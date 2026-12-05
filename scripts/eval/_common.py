"""Shared pieces of the evaluation drivers in scripts/eval/.

run_cases: roll a checkpoint out on each case, save the rollout, score it against the ground
truth with shield.metrics, and append one JSON line per case to OUT/cells.jsonl (a rerun skips
cases already there). summarize: the paper's statistics for a set of checkpoints (seeds).
read_ledger / compare: check results against a published cell file (`CELL | model | case | ...`).

Numerics follow the published runs: padded neighbour slots are counted unless
SHIELD_MASK_PADDING=1 (shield.model.COUNT_PADDING), and each checkpoint's meta says whether
predicted frames enter the past-velocity inputs (fill_history).
"""
import json
import os
import re
import sys

import numpy as np

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from shield import models  # noqa: E402
from shield.data import load_trajectory  # noqa: E402
from shield.metrics import score_rollout  # noqa: E402
from shield.rollout import rollout, save_h5part  # noqa: E402

CLASSES = ("plausible", "explode", "under-reacts", "collapse")


def name_of(ckpt):
    return os.path.splitext(os.path.basename(ckpt))[0]


def run_cases(model, meta, cases, out, steps, save=True):
    """cases: iterable of (case, model_input.h5part, ground_truth.h5part). Returns all rows in OUT/cells.jsonl.

    The model starts from frame 0 of the input file; scores use the ground-truth file, so an input
    that differs only in its labels (e.g. remapped part ids) is scored against the original."""
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "cells.jsonl")
    done = {json.loads(l)["case"] for l in open(log)} if os.path.exists(log) else set()
    for case, inp, gt in cases:
        if case in done:
            continue
        traj = load_trajectory(inp, max_frames=steps + 1)
        pos, vel = rollout(model, traj, meta["scales"], meta["r_cut"], steps=steps,
                           max_neighbors=meta.get("max_neighbors", 64),
                           fill_history=meta.get("fill_history", False))
        roll = os.path.join(out, case + ".h5part")
        save_h5part(roll, pos, vel, traj)
        res = {"case": case, **score_rollout(roll, gt)}
        if not save:
            os.remove(roll)
        print(json.dumps(res), flush=True)
        with open(log, "a") as f:
            f.write(json.dumps(res) + "\n")
    return [json.loads(l) for l in open(log)]


def summarize(per_seed, label=""):
    """per_seed: {seed name: [rows]}. Prints and returns the paper's statistics: KEwCD as mean +- sd
    of per-seed medians, the pooled outcome rates, and the pooled median KE drift."""
    med = np.array([np.median([r["kewcd_pct"] for r in rows]) for rows in per_seed.values()])
    pooled = [r for rows in per_seed.values() for r in rows]
    rates = {c: 100.0 * np.mean([r["outcome"] == c for r in pooled]) for c in CLASSES}
    drift = 100.0 * np.median([r["ke_drift"] for r in pooled])
    sd = med.std(ddof=1) if len(med) > 1 else 0.0
    print(f"{label}  KEwCD {med.mean():.2f} +- {sd:.2f}  seeds {len(med)}  cells {len(pooled)}  "
          + "  ".join(f"{c} {rates[c]:.0f}%" for c in CLASSES) + f"  median KE drift {drift:+.0f}%", flush=True)
    return {"kewcd_mean": float(med.mean()), "kewcd_sd": float(sd), "seeds": len(med), "cells": len(pooled),
            "rates_pct": rates, "median_ke_drift_pct": float(drift)}


def read_ledger(path):
    """{case: {kew_cd, vel_ratio, ke_drift (fraction)}} from a published `CELL | model | case | k=v ...` file."""
    out = {}
    for line in open(path):
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4 or parts[0] != "CELL":
            continue
        kv = dict(re.findall(r"(\w+)=([-+\w.]+)", parts[3]))
        if "kew_cd" in kv:
            out[parts[2]] = {"kew_cd": float(kv["kew_cd"]), "vel_ratio": float(kv["vel_ratio"]),
                             "ke_drift": float(kv["ke_drift"]) / 100.0}
    return out


def compare(rows, ledger_path, key=lambda case: case):
    """Print clean vs published per case and the summary differences."""
    pub = read_ledger(ledger_path)
    dk, dv = [], []
    print(f"{'case':<12} {'KEwCD clean':>11} {'pub':>7} {'vr clean':>9} {'pub':>6} {'drift clean':>11} {'pub':>7}")
    for r in rows:
        p = pub.get(key(r["case"]))
        if p is None:
            continue
        dk.append(r["kewcd_pct"] - p["kew_cd"])
        dv.append(r["vel_ratio"] - p["vel_ratio"])
        print(f"{r['case']:<12} {r['kewcd_pct']:>11.3f} {p['kew_cd']:>7.3f} {r['vel_ratio']:>9.3f} {p['vel_ratio']:>6.3f} "
              f"{100 * r['ke_drift']:>+10.1f}% {100 * p['ke_drift']:>+6.1f}%")
    if dk:
        mk = [r["kewcd_pct"] for r in rows if key(r["case"]) in pub]
        mp = [pub[key(r["case"])]["kew_cd"] for r in rows if key(r["case"]) in pub]
        print(f"matched {len(dk)} cells | median KEwCD clean {np.median(mk):.3f} pub {np.median(mp):.3f} | "
              f"max |dKEwCD| {np.max(np.abs(dk)):.3f} | max |d vel ratio| {np.max(np.abs(dv)):.3f}", flush=True)
