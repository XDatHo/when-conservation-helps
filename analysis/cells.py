"""Read per-rollout score files ("cells") and apply the paper's aggregation rule.

A cell is one rollout of one checkpoint on one test case. Two file formats are read:

- `cells.jsonl` written by `scripts/battery.py` (one JSON object per case, `ke_drift` as a fraction);
- the published ledgers `cells_<run>.txt` (lines `CELL | <run> | <case> | kew_cd=... vel_ratio=...
  ke_drift=+12.3`, KEwCD and KE drift in percent). Re-runs were appended to the same ledger, so the
  last line for a case wins; failed lines (`INFER_FAILED`, non-finite KEwCD) are skipped;
- older multi-run ledgers with lines `RESULT | <run>_s<seed>_<case> | ... KE-drift -14.9%  vel-ratio 0.94
  ... KE-weighted-Chamfer 4.51% ...` (e.g. the data-scaling ledger). Pass them as `FILE::<run prefix>`,
  e.g. `scaling_best_results.txt::blbest_n3`, to select one model; the seed comes from the label.

Aggregation used for every KEwCD in the paper: the median over a seed's test cases, then
mean ± sample sd over seeds (supp. Table 3 caption: "mean ± sd of per-seed medians").
Outcome classes follow supp. Table 3 and `shield.metrics.outcome`.

KE drift in the legacy ledgers is corrected on load. The legacy rollout writer stored particle mass as
(m / (s + 1e-8)) * s = LEGACY_MASS * m for the plate mass scale s, and its drift used that stored mass,
so every ledger drift is low by that factor. `_true_drift` undoes it exactly; the paper prints the
corrected values (camera-ready). `cells.jsonl` from `scripts/battery.py` stores true masses and is not touched.
"""
import json
import re
import statistics as st
from pathlib import Path

VELOCITY = [f"dump_plate_1_2{i}" for i in range(1, 6)]
GEOMETRY = ["dump_plate_2_21", "dump_plate_2_22", "dump_plate_3_21", "dump_plate_3_22",
            "dump_plate_geom_4", "dump_plate_geom_39", "dump_plate_geom_11", "dump_plate_geom_27",
            "dump_plate_geom_38"]
SIMS14 = VELOCITY + GEOMETRY
VALIDATION = "dump_plate_1_21"  # validation impact of every plate run; also one of the 14 test cases

LEGACY_MASS = 0.971254  # stored/true mass in every published plate rollout, measured per family


def _true_drift(pct):
    """Ledger KE drift (percent, legacy stored mass) -> fraction with the true mass."""
    return (1.0 + pct / 100.0) / LEGACY_MASS - 1.0


_NUM = r"[-+]?(?:nan|inf|\d+\.?\d*(?:[eE][-+]?\d+)?)"
_LINE = re.compile(rf"CELL \| (?P<run>\S+) \| (?P<case>\S+) \|.*?kew_cd=(?P<kew>{_NUM})")
_FIELD = {k: re.compile(rf"\b{k}=(?P<v>{_NUM})") for k in ("vel_ratio", "ke_drift")}


def load(path):
    """{case: {"kewcd": %, "vel_ratio": ratio, "ke_drift": fraction}} for one cell file."""
    out = {}
    path = Path(path)
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if path.suffix == ".jsonl":
            d = json.loads(line)
            out[d["case"]] = {"kewcd": d["kewcd_pct"], "vel_ratio": d["vel_ratio"], "ke_drift": d["ke_drift"],
                              **{k: d[k] for k in ("chamfer_mm", "emd_mm") if k in d}}
            continue
        m = _LINE.search(line)
        if not m or not _finite(float(m.group("kew"))):
            continue
        rec = {"kewcd": float(m.group("kew"))}
        for k, rx in _FIELD.items():
            f = rx.search(line)
            rec[k] = float(f.group("v")) if f else float("nan")
        rec["ke_drift"] = _true_drift(rec["ke_drift"])  # ledgers print percent
        out[m.group("case")] = rec
    return out


_RESULT = re.compile(rf"RESULT \| (?P<run>\S+?)_s(?P<seed>\d+)_(?P<case>dump_\S+) \|.*?KE-drift (?P<kd>{_NUM})%"
                     rf".*?vel-ratio (?P<vr>{_NUM}).*?KE-weighted-Chamfer (?P<kew>{_NUM})%")


def load_result_ledger(path, prefix):
    """{seed: {case: cell}} for the runs `<prefix>_s<seed>` of a RESULT ledger (last line wins)."""
    arm = {}
    for m in map(_RESULT.search, Path(path).read_text().splitlines()):
        if m and m.group("run") == prefix:
            arm.setdefault(int(m.group("seed")), {})[m.group("case")] = {
                "kewcd": float(m.group("kew")), "vel_ratio": float(m.group("vr")),
                "ke_drift": _true_drift(float(m.group("kd")))}
    return arm


def seed_of(path):
    """Seed parsed from a file name ending in `_s<seed>.txt` or a directory `<run>_s<seed>/cells.jsonl`."""
    m = re.search(r"_s(\d+)(?:\.txt|\.jsonl|/cells\.jsonl)$", str(path))
    if not m:
        raise ValueError(f"cannot read the seed from {path}")
    return int(m.group(1))


def load_arm(paths, cases=None, drop=()):
    """{seed: {case: cell}} for one model; `cases` restricts and orders the test cases, `drop` removes some."""
    arm = {}
    for p in paths:
        if "::" in str(p):
            for seed, cells in load_result_ledger(*str(p).split("::")).items():
                keep = cases if cases is not None else list(cells)
                arm[seed] = {c: cells[c] for c in keep if c in cells and c not in drop}
            continue
        cells = load(p)
        keep = cases if cases is not None else list(cells)
        arm[seed_of(p)] = {c: cells[c] for c in keep if c in cells and c not in drop}
    return arm


def seed_medians(arm, key="kewcd"):
    return {s: st.median(c[key] for c in cells.values()) for s, cells in arm.items() if cells}


def mean_sd(values):
    values = list(values)
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def outcome(vel_ratio, ke_drift, under_first=False):
    """Supp. Table 3: explode = ratio > 2; collapse = ratio < 0.5 or drift < -50%;
    under-reacts = drift > +100% at ratio <= 2; plausible otherwise.

    A rollout can meet both the collapse and the under-react rule (ratio < 0.5 with drift > +100%).
    The published class rates of supp. Table 3 counted it as under-reacting (`under_first=True`);
    the epsilon-control blow-up count (main §6.2) and `shield.metrics.outcome` count it as collapsed.
    """
    if vel_ratio > 2:
        return "explode"
    if under_first and ke_drift > 1.0:
        return "under-reacts"
    if vel_ratio < 0.5 or ke_drift < -0.5:
        return "collapse"
    if ke_drift > 1.0:
        return "under-reacts"
    return "plausible"


def _finite(x):
    return x == x and abs(x) != float("inf")
