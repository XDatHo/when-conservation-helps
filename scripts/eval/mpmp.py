"""24-case multi-projectile multi-plate test set (main §6.1; supplement Table 3, "Multi-projectile
test set" rows, and Table 4, capacity scaling).

    python scripts/eval/mpmp.py MPMP_ROOT REMAP_ROOT OUT_DIR CKPT.npz [CKPT.npz ...] [--compare LEDGER]

MPMP_ROOT holds the original simulations, dump_mpmp_<k>/volume.h5part (k = 1..24); they are the
ground truth every rollout is scored against. REMAP_ROOT holds the model-facing copies with the
part ids remapped to the training vocabulary (projectiles -> 1, plates -> 2; scripts/data/),
as mpmp_<k>/volume.h5part or mpmp_<k>.h5part. Only `part` differs between the two files.

Protocol (as published): roll out 60 steps from frame 0 of the remapped copy (61 frames,
eval_rollout_steps=60), radius graph r_cut = 1.5 mm, score every frame shared with the ground
truth; outcome classes from shield.metrics.outcome. Each checkpoint writes OUT_DIR/<name>/cells.jsonl;
with several checkpoints the pooled statistics (mean +- sd of per-seed median KEwCD, outcome
rates) are printed at the end.

Paper checkpoints (6 seeds each):
  SHIELD  bl_s2, bl_s7, bl_s18, bl_s23, bl_s31, bl_s44                (epoch_100)
  GNS     gns_s1, gns_s5, gns_s11, gns_s13, gns_s21, gns_s42
  SEGNN   segnn_s1, segnn_s5, segnn_s11, segnn_s13, segnn_s21, segnn_s42
--compare takes a published cell file, e.g. figures/data/ledgers/multiprojood__cells_shield_s2.txt.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with python -I
from _common import compare, models, name_of, run_cases, summarize

CASES = [f"mpmp_{k}" for k in range(1, 25)]


def remapped(root, case):
    for p in (os.path.join(root, case, "volume.h5part"), os.path.join(root, case + ".h5part")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no remapped copy of {case} under {root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mpmp_root")
    ap.add_argument("remap_root")
    ap.add_argument("out")
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--compare", help="published cell file for a single checkpoint")
    a = ap.parse_args()
    cases = [(c, remapped(a.remap_root, c), os.path.join(a.mpmp_root, f"dump_{c}", "volume.h5part")) for c in CASES]
    per_seed = {}
    for ck in a.ckpts:
        model, meta = models.load(ck)
        per_seed[name_of(ck)] = run_cases(model, meta, cases, os.path.join(a.out, name_of(ck)), a.steps)
        summarize({name_of(ck): per_seed[name_of(ck)]}, name_of(ck))
    if len(per_seed) > 1:
        summarize(per_seed, "POOLED")
    if a.compare:
        compare(per_seed[name_of(a.ckpts[-1])], a.compare)


if __name__ == "__main__":
    main()
