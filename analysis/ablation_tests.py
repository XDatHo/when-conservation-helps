"""Leave-one-out ablation rows of supp. Table 11 (and main §6.2) with their sign tests.

Paper (Table 11): SPH features 3.03 -> 3.32 (+0.29, p=0.69); GRU memory 3.03 -> 3.14 (+0.11, p=0.69);
FiLM gate 3.03 -> 3.18 (+0.15, p=0.69); per-particle decoder 3.03 -> 10.61 (+7.58, 6/6 worse, p=0.031).
"4 of 6 seeds are worse in each component row"; "One full-SHIELD seed in the six-seed pool is an outlier
(3.97%); without it the memory row's Delta is +0.38". Main §6.2: "every one of its [decoder] seeds is
worse than every SHIELD seed". Test: exact two-sided sign test on the per-seed median differences.
Main §6.4 (central-force variant): "On the two seeds where both models are scored on all 14 cases, a
trained central-force variant is 0.04 to 0.21 points better in KEwCD" = --control cells_bl_s{1,42}
--removed central cells_angmom_plate_s*.txt (the per-seed differences).

  python analysis/ablation_tests.py --control cells_bl_s{1,5,11,13,21,42}.txt \
      --removed SPH cells_abl_nosphv26_s*.txt --removed GRU cells_abl_nomem6_s*.txt ...
`--drop-seed 21` repeats every row without that seed.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells as C  # noqa: E402
from stats import sign_test  # noqa: E402


def compare(ctrl, rem, name):
    seeds = sorted(set(ctrl) & set(rem))
    c, r = np.array([ctrl[s] for s in seeds]), np.array([rem[s] for s in seeds])
    t = sign_test(r - c)
    sep = "every seed worse than every control seed" if r.min() > c.max() else "distributions overlap"
    print(f"{name:<12} control {c.mean():.2f}  removed {r.mean():.2f}  delta {r.mean() - c.mean():+.2f}  "
          f"worse {t['positive']}/{t['n']}  sign-test p={t['p']:.4f}  ({sep})")
    print("    per-seed diff: " + "  ".join(f"s{s} {x:+.2f}" for s, x in zip(seeds, r - c)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control", nargs="+", required=True)
    ap.add_argument("--removed", nargs="+", action="append", required=True, metavar=("NAME", "FILE"))
    ap.add_argument("--drop-seed", type=int, action="append", default=[])
    a = ap.parse_args()
    ctrl = C.seed_medians(C.load_arm(a.control, C.SIMS14))
    print("control per-seed medians:", {s: round(v, 3) for s, v in sorted(ctrl.items())})
    for name, *files in a.removed:
        rem = C.seed_medians(C.load_arm(files, C.SIMS14))
        compare(ctrl, rem, name)
        for s in a.drop_seed:
            compare({k: v for k, v in ctrl.items() if k != s}, {k: v for k, v in rem.items() if k != s},
                    f"{name}-s{s}")
