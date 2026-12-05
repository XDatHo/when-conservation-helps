"""The epsilon control (main §6.2; supp. Table 11, first row).

Paper: "KEwCD rises from 3.02% to 4.36% (+1.34 points) and is worse on 11 of 12 seeds (p=0.0005)"
(exact one-sided paired randomisation over all 2^12 sign swaps of the per-seed median differences,
pre-registered), and "The pooled rate of exploding or collapsing rollouts also rises, from 17% to 29%,
mostly through new collapses (explosions 17% to 18%); per seed the change is not significant (p=0.10)"
(same test on each seed's blow-up rate over its 14 rollouts). Four seeds have no change, so many sign
swaps tie the observed mean; counting them (as an exact test must) gives one-sided p = 0.098 (printed 0.10). The
submitted paper's 0.086 compared floats and lost some of the ties to round-off.

  python analysis/eps_control.py --eps0 cells_epsc_e0_s*.txt --eps1 cells_epsc_e10_s*.txt
Pairs are matched by the seed in the file name; only seeds with all 14 cases in both arms count.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells as C  # noqa: E402
from stats import paired_randomisation  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps0", nargs="+", required=True)
    ap.add_argument("--eps1", nargs="+", required=True)
    a = ap.parse_args()
    arms = {k: C.load_arm(v, C.SIMS14) for k, v in (("eps0", a.eps0), ("eps1", a.eps1))}
    seeds = sorted(s for s in arms["eps0"] if len(arms["eps0"][s]) == 14 and len(arms["eps1"].get(s, {})) == 14)
    med = {k: C.seed_medians(arm) for k, arm in arms.items()}

    print(f"{'seed':>5} {'eps=0':>7} {'eps=1':>7} {'diff':>7}")
    for s in seeds:
        print(f"{s:>5} {med['eps0'][s]:7.3f} {med['eps1'][s]:7.3f} {med['eps1'][s] - med['eps0'][s]:+7.3f}")
    d = [med["eps1"][s] - med["eps0"][s] for s in seeds]
    r = paired_randomisation(d)
    print(f"\nKEwCD: eps=0 {np.mean([med['eps0'][s] for s in seeds]):.2f}%  eps=1 "
          f"{np.mean([med['eps1'][s] for s in seeds]):.2f}%  mean diff {r['mean']:+.2f} points, worse on "
          f"{r['positive']}/{r['n']} seeds, exact paired randomisation p one-sided {r['p_one']:.5f}, "
          f"two-sided {r['p_two']:.5f}")

    print("\nblow-ups (explode or collapse), pooled over seeds x 14 cases:")
    rate = {}
    for k, arm in arms.items():
        cls = {s: [C.outcome(c["vel_ratio"], c["ke_drift"]) for c in arm[s].values()] for s in seeds}
        pool = [x for v in cls.values() for x in v]
        ex, co = pool.count("explode"), pool.count("collapse")
        n = len(pool)
        print(f"  {k}: explode {ex}/{n} = {100 * ex / n:.1f}%  collapse {co}/{n} = {100 * co / n:.1f}%  "
              f"blow-up {ex + co}/{n} = {100 * (ex + co) / n:.1f}%")
        rate[k] = {s: 100 * (v.count("explode") + v.count("collapse")) / len(v) for s, v in cls.items()}
    r = paired_randomisation([rate["eps1"][s] - rate["eps0"][s] for s in seeds])
    print(f"  per-seed paired change {r['mean']:+.1f} points, higher on {r['positive']}/{r['n']} seeds, "
          f"exact paired randomisation p one-sided {r['p_one']:.5f}, two-sided {r['p_two']:.5f}")
