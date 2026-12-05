"""Exact two-sided Mann-Whitney tests between two models (unpaired).

Produces:
- supp. Table 11 / Fig. 8: SHIELD against its sign-flipped twin, "exact Mann-Whitney p=7.4e-7" on the
  12 per-seed median KEwCDs of each (the distributions separate completely; SHIELD 3.03, twin 6.13):
    python analysis/mann_whitney.py --a SHIELD cells_bl_s*.txt --b signflip cells_abl_momsym_s*.txt --paired-seeds
- main §6.1 (data scaling): "SHIELD's four points do not differ from one another (Mann-Whitney over 15
  rollouts each, p>0.09)" — per-rollout KEwCD on the 5 velocity cases x 3 seeds, every pair of N:
    python analysis/mann_whitney.py --per-rollout --cases velocity \
        --a N3 scaling_best_results.txt::blbest_n3 --b N20 scaling_best_results.txt::blbest_n20
  (one call per pair; smallest p = 0.0975 for N=3 vs N=20 with the exact method; the published 0.0929
  used scipy's tie-corrected normal approximation)
  and "SHIELD scores below GNS at N=20 on every seed, but three seeds per point cannot reach p<0.10"
  (3 vs 3 per-seed means, --seed-stat mean; complete separation gives the smallest attainable p, 0.10).

`--paired-seeds` keeps only seeds present in both models (the sign-flip panel pairs 12 seeds).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells as C  # noqa: E402
from stats import mann_whitney  # noqa: E402

CASES = {"all": None, "sims14": C.SIMS14, "velocity": C.VELOCITY}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True, metavar=("NAME", "FILE"))
    ap.add_argument("--b", nargs="+", required=True, metavar=("NAME", "FILE"))
    ap.add_argument("--cases", choices=CASES, default="sims14")
    ap.add_argument("--per-rollout", action="store_true", help="test rollouts, not per-seed values")
    ap.add_argument("--seed-stat", choices=("median", "mean"), default="median")
    ap.add_argument("--paired-seeds", action="store_true")
    a = ap.parse_args()
    arms = {x[0]: C.load_arm(x[1:], CASES[a.cases]) for x in (a.a, a.b)}
    if a.paired_seeds:
        keep = set.intersection(*(set(v) for v in arms.values()))
        arms = {k: {s: v[s] for s in keep} for k, v in arms.items()}
    vals = {}
    for name, arm in arms.items():
        if a.per_rollout:
            vals[name] = [c["kewcd"] for s in sorted(arm) for c in arm[s].values()]
        else:
            f = np.median if a.seed_stat == "median" else np.mean
            vals[name] = [float(f([c["kewcd"] for c in arm[s].values()])) for s in sorted(arm)]
        v = vals[name]
        print(f"{name:<12} n={len(v):3d} mean {np.mean(v):.2f}  sd {np.std(v, ddof=1):.2f}  "
              f"min {min(v):.2f}  max {max(v):.2f}  seeds {sorted(arm)}")
    (na, va), (nb, vb) = vals.items()
    r = mann_whitney(va, vb)
    print(f"exact two-sided Mann-Whitney {na} vs {nb}: U={r['U']:.1f}  p={r['p']:.3g}"
          f"{'  (complete separation)' if max(va) < min(vb) or max(vb) < min(va) else ''}")
