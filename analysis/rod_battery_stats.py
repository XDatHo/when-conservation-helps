"""The 20-impact rod battery (main §6.4; supp. Table 15 and its caption).

Per impact: mean Chamfer distance over the three seeds of each arm; summary: median over impacts.
Gap = projected (central) minus unprojected; |gap| <= 0.01 mm is a tie. Exact two-sided sign test on
the non-tied impacts; 95% bootstrap CI of the mean gap (20,000 resamples, rng 0).

Paper: cap formation (frame 22) "worse on all 17 impacts that separate the models (median +0.067 mm
over all 20, p=1.5e-5)", "95% CI [+0.051, +0.092]"; settling (frame 50) "better on all 20 (median
-0.652 mm)", "seed 42 reads +0.340 mm, the other two -0.375 and -1.910 mm"; net-torque arm "worse than
the unprojected model on 19 of 20 impacts (median +0.037 mm, p=4e-5), and at settling it ties
(median -0.045 mm, p=0.06)". Supp. Table 15 rows are the per-impact means printed with --table.

  python analysis/rod_battery_stats.py --arm off off_s{1,3,42}.jsonl --arm central central_s*.jsonl \
      [--arm torque torque_s*.jsonl] [--table] [--cases 4 3 5 6 10]
`--cases` replaces the 20 battery impacts: `4 3 5 6 10` gives supp. Table 16 (the earlier five rods,
mean ± sd over seeds with --table; "unprojected better on 9 of 15 pairs, five ties, one reversal; median
gap 0.06 mm" = the seed x impact line, where |gap| < 0.05 mm is a tie); `11 12 14 16 18 19` the six
low-velocity rods ("median gap 0.008 mm, three of the six pairs tied": per-impact gaps 0.000, 0.000 and
0.007 mm are below 0.01 mm).
Each file is the cells.jsonl of one seed (scripts/rod_battery.py or analysis/rod_cells.py); the seed is
read from the file name (..._s<seed>.jsonl or .../<run>_s<seed>/cells.jsonl).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cells import seed_of  # noqa: E402
from stats import bootstrap_ci, sign_test  # noqa: E402

TAU = 0.01
PAIR_TAU = 0.05
BATTERY = [3, 5, 6, 10, 13, 15, 17, 20] + list(range(21, 33))
FRAMES = {"cap": "cap formation (frame 22)", "settle": "settling (frame 50)"}


def load(files):
    """{seed: {case: {frame: mm}}}"""
    out = {}
    for f in files:
        rows = [json.loads(line) for line in open(f) if line.strip()]
        out[seed_of(f)] = {r["case"]: {k: r[f"chamfer_{k}_mm"] for k in FRAMES} for r in rows}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", nargs="+", action="append", required=True, metavar=("NAME", "FILE"))
    ap.add_argument("--table", action="store_true", help="print the per-impact rows of supp. Table 15")
    ap.add_argument("--cases", type=int, nargs="+", default=BATTERY, help="rod numbers k of dump_tror_<k>")
    a = ap.parse_args()
    arms = {x[0]: load(x[1:]) for x in a.arm}
    have = set.intersection(*(set(cs) for arm in arms.values() for cs in arm.values()))
    cases = [f"dump_tror_{k}" for k in a.cases if f"dump_tror_{k}" in have]
    print(f"impacts scored by every seed of every arm: {len(cases)}; seeds "
          + ", ".join(f"{k} {sorted(v)}" for k, v in arms.items()))
    names = list(arms)
    pairs = [(x, "off") for x in names if x != "off"] + (
        [("central", "torque")] if {"central", "torque"} <= set(names) else [])
    for fr, title in FRAMES.items():
        m = {k: np.array([np.mean([arm[s][c][fr] for s in arm]) for c in cases]) for k, arm in arms.items()}
        print(f"\n=== {title} ===  medians: " + "  ".join(f"{k} {np.median(v):.3f}" for k, v in m.items()))
        for x, y in pairs:
            d = m[x] - m[y]
            t, (lo, hi) = sign_test(d, TAU), bootstrap_ci(d)
            print(f"  {x} - {y}: median {t['median']:+.3f} mm | {x} worse on {t['positive']}/{t['n']} non-ties "
                  f"({t['ties']} ties) | sign test p={t['p']:.2g} | 95% CI [{lo:+.3f}, {hi:+.3f}]")
            common = sorted(set(arms[x]) & set(arms[y]))
            per_seed = {s: np.median([arms[x][s][c][fr] - arms[y][s][c][fr] for c in cases]) for s in common}
            print("     per-seed median gap: " + ", ".join(f"s{s} {v:+.3f}" for s, v in per_seed.items()))
            g = np.round([arms[x][s][c][fr] - arms[y][s][c][fr] for s in common for c in cases], 6)
            print(f"     seed x impact pairs: {x} worse on {int((g >= PAIR_TAU).sum())}/{len(g)}, "
                  f"{int((np.abs(g) < PAIR_TAU).sum())} ties (|gap| < {PAIR_TAU}), "
                  f"{int((g <= -PAIR_TAU).sum())} reversed, median {np.median(g):+.3f}")
        if a.table and {"central", "off"} <= set(names):
            print(f"  {'case':<14}{'proj (mean ± sd)':>18}{'unproj':>14}{'gap':>8}   per-seed gaps")
            for i, c in enumerate(cases):
                sd = {k: np.std([arms[k][s][c][fr] for s in arms[k]], ddof=1) for k in ("central", "off")}
                g = [arms["central"][s][c][fr] - arms["off"][s][c][fr] for s in sorted(arms["off"])]
                print(f"  {c:<14}{m['central'][i]:9.2f} ± {sd['central']:.2f}{m['off'][i]:8.2f} ± {sd['off']:.2f}"
                      f"{m['central'][i] - m['off'][i]:+8.3f}   " + " ".join(f"{x:+.2f}" for x in g))
