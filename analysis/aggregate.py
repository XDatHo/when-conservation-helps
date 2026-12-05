"""Aggregate cell files into the rows of supp. Table 3 (and every KEwCD quoted from it).

Per model: KEwCD = mean ± sd over seeds of the per-seed median over test cases; outcome-class rates
pooled over all rollouts (supp. Table 3 caption); median KE drift pooled over rollouts. A rollout that
meets both the collapse and the under-react rule counts as under-reacting, as in the published table
(it decides SEGNN's 98% under-react; `--collapse-first` gives the other order).

  python analysis/aggregate.py --arm SHIELD cells_bl_s*.txt --arm GNS cells_gns_s*.txt
  python analysis/aggregate.py --cases sims14 --drop dump_plate_1_21 --arm ...   # supp. §D
  python analysis/aggregate.py --cases velocity --arm ...                         # velocity test set
  python analysis/aggregate.py --cases dump_plate_1_21 --per-seed --arm ...        # one case, every seed
  python analysis/aggregate.py --metric chamfer_mm --arm ... results/*/cells.jsonl # supp. Table 14 (CD, EMD)

`--metric chamfer_mm` / `emd_mm` reads the symmetric metrics that `scripts/battery.py` writes (final
frame, mm); supp. Table 14 reports them as per-seed median over the 14 cases, mean ± sd over seeds.

`--drop dump_plate_1_21` gives the supp. §D sentence "Dropping it lowers every model's KEwCD and
changes no ranking: SHIELD 3.03% to 2.99%, the sign-flipped twin 6.13% to 5.80%, GNS 8.49% to 7.81%,
SEGNN 10.75% to 10.33%, GENERIC 9.21% to 8.18%; epsilon 3.02 vs 4.36 to 2.96 vs 4.14".
"""
import argparse
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells as C  # noqa: E402

CASES = {"all": None, "sims14": C.SIMS14, "velocity": C.VELOCITY}
CLASSES = ("plausible", "explode", "under-reacts", "collapse")


def row(name, arm, under_first, metric="kewcd"):
    meds = C.seed_medians(arm, metric)
    m, sd = C.mean_sd(meds.values())
    pool = [c for cs in arm.values() for c in cs.values()]
    cls = [C.outcome(c["vel_ratio"], c["ke_drift"], under_first) for c in pool]
    rates = " ".join(f"{100 * cls.count(k) / len(cls):5.1f}" for k in CLASSES)
    drift = 100 * st.median(c["ke_drift"] for c in pool)
    return f"{name:<24} {m:6.2f} ± {sd:4.2f} {len(meds):5d} {len(pool):5d}   {rates}   {drift:+8.0f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", nargs="+", action="append", required=True, metavar=("NAME", "FILE"))
    ap.add_argument("--cases", nargs="+", default=["all"], help="all, sims14, velocity, or case names")
    ap.add_argument("--metric", default="kewcd", help="kewcd, or chamfer_mm / emd_mm (cells.jsonl only)")
    ap.add_argument("--per-seed", action="store_true", help="also print each seed's median")
    ap.add_argument("--drop", nargs="*", default=[], help="test cases to leave out")
    ap.add_argument("--collapse-first", action="store_true",
                    help="count a rollout meeting both the collapse and under-react rules as collapsed "
                         "(default: under-reacts, as the published supp. Table 3 rates did)")
    a = ap.parse_args()
    print(f"cases={a.cases} drop={a.drop or '-'} overlap={'collapse' if a.collapse_first else 'under-reacts'}")
    print(f"{'model':<24} {a.metric:>13} {'seeds':>5} {'rolls':>5}   "
          f"{'good':>5} {'expl':>5} {'under':>5} {'coll':>5}   {'medKEdrift%':>8}")
    cases = CASES[a.cases[0]] if a.cases[0] in CASES else a.cases
    for name, *files in a.arm:
        arm = C.load_arm(files, cases, a.drop)
        print(row(name, arm, not a.collapse_first, a.metric))
        if a.per_seed:
            print("    " + "  ".join(f"s{s} {v:.3f}" for s, v in sorted(C.seed_medians(arm, a.metric).items())))
