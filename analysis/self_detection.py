"""Self-detection of failing rollouts at inference (main §6.6).

Paper: "a rollout whose kinetic energy climbs instead of decaying is likely failing (precision 0.88,
recall 0.82 over 172 rollouts of SHIELD and its twin; 0.93 and 0.78 on SHIELD alone)".
Detector: flag a rollout when ke_peak = max_t KE(t) / KE(0) of its own rollout exceeds 1.2 (KE from
finite-difference velocities of the stored positions, uniform mass). Label: the rollout blew up, i.e.
its frame-averaged KE drift against the ground truth exceeds +100%. The threshold was chosen on the
same 172 rollouts (no held-out split).

Input: a JSON whose "rows" list holds one object per rollout with `fam` (model), `ke_peak` and
`ke_drift` (percent), as written by the published detector run (`runtime_detector_eval.json`; the
172 stored rollouts it was computed from are not on disk any more).

  python analysis/self_detection.py runtime_detector_eval.json [--tau 1.2]
The 172 rollouts are SHIELD `bl` seeds {2, 7, 18, 23, 31, 44} x 14 cases plus `bl_s3` on its 4 surviving
cases (88), and the sign-flipped twin `abl_momsym` seeds {1, 5, 11, 13, 21, 42} x 14 (84).
"""
import argparse
import json


def score(rows, tau):
    tp = sum(r["ke_peak"] > tau and r["ke_drift"] > 100 for r in rows)
    fp = sum(r["ke_peak"] > tau and not r["ke_drift"] > 100 for r in rows)
    fn = sum(not r["ke_peak"] > tau and r["ke_drift"] > 100 for r in rows)
    pos = tp + fn
    return (f"n={len(rows):3d} blown up {pos:3d}  TP {tp} FP {fp} FN {fn}  "
            f"precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(pos, 1):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("detector_json")
    ap.add_argument("--tau", type=float, default=1.2)
    a = ap.parse_args()
    rows = [r for r in json.load(open(a.detector_json))["rows"] if r.get("found", 1)]
    print("pooled      ", score(rows, a.tau))
    for fam in sorted({r["fam"] for r in rows}):
        print(f"{fam:<12}", score([r for r in rows if r["fam"] == fam], a.tau))
