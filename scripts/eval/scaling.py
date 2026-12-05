"""Data scaling and data efficiency (supplement Fig. 5, Table 5, and the data-efficiency rows of
Table 3), evaluated from a list of checkpoints.

    python scripts/eval/scaling.py CKPT_LIST DATA_ROOT OUT_DIR [--set velocity|plate14]

CKPT_LIST: one checkpoint per line, `label N path/to/ckpt.npz` (# starts a comment); every line
with the same (label, N) is one seed of that point. DATA_ROOT is as for scripts/battery.py.

--set velocity  (Fig. 5) the five velocity test impacts, dump_plate_1_21..25; a point is the mean
                over seeds of each seed's mean KEwCD over the five impacts.
--set plate14   (Table 5, Table 3 data-efficiency rows) the 14-case test set; a point is the
                mean +- sd over seeds of each seed's median KEwCD, with pooled outcome rates.
Rollouts: 50 steps from frame 0, as scripts/battery.py.

Checkpoint selection (supplement §D, Training Details): no run stops early, but these runs are
scored at the checkpoint with the best rollout-shape score on the validation impact
(dump_plate_1_21, 4549 m/s; also one of the five velocity cases and of the 14 test cases), or at
their last epoch where training saved no such checkpoint: the data-scaling runs of SHIELD, GNS
and SEGNN, the data-efficiency rows, GNS-big at N = 3, GNS seeds 1 and 42, SEGNN seed 2. The
checkpoints listed must therefore be the best-validation ones where they exist.

Published points: Fig. 5 (velocity, seeds 1/5/42 for SHIELD) SHIELD 3.41 / 3.04 / 3.10 / 3.00,
GNS 18.79 / 10.78 / 7.15 / 7.49, SEGNN 14.11 / 11.71 / 12.29 / 12.44 at N = 3 / 5 / 10 / 20.
Table 5 (plate14, seeds 1/11/42, best validation): SHIELD N=20 2.81, sign flip N=20 8.15;
Table 3: SHIELD N=3 2.79, sign flip N=3 5.43. Released checkpoints cover only the SHIELD N = 3
point of Fig. 5 (bodylevel_stab_s1, _s5, _s42, epoch_100, which give 3.42 against the published 3.41); the
other points need checkpoints not yet in the release.
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with python -I
from _common import models, name_of, run_cases, summarize
from battery import GEOMETRY, VELOCITY, case_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_list")
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--set", default="velocity", choices=["velocity", "plate14"])
    a = ap.parse_args()
    names = VELOCITY if a.set == "velocity" else VELOCITY + GEOMETRY
    cases = [(c, case_path(a.root, c), case_path(a.root, c)) for c in names]
    points = defaultdict(dict)
    for line in open(a.ckpt_list):
        line = line.split("#")[0].split()
        if not line:
            continue
        label, n, ck = line[0], int(line[1]), line[2]
        model, meta = models.load(ck)
        rows = run_cases(model, meta, cases, os.path.join(a.out, f"{label}_n{n}", name_of(ck)), 50)
        points[(label, n)][name_of(ck)] = [r for r in rows if r["case"] in names]
    for (label, n), per_seed in sorted(points.items()):
        if a.set == "velocity":
            means = [np.mean([r["kewcd_pct"] for r in rows]) for rows in per_seed.values()]
            print(f"{label} N={n}  velocity-test KEwCD {np.mean(means):.2f}  (seeds {len(means)}: "
                  + ", ".join(f"{s} {m:.2f}" for s, m in zip(per_seed, means)) + ")")
        else:
            summarize(per_seed, f"{label} N={n}")


if __name__ == "__main__":
    main()
