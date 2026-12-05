"""Cross-material zero-shot: copper and titanium plates (supplement Table 13 and the titanium
statement in the supplement's cross-material section and main §7 limitations).

    python scripts/eval/multimat.py CKPT.npz MULTIMAT_ROOT OUT_DIR [--material cu|ti] [--ti-descriptor]

Checkpoint: mm_fsep_s42 (multimat_train_indistval, seed 42, job 3090699, epoch_100), trained on
Al + steel plates (al_1-4, steel_1-4; al_5/steel_5 validation). MULTIMAT_ROOT holds
<material>/<material>_<k>.h5part, k = 1..5, with the plate relabelled to its material's part id
(steel 3, copper 4, titanium 5; projectile 1).

Protocol (as published): 50 steps from frame 0, history masked. The radius graph uses
r_cut = 1.5 mm, the checkpoint's meta value: the published copper rollouts came from an
evaluation tool whose default overrode the smoothing length to 1 mm (cut-off 1.5 h), although the
model trained at h = 0.8 mm (cut-off 1.2 mm, kept in the meta as train_r_cut).

Copper (part 4) is in the model's material table. Titanium (part 5) is not, so by default its
plate reads the model's global material (Al6061) in the material gate, as in the first published
titanium evaluation; --ti-descriptor adds Ti-6Al-4V's descriptor for part 5 instead
(rho0 4430, c0 5206, yield 1098 MPa, shear 42.4 GPa, pressure scale 113.8 GPa, Gruneisen 1.23;
the corrected evaluation of 2026-06-25). The paper makes only a qualitative statement about
titanium. Note that the mean velocity ratio is about 2 either way, so several titanium rollouts
cross the velocity-ratio > 2 "explode" threshold of shield.metrics.outcome.

Published copper cells (Table 13): KEwCD 4.76 / 5.13 / 6.98 / 5.49 / 5.24 %, mean 5.52 %;
velocity ratio 1.02 / 0.96 / 0.88 / 0.92 / 0.98, mean 0.95.
"""
import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with python -I
from _common import models, run_cases, summarize

TI = (5.0, 4430.0, 5206.0, 1098e6, 42.4e9, 113.8e9, 1.23)   # (part, rho0, c0, yield, shear, p_scale, gamma0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--material", default="cu", choices=["cu", "ti"])
    ap.add_argument("--ti-descriptor", action="store_true")
    ap.add_argument("--steps", type=int, default=50)
    a = ap.parse_args()
    model, meta = models.load(a.ckpt)
    if a.ti_descriptor:
        model.cfg = dataclasses.replace(model.cfg, materials=model.cfg.materials + (TI,))
    cases = [(f"{a.material}_{k}", p, p) for k in range(1, 6)
             for p in [os.path.join(a.root, a.material, f"{a.material}_{k}.h5part")]]
    tag = a.material + ("_tidesc" if a.ti_descriptor else "")
    rows = run_cases(model, meta, cases, os.path.join(a.out, tag), a.steps)
    for r in rows:
        print(f"{r['case']}  KEwCD {r['kewcd_pct']:.2f}%  velocity ratio {r['vel_ratio']:.2f}  {r['outcome']}")
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    print(f"mean  KEwCD {mean('kewcd_pct'):.2f}%  velocity ratio {mean('vel_ratio'):.2f}")
    summarize({tag: rows}, tag)


if __name__ == "__main__":
    main()
