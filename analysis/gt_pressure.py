"""Peak pressure against the deviatoric-stress cap in the gamma-SPH ground truth (main §6.4).

Paper: "at 4.5 km/s the peak pressure is 96 GPa against a 0.26 GPa shear cap (370x)" and, for the rod,
"peak pressure is only ~6x the ground-truth (GT) deviatoric-stress cap". For each file: the maximum of
the solver's pressure field `p` and of its von Mises stress `vonMises` over all frames, and their ratio.
The plate figure is dump_plate_1_21 (4549 m/s): 95.6 GPa / 0.260 GPa = 368. The rod "~6x" is the
validation rod dump_tror_4 (6.4x); over all 33 rods the ratio spans about 1.5x to 6.8x.
Needs the fields `p` and `vonMises` in the data files.

  python analysis/gt_pressure.py <data>/plate_2/1_plate/dump_plate_1_21/volume.h5part
  python analysis/gt_pressure.py <data>/taylor_rod_on_rod/simple/dump_tror_*/volume.h5part
"""
import os
import sys

import h5py
import numpy as np

if __name__ == "__main__":
    ratios = []
    for path in sys.argv[1:]:
        with h5py.File(path, "r") as f:
            ks = [k for k in f if k.startswith("Step#")]
            p = max(float(np.nanmax(f[k]["p"])) for k in ks)
            vm = max(float(np.nanmax(f[k]["vonMises"])) for k in ks)
        ratios.append(p / vm)
        print(f"{os.path.basename(os.path.dirname(path)):<20} peak p {p / 1e9:7.2f} GPa  "
              f"max von Mises {vm / 1e9:6.3f} GPa  ratio {p / vm:6.1f}")
    if len(ratios) > 1:
        print(f"ratio over {len(ratios)} files: min {min(ratios):.1f}  median {np.median(ratios):.1f}  "
              f"max {max(ratios):.1f}")
