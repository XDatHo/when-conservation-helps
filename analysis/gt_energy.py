"""Kinetic-energy statistics of the gamma-SPH ground truth, from the solver's own fields (m, vx, vy, vz).

  plate FILES   main §1/§3, supp. Table 7: "plate impacts destroy 47% of the projectile's initial kinetic
                energy" = median over the 25 single-plate impacts (dump_plate_1_{1..25}) of
                (KE_0 - min_t KE_t) / KE_0.
  rod FILES     main §1/§3, supp. Table 7: "rod impacts dissipate 99.5% to 100% ... from the solver's own
                velocity fields, over all 33 rod simulations" = 1 - KE_last / KE_0 per rod (min and max over
                dump_tror_{0..32}); supp. Fig. 12 caption "~99.7%" = dump_tror_4; supp. Table 18 ground-truth
                row (KE_last / KE_0: 0.0029, 0.0046, 1.5e-4, 1.3e-4, 6.9e-6 for tror_4, 3, 5, 6, 10).
  concentration FILE [--frames 10 25]
                main §5: "the fastest 10% of particles carry 96% of the kinetic energy while 84% barely
                move". No producing script survives; this prints, per frame, the KE share of the fastest
                10% of particles and the fraction slower than 10% of the 99th-percentile speed. On
                dump_plate_1_21 these give 0.95-0.96 and 0.84 at frames 10-25 (definition reconstructed).

  python analysis/gt_energy.py plate <data>/plate_2/1_plate/dump_plate_1_*/volume.h5part
"""
import argparse
import os

import h5py
import numpy as np


def steps(f):
    return sorted((k for k in f if k.startswith("Step#")), key=lambda k: int(k.split("#")[1]))


def mass_vel(g):
    return (np.asarray(g["m"], np.float64),
            np.stack([np.asarray(g[c], np.float64) for c in ("vx", "vy", "vz")], -1))


def ke_series(path):
    with h5py.File(path, "r") as f:
        return np.array([0.5 * np.sum(m * np.sum(v * v, 1)) for m, v in (mass_vel(f[k]) for k in steps(f))])


def name(path):
    return os.path.basename(os.path.dirname(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("plate", "rod", "concentration"))
    ap.add_argument("files", nargs="+")
    ap.add_argument("--frames", type=int, nargs="+", default=[10, 25])
    a = ap.parse_args()
    if a.mode == "plate":
        lost = {name(p): (ke[0] - ke.min()) / ke[0] for p in a.files for ke in [ke_series(p)]}
        for k, v in lost.items():
            print(f"{k:<20} KE lost {v:.4f}")
        print(f"median over {len(lost)} impacts: {np.median(list(lost.values())):.4f}")
    elif a.mode == "rod":
        ratio = {name(p): ke[-1] / ke[0] for p in a.files for ke in [ke_series(p)]}
        for k, v in ratio.items():
            print(f"{k:<16} KE_last/KE_0 {v:.3e}  dissipated {100 * (1 - v):.2f}%")
        diss = 100 * (1 - np.array(list(ratio.values())))
        print(f"{len(ratio)} rods: dissipated {diss.min():.2f}% to {diss.max():.2f}%")
    else:
        with h5py.File(a.files[0], "r") as f:
            ks = steps(f)
            for t in a.frames:
                m, v = mass_vel(f[ks[t]])
                sp = np.linalg.norm(v, axis=1)
                ke = 0.5 * m * sp ** 2
                top = ke[sp >= np.percentile(sp, 90)].sum() / ke.sum()
                slow = (sp < 0.1 * np.percentile(sp, 99)).mean()
                print(f"{name(a.files[0])} frame {t}: fastest 10% carry {100 * top:.1f}% of KE; "
                      f"{100 * slow:.1f}% move slower than 10% of the p99 speed")
