"""Give each plate material its own part id in the cross-material simulations.

Paper result: the cross-material test (main text Limitations: "copper transfers zero-shot
(5.5% KEwCD) ... but titanium does not"; supplement tab:cutransfer). The multimat model looks
up a particle's material by its part id, so the published checkpoints trained and were
scored on relabelled copies of the solver output.

The solver labels every plate 2, whatever its material, and the aluminium projectile 1.
This script keeps the projectile at 1 and gives the plate an id per material:

    al 2 (unchanged), steel 3, cu 4, ti 5

Only `part` changes; the file is copied byte for byte first and `part` is overwritten in
every Step group (it is stored per frame). Steel and copper follow the research code's
relabel_multimat_parts.py. Titanium had no script; its rule (raw [1, 2] -> [1, 5]) was read
off the published Ti files and the Ti dataset configs (multimat_ti_*.yaml: parts [1..5]),
and this script reproduces those files' part arrays in every frame.

    python scripts/data/relabel_multimat.py SRC OUT [--materials al steel cu ti]

SRC is the solver data root: it holds plate_2/multimat_<m>/dump_<m>_<i>/volume.h5part.
Writes OUT/multimat/<m>/<m>_<i>.h5part for i = 1..5, the layout of the data package.
"""
import argparse
import os
import shutil

import h5py
import numpy as np

PROJECTILE, RAW_PLATE = 1, 2
PLATE_PART = {"al": 2, "steel": 3, "cu": 4, "ti": 5}
SIMS = range(1, 6)


def relabel(part, material):
    """Part ids with the plate (raw id 2) moved to the material's id; the projectile stays 1."""
    part = np.asarray(part)
    extra = set(np.unique(part).tolist()) - {PROJECTILE, RAW_PLATE}
    if extra:
        raise ValueError(f"unexpected raw part ids {sorted(extra)} (expected only 1 and 2)")
    return np.where(part == RAW_PLATE, PLATE_PART[material], part).astype(part.dtype)


def relabel_file(src, dst, material):
    """Copy src to dst and relabel `part` in every Step group of dst."""
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    shutil.copyfile(src, dst)
    with h5py.File(dst, "r+") as f:
        for key in f:
            if key.startswith("Step#"):
                f[key]["part"][...] = relabel(f[key]["part"][()], material)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("src", help="solver data root (holds plate_2/multimat_<m>/)")
    p.add_argument("out", help="output root; files go to OUT/multimat/<m>/<m>_<i>.h5part")
    p.add_argument("--materials", nargs="+", default=list(PLATE_PART), choices=list(PLATE_PART))
    a = p.parse_args()
    for m in a.materials:
        for i in SIMS:
            src = os.path.join(a.src, "plate_2", f"multimat_{m}", f"dump_{m}_{i}", "volume.h5part")
            dst = os.path.join(a.out, "multimat", m, f"{m}_{i}.h5part")
            relabel_file(src, dst, m)
            print(f"{m}_{i}: plate part {RAW_PLATE} -> {PLATE_PART[m]}  {dst}")


if __name__ == "__main__":
    main()
