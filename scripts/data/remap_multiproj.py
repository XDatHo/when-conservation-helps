"""Map the multi-projectile multi-plate part ids onto the single-plate training labels.

Paper result: the 24-case multi-projectile multi-plate test (main text: SHIELD KEwCD
3.09 +- 0.17% and 28% blow-ups over 144 rollouts, GNS 59%, SEGNN under-reacts on 98%;
supplement tab:consolidated 24-case rows and tab:capacity; the third row of fig:arms).

The models were trained on one projectile (part 1) hitting one plate (part 2). The solver
numbers the n_proj projectiles 1..n_proj and the plates after them, so a second projectile
would look like a plate. The published evaluation fed the models a copy with

    part <= n_proj -> 1 (projectile),   part > n_proj -> 2 (plate)

and scored against the original file. Only `part` changes; the copy is otherwise byte for
byte the solver output. n_proj comes from the dataset's manifest.csv. Ported from the
research code's multiproj_remap_part.py.

    python scripts/data/remap_multiproj.py SRC OUT [mpmp_1 mpmp_2 ...]

SRC is plate_2/multiproj_multiplate (holds manifest.csv and dump_mpmp_<i>/volume.h5part).
Writes OUT/<name>/volume.h5part (default: all simulations in the manifest).
"""
import argparse
import csv
import os
import shutil

import h5py
import numpy as np


def remap(part, n_proj):
    """Projectiles (ids 1..n_proj) -> 1, plates (ids > n_proj) -> 2, keeping the dtype."""
    part = np.asarray(part)
    return np.where(part <= n_proj, 1, 2).astype(part.dtype)


def read_manifest(path):
    """{simulation name: number of projectiles}."""
    with open(path, newline="") as f:
        return {row["name"]: int(row["n_proj"]) for row in csv.DictReader(f)}


def remap_file(src, dst, n_proj):
    """Copy src to dst and remap `part` in every Step group of dst."""
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    shutil.copyfile(src, dst)
    with h5py.File(dst, "r+") as f:
        for key in f:
            if key.startswith("Step#"):
                f[key]["part"][...] = remap(f[key]["part"][()], n_proj)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("src", help="plate_2/multiproj_multiplate directory")
    p.add_argument("out", help="output directory; files go to OUT/<name>/volume.h5part")
    p.add_argument("names", nargs="*", help="simulations to remap (default: every manifest row)")
    a = p.parse_args()
    n_proj = read_manifest(os.path.join(a.src, "manifest.csv"))
    for name in a.names or n_proj:
        dst = os.path.join(a.out, name, "volume.h5part")
        remap_file(os.path.join(a.src, f"dump_{name}", "volume.h5part"), dst, n_proj[name])
        print(f"{name}: n_proj {n_proj[name]}  {dst}")


if __name__ == "__main__":
    main()
