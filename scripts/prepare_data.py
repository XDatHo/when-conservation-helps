"""Build the released ground-truth package from the gamma-SPH solver output.

Each simulation is one H5Part file: one group `Step#k` per frame, one dataset per field.
The solver writes about 40 fields. We keep the 15 that the code or a number in the paper
reads (FIELDS) and drop the rest (stress and strain tensors, damage, temperature, ...).

Kept fields keep their dtype, shape, values and dataset attributes. They are stored with
gzip (level 4, byte shuffle). That is lossless and h5py decompresses it on read, so the
loaders need no change; it roughly halves the size. Every file attribute and every Step
attribute is copied too. This matters: the Step attribute `time` holds the frame time,
and frames are not evenly spaced. The N-body and drag-TGV files are copied byte for byte.

The output tree mirrors the source tree, so the scripts that take a data root
(scripts/battery.py, scripts/rod_battery.py, scripts/nbody.py) work on the package as is.

    python scripts/prepare_data.py build  SRC OUT [--fluid DIR] [--shard I/N]
    python scripts/prepare_data.py verify SRC OUT [--fluid DIR] [--shard I/N]
    python scripts/prepare_data.py sums   OUT

SRC is the solver data root (it holds plate_2/, taylor_rod_on_rod/, multimat/, nbody_gravity/).
--fluid is the drag-TGV dataset directory (2D_DRAGTGV_ON_2500_10kevery100).
`verify` checks that every kept field and every attribute is bit-identical to the source and
prints one JSON line per file. `sums` writes SHA256SUMS and prints file counts and sizes.
"""
import argparse
import hashlib
import json
import os
import shutil

import h5py
import numpy as np

FIELDS = ("x", "y", "z", "vx", "vy", "vz", "rho", "u", "m", "h", "part", "p", "c", "uid", "vonMises")
FLUID = "fluids/2D_DRAGTGV_ON_2500_10kevery100"


def plan(fluid=None):
    """(family, action, source path, package path) for every shipped file; action is strip or copy."""
    out = []
    plate = [("1_plate", "plate_1", range(1, 26)), ("2_plate", "plate_2", range(1, 26)),
             ("3_plate", "plate_3", range(1, 26)), ("plate_geom", "plate_geom", range(1, 41))]
    for d, stem, ids in plate:
        for i in ids:
            out.append(("plate", "strip", f"plate_2/{d}/dump_{stem}_{i}/volume.h5part"))
            out.append(("plate", "copy", f"plate_2/{d}/{stem}_{i}.k"))
    out += [("plate", "copy", f"plate_2/plate_geom/{f}") for f in ("manifest.csv", "split.json")]

    mp = "plate_2/multiproj_multiplate"
    for i in range(1, 25):
        out.append(("mpmp", "strip", f"{mp}/dump_mpmp_{i}/volume.h5part"))
        out.append(("mpmp", "copy", f"{mp}/mpmp_{i}.k"))
    out += [("mpmp", "copy", f"{mp}/{f}") for f in ("manifest.csv", "split.json")]

    rod = "taylor_rod_on_rod/simple"
    for i in range(33):
        out.append(("rod", "strip", f"{rod}/dump_tror_{i}/volume.h5part"))
        out.append(("rod", "copy", f"{rod}/tror_{i}.k"))
    out += [("rod", "copy", f"{rod}/{f}") for f in
            ("manifest_tror_11_20.csv", "manifest_tror_21_32.csv", "generate_taylor_rod_on_rod.py")]
    out = [(fam, act, rel, rel) for fam, act, rel in out]

    # Cross-material: the model-facing copies (plate part id relabelled, see the data card);
    # their decks and manifest live with the raw solver dumps in plate_2/multimat_<m>/.
    for m in ("al", "steel", "cu", "ti"):
        for i in range(1, 6):
            out.append(("multimat", "strip", f"multimat/{m}/{m}_{i}.h5part", f"multimat/{m}/{m}_{i}.h5part"))
            out.append(("multimat", "copy", f"plate_2/multimat_{m}/{m}_{i}.k", f"multimat/{m}/{m}_{i}.k"))
        out.append(("multimat", "copy", f"plate_2/multimat_{m}/manifest.csv", f"multimat/{m}/manifest.csv"))

    out += [("nbody", "copy", f"nbody_gravity/sim_{i}.h5part", f"nbody_gravity/sim_{i}.h5part") for i in range(12)]
    if fluid:
        out += [("dragtgv", "copy", os.path.join(fluid, f), f"{FLUID}/{f}")
                for f in ("metadata.json", "momentum_diag.json", "train.h5", "valid.h5", "test.h5")]
    return out


def steps(f):
    return sorted(f, key=lambda k: int(k.split("#")[1]))


def strip(src, dst):
    tmp = dst + ".part"
    with h5py.File(src, "r") as fi, h5py.File(tmp, "w") as fo:
        fo.attrs.update(fi.attrs)
        for s in steps(fi):  # a source file holds only Step# groups (checked by verify)
            go = fo.create_group(s)
            go.attrs.update(fi[s].attrs)
            for k in FIELDS:
                if k in fi[s]:
                    d = fi[s][k]
                    o = go.create_dataset(k, data=d[()], dtype=d.dtype, compression="gzip",
                                          compression_opts=4, shuffle=True)
                    o.attrs.update(d.attrs)
    os.replace(tmp, dst)


def same_attrs(a, b):
    def raw(v):
        v = np.asarray(v)
        return v.dtype, v.shape, v.tobytes()
    return set(a) == set(b) and all(raw(a[k]) == raw(b[k]) for k in a)


def check(src, dst):
    """Bit-identity of every kept field and every attribute; returns a dict (ok + what was compared)."""
    r = {"missing": [], "bad": []}
    with h5py.File(src, "r") as fi, h5py.File(dst, "r") as fo:
        r["frames"] = len(fo)
        r["ok_frames"] = sorted(fi) == sorted(fo)
        r["non_step"] = [k for k in fi if not k.startswith("Step#")]
        if not same_attrs(fi.attrs, fo.attrs):
            r["bad"].append("file attrs")
        r["missing"] = [k for k in FIELDS if k not in fi["Step#0"]]
        for s in fi:
            gi, go = fi[s], fo[s]
            if not same_attrs(gi.attrs, go.attrs):
                r["bad"].append(f"{s} attrs")
            if sorted(go) != sorted(k for k in FIELDS if k in gi):
                r["bad"].append(f"{s} field set")
            for k in go:
                a, b = gi[k], go[k]
                if a.dtype != b.dtype or a.shape != b.shape or a[()].tobytes() != b[()].tobytes() \
                        or not same_attrs(a.attrs, b.attrs):
                    r["bad"].append(f"{s}/{k}")
    r["ok"] = r["ok_frames"] and not r["bad"] and not r["non_step"]
    return r


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def sums(out):
    files = sorted(os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs
                   if f != "SHA256SUMS")
    with open(os.path.join(out, "SHA256SUMS"), "w") as fh:
        for rel in files:
            fh.write(f"{sha256(os.path.join(out, rel))}  {rel}\n")
    family = {d: f for f, _, _, d in plan(fluid="-")}
    fams = {}
    for rel in files:
        fam = family.get(rel, "other")
        n, b, nd = fams.get(fam, (0, 0, 0))
        data = rel.endswith((".h5part", ".h5"))
        fams[fam] = (n + 1, b + os.path.getsize(os.path.join(out, rel)), nd + data)
    for fam, (n, b, nd) in sorted(fams.items()):
        print(json.dumps({"family": fam, "files": n, "data_files": nd, "bytes": b}))
    print(json.dumps({"family": "total", "files": len(files),
                      "bytes": sum(b for _, b, _ in fams.values())}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "verify", "sums"))
    ap.add_argument("dirs", nargs="+", help="SRC OUT (build, verify) or OUT (sums)")
    ap.add_argument("--fluid", help="drag-TGV dataset directory")
    ap.add_argument("--shard", default="0/1", help="I/N: handle every N-th file starting at I")
    a = ap.parse_args()
    if a.cmd == "sums":
        return sums(a.dirs[0])
    src, out = a.dirs
    i, n = map(int, a.shard.split("/"))
    for fam, act, s, d in plan(a.fluid)[i::n]:
        s, d = os.path.join(src, s), os.path.join(out, d)
        if a.cmd == "build":
            os.makedirs(os.path.dirname(d), exist_ok=True)
            strip(s, d) if act == "strip" else shutil.copyfile(s, d)
        elif act == "strip":
            print(json.dumps({"file": os.path.relpath(d, out), "family": fam, **check(s, d)}), flush=True)
        else:
            print(json.dumps({"file": os.path.relpath(d, out), "family": fam,
                              "ok": sha256(s) == sha256(d)}), flush=True)


if __name__ == "__main__":
    main()
