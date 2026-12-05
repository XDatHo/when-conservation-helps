"""Convert a PySPH output directory (generate.py) to the H5Part layout the models read.

python scripts/pysph/to_h5part.py OUT_DIR pysph_1_21.h5part

PySPH's impact axis is +X; gamma-SPH's is -Z. The frames are rotated 90 degrees about Y
(x' = z, y' = y, z' = -x) so the plate sits at z in [0, 2 mm] -> [-2 mm, 0] as in the gamma-SPH dumps.
Per Step#t: x y z vx vy vz m h rho (float64), part (1 plate, 2 projectile) and uid (plate block, then
projectile block). There is no sound-speed field `c`; the models then use their configured c0.
"""
import re, sys
from pathlib import Path
import h5py
import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
frames = sorted((int(m.group(1)), f) for f in src.iterdir()
                if (m := re.match(r"impact_abstrao_(\d+)\.hdf5$", f.name)))
assert frames, f"no impact_abstrao_*.hdf5 in {src}"
dst.parent.mkdir(parents=True, exist_ok=True)
with h5py.File(dst, "w") as out:
    for t, (_, path) in enumerate(frames):
        with h5py.File(path, "r") as f:
            a = {n: {k: f["particles"][n]["arrays"][k][:] for k in ("x", "y", "z", "u", "v", "w", "m", "h", "rho")}
                 for n in ("plate", "projectile")}
        n_plate, n_proj = len(a["plate"]["x"]), len(a["projectile"]["x"])
        cat = lambda k: np.concatenate([a["plate"][k], a["projectile"][k]]).astype(np.float64)
        g = out.create_group(f"Step#{t}")
        for name, val in (("x", cat("z")), ("y", cat("y")), ("z", -cat("x")),
                          ("vx", cat("w")), ("vy", cat("v")), ("vz", -cat("u")),
                          ("m", cat("m")), ("h", cat("h")), ("rho", cat("rho"))):
            g.create_dataset(name, data=val)
        g.create_dataset("part", data=np.repeat(np.array([1, 2], np.int32), [n_plate, n_proj]))
        g.create_dataset("uid", data=np.arange(n_plate + n_proj, dtype=np.int64))
print(f"wrote {dst}: {len(frames)} frames, {n_plate} plate + {n_proj} projectile")
