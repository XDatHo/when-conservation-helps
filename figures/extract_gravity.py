"""Extract the N-body gravity control data (supp. Fig. 10) from the stored rollouts.

Same selection and scoring as jax-ngnn scripts/make_fig_gravity_control.py (camera-ready
branch, lines 27-121 and 157-176): eps = 0.25, both validation sims, one matched rollout per
model per sim, frame-0 match. Writes data/gravity_drift.dat and data/gravity_traj.dat.

  python figures/extract_gravity.py RUNS_ROOT NBODY_GT_DIR

RUNS_ROOT holds the stored rollouts as output/<run>/seed_3/<job>/rollouts/nbody_gravity_*.h5part
(runs hnn_gravity and gns_gravity; the rollouts are not part of the release). NBODY_GT_DIR is the
N-body ground truth (sim_10.h5part, sim_11.h5part; `nbody_gravity` in the data release, see DATA.md).
"""
import glob
import os
import sys
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py
import numpy as np

if len(sys.argv) != 3:  # usage (exit 0 for -h/--help)
    print(__doc__)
    sys.exit(0 if sys.argv[1:] in (["-h"], ["--help"]) else 2)
REPO, GTDIR = sys.argv[1:3]
OUT = Path(__file__).resolve().parent / "data"
G, EPS, NSTEP = 1.0, 0.25, 100
SIMS = ["sim_10", "sim_11"]
RUNS = {"hnn": "hnn_gravity", "gns": "gns_gravity"}


def load(fp, nstep):
    with h5py.File(fp, "r") as f:
        S = sorted([k for k in f if k.startswith("Step")], key=lambda s: int(s.split("#")[1]))[:nstep + 1]
        m = None
        X, V = [], []
        for k in S:
            g = f[k]
            if m is None:
                m = np.asarray(g["mass" if "mass" in g else "m"], np.float64)
            X.append(np.stack([g["x"][:], g["y"][:], g["z"][:]], 1).astype(np.float64))
            V.append(np.stack([g["vx"][:], g["vy"][:], g["vz"][:]], 1).astype(np.float64))
    return np.array(X), np.array(V), m


def etot(X, V, m):
    ke = 0.5 * (m[None, :] * (V * V).sum(-1)).sum(-1)
    d = X[:, None, :, :] - X[:, :, None, :]
    r = np.sqrt((d * d).sum(-1) + EPS * EPS)
    iu = np.triu_indices(X.shape[1], 1)
    pe = -G * (m[:, None] * m[None, :])[iu][None, :] / r[:, iu[0], iu[1]]
    return ke + pe.sum(-1)


def drift(E):
    return np.abs(E - E[0]) / abs(E[0])


def rollout_files(run):
    dirs = sorted(glob.glob(os.path.join(REPO, f"output/{run}/seed_3/*/rollouts")), key=os.path.getmtime)
    for d in reversed(dirs):
        c = sorted(glob.glob(os.path.join(d, "nbody_gravity_*_*.h5part")), key=os.path.getmtime)
        if c:
            return c
    return []


gts = {s: load(os.path.join(GTDIR, f"{s}.h5part"), 200) for s in SIMS}


def match_sim(fp):
    X0 = load(fp, 0)[0][0]
    best = (None, None, np.inf)
    for sim, (gX, _, _) in gts.items():
        for off in range(12):
            err = float(((X0 - gX[off]) ** 2).sum())
            if err < best[2]:
                best = (sim, off, err)
    return best


arms = {}
for key, run in RUNS.items():
    arms[key] = {}
    for fp in rollout_files(run):
        sim, off, err0 = match_sim(fp)
        if err0 <= 1.0 and sim not in arms[key]:
            arms[key][sim] = load(fp, NSTEP) + (off,)
            print(f"{key} {sim}: {fp} (offset {off})")
        if len(arms[key]) == len(SIMS):
            break

# energy drift on steps 1..100, NaN where a series is shorter
steps = np.arange(1, NSTEP + 1)
cols, names = [steps.astype(float)], ["step"]
for sim in SIMS:
    d = drift(etot(*gts[sim]))
    cols.append(np.maximum(d[1:NSTEP + 1], 1e-8)); names.append(f"gt_{sim}")
    print(f"gt {sim}: drift@100 = {d[NSTEP]:.3e}")
for key in RUNS:
    for sim in SIMS:
        X, V, m, off = arms[key][sim]
        d = drift(etot(X, V, m))
        n = min(len(d), len(gts[sim][0]) - off, NSTEP + 1)
        a = np.full(NSTEP, np.nan)
        a[:n - 1] = np.maximum(d[1:n], 1e-8)
        cols.append(a); names.append(f"{key}_{sim}")
        print(f"{key} {sim}: drift@{n - 1} = {d[n - 1]:.4%}")
np.savetxt(OUT / "gravity_drift.dat", np.column_stack(cols), header=" ".join(names), comments="", fmt="%.6g")

# trajectories of every body on the display sim (sim_10), as plotted in panel (a);
# model column: 0 = ground truth, 1 = conservative HNN, 2 = GNS
gX = gts[SIMS[0]][0]
nT = min(NSTEP + 1, len(gX))
rows = []
for key, X in [("gt", gX[:nT])] + [(k, arms[k][SIMS[0]][0][:min(len(arms[k][SIMS[0]][0]), len(gX) - arms[k][SIMS[0]][3], nT)]) for k in RUNS]:
    src = {"gt": 0, "hnn": 1, "gns": 2}[key]
    for t in range(len(X)):
        for b in range(X.shape[1]):
            rows.append((src, b, t, X[t, b, 0], X[t, b, 1]))
np.savetxt(OUT / "gravity_traj.dat", np.array(rows), header="model body step x y",
           comments="", fmt=["%d", "%d", "%d", "%.6g", "%.6g"])
print("wrote", OUT / "gravity_drift.dat", OUT / "gravity_traj.dat")
