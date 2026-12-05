"""N-body gravity control (supplement fig:gravity): energy drift of the HNN and GNS over 100 steps.

Rolls each model out from frame 0 of the held-out trajectories (sim_10, sim_11) and scores the
total energy E = KE + PE with the generator's analytic softened potential
(PE = -G m_i m_j / sqrt(r^2 + eps^2), G = 1, eps = 0.25; scripts/gen_nbody_gravity.py), so no
learned quantity enters the score. Drift = |E(100) - E(0)| / |E(0)|.

    python scripts/nbody.py DATA_DIR CKPT.npz [CKPT.npz ...] [--steps 100] [--save OUT_DIR]
    python scripts/nbody.py DATA_DIR --score ROLLOUT.h5part [...]      # score existing rollouts
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

G, EPS = 1.0, 0.25
VAL_SIMS = ("sim_10", "sim_11")


def total_energy(x, v, m):
    """(T,) total energy for positions/velocities (T, N, 3) and masses (N,)."""
    ke = 0.5 * np.sum(m[None] * np.sum(v * v, -1), -1)
    d = x[:, :, None] - x[:, None, :]
    r = np.sqrt(np.sum(d * d, -1) + EPS**2)
    i, j = np.triu_indices(x.shape[1], 1)
    return ke - G * np.sum((m[i] * m[j])[None] / r[:, i, j], -1)


def drift(x, v, m, step):
    e = total_energy(np.asarray(x, np.float64), np.asarray(v, np.float64), np.asarray(m, np.float64))
    return float(abs(e[step] - e[0]) / abs(e[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("ckpts", nargs="*")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--save")
    p.add_argument("--score", nargs="*", default=[])
    a = p.parse_args()
    from shield.data import load_trajectory
    gts = {s: load_trajectory(os.path.join(a.data, f"{s}.h5part")) for s in VAL_SIMS}
    for s, t in gts.items():
        print(f"GT {s}: N={t.pos.shape[1]} frames={t.pos.shape[0]} drift@{a.steps} "
              f"{drift(t.pos, t.vel, t.mass[:, 0], a.steps):.3e}")

    from shield.metrics import load_frames
    for path in a.score:                     # published rollouts: identify the sim by frame 0
        fr = load_frames(path)
        x = np.stack([fr[k]["pos"] for k in sorted(fr)])
        v = np.stack([fr[k]["vel"] for k in sorted(fr)])
        sim = min(gts, key=lambda s: float(np.sum((gts[s].pos[0] - x[0]) ** 2)))
        off = float(np.abs(gts[sim].pos[0] - x[0]).max())
        print(f"ROLLOUT {path}: {sim} (|x0 - gt0| max {off:.1e}) drift@{a.steps} "
              f"{drift(x, v, gts[sim].mass[:, 0], a.steps):.4%}")

    from shield import models
    from shield.rollout import rollout, save_h5part
    for ck in a.ckpts:
        model, meta = models.load(ck)
        for s, t in gts.items():
            x, v = rollout(model, t, meta["scales"], meta["r_cut"], steps=a.steps,
                           max_neighbors=meta["max_neighbors"], dt=meta["dt"],
                           fill_history=meta.get("fill_history", False))
            rmse = float(np.sqrt(np.mean(np.sum((x - t.pos[:a.steps + 1]) ** 2, -1)[-1])))
            print(f"CLEAN {os.path.basename(ck)} {s}: drift@{a.steps} {drift(x, v, t.mass[:, 0], a.steps):.4%}  "
                  f"position RMSE@{a.steps} {rmse:.3f}")
            if a.save:
                os.makedirs(a.save, exist_ok=True)
                save_h5part(os.path.join(a.save, f"{os.path.basename(ck)[:-4]}_{s}.h5part"), x, v, t)


if __name__ == "__main__":
    main()
