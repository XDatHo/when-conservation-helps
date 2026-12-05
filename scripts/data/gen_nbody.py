"""Generate the N-body gravity dataset (12 trajectories, sim_0..sim_11).

Paper result: the N-body control (main text: the HNN holds energy to 0.5% and 2.6% over a
hundred steps against 24% and 17% for GNS; supplement fig:gravity). Train on sim_0..9,
hold out sim_10 and sim_11 (scripts/nbody.py scores them).

What the data is (the values in the released files): 6 bodies of equal mass 1, G = 1, softened gravity
F_ij = G m_i m_j r_ij / (|r_ij|^2 + eps^2)^(3/2) with eps = 0.25. Kick-drift-kick leapfrog
at dt = 2e-3, saved every 25 steps (frame step 0.05), 241 frames, numpy seed 7. Positions
and velocities start from N(0, 1) in the centre-of-mass frame, with velocities scaled so that
KE = |PE| / 2. A trajectory is redrawn if any pair gets farther apart than 8 (the models'
neighbour radius is 9) or closer than 0.15. Equal masses make the force exactly -grad V(|r|),
so a pair-potential energy model can represent it.

Each file holds one group Step#t per frame with x y z vx vy vz m (float32), part (int32, all 1)
and id (int64). Same arithmetic, random-draw order and write order as the research code's
gen_nbody_gravity.py, so the output is bit-identical to the released files.

    python scripts/data/gen_nbody.py OUT_DIR
"""
import argparse
import os

import h5py
import numpy as np

N_TRAJ, N_BODY, N_FRAME = 12, 6, 241
G, EPS = 1.0, 0.25
DT_FINE, SUBSTEP = 2.0e-3, 25          # frame step 0.05
SEED = 7
MAX_PAIRDIST, MIN_RMIN = 8.0, 0.15     # rejection bounds on pair distance
MAX_ATTEMPTS = 200


def accel(x, m):
    d = x[None, :, :] - x[:, None, :]                       # d[i, j] = x_j - x_i
    r2 = (d * d).sum(-1) + EPS * EPS
    np.fill_diagonal(r2, np.inf)
    inv = r2 ** -1.5
    return G * (d * (m[None, :, None] * inv[..., None])).sum(1)


def potential(x, m):
    d = x[None, :, :] - x[:, None, :]
    r2 = (d * d).sum(-1) + EPS * EPS
    iu = np.triu_indices(len(x), 1)
    return -G * (m[:, None] * m[None, :] / np.sqrt(r2))[iu].sum()


def simulate(rng):
    """One candidate trajectory: masses, frame positions and velocities, and (E0, drift, rmin, rmax)."""
    m = np.ones(N_BODY)
    x = rng.normal(0, 1.0, (N_BODY, 3))
    x -= (m[:, None] * x).sum(0) / m.sum()
    v = rng.normal(0, 1.0, (N_BODY, 3))
    v -= (m[:, None] * v).sum(0) / m.sum()
    ke = 0.5 * (m * (v * v).sum(1)).sum()
    v *= np.sqrt(0.5 * abs(potential(x, m)) / ke)
    e0 = 0.5 * (m * (v * v).sum(1)).sum() + potential(x, m)
    xs, vs = [x.copy()], [v.copy()]
    a = accel(x, m)
    rmin, rmax = np.inf, 0.0
    for _ in range(N_FRAME - 1):
        for _ in range(SUBSTEP):
            v += 0.5 * DT_FINE * a
            x += DT_FINE * v
            a = accel(x, m)
            v += 0.5 * DT_FINE * a
        d = x[None, :, :] - x[:, None, :]
        r = np.sqrt((d * d).sum(-1))
        np.fill_diagonal(r, np.inf)
        rmin = min(rmin, r.min())
        rmax = max(rmax, np.where(np.isfinite(r), r, 0.0).max())
        xs.append(x.copy())
        vs.append(v.copy())
    e1 = 0.5 * (m * (v * v).sum(1)).sum() + potential(x, m)
    return m, xs, vs, (e0, (e1 - e0) / abs(e0), rmin, rmax)


def write(path, m, xs, vs):
    with h5py.File(path, "w") as f:
        for t, (x, v) in enumerate(zip(xs, vs)):
            g = f.create_group(f"Step#{t}")
            g["x"] = x[:, 0].astype(np.float32)
            g["y"] = x[:, 1].astype(np.float32)
            g["z"] = x[:, 2].astype(np.float32)
            g["vx"] = v[:, 0].astype(np.float32)
            g["vy"] = v[:, 1].astype(np.float32)
            g["vz"] = v[:, 2].astype(np.float32)
            g["m"] = m.astype(np.float32)
            g["part"] = np.ones(N_BODY, np.int32)
            g["id"] = np.arange(N_BODY, dtype=np.int64)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", help="output directory for sim_<k>.h5part")
    out = p.parse_args().out
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for s in range(N_TRAJ):
        for attempt in range(MAX_ATTEMPTS):
            m, xs, vs, (e0, drift, rmin, rmax) = simulate(rng)
            if rmax <= MAX_PAIRDIST and rmin >= MIN_RMIN:
                break
        else:
            raise SystemExit(f"sim_{s}: no acceptable trajectory in {MAX_ATTEMPTS} attempts")
        write(os.path.join(out, f"sim_{s}.h5part"), m, xs, vs)
        print(f"sim_{s}: E0 {e0:+.4f}  drift {drift:+.2e}  rmin {rmin:.3f}  "
              f"max pair distance {rmax:.2f}  (attempt {attempt})")


if __name__ == "__main__":
    main()
