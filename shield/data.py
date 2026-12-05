"""Read particle trajectories from H5Part files (one group `Step#k` per frame).

Particles can be reordered between frames, so every frame is sorted by its `uid`
(or `id`) before anything is differenced. Velocities are not read from the file: they
are recomputed from positions, v_t = (x_t - x_{t-1}) / dt, exactly as for training,
so the model always sees the same kind of velocity it learned from.
"""
from dataclasses import dataclass

import h5py
import numpy as np


@dataclass
class Trajectory:
    pos: np.ndarray          # (T, N, 3) metres
    vel: np.ndarray          # (T, N, 3) m/s, the solver's own velocity field (used to start rollouts)
    mass: np.ndarray         # (N, 1) kg
    part: np.ndarray         # (N, 1) body label
    sound_speed: np.ndarray  # (T, N, 1) m/s (zeros if the file has none)
    internal_energy: np.ndarray  # (T, N, 1) J/kg (zeros if the file has none); read only by the energy oracles
    uid: np.ndarray          # (N,)

    def velocities(self, dt):
        """Backward differences; the first frame is linearly extrapolated."""
        v = np.diff(self.pos, axis=0) / dt
        first = 2 * v[0] - v[1] if len(v) > 1 else v[0]
        return np.concatenate([first[None], v], axis=0)


def _frames(f):
    keys = [k for k in f if k.startswith("Step#")]
    return sorted(keys, key=lambda k: int(k.split("#")[1]))


def load_trajectory(path, max_frames=None) -> Trajectory:
    with h5py.File(path, "r") as f:
        keys = _frames(f)[:max_frames]
        pos, vel, c, u = [], [], [], []
        for k in keys:
            g = f[k]
            order = np.argsort(np.asarray(g["uid"] if "uid" in g else g["id"]))
            pos.append(np.stack([g[a][:][order] for a in "xyz"], -1))
            vel.append(np.stack([g[a][:][order] for a in ("vx", "vy", "vz")], -1))
            c.append(g["c"][:][order] if "c" in g else np.zeros(len(order)))
            u.append(g["u"][:][order] if "u" in g else np.zeros(len(order)))
            if k == keys[0]:
                uid = np.asarray(g["uid"] if "uid" in g else g["id"])[order]
                mass = np.asarray(g["m"][:][order], np.float32)[:, None]
                part = np.asarray(g["part"][:][order], np.float32)[:, None]
    return Trajectory(pos=np.asarray(pos, np.float32), vel=np.asarray(vel, np.float32), mass=mass, part=part,
                      sound_speed=np.asarray(c, np.float32)[..., None],
                      internal_energy=np.asarray(u, np.float32)[..., None], uid=uid)
