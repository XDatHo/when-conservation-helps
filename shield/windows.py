"""Training windows: a few input frames and the frame that follows, cut from a trajectory.

Every window has `history` input frames and one target frame. Windows that would start
before frame 0 are kept: their missing frames are filled by moving the first frame
backwards along its solver velocity (x_-k = x_0 - k v_0 dt), so the model also learns
from the very first frames of an impact. This is how the published runs built their
training set (frames 0-24 of each simulation: 4 short windows plus 20 full ones).

The filled frames are NOT masked in training: the published loader dropped the window's
time mask, so the model saw the back-extrapolated velocities as real history. (Rollouts,
in contrast, mask the history for the whole run; see shield.rollout.)

A batch pads every simulation to a common particle count (a multiple of `bucket`);
padded particles carry node_mask 0, mass 0 and body label -1.
"""
import numpy as np

from shield.data import Trajectory


def window_index(n_frames, history=5, frame_range=(0, 25)):
    """(start, length) of every window whose frames lie in [frame_range[0], frame_range[1]).

    `length` is the number of real input frames (< history only for windows at the start).
    """
    t0, t1 = frame_range
    n = min(n_frames, t1)
    short = [(0, length) for length in range(1, history) if t0 <= 0 and length + 1 <= n]
    full = [(start, history) for start in range(t0, max(t0, n - history))]
    return short + full


def read_window(traj: Trajectory, start, length, history=5, dt=2e-7):
    """One window as arrays: positions of the `history` input frames and the target, in metres."""
    frames = traj.pos[start:start + length + 1]                      # (length + 1, N, 3)
    pad = history - length
    if pad:
        v0 = traj.vel[start]
        back = [frames[0] - v0 * dt * k for k in range(pad, 0, -1)]
        frames = np.concatenate([np.stack(back), frames])
    return {"pos": frames.astype(np.float32), "mass": traj.mass, "part": traj.part,
            "sound_speed": traj.sound_speed[start + length - 1]}


def collate(windows, bucket=256):
    """Stack windows into one batch, padding the particle axis to a multiple of `bucket`."""
    n_max = max(w["pos"].shape[1] for w in windows)
    n_pad = -(-n_max // bucket) * bucket

    def pad(x, value, axis):
        width = [(0, 0)] * x.ndim
        width[axis] = (0, n_pad - x.shape[axis])
        return np.pad(x, width, constant_values=value)

    return {"pos": np.stack([pad(w["pos"], 0.0, 1) for w in windows]),
            "mass": np.stack([pad(w["mass"], 0.0, 0) for w in windows]),
            "part": np.stack([pad(w["part"], -1.0, 0) for w in windows]),
            "sound_speed": np.stack([pad(w["sound_speed"], 0.0, 0) for w in windows]),
            "node_mask": np.stack([pad(np.ones_like(w["mass"]), 0.0, 0) for w in windows])}
