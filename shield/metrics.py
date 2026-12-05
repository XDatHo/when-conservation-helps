"""Rollout metrics used in the paper.

All metrics compare a predicted rollout with the ground truth frame by frame, using the
positions and velocities stored in each file, and average over the frames both share.

- KEwCD  (Eq. 3): for every ground-truth particle, the distance to the nearest predicted
  particle, weighted by sqrt(m |v|^2) of that ground-truth particle, divided by the spread
  of the final ground-truth cloud (sum of per-axis standard deviations).
- KE drift: relative error of the total kinetic energy.
- velocity ratio: mean predicted speed over mean true speed.
- outcome class: explode (ratio > 2), collapse (ratio < 0.5 or drift < -50%),
  under-reacts (drift > +100% at ratio <= 2), else plausible.
"""
import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def load_frames(path):
    """{frame: {pos, vel, mass}} as stored in an H5Part file."""
    out = {}
    with h5py.File(path, "r") as f:
        for key in f:
            if not key.startswith("Step#"):
                continue
            g = f[key]
            out[int(key.split("#")[1])] = {
                "pos": np.stack([g[a][:] for a in "xyz"], -1).astype(np.float64),
                "vel": np.stack([g[a][:] for a in ("vx", "vy", "vz")], -1).astype(np.float64),
                "mass": np.asarray(g["mass"] if "mass" in g else g["m"], np.float64).reshape(-1)}
    return out


def kinetic_energy(mass, vel):
    return 0.5 * np.sum(mass * np.sum(vel * vel, 1))


def kewcd(gt_pos, gt_vel, gt_mass, pred_pos, extent):
    w = np.sqrt(np.clip(gt_mass * np.sum(gt_vel * gt_vel, 1), 0, None))
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
    d, _ = cKDTree(pred_pos).query(gt_pos, k=1)
    return float(np.sum(w * d) / (extent + 1e-12))


def symmetric_chamfer(pred, gt):
    """Mean nearest-neighbour distance, averaged over both directions (same units as the input)."""
    return 0.5 * float(cKDTree(gt).query(pred)[0].mean() + cKDTree(pred).query(gt)[0].mean())


def emd(pred, gt, n=1024):
    """Earth mover's distance between random subsamples of n points (rng seed 0, prediction drawn first)."""
    rng = np.random.default_rng(0)
    a = pred[rng.choice(len(pred), min(n, len(pred)), replace=False)]
    b = gt[rng.choice(len(gt), min(n, len(gt)), replace=False)]
    cost = np.linalg.norm(a[:, None] - b[None], axis=-1)
    i, j = linear_sum_assignment(cost)
    return float(cost[i, j].mean())


def outcome(vel_ratio, ke_drift):
    if vel_ratio > 2:
        return "explode"
    if vel_ratio < 0.5 or ke_drift < -0.5:
        return "collapse"
    if ke_drift > 1.0:
        return "under-reacts"
    return "plausible"


def score_rollout(pred_path, gt_path):
    """Frame-averaged KEwCD (%), KE drift, velocity ratio and the outcome class."""
    pred, gt = load_frames(pred_path), load_frames(gt_path)
    frames = sorted(set(pred) & set(gt))
    extent = float(np.std(gt[frames[-1]]["pos"], axis=0).sum())
    kew, drift, ratio = [], [], []
    for t in frames:
        p, g = pred[t], gt[t]
        kew.append(kewcd(g["pos"], g["vel"], g["mass"], p["pos"], extent))
        ke_g = kinetic_energy(g["mass"], g["vel"])
        drift.append((kinetic_energy(p["mass"], p["vel"]) - ke_g) / (ke_g + 1e-30))
        ratio.append(np.linalg.norm(p["vel"], axis=1).mean() / (np.linalg.norm(g["vel"], axis=1).mean() + 1e-30))
    res = {"kewcd_pct": 100 * float(np.nanmean(kew)), "ke_drift": float(np.nanmean(drift)),
           "vel_ratio": float(np.nanmean(ratio))}
    res["outcome"] = outcome(res["vel_ratio"], res["ke_drift"])
    last = frames[-1]
    res["chamfer_mm"] = 1e3 * symmetric_chamfer(pred[last]["pos"], gt[last]["pos"])
    res["emd_mm"] = 1e3 * emd(pred[last]["pos"], gt[last]["pos"])
    return res
