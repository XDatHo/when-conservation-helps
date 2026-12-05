"""Autoregressive rollout of a trained model from the first ground-truth frame.

The start follows the paper's protocol: one real frame (positions and the solver's
velocities at frame 0), zero GRU memory, and the past-speed inputs masked for the whole
rollout. The neighbour graph is rebuilt from the predicted positions at every step.

Normalisation: the published models were trained with inputs divided by (scale + 1e-8),
while the model multiplies back by the plain scale for its SPH features. For the mass scale
(3.4e-7 kg) that is a 3% difference the weights are tuned to, so we keep the convention.
"""

EPS = 1e-8
GRAPH_ROWS = 1024  # senders per neighbour-search block after the first step (memory only)


def to_model(x, scale):
    return x / (scale + EPS)


def to_si(x, scale):
    return x * (scale + EPS)
import dataclasses

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from shield.data import Trajectory
from shield.graph import radius_graph_jit
from shield.model import State
from shield.models import step as model_step


def start_velocity(x0, v0, scales, dt):
    """Velocity the model sees at frame 0, built as in training: back-extrapolate one frame,
    x_-1 = x0 - v0 dt, then difference the normalised positions."""
    x_prev = x0 - v0 * np.float32(dt)
    xn, xpn = to_model(jnp.asarray(x0), scales["pos"]), to_model(jnp.asarray(x_prev), scales["pos"])
    return to_model((xn * scales["pos"] - xpn * scales["pos"]) / (dt + 1e-12), scales["vel"])


def initial_state(traj: Trajectory, scales, dt, memory_dim=16, history=4):
    n = traj.pos.shape[1]
    vel = start_velocity(traj.pos[0], traj.vel[0], scales, dt)
    return State(pos=jnp.asarray(to_model(traj.pos[0], scales["pos"])), vel=vel,
                 mass=jnp.asarray(to_model(traj.mass, scales["m"])), part=jnp.asarray(traj.part),
                 sound_speed=jnp.asarray(traj.sound_speed[0]),
                 memory=jnp.zeros((n, memory_dim), jnp.float32),
                 past_vel=jnp.broadcast_to(vel, (history, n, 3)),
                 past_mask=jnp.zeros((history,), jnp.float32))


# compiled once per model structure and input shape, shared by every rollout call
_step = nnx.jit(lambda m, g, s, scales: model_step(m, g, s, dict(scales)), static_argnums=3)


def rollout(model, traj: Trajectory, scales, r_cut, steps=50, max_neighbors=64, dt=2e-7, history=4,
            fill_history=False):
    """Return predicted positions and velocities in SI units, shape (steps + 1, N, 3).

    fill_history: let each predicted frame enter the past-speed inputs (some later runs were
    evaluated this way; the checkpoint metadata says which). Default keeps them masked.

    The graph and the model step stay two compiled calls, as published: compiled together, the
    compiler fuses across them differently and the float32 results change.
    """
    dt = getattr(model.cfg, "dt", dt)                      # frame interval the model was trained with
    s = initial_state(traj, scales, dt, getattr(model.cfg, "memory", 0), history)
    node_mask = jnp.ones((s.pos.shape[0], 1), jnp.float32)
    scale_items = tuple(sorted(scales.items()))
    pos, vel = [s.pos], [s.vel]
    oracle = getattr(model.cfg, "u_oracle", False)          # energy oracles read the true u at every step
    for t in range(steps):
        if oracle:
            s = dataclasses.replace(s, internal_energy=jnp.asarray(traj.internal_energy[t]))
        # the first graph comes from the data pipeline (x * scale, chunks of 64), later ones
        # from the rollout loop (x * (scale + eps), one chunk); both kept as published. The
        # one-chunk graph is searched GRAPH_ROWS senders at a time: less memory, same graph.
        x_si = s.pos * scales["pos"] if t == 0 else to_si(s.pos, scales["pos"])
        chunk, rows = (64, None) if t == 0 else (s.pos.shape[0], GRAPH_ROWS)
        g = radius_graph_jit(x_si, node_mask, r_cut, max_neighbors, chunk, rows)
        _, p, v, mem = _step(model, g, s, scale_items)
        s = State(pos=p, vel=v, mass=s.mass, part=s.part, sound_speed=s.sound_speed, memory=mem,
                  past_vel=jnp.concatenate([s.past_vel[1:], s.vel[None]]),
                  past_mask=jnp.concatenate([s.past_mask[1:], jnp.ones((1,))]) if fill_history else s.past_mask)
        pos.append(p)
        vel.append(v)
    return to_si(np.asarray(jnp.stack(pos)), scales["pos"]), to_si(np.asarray(jnp.stack(vel)), scales["vel"])


def save_h5part(path, pos, vel, traj: Trajectory):
    """Write a rollout in the same H5Part layout as the ground truth (SI units)."""
    with h5py.File(path, "w") as f:
        for t in range(len(pos)):
            g = f.create_group(f"Step#{t}")
            for i, a in enumerate("xyz"):
                g[a] = pos[t][:, i]
                g["v" + a] = vel[t][:, i]
            g["m"], g["part"], g["id"] = traj.mass[:, 0], traj.part[:, 0], traj.uid
