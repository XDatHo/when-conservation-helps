"""The compiled rollout reproduces a plain step-by-step loop bit for bit.

The reference below is the loop the rollout replaces: rebuild the graph with `radius_graph`, call
`models.step`, update the state on the host. The particles sit on a lattice, so many neighbour
distances tie exactly and the cap of 64 neighbours decides which ties survive.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from shield.baselines.energy import HNN, EnergyConfig
from shield.baselines.gns import GNS, GNSConfig
from shield.data import Trajectory
from shield.graph import radius_graph
from shield.model import SHIELD, ShieldConfig, State
from shield.models import step as model_step
from shield.rollout import initial_state, rollout, to_si

SCALES = {"pos": 1e-3, "vel": 5000.0, "m": 3.37875e-7}
R_CUT, DX, STEPS = 1.5e-3, 5e-4, 4


def lattice(steps=STEPS):
    """A 7x7x4 plate with a 2x2x2 projectile above it moving down at 3 km/s."""
    g = np.arange(7) * DX
    plate = np.stack(np.meshgrid(g, g, np.arange(4) * DX, indexing="ij"), -1).reshape(-1, 3)
    proj = np.stack(np.meshgrid(*[np.arange(2) * DX + 1.5e-3] * 2, np.arange(2) * DX + 2.5e-3, indexing="ij"),
                    -1).reshape(-1, 3)
    x = np.concatenate([plate, proj]).astype(np.float32)
    n, n_proj = len(x), len(proj)
    v = np.zeros_like(x)
    v[-n_proj:, 2] = -3000.0
    rng = np.random.default_rng(0)
    t = steps + 1
    return Trajectory(pos=np.broadcast_to(x, (t, n, 3)).copy(), vel=np.broadcast_to(v, (t, n, 3)).copy(),
                      mass=np.full((n, 1), 3.3e-7, np.float32),
                      part=np.where(np.arange(n) < n - n_proj, 2.0, 1.0).astype(np.float32)[:, None],
                      sound_speed=np.full((t, n, 1), 4838.0, np.float32),
                      internal_energy=rng.uniform(0, 1e5, (t, n, 1)).astype(np.float32), uid=np.arange(n))


def reference(model, traj, steps=STEPS, fill_history=False):
    s = initial_state(traj, SCALES, getattr(model.cfg, "dt", 2e-7), getattr(model.cfg, "memory", 0))
    node_mask = jnp.ones((s.pos.shape[0], 1), jnp.float32)
    step = nnx.jit(lambda m, g, s: model_step(m, g, s, SCALES))
    graph = jax.jit(radius_graph, static_argnums=(2, 3, 4))
    pos, vel = [s.pos], [s.vel]
    for t in range(steps):
        if getattr(model.cfg, "u_oracle", False):
            s = dataclasses.replace(s, internal_energy=jnp.asarray(traj.internal_energy[t]))
        x_si = s.pos * SCALES["pos"] if t == 0 else to_si(s.pos, SCALES["pos"])
        g = graph(x_si, node_mask, R_CUT, 64, 64 if t == 0 else s.pos.shape[0])
        _, p, v, mem = step(model, g, s)
        s = State(pos=p, vel=v, mass=s.mass, part=s.part, sound_speed=s.sound_speed, memory=mem,
                  past_vel=jnp.concatenate([s.past_vel[1:], s.vel[None]]),
                  past_mask=jnp.concatenate([s.past_mask[1:], jnp.ones((1,))]) if fill_history else s.past_mask)
        pos.append(p)
        vel.append(v)
    return to_si(np.asarray(pos), SCALES["pos"]), to_si(np.asarray(vel), SCALES["vel"])


def shield():
    model = SHIELD(ShieldConfig(), rngs=nnx.Rngs(1))
    model.log_output_scale.value = jnp.array(-3.0)      # forces large enough to move the lattice
    return model


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="bit identity holds on CPU only: GPU scatter-adds sum in a varying order")
@pytest.mark.parametrize("make, fill_history", [
    (shield, False), (shield, True), (lambda: GNS(GNSConfig(), rngs=nnx.Rngs(2)), True),
    (lambda: HNN(EnergyConfig(u_oracle=True), rngs=nnx.Rngs(3)), False)])     # oracle: reads u at every step
def test_rollout_matches_step_loop(make, fill_history):
    model, traj = make(), lattice()
    want = reference(model, traj, fill_history=fill_history)
    for _ in range(2):                                  # the second call reuses the compiled rollout
        got = rollout(model, traj, SCALES, R_CUT, steps=STEPS, fill_history=fill_history)
        for a, b in zip(got, want):
            assert all(np.array_equal(a[t], b[t]) for t in range(STEPS + 1))
    assert not np.array_equal(want[0][-1], want[0][0])  # the particles did move


def test_search_block_leaves_graph_unchanged():
    x = jnp.asarray(lattice().pos[0])
    mask = jnp.ones((x.shape[0], 1), jnp.float32)
    full = radius_graph(x, mask, R_CUT, 64, x.shape[0])
    for rows in (7, 50, 1024):
        blocked = radius_graph(x, mask, R_CUT, 64, x.shape[0], rows)
        assert all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(full), jax.tree.leaves(blocked)))
