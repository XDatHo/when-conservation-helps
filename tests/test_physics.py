"""Physics properties the paper relies on, checked on a small random particle cloud.

- SHIELD conserves total linear momentum exactly (internal forces sum to zero).
- The sign-flipped and epsilon exchanges break it by the expected amount.
- SHIELD is E(3)-equivariant: rotating or reflecting the input rotates/reflects the output.
  Exception, kept from the published code: the body-motion features divide by (body mass + 1e-6 kg),
  which pulls each body's centre slightly toward the origin. For the paper's bodies (thousands of
  particles, >1e-4 kg) the bias is below 1%; for this test's tiny bodies it is large, so the exact
  test switches those features off and a second test pins the size of the effect.
- The central-force variant also conserves angular momentum.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from shield.graph import radius_graph
from shield.model import SHIELD, ShieldConfig, State

SCALES = {"pos": 1e-3, "vel": 5000.0, "m": 3.37875e-7}
R_CUT = 1.5e-3


def cloud(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 6e-3, (n, 3)).astype(np.float32)            # metres
    v = rng.normal(0, 300.0, (n, 3)).astype(np.float32)             # m/s
    m = np.full((n, 1), 3.3e-7, np.float32) * rng.uniform(0.8, 1.2, (n, 1)).astype(np.float32)
    part = np.where(np.arange(n) < n // 4, 1.0, 2.0).astype(np.float32)[:, None]
    return x, v, m, part


def state(x, v, m, part, memory=None):
    n = x.shape[0]
    vel = jnp.asarray(v / SCALES["vel"])
    return State(pos=jnp.asarray(x / SCALES["pos"]), vel=vel, mass=jnp.asarray(m / SCALES["m"]),
                 part=jnp.asarray(part), sound_speed=jnp.full((n, 1), 4838.0),
                 memory=jnp.zeros((n, 16)) if memory is None else memory,
                 past_vel=jnp.broadcast_to(vel, (4, n, 3)), past_mask=jnp.ones((4,)))


def step(cfg, x, v, m, part, seed=1):
    model = SHIELD(cfg, rngs=nnx.Rngs(seed))
    # give the force head non-trivial weights (the output scale starts tiny)
    model.log_output_scale.value = jnp.array(0.0)
    g = radius_graph(jnp.asarray(x), jnp.ones((x.shape[0], 1)), R_CUT, 64, x.shape[0])
    s = state(x, v, m, part)
    acc, _, _, _ = model(g, s, SCALES)
    return np.asarray(acc), np.asarray(s.mass), g, model, s


def test_momentum_is_conserved():
    x, v, m, part = cloud()
    acc, mass, *_ = step(ShieldConfig(), x, v, m, part)
    force = (acc * (mass + 1e-5)).sum(0)                  # model's own a = F / (m + 1e-5)
    assert np.abs(force).max() < 1e-5 * np.abs(acc * mass).sum()


@pytest.mark.parametrize("cfg", [ShieldConfig(exchange="signflip"), ShieldConfig(exchange="eps", eps=1.0),
                                 ShieldConfig(exchange="eps", eps=1.0, eps_split="receiver")])
def test_broken_exchanges_do_not_conserve(cfg):
    x, v, m, part = cloud()
    acc, mass, *_ = step(cfg, x, v, m, part)
    force = (acc * (mass + 1e-5)).sum(0)
    assert np.abs(force).max() > 1e-3 * np.abs(acc * mass).sum()


def _rotation(seed=3, reflect=False):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.linalg.det(q))                      # proper rotation
    return (q @ np.diag([1, 1, -1])) if reflect else q


@pytest.mark.parametrize("reflect", [False, True])
def test_equivariance(reflect):
    x, v, m, part = cloud()
    R = _rotation(reflect=reflect).astype(np.float32)
    centre, cfg = x.mean(0), ShieldConfig(body=False)
    acc, *_ = step(cfg, x, v, m, part)
    acc_r, *_ = step(cfg, (x - centre) @ R.T + centre, v @ R.T, m, part)
    assert np.abs(acc_r - acc @ R.T).max() < 1e-4 * np.abs(acc).max()


def test_body_centre_bias_is_small_for_paper_sized_bodies():
    from shield.model import body_motion
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 6e-3, (5000, 3)).astype(np.float32)
    v = rng.normal(0, 300.0, (5000, 3)).astype(np.float32)
    m = np.full((5000,), 3.4e-7, np.float32)                 # 1.7e-3 kg, a plate-sized body
    part = np.full((5000, 1), 2.0, np.float32)
    a = np.asarray(body_motion(jnp.asarray(x), jnp.asarray(v), jnp.asarray(m), jnp.asarray(part), 4838.0))
    b = np.asarray(body_motion(jnp.asarray(x + 0.01), jnp.asarray(v), jnp.asarray(m), jnp.asarray(part), 4838.0))
    assert np.abs(a - b).max() < 0.01 * np.abs(a).max()      # shifting the body by 1 cm changes it < 1%


def test_central_forces_conserve_angular_momentum():
    x, v, m, part = cloud()
    acc, mass, g, *_ = step(ShieldConfig(central=True), x, v, m, part)
    force = acc * (mass + 1e-5)
    torque = np.cross(x / SCALES["pos"], force).sum(0)
    assert np.abs(torque).max() < 1e-4 * np.abs(np.cross(x / SCALES["pos"], force)).sum()
