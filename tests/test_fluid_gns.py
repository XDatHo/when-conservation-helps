"""Fluid GNS (LagrangeBench): the momentum decoder's accelerations sum to zero; the base decoder's do not."""
import jax
import jax.numpy as jnp
from flax import nnx

from shield.baselines.fluid_gns import Box, FluidGNS, FluidGNSConfig, features, radius_graph, stats_from_metadata

META = {"vel_mean": [0.0, 0.0], "vel_std": [0.01, 0.01], "acc_mean": [0.0, 0.0], "acc_std": [1e-3, 1e-3]}


def _inputs(n=300):
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.uniform(k1, (n, 2))
    window = x[:, None, :] + 0.002 * jnp.cumsum(jax.random.normal(k2, (n, 6, 2)), 1)
    box = Box([1.0, 1.0], True)
    window = jnp.mod(window, 1.0)
    g, count = radius_graph(window[:, -1], box, 0.08, max_neighbors=64)
    assert int(count) <= 64
    node, edge = features(window, g, stats_from_metadata(META, 0.0), box, 0.08)
    return node, edge, jnp.zeros((n,), jnp.int32), g


def test_momentum_decoder_conserves():
    node, edge, ptype, g = _inputs()
    for momentum, conserved in ((True, True), (False, False)):
        model = FluidGNS(FluidGNSConfig(momentum=momentum), rngs=nnx.Rngs(1))
        acc = model(node, edge, ptype, g)
        total = float(jnp.abs(acc.sum(0)).max())
        assert (total < 1e-4 * float(jnp.abs(acc).max()) * acc.shape[0] ** 0.5) == conserved, total
