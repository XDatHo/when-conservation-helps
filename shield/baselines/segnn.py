"""SEGNN baseline (Brandstetter et al. 2022, as implemented in LagrangeBench).

Every hidden feature is a set of E(3) irreps (scalars and vectors). Layers are tensor products
with "attributes" (spherical harmonics of geometry) followed by learned linear maps, so the
predicted acceleration rotates with the input.

  node features   the last `frames` velocities, newest first (frames x 1o)
  node attribute  Y(mean velocity) + mean over incoming edges of Y(r_ij), scalar part set to 1
  edge attribute  Y(r_ij);   edge features  [r_ij, |r_ij|]  (1o + 0e)
  embed -> K layers (message, aggregate, residual update, batch RMS norm) -> decode one vector
  v' = v + a,  x' = x + v'  (normalised units, as SHIELD)
"""
from dataclasses import dataclass
from math import prod

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
from e3nn_jax import Irreps, IrrepsArray
from flax import nnx

from shield.baselines import History
from shield.model import Graph, segsum, sum_mask


@dataclass(frozen=True)
class SEGNNConfig:
    scalar_units: int = 72    # sets the hidden irreps (see balanced_irreps)
    lmax: int = 1             # highest degree of the attributes and hidden irreps
    steps: int = 3            # message-passing layers (separate weights)
    frames: int = 5           # velocity frames fed in: the current one and frames - 1 past ones
    output_init: float = 1e-3


def balanced_irreps(scalar_units, irreps_attr, lmax):
    """Smallest n such that (n copies of Y_0..Y_lmax) x attributes has >= scalar_units^2 weights."""
    n = 0
    while True:
        n += 1
        left = (Irreps.spherical_harmonics(lmax) * n).sort().irreps.simplify()
        weights = sum(prod([left[i1].mul ** 2, irreps_attr[i2].mul])
                      for i1, (_, ir1) in enumerate(left) for i2, (_, ir2) in enumerate(irreps_attr)
                      for _, (_, ir_out) in enumerate(left) if ir_out in ir1 * ir2)
        if weights >= scalar_units ** 2:
            return Irreps(left)


class IrrepsLinear(nnx.Module):
    """Equivariant linear map (no biases); all path weights in one flat vector."""

    def __init__(self, irreps_in, irreps_out, *, rngs):
        self.lin = e3nn.FunctionalLinear(Irreps(irreps_in), Irreps(irreps_out))
        keys = jax.random.split(rngs.params(), len(self.lin.instructions))
        self.w = nnx.Param(jnp.concatenate([ins.weight_std * jax.random.normal(k, ins.path_shape).reshape(-1)
                                            for ins, k in zip(self.lin.instructions, keys)]))

    def __call__(self, x: IrrepsArray):
        return e3nn.utils.vmap(lambda row: self.lin(self.w.value, row))(x)


class TensorProduct(nnx.Module):
    """Linear(x (x) y), optionally gated: extra scalars gate each non-scalar output (silu / sigmoid)."""

    def __init__(self, irreps_x, irreps_y, irreps_out, *, rngs, gate=False):
        out = Irreps(irreps_out)
        if gate:
            n_gates = out.num_irreps - out.count("0e")
            out = (Irreps(f"{n_gates}x0e") + out).regroup()
        self.gate = gate
        self.linear = IrrepsLinear(e3nn.tensor_product(Irreps(irreps_x), Irreps(irreps_y)), out, rngs=rngs)

    def __call__(self, x, y):
        out = self.linear(e3nn.tensor_product(x, y))
        return e3nn.gate(out, even_act=jax.nn.silu, odd_gate_act=jax.nn.sigmoid) if self.gate else out


class BatchRMSNorm(nnx.Module):
    """Divide each channel by its RMS over all real rows and components (equivariant); gain, scalar bias."""

    def __init__(self, irreps, eps=1e-5):
        self.irreps, self.eps = Irreps(irreps), eps
        self.gain = nnx.List([nnx.Param(jnp.ones((mul, 1))) for mul, _ in self.irreps])
        self.bias = nnx.List([nnx.Param(jnp.zeros((mul, 1))) for mul, ir in self.irreps if ir.l == 0])

    def __call__(self, x: IrrepsArray, mask):
        w = mask[:, :, None]                                     # (rows, 1, 1)
        chunks, biases = [], iter(self.bias)
        for (mul, ir), chunk, gain in zip(self.irreps, x.chunks, self.gain):
            ms = jnp.sum(w * chunk * chunk, axis=(0, 2), keepdims=True) / (jnp.sum(w) * ir.dim)
            out = chunk / jnp.sqrt(ms + self.eps) * gain.value
            chunks.append(out + next(biases).value if ir.l == 0 else out)
        return e3nn.from_chunks(self.irreps, chunks, x.shape[:-1], x.dtype)


class Layer(nnx.Module):
    """Message (gated TP on [h_s, h_r, edge features] with Y(r_ij)) -> sum at receiver -> residual update."""

    def __init__(self, hidden, attr, edge_irreps, *, rngs):
        self.msg_in = (hidden + hidden + edge_irreps).simplify()
        self.update_in = (hidden + hidden).simplify()
        self.message = TensorProduct(self.msg_in, attr, hidden, gate=True, rngs=rngs)
        self.update = TensorProduct(self.update_in, attr, hidden, rngs=rngs)
        self.msg_norm = BatchRMSNorm(hidden)
        self.node_norm = BatchRMSNorm(hidden)

    def __call__(self, h, node_attr, edge_attr, edge_feat, g: Graph):
        snd, rcv = g.senders, g.receivers
        pair = [IrrepsArray(h.irreps, h.array[snd]), IrrepsArray(h.irreps, h.array[rcv]), edge_feat]
        msg = self.msg_norm(self.message(e3nn.concatenate(pair, axis=-1).rechunk(self.msg_in), edge_attr),
                            sum_mask(g))
        agg = IrrepsArray(msg.irreps, segsum(msg.array * sum_mask(g), rcv, h.shape[0]))
        x = e3nn.concatenate([h, agg], axis=-1).rechunk(self.update_in)
        return self.node_norm(h + self.update(x, node_attr), g.node_mask)


class SEGNN(nnx.Module):
    def __init__(self, cfg: SEGNNConfig = SEGNNConfig(), *, rngs: nnx.Rngs):
        self.cfg = cfg
        self.attr = Irreps.spherical_harmonics(cfg.lmax)
        hidden = balanced_irreps(cfg.scalar_units, self.attr, cfg.lmax)
        self.node_irreps = Irreps(f"{cfg.frames}x1o")
        self.edge_irreps = Irreps("1x1o + 1x0e")
        self.embed = TensorProduct(self.node_irreps, self.attr, hidden, rngs=rngs)
        self.layers = nnx.List([Layer(hidden, self.attr, self.edge_irreps, rngs=rngs) for _ in range(cfg.steps)])
        self.decode_hidden = TensorProduct(hidden, self.attr, hidden, gate=True, rngs=rngs)
        self.decode_out = TensorProduct(hidden, self.attr, "1x1o", rngs=rngs)
        self.log_output_scale = nnx.Param(jnp.log(jnp.asarray(cfg.output_init)))

    def inputs(self, g: Graph, s: History):
        """Node features, node attributes, edge attributes and edge features."""
        n, mask, em = s.pos.shape[0], g.node_mask, g.edge_mask
        weight = jnp.concatenate([s.past_mask, jnp.ones((1,), s.vel.dtype)])[::-1]     # newest first
        vels = jnp.concatenate([s.past_vel, s.vel[None]])[::-1] * weight[:, None, None]
        vels = jnp.transpose(vels, (1, 0, 2))                                            # (N, frames, 3)
        v_mean = jnp.sum(vels, axis=1) / (jnp.sum(weight) + 1e-8)
        rij = g.rij * em
        sh = lambda v: e3nn.spherical_harmonics(self.attr, v, normalize=True, normalization="integral")
        edge_attr = sh(rij)
        incoming = segsum(edge_attr.array * em, g.receivers, n) / (segsum(em, g.receivers, n) + 1e-8)
        node_attr = IrrepsArray(self.attr, (sh(v_mean).array + incoming).at[:, 0].set(1.0) * mask)
        nodes = IrrepsArray(self.node_irreps, vels.reshape(n, -1) * mask)
        edge_feat = IrrepsArray(self.edge_irreps, jnp.concatenate([rij, g.rij_mag], -1) * em)
        return nodes, node_attr, edge_attr, edge_feat

    def __call__(self, g: Graph, s: History):
        """Return (acceleration, new position, new velocity), all normalised."""
        nodes, node_attr, edge_attr, edge_feat = self.inputs(g, s)
        h = self.embed(nodes, node_attr)
        for layer in self.layers:
            h = layer(h, node_attr, edge_attr, edge_feat, g)
        acc = self.decode_out(self.decode_hidden(h, node_attr), node_attr).array
        acc = acc * jnp.exp(self.log_output_scale.value) * g.node_mask * (s.part != -1)
        vel = s.vel + acc
        return acc, s.pos + vel, vel
