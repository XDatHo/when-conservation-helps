"""GNS baseline (Sanchez-Gonzalez et al. 2020, as implemented in LagrangeBench).

Encode -> K message-passing steps (separate weights per step, residual) -> decode one
acceleration per particle -> v' = v + a, x' = x + v'  (normalised units, as SHIELD).

Inputs per particle: the last `frames` velocities (oldest first), |v|, mass, body label.
Inputs per edge: the edge vector rij and its length, in cut-off units. Raw rij makes the
model translation- but not rotation-invariant, as in the original GNS.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx

from shield.baselines import History
from shield.model import Graph, segsum
from shield.nn import MLPNorm

_he2 = nnx.initializers.variance_scaling(2.0, "fan_in", "truncated_normal")


@dataclass(frozen=True)
class GNSConfig:
    latent: int = 52          # width of every latent vector and MLP
    steps: int = 3            # message-passing steps
    frames: int = 5           # velocity frames fed in: the current one and frames - 1 past ones
    output_init: float = 0.1  # initial acceleration scale (the published run used this default)

    @property
    def node_dim(self):
        return 3 * self.frames + 3


def linear(d_in, d_out, *, rngs, bias=True, init=_he2):
    return nnx.Linear(d_in, d_out, use_bias=bias, kernel_init=init, rngs=rngs)


class MLP(nnx.Module):
    """Linear -> GELU -> Linear, optionally followed by LayerNorm."""

    def __init__(self, d_in, d_hidden, d_out, *, rngs, layer_norm=True, out_init=_he2):
        self.l1 = linear(d_in, d_hidden, rngs=rngs)
        self.l2 = linear(d_hidden, d_out, rngs=rngs, init=out_init)
        self.norm = nnx.LayerNorm(d_out, rngs=rngs) if layer_norm else None

    def __call__(self, x):
        y = self.l2(nnx.gelu(self.l1(x)))
        return y if self.norm is None else self.norm(y)


class EdgeUpdate(nnx.Module):
    """LayerNorm(W2 gelu(W_s h_s + W_r h_r + W_e e)): the concatenated-input MLP, factored per input."""

    def __init__(self, d, *, rngs):
        self.snd = linear(d, d, rngs=rngs, bias=False)
        self.rcv = linear(d, d, rngs=rngs, bias=False)
        self.edge = linear(d, d, rngs=rngs)
        self.out = linear(d, d, rngs=rngs)
        self.norm = nnx.LayerNorm(d, rngs=rngs)

    def __call__(self, h, e, snd, rcv):
        return self.norm(self.out(nnx.gelu(self.snd(h)[snd] + self.rcv(h)[rcv] + self.edge(e))))


class GNS(nnx.Module):
    def __init__(self, cfg: GNSConfig = GNSConfig(), *, rngs: nnx.Rngs):
        d = cfg.latent
        self.cfg = cfg
        self.encode_node = MLP(cfg.node_dim, d, d, rngs=rngs)
        self.encode_edge = MLP(4, d, d, rngs=rngs)
        self.edge_updates = nnx.List([EdgeUpdate(d, rngs=rngs) for _ in range(cfg.steps)])
        self.node_updates = nnx.List([MLPNorm(2 * d, d, d, rngs=rngs) for _ in range(cfg.steps)])
        small = nnx.initializers.variance_scaling(0.01, "fan_in", "truncated_normal")
        self.decode = MLP(d, d, 3, rngs=rngs, layer_norm=False, out_init=small)
        self.log_output_scale = nnx.Param(jnp.log(jnp.asarray(cfg.output_init)))

    def __call__(self, g: Graph, s: History):
        """Return (acceleration, new position, new velocity), all normalised."""
        n, snd, rcv = s.pos.shape[0], g.senders, g.receivers
        mask, edge_mask = g.node_mask, g.edge_mask
        weight = jnp.concatenate([s.past_mask, jnp.ones((1,), s.vel.dtype)])         # current frame is real
        vels = jnp.concatenate([s.past_vel, s.vel[None]]) * weight[:, None, None]       # (frames, N, 3)
        history = jnp.transpose(vels, (1, 0, 2)).reshape(n, -1) * mask
        speed = jnp.linalg.norm(s.vel * mask, axis=-1, keepdims=True)
        x = jnp.concatenate([history, speed, s.mass, s.part], -1) * mask
        h = self.encode_node(x) * mask
        e = self.encode_edge(jnp.concatenate([g.rij, g.rij_mag], -1) * edge_mask) * edge_mask
        for edge_update, node_update in zip(self.edge_updates, self.node_updates):
            msg = edge_update(h, e, snd, rcv) * edge_mask * mask[rcv]
            agg = segsum(msg, rcv, n) * mask
            h = (h + node_update(jnp.concatenate([h, agg], -1))) * mask
            e = (e + msg) * edge_mask
        acc = self.decode(h) * mask * jnp.exp(self.log_output_scale.value)
        acc = acc * (s.part != -1)
        vel = s.vel + acc
        return acc, s.pos + vel, vel
