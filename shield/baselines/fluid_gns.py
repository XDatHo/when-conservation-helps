"""GNS on the LagrangeBench fluids, with and without the momentum-conserving decoder (paper §6.5).

This is LagrangeBench's GNS (Toshev et al. 2023, package version 0.2.0) as the paper trained
it, rewritten in flax. The two arms differ only in the decoder:

  base       one MLP per particle: processed node latent -> acceleration
  momentum   one MLP per directed edge: processed edge latent -> f_ij, then
             a_i = sum_{edges j->i} f_ij - sum_{edges i->j} f_ij,
             so the predicted (normalised) accelerations sum to zero exactly.

Everything else is LagrangeBench's: inputs are the last `frames` positions; node features are
the normalised velocity history (plus the external force field where the dataset has one),
with a learned embedding of the particle type; edge features are the displacement to each
neighbour within the connectivity radius (self-pairs included) and its length, both divided by
the radius; 10 message-passing steps with separate weights; MLPs are Linear -> ReLU -> Linear,
then LayerNorm (except the decoder). The output is the normalised acceleration; one
semi-implicit Euler step with dt = 1 in data units gives the next position.

Quirk kept from the published code: the acceleration is de-normalised as mean + a * std, so with
the momentum decoder the total acceleration is N * mean, not zero. The dataset means are
1e-14 (TGV-2D) to 1e-5 (DAM2D, drag-TGV).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from shield.model import segsum

FLUID, SOLID_WALL, MOVING_WALL, PAD = 0, 1, 2, -1


@dataclass(frozen=True)
class FluidGNSConfig:
    dim: int = 2
    latent: int = 128
    steps: int = 10
    frames: int = 6              # input positions; the model sees frames - 1 velocities
    type_embedding: int = 16
    num_types: int = 9           # LagrangeBench NodeType.SIZE
    force: bool = False          # node input: the dataset's external force at the particle
    momentum: bool = False       # edge decoder with antisymmetric scatter

    @property
    def node_dim(self):
        return (self.frames - 1) * self.dim + self.force * self.dim + self.type_embedding


@dataclass
class FluidGraph:
    """Neighbour pairs within the connectivity radius, self-pairs included. Padded slots
    carry index N (dropped by every sum) and mask 0."""
    senders: jax.Array
    receivers: jax.Array
    edge_mask: jax.Array    # (E,)


jax.tree_util.register_dataclass(FluidGraph, data_fields=["senders", "receivers", "edge_mask"], meta_fields=[])


class MLP(nnx.Module):
    """Linear -> ReLU -> Linear, optionally followed by LayerNorm (haiku's eps 1e-5)."""

    def __init__(self, d_in, d_hidden, d_out, *, rngs, layer_norm=True):
        self.l1 = nnx.Linear(d_in, d_hidden, rngs=rngs)
        self.l2 = nnx.Linear(d_hidden, d_out, rngs=rngs)
        self.norm = nnx.LayerNorm(d_out, epsilon=1e-5, use_fast_variance=False, rngs=rngs) if layer_norm else None

    def __call__(self, x):
        y = self.l2(jax.nn.relu(self.l1(x)))
        return y if self.norm is None else self.norm(y)


class FluidGNS(nnx.Module):
    def __init__(self, cfg: FluidGNSConfig = FluidGNSConfig(), *, rngs: nnx.Rngs):
        d = cfg.latent
        self.cfg = cfg
        self.type_embedding = nnx.Embed(cfg.num_types, cfg.type_embedding, rngs=rngs)
        self.encode_node = MLP(cfg.node_dim, d, d, rngs=rngs)
        self.encode_edge = MLP(cfg.dim + 1, d, d, rngs=rngs)
        self.edge_updates = nnx.List([MLP(3 * d, d, d, rngs=rngs) for _ in range(cfg.steps)])
        self.node_updates = nnx.List([MLP(2 * d, d, d, rngs=rngs) for _ in range(cfg.steps)])
        self.decode = MLP(d, d, cfg.dim, rngs=rngs, layer_norm=False)

    def __call__(self, node_in, edge_in, ptype, g: FluidGraph):
        """Normalised acceleration (N, dim) from node features (N, node_dim - type_embedding),
        edge features (E, dim + 1) and particle types (N,)."""
        n, snd, rcv = node_in.shape[0], g.senders, g.receivers
        h = self.encode_node(jnp.concatenate([node_in, self.type_embedding(ptype)], -1))
        e = self.encode_edge(edge_in)
        for edge_update, node_update in zip(self.edge_updates, self.node_updates):
            # sender / receiver latents of padded slots are clamped gathers; they never reach a sum
            de = edge_update(jnp.concatenate([h[snd], h[rcv], e], -1))
            dh = node_update(jnp.concatenate([h, segsum(de, rcv, n)], -1))
            h, e = h + dh, e + de
        if not self.cfg.momentum:
            return self.decode(h)
        f = self.decode(e)
        return segsum(f, rcv, n) - segsum(f, snd, n)


# ----------------------------------------------------------------------------- data-side pieces
class Box:
    """Periodic (or free) displacement and shift, as jax_md.space."""

    def __init__(self, side, periodic):
        self.side, self.periodic = jnp.asarray(side, jnp.float32), bool(periodic)

    def disp(self, a, b):
        d = a - b
        return jnp.mod(d + self.side * 0.5, self.side) - 0.5 * self.side if self.periodic else d

    def shift(self, x, dx):
        return jnp.mod(x + dx, self.side) if self.periodic else x + dx


def radius_graph(x, box: Box, r_cut, max_neighbors=32, chunk=512):
    """Every pair (sender i, receiver j) with |x_i - x_j| < r_cut, i = j included (LagrangeBench /
    jax_md sparse list with mask_self=False). Fixed size N * max_neighbors; returns the graph and the
    largest neighbour count, which must not exceed max_neighbors."""
    n = x.shape[0]
    n_pad = -(-n // chunk) * chunk
    xp = jnp.pad(x, ((0, n_pad - n), (0, 0)))

    def one_chunk(start):
        snd = start + jnp.arange(chunk)
        d = box.disp(xp[snd][:, None, :], x[None, :, :])
        ok = (jnp.sum(d * d, -1) < r_cut * r_cut) & (snd[:, None] < n)
        count = jnp.sum(ok, -1)
        _, rcv = jax.lax.top_k(ok.astype(jnp.int32) * (n - jnp.arange(n))[None, :], max_neighbors)  # lowest index first
        keep = jnp.take_along_axis(ok, rcv, -1)
        return jnp.where(keep, snd[:, None], n), jnp.where(keep, rcv, n), keep, jnp.max(count)

    _, (snd, rcv, keep, count) = jax.lax.scan(lambda c, s: (c, one_chunk(s)), None, jnp.arange(0, n_pad, chunk))
    return FluidGraph(senders=snd.reshape(-1), receivers=rcv.reshape(-1),
                      edge_mask=keep.reshape(-1).astype(x.dtype)), jnp.max(count)


def features(window, g: FluidGraph, stats, box: Box, r_cut, force_fn=None):
    """LagrangeBench's node and edge features. window: (N, frames, dim) positions, oldest first."""
    vel = box.disp(window[:, 1:], window[:, :-1])
    node = [((vel - stats["vel_mean"]) / stats["vel_std"]).reshape(window.shape[0], -1)]
    x = window[:, -1]
    if force_fn is not None:
        node.append(jax.vmap(force_fn)(x))
    rel = box.disp(x[g.receivers], x[g.senders]) / r_cut          # receiver minus sender, as published
    d2 = jnp.sum(rel * rel, -1, keepdims=True)
    dist = jnp.where(d2 > 0, jnp.sqrt(jnp.where(d2 > 0, d2, 0.0)), 0.0)
    return jnp.concatenate(node, -1), jnp.concatenate([rel, dist], -1)


def stats_from_metadata(meta, noise_std):
    """Normalisation as LagrangeBench builds it: std = sqrt(std_data^2 + noise_std^2).
    The published fluid rollouts used noise_std = 0 here although training used 3e-4."""
    f = lambda k: jnp.asarray(meta[k], jnp.float32)
    return {"vel_mean": f("vel_mean"), "vel_std": jnp.sqrt(f("vel_std") ** 2 + noise_std**2),
            "acc_mean": f("acc_mean"), "acc_std": jnp.sqrt(f("acc_std") ** 2 + noise_std**2)}


def step(model, window, ptype, stats, box: Box, r_cut, force_fn=None, max_neighbors=32):
    """Next position (N, dim) and the neighbour count check."""
    g, count = radius_graph(window[:, -1], box, r_cut, max_neighbors)
    node_in, edge_in = features(window, g, stats, box, r_cut, force_fn)
    acc = stats["acc_mean"] + model(node_in, edge_in, ptype, g) * stats["acc_std"]
    vel = box.disp(window[:, -1], window[:, -2]) + acc
    return box.shift(window[:, -1], vel), count


def rollout(model, window, ptype, stats, box: Box, r_cut, steps, force_fn=None, kinematic_path=None,
            max_neighbors=32):
    """Autoregressive rollout (steps, N, dim). Wall particles (types 1, 2, padding) are not
    predicted: they follow `kinematic_path` (steps, N, dim), the published evaluation protocol."""
    kin = jnp.asarray(np.isin(np.asarray(ptype), (SOLID_WALL, MOVING_WALL, PAD)))[:, None]
    run = nnx.jit(lambda m, w: step(m, w, ptype, stats, box, r_cut, force_fn, max_neighbors))
    out = []
    for t in range(steps):
        nxt, count = run(model, window)
        assert int(count) <= max_neighbors, f"{int(count)} neighbours > max_neighbors={max_neighbors}"
        if kinematic_path is not None:
            nxt = jnp.where(kin, kinematic_path[t], nxt)
        out.append(nxt)
        window = jnp.concatenate([window[:, 1:], nxt[:, None]], 1)
    return jnp.stack(out)


def position_mse(pred, gt, ptype, side=None):
    """Mean over steps and fluid particles of |x_pred - x_gt|^2 (minimum image if `side`)."""
    fluid = np.asarray(ptype) == FLUID
    err = np.asarray(pred, np.float64)[:, fluid] - np.asarray(gt, np.float64)[:, fluid]
    if side is not None:
        err = err - np.asarray(side) * np.round(err / np.asarray(side))
    return float((err**2).sum(-1).mean())
