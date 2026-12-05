"""Radius neighbour graph, rebuilt every step.

Each particle connects to at most `max_neighbors` nearest particles within `r_cut`
(no self-edges). On impact lattices the cap is usually active, so ties are broken the
same way as the published code: `jax.lax.top_k` on the distances, lowest index first.
"""
import jax
import jax.numpy as jnp
import numpy as np

from shield.model import Graph


def radius_graph(pos_phys, node_mask, r_cut, max_neighbors=64, chunk=64, rows=None):
    """Edges (sender -> receiver) for every particle and its nearest neighbours.

    Args:
        pos_phys: (N, 3) positions in metres.
        node_mask: (N, 1) 1 for real particles.
        r_cut: cut-off radius in metres.
        chunk: particles are padded to a multiple of `chunk`, as published (one edge slot per
            neighbour of every padded particle).
        rows: senders searched at once (default `chunk`). Only memory depends on it: each sender's
            distances and top_k are the same, so the graph is identical.
    Returns:
        Graph with edge vectors in cut-off units, padded edges masked out
        (padding is kept so shapes stay fixed for jit; masked edges add nothing).
    """
    n = pos_phys.shape[0]
    n_pad = -(-n // chunk) * chunk
    pos = jnp.pad(pos_phys, ((0, n_pad - n), (0, 0)))
    valid = jnp.pad(node_mask[:, 0] > 0.5, (0, n_pad - n))
    k = min(max_neighbors, n_pad - 1)
    rows = min(rows or chunk, n_pad)
    n_scan = -(-n_pad // rows) * rows                                  # sender rows beyond n_pad are dropped
    pos_snd, valid_snd = jnp.pad(pos, ((0, n_scan - n_pad), (0, 0))), jnp.pad(valid, (0, n_scan - n_pad))

    def one_chunk(start):
        snd = start + jnp.arange(rows)
        diff = pos_snd[snd][:, None, :] - pos[None, :, :]             # x_s - x_r
        # same float32 arithmetic as the published code: ties on a lattice decide which
        # neighbours survive the cap, so the distance must match bit for bit
        exact = jnp.linalg.norm(diff, axis=-1) + 1e-8
        smooth = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-12)
        dist = smooth + jax.lax.stop_gradient(exact - smooth)
        ok = (dist <= r_cut) & valid_snd[snd][:, None] & valid[None, :] & (jnp.arange(n_pad)[None, :] != snd[:, None])
        dist = jnp.where(ok, dist, jnp.inf)
        _, rcv = jax.lax.top_k(-dist, k)                               # nearest first
        row = jnp.arange(rows)[:, None]
        d_sel = dist[row, rcv]
        keep = jnp.isfinite(d_sel)
        rij = jnp.where(keep[..., None], diff[row, rcv] / r_cut, 0.0)
        rmag = jnp.where(keep, d_sel / r_cut, 0.0)
        return jnp.broadcast_to(snd[:, None], rcv.shape), rcv, rij, rmag, keep

    _, (snd, rcv, rij, rmag, keep) = jax.lax.scan(lambda c, s: (c, one_chunk(s)), None,
                                                  jnp.arange(0, n_scan, rows))
    e = n_pad * k
    snd, rcv, keep = snd.reshape(-1)[:e], rcv.reshape(-1)[:e], keep.reshape(-1)[:e]
    rij, rmag = rij.reshape(-1, 3)[:e], rmag.reshape(-1, 1)[:e]
    order = jnp.argsort(jnp.where(keep, rcv, n_pad + n))                # sort by receiver, padding last
    return Graph(senders=snd[order], receivers=rcv[order], rij=rij[order], rij_mag=rmag[order],
                 edge_mask=keep[order][:, None].astype(pos.dtype), node_mask=node_mask)


radius_graph_jit = jax.jit(radius_graph, static_argnums=(2, 3, 4, 5))


def strip_padding(g: Graph) -> Graph:
    """Drop masked edges (host-side, for inspection or variable-size evaluation)."""
    keep = np.asarray(g.edge_mask[:, 0]) > 0
    return Graph(senders=g.senders[keep], receivers=g.receivers[keep], rij=g.rij[keep],
                 rij_mag=g.rij_mag[keep], edge_mask=g.edge_mask[keep], node_mask=g.node_mask)
