"""Baselines compared against SHIELD in the paper: GNS (data-driven) and SEGNN (E(3)-equivariant).

Both take the neighbour graph `shield.model.Graph` and a `History` (current state plus a short
velocity history), and return (acceleration, new position, new velocity) in normalised units with
the same semi-implicit Euler step as SHIELD. Neither conserves momentum: each particle's
acceleration is decoded on its own.
"""
from dataclasses import dataclass

import jax


@dataclass
class History:
    pos: jax.Array          # (N, 3) normalised
    vel: jax.Array          # (N, 3) normalised, current frame
    mass: jax.Array         # (N, 1) normalised
    part: jax.Array         # (N, 1) body label; -1 marks fixed particles
    past_vel: jax.Array     # (T-1, N, 3) earlier velocities, oldest first
    past_mask: jax.Array    # (T-1,) 1 where the past frame is real


jax.tree_util.register_dataclass(History, data_fields=list(History.__dataclass_fields__), meta_fields=[])
