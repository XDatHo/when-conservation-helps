"""SHIELD with a material gate: the copper-transfer model (trained on Al + steel, tested on Cu).

The only addition to SHIELD is a second FiLM gate on the encoded edge latents, applied right
after SHIELD's own. It reads a six-number material descriptor per particle, looked up from the
particle's body label (part id),

    d_i = (rho0, c0, yield stress, shear modulus, pressure scale, Gruneisen) / Al6061 values,

as the swap-symmetric pair [(d_i + d_j) / 2, |d_i - d_j|] (12 numbers per edge). Parts not in
the table get the model's global material (Al6061, so d = 1). Everything else, including the
SPH features (density, pressure, sound speed, smoothing length), stays the single-material Al
SHIELD: the published run listed copper and steel only in this table, and the code it ran
never used the table anywhere else. The gate sits on the latents, so momentum stays exact.
"""
from dataclasses import dataclass

import jax.numpy as jnp
from flax import nnx

from shield.model import SHIELD, Graph, ShieldConfig, State
from shield.nn import MLPNorm

# the descriptor's denominators (the published code's reference material, Al6061)
REFERENCE = (2703.0, 4838.0, 2.6e8, 28.6e9, 7.6e10, 2.0)


@dataclass(frozen=True)
class MultiMatConfig(ShieldConfig):
    # per-part material: ((part, rho0, c0, yield, shear, pressure_scale, gamma0), ...)
    materials: tuple = ()
    yield_stress: float = 2.6e8      # global material's yield stress [Pa] (descriptor only)
    shear_modulus: float = 28.6e9    # global material's shear modulus [Pa] (descriptor only)

    def __post_init__(self):
        object.__setattr__(self, "materials", tuple(tuple(float(x) for x in row) for row in self.materials))
        assert self.materials, "a material table is required (without one the published model skips the gate)"


class MaterialFiLM(nnx.Module):
    """e -> (e (1 + gamma) + beta) * mask, with (gamma, beta) from the 12 material edge numbers; identity at init."""

    def __init__(self, latent, *, rngs):
        zeros = nnx.initializers.zeros
        self.mlp = MLPNorm(12, latent, latent, rngs=rngs)
        self.out = nnx.Linear(latent, 2 * latent, kernel_init=zeros, bias_init=zeros, rngs=rngs)

    def __call__(self, e, block, mask):
        gamma, beta = jnp.split(self.out(self.mlp(block)), 2, -1)
        return (e * (1.0 + gamma) + beta) * mask


class MultiMatSHIELD(SHIELD):
    def __init__(self, cfg: MultiMatConfig = MultiMatConfig(materials=((1, *REFERENCE),)), *, rngs: nnx.Rngs):
        super().__init__(cfg, rngs=rngs)
        self.material_film = MaterialFiLM(cfg.latent, rngs=rngs)

    def descriptor(self, part):
        """(N, 6) material descriptor of each particle."""
        cfg = self.cfg
        glob = (cfg.rho0, cfg.c0, cfg.yield_stress, cfg.shear_modulus, cfg.p_scale, cfg.gamma0)
        p = part[:, 0]
        cols = []
        for k, ref in enumerate(REFERENCE):
            x = jnp.full(p.shape, glob[k], jnp.float32)
            for row in cfg.materials:
                x = jnp.where(p == row[0], jnp.float32(row[1 + k]), x)
            cols.append(x / ref)
        return jnp.stack(cols, -1)

    def edge_film(self, e, phys, phi, g: Graph, s: State):
        e = super().edge_film(e, phys, phi, g, s)
        d = self.descriptor(s.part) * g.node_mask
        ds, dr = d[g.senders], d[g.receivers]
        return self.material_film(e, jnp.concatenate([0.5 * (ds + dr), jnp.abs(ds - dr)], -1), phi)
