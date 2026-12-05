"""Energy-structured baselines: conservative HNN, dissipative HNN, GENERIC, deep energy.

Each is what the published run (`energy_gen` / `onsager_var` in the research code) actually
computes, with the paths its configuration switched off removed. All four take SHIELD's
inputs (`Graph`, `State`, scales) and return (acceleration, position, velocity, memory).

The common piece is a learned pair energy E(r_ij) of the edge vector r_ij (cut-off units):

    E = MLP([c_ij, |r_ij|]) + K softplus((r_min - |r_ij|) / tau)^4,    f_ij = -dE/dr_ij,

where c_ij is an optional per-edge condition that is held fixed (not differentiated). The
force is central and is scattered +f on the sender, -f on the receiver, so momentum is exact.

  HNN             E(|r|) only. Nothing of the SHIELD backbone reaches the output except the
                  cosine edge envelope phi, so the backbone is not run.
  DissipativeHNN  HNN plus a damping "port" read from SHIELD's edge latents (backbone runs).
  GENERIC         E(|r|) plus a learned convex dissipation potential, stepped by a proximal
                  (implicit) solve instead of the explicit Euler step. Backbone not run.
  DeepEnergy      E(2 e_ij, |r|) conditioned on SHIELD's post-message-passing edge latents
                  e_ij (backbone runs). e_ij is held fixed when differentiating, so the
                  force is the gradient of E in |r| only, not of a total energy of positions.

Energy oracles (`u_oracle`, HNN and GENERIC): E(u_ij, |r|) also reads the ground-truth internal
energy of both particles (`State.internal_energy`, teacher-forced from the data at every step).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx

from shield.model import Backbone, Graph, ShieldConfig, State, apply_forces, cosine_envelope


@dataclass(frozen=True)
class EnergyConfig(ShieldConfig):
    """SHIELD's backbone settings plus the energy heads. Defaults are the published values."""
    energy_hidden: int = 128     # width of the two hidden layers of the pair-energy MLP
    port_hidden: int = 32        # dissipative HNN: hidden width of each damping head
    phi_hidden: int = 16         # GENERIC: units of the convex dissipation potential
    barrier_k: float = 1.0       # short-range barrier K softplus((r_min - r) / tau)^4, r in cut-off units
    barrier_r_min: float = 0.5
    barrier_tau: float = 0.05
    # the N-body gravity control (attractive, long-range) ran with neither the barrier nor the
    # cosine edge envelope; the impact arms use both. radial_cutoff=False is implemented for the
    # arms without the backbone (HNN, GENERIC) only.
    barrier: bool = True
    radial_cutoff: bool = True
    # GENERIC proximal solve
    solve_steps: int = 5         # inner descent steps per frame
    energy_weight: float = 0.3   # weight of grad E in the descent direction
    step_cap: float = 0.25       # max displacement per inner step, as a fraction of the mean edge length
    q_floor: float = 0.25        # strict-convexity floor of the dissipation potential
    backtrack_shrink: float = 0.5
    backtrack_max: int = 25
    # energy oracle (HNN and GENERIC only): E also reads the ground-truth internal energy u
    u_oracle: bool = False

    def __post_init__(self):
        # SHIELD's force-head options do not exist here
        assert self.exchange == "antisymmetric" and not (self.central or self.l2_direction or self.lab_frame_direction)


class PairEnergy(nnx.Module):
    """E(r_ij; c_ij) per edge, with GELU MLP and the analytic short-range barrier."""

    def __init__(self, d_cond, cfg: EnergyConfig, *, rngs):
        he = nnx.initializers.variance_scaling(2.0, "fan_in", "truncated_normal")
        h = cfg.energy_hidden
        self.l1 = nnx.Linear(d_cond + 1, h, kernel_init=he, rngs=rngs)
        self.l2 = nnx.Linear(h, h, kernel_init=he, rngs=rngs)
        self.l3 = nnx.Linear(h, 1, kernel_init=nnx.initializers.normal(0.01), rngs=rngs)
        self.k, self.r_min, self.tau = cfg.barrier_k, cfg.barrier_r_min, cfg.barrier_tau
        self.barrier = cfg.barrier
        self.cond_last = cfg.u_oracle      # the published oracle reads [|r|, u]; deep energy reads [e, |r|]

    def __call__(self, rij, cond=None):
        r = jnp.sqrt(jnp.sum(rij * rij, -1, keepdims=True) + 1e-24)
        x = r if cond is None else jnp.concatenate([r, cond] if self.cond_last else [cond, r], -1)
        e = self.l3(nnx.gelu(self.l2(nnx.gelu(self.l1(x)))))[:, 0]
        if not self.barrier:
            return e
        return e + self.k * jax.nn.softplus((self.r_min - r[:, 0]) / self.tau) ** 4

    def force(self, rij, cond=None):
        """-dE/dr_ij per edge (E, 3); `cond` is held fixed."""
        return -jax.grad(lambda x: jnp.sum(self(x, cond)))(rij)


def _envelope(model, g, scales):
    if not model.cfg.radial_cutoff:
        return g.edge_mask
    return cosine_envelope(g, scales, model.cfg) * g.edge_mask


def internal_energy_condition(g: Graph, s: State, cfg: EnergyConfig, phi):
    """Energy oracle: the ground-truth internal energy at both ends of each edge, as
    {mean, |difference|} of u / c0^2. It conditions E but is never differentiated, so the
    force stays central and momentum stays exact. As published it is scaled by phi."""
    u = s.internal_energy / cfg.c0**2 * g.node_mask
    u_s, u_r = u[g.senders], u[g.receivers]
    return jnp.concatenate([0.5 * (u_s + u_r), jnp.abs(u_s - u_r)], -1) * phi


class HNN(nnx.Module):
    """Conservative HNN: a pair potential of distance alone, f_ij = -dV/dr_ij phi_ij^2.
    With `u_oracle` the potential is V(u_ij, |r_ij|) (see `internal_energy_condition`)."""

    def __init__(self, cfg: EnergyConfig = EnergyConfig(), *, rngs: nnx.Rngs):
        self.cfg = cfg
        self.energy = PairEnergy(2 if cfg.u_oracle else 0, cfg, rngs=rngs)
        self.log_output_scale = nnx.Param(jnp.log(jnp.asarray(cfg.output_init)))

    def __call__(self, g: Graph, s: State, scales):
        phi = _envelope(self, g, scales)
        cond = internal_energy_condition(g, s, self.cfg, phi) if self.cfg.u_oracle else None
        f = self.energy.force(g.rij, cond) * phi * phi     # published: the envelope is applied twice
        return (*apply_forces(f, g, s, self.log_output_scale.value), s.memory)


class Port(nnx.Module):
    """Damping coefficients from the edge latents, along r_hat (gamma_r) and across it (gamma_t)."""

    def __init__(self, d, hidden, *, rngs):
        he = nnx.initializers.variance_scaling(1.0, "fan_in", "truncated_normal")
        lin = lambda a, b: nnx.Linear(a, b, kernel_init=he, rngs=rngs)
        self.radial_in, self.radial_out = lin(d, hidden), lin(hidden, 1)
        self.shear_in, self.shear_out = lin(d, hidden), lin(hidden, 1)

    def __call__(self, e, r_hat, vij, phi):
        gamma_r = jax.nn.sigmoid(self.radial_out(nnx.silu(self.radial_in(e)))) * phi
        gamma_t = jax.nn.sigmoid(self.shear_out(nnx.silu(self.shear_in(e)))) * phi
        v_r = jnp.sum(vij * r_hat, -1, keepdims=True)
        return gamma_r * v_r * r_hat + gamma_t * (vij - v_r * r_hat)


class DissipativeHNN(Backbone):
    """HNN plus a port force gamma_r (v_ij.r_hat) r_hat + gamma_t v_ij,perp from SHIELD's edge latents.

    As published the port enters the pair force with a plus sign, so its power on each pair,
    f.v_ij = gamma_r (v_ij.r_hat)^2 + gamma_t |v_ij,perp|^2, is never negative: it injects
    kinetic energy rather than removing it."""

    def __init__(self, cfg: EnergyConfig = EnergyConfig(), *, rngs: nnx.Rngs):
        assert not cfg.u_oracle, "the energy oracle exists for HNN and GENERIC only"
        super().__init__(cfg, rngs=rngs)
        self.energy = PairEnergy(0, cfg, rngs=rngs)
        self.port = Port(cfg.latent, cfg.port_hidden, rngs=rngs)
        self.log_output_scale = nnx.Param(jnp.log(jnp.asarray(cfg.output_init)))

    def __call__(self, g: Graph, s: State, scales):
        _, phi, _, _, edges, memory = self.latents(g, s, scales)
        r_hat = g.rij / (g.rij_mag + 1e-5)
        port = self.port(edges, r_hat, s.vel[g.senders] - s.vel[g.receivers], phi)
        f = (self.energy.force(g.rij) * phi + port) * phi
        return (*apply_forces(f, g, s, self.log_output_scale.value), memory)


class DeepEnergy(Backbone):
    """Pair energy conditioned on SHIELD's edge latents: f_ij = -dE(2 e_ij, |r_ij|)/dr_ij phi_ij^2."""

    def __init__(self, cfg: EnergyConfig = EnergyConfig(), *, rngs: nnx.Rngs):
        assert not cfg.u_oracle, "the energy oracle exists for HNN and GENERIC only"
        super().__init__(cfg, rngs=rngs)
        self.energy = PairEnergy(cfg.latent, cfg, rngs=rngs)
        self.log_output_scale = nnx.Param(jnp.log(jnp.asarray(cfg.output_init)))

    def __call__(self, g: Graph, s: State, scales):
        _, phi, _, _, edges, memory = self.latents(g, s, scales)
        f = self.energy.force(g.rij, edges + edges) * phi * phi
        return (*apply_forces(f, g, s, self.log_output_scale.value), memory)


class ConvexDissipation(nnx.Module):
    """Phi(w) = sum_i [ w2 . (softplus(w1 q_i + b1) - softplus(b1)) + (q_floor + c2) q_i ],  q_i = |w_i|^2 / 2,
    with w1, w2, c2 >= 0 (softplus of the raw parameters): convex in w, minimum 0 at w = 0."""

    def __init__(self, cfg: EnergyConfig, *, rngs):
        self.w1 = nnx.Param(jax.random.normal(rngs.params(), (cfg.phi_hidden,)))
        self.b1 = nnx.Param(jnp.zeros((cfg.phi_hidden,)))
        self.w2 = nnx.Param(jnp.full((cfg.phi_hidden,), -1.0))
        self.c2 = nnx.Param(jnp.asarray(-1.0))
        self.q_floor = cfg.q_floor

    def __call__(self, w):
        sp = jax.nn.softplus
        q = 0.5 * jnp.sum(w * w, -1, keepdims=True)
        hidden = sp(q * sp(self.w1.value) + self.b1.value) - sp(self.b1.value)
        return jnp.sum(jnp.sum(hidden * sp(self.w2.value), -1, keepdims=True) + (self.q_floor + sp(self.c2.value)) * q)


class GENERIC(nnx.Module):
    """One frame = an approximate minimiser of  Phi(x - y) + E(x),  y = x_t + v_t  (ballistic predictor),

    with E(x) = sum_ij phi_ij E(phi_ij k (x_i - x_j)) the learned pair energy (k converts
    positions to cut-off units) and Phi the convex dissipation potential. `solve_steps`
    preconditioned descent steps (Armijo backtracking on the true objective, a per-particle
    step cap, mass-weighted re-centring so momentum is exact); then v' = x' - x_t."""

    def __init__(self, cfg: EnergyConfig = EnergyConfig(), *, rngs: nnx.Rngs):
        self.cfg = cfg
        self.energy = PairEnergy(2 if cfg.u_oracle else 0, cfg, rngs=rngs)
        self.dissipation = ConvexDissipation(cfg, rngs=rngs)

    def __call__(self, g: Graph, s: State, scales):
        cfg, snd, rcv = self.cfg, g.senders, g.receivers
        phi = _envelope(self, g, scales)
        m = s.mass + 1e-5
        dpos = s.pos[snd] - s.pos[rcv]
        k = jnp.sum(phi * g.rij * dpos) / (jnp.sum(phi * dpos * dpos) + 1e-12)   # rij = k (x_s - x_r)
        # step cap: a fraction of the mean length of edges with phi > 0.5
        near = phi[:, 0] > 0.5
        length = jnp.sqrt(jnp.sum(dpos * dpos, -1) + 1e-24)
        cap = cfg.step_cap * jnp.sum(jnp.where(near, length, 0.0)) / jnp.maximum(jnp.sum(near), 1.0)
        y = s.pos + s.vel

        cond = internal_energy_condition(g, s, cfg, phi) if cfg.u_oracle else None   # held fixed in the solve
        energy = lambda x: jnp.sum(self.energy(k * (x[snd] - x[rcv]) * phi, cond) * phi[:, 0])
        objective = lambda x: self.dissipation(x - y) + energy(x)
        grad_e, grad_phi = jax.grad(energy), jax.grad(lambda x: self.dissipation(x - y))

        def descend(_, x):
            d = (grad_phi(x) + cfg.energy_weight * grad_e(x)) / m
            g0, slope = objective(x), jnp.sum(m * d * d) + 1e-30
            too_long = lambda st: ~(objective(x - st[0] * d) <= g0 - 1e-4 * st[0] * slope) & (st[1] < cfg.backtrack_max)
            eta, _ = jax.lax.while_loop(too_long, lambda st: (st[0] * cfg.backtrack_shrink, st[1] + 1),
                                        (jnp.asarray(1.0, x.dtype), 0))
            dx = -jax.lax.stop_gradient(eta) * d     # the line search sets a step size, not a direction
            dx = dx * jnp.minimum(1.0, cap / jnp.sqrt(jnp.sum(dx * dx, -1, keepdims=True) + 1e-24))
            return x + (dx - jnp.sum(m * dx, 0, keepdims=True) / jnp.sum(m))

        pos = jax.lax.fori_loop(0, cfg.solve_steps, descend, y)
        vel = pos - s.pos
        return vel - s.vel, pos, vel, s.memory
