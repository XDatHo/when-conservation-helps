"""SPH operators used to build SHIELD's physics features (all in SI units).

Edges point from sender s to receiver r; sums run over a receiver's incoming edges.
"""
import jax
import jax.numpy as jnp

from shield.nn import norm


@jax.custom_jvp
def cubic_spline(r, h):
    """3-D cubic-spline kernel W(r, h) with support 2h.

    The operation order follows the published code exactly. Where neighbour sums cancel
    (e.g. the symmetric contact plane of two identical rods) the result is round-off, and
    the trained models depend on the published code's round-off pattern there.
    """
    q = r / h
    norm = (1.0 / jnp.pi) / (h**3)
    w = jnp.where(q <= 1.0, 1.0 - 1.5 * q**2 + 0.75 * q**3,
                  jnp.where((q > 1.0) & (q <= 2.0), 0.25 * (2.0 - q) ** 3, 0.0))
    return norm * w


def cubic_spline_dr(r, h):
    """dW/dr, written out so second derivatives stay finite."""
    q = r / h
    norm = (1.0 / jnp.pi) / (h**3)
    dw = jnp.where(q <= 1.0, -3.0 * q + 2.25 * q**2,
                   jnp.where((q > 1.0) & (q <= 2.0), -0.75 * (2.0 - q) ** 2, 0.0))
    return norm * dw / h


@cubic_spline.defjvp
def _cubic_spline_jvp(primals, tangents):
    r, h = primals
    return cubic_spline(r, h), cubic_spline_dr(r, h) * tangents[0]


def density(x, m, s, r, h, n):
    """Summation density rho_i = m_i W(0) + sum_j m_j W(r_ij)."""
    dist = norm(x[s] - x[r])[:, 0]
    return jax.ops.segment_sum(m[s] * cubic_spline(dist, h), r, num_segments=n) + m * cubic_spline(0.0, h)


def _grad_kernel(x, s, r, h):
    rij = x[s] - x[r]
    dist = jnp.sqrt(jnp.sum(rij * rij, axis=-1) + 1e-12)
    return cubic_spline_dr(dist, h)[:, None] * (rij / dist[:, None])          # (E, 3)


def velocity_divergence(x, v, m, rho, s, r, h, n, dt):
    """dt * div(v)_i, SPH form sum_j (m_j / rho_j) (v_j - v_i) . grad W_ij  (dimensionless)."""
    term = (m[s] / (rho[s] + 1e-6))[:, None] * (v[s] - v[r]) * _grad_kernel(x, s, r, h)
    return dt * jax.ops.segment_sum(jnp.sum(term, axis=-1), r, num_segments=n)


def density_gradient(x, m, s, r, h, n):
    """grad(rho)_i = sum_j m_j grad W_ij."""
    return jax.ops.segment_sum(m[s][:, None] * _grad_kernel(x, s, r, h), r, num_segments=n)


def mie_gruneisen_pressure(rho, rho0, c0, gamma0, s1, p_min, u=0.0):
    """Mie-Gruneisen pressure (linear Us-up Hugoniot), floored at p_min (spall cut-off)."""
    mu = rho / rho0 - 1.0
    p_energy = gamma0 * rho0 * u
    denom = jnp.maximum(1.0 - (s1 - 1.0) * mu, 0.1)
    p_comp = rho0 * c0**2 * mu * (1.0 + (1.0 - gamma0 / 2.0) * mu) / denom**2 + p_energy
    p_exp = rho0 * c0**2 * mu + p_energy
    return jnp.maximum(jnp.where(mu >= 0.0, p_comp, p_exp), p_min)
