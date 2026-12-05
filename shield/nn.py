"""Small building blocks shared by every model."""
import jax
import jax.numpy as jnp
from flax import nnx

_he = nnx.initializers.variance_scaling(1.0, "fan_in", "truncated_normal")


class GatedMLP(nnx.Module):
    """One hidden layer with a SiLU gate: w2(silu(gate) * value)."""

    def __init__(self, d_in, d_hidden, d_out, *, rngs, out_init=None):
        self.w_gate = nnx.Linear(d_in, 2 * d_hidden, kernel_init=_he, rngs=rngs)
        self.w2 = nnx.Linear(d_hidden, d_out, kernel_init=out_init or _he, rngs=rngs)

    def __call__(self, x):
        gate, value = jnp.split(self.w_gate(x), 2, axis=-1)
        return self.w2(nnx.silu(gate) * value)


class MLPNorm(nnx.Module):
    """GatedMLP followed by LayerNorm."""

    def __init__(self, d_in, d_hidden, d_out, *, rngs):
        self.mlp = GatedMLP(d_in, d_hidden, d_out, rngs=rngs)
        self.norm = nnx.LayerNorm(d_out, rngs=rngs)

    def __call__(self, x):
        return self.norm(self.mlp(x))


def safe_norm(x, eps=1e-12):
    """|x| with a finite gradient at x = 0."""
    return jnp.sqrt(jnp.sum(x * x, axis=-1, keepdims=True) + eps)


def norm(x):
    """Exact |x| in the forward pass, with the gradient of the eps-regularised norm."""
    exact = jnp.linalg.norm(x, axis=-1, keepdims=True)
    smooth = safe_norm(x)
    return smooth + jax.lax.stop_gradient(exact - smooth)
