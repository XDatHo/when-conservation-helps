"""SHIELD: a graph network whose pairwise forces conserve linear momentum exactly.

One call advances the particle state by one frame:

    edge features  ->  encode  ->  FiLM gate  ->  K message-passing steps
    ->  per-edge force  f_ij = s_ij * d_ij  ->  +f_ij on i, -f_ij on j  ->  a = F / m
    ->  v' = v + a,  x' = x + v'          (semi-implicit Euler, normalised units)

Because every edge adds +f to one particle and -f to the other, the internal forces sum
to zero whatever the network predicts, so total momentum never changes.

Units. Positions, velocities and masses arrive normalised by the dataset scales
(`scales.pos`, `scales.vel`, `scales.m`); edge vectors `rij` arrive in units of the graph
cut-off radius (as built by `shield.graph`). SPH features are computed in SI units.
"""
import os
from dataclasses import dataclass

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
from flax import nnx

from shield import sph
from shield.nn import GatedMLP, MLPNorm, norm, safe_norm

FILM_COLUMNS = (1, 2, 4, 5, 8, 9)          # swap-symmetric kinematic columns that condition FiLM
ACTIVITY_COLUMNS = (1, 2, 4, 5, 8, 9, 10)  # columns that gate the magnitude head
V_REF = 0.03                               # softening of the relative-velocity direction


@dataclass(frozen=True)
class ShieldConfig:
    latent: int = 32             # width of every latent vector and MLP
    steps: int = 3               # message-passing steps (weights shared across steps)
    memory: int = 16             # per-particle GRU state
    history: int = 4             # past frames whose speeds are fed in
    direction_hidden: int = 16
    e3nn_channels: int = 4
    e3nn_beta_init: float = 1e-3
    # material and kernel (aluminium 6061)
    h: float = 8e-4              # SPH smoothing length [m]
    rho0: float = 2703.0         # reference density [kg/m^3]
    c0: float = 4838.0           # bulk sound speed [m/s]
    gamma0: float = 2.0          # Gruneisen coefficient
    s1: float = 1.338            # Us-up slope
    p_min: float = -2e10         # pressure floor used for the feature [Pa]
    p_scale: float = 7.6e10      # pressure normalisation [Pa]
    dt: float = 2e-7             # frame interval [s]
    cutoff_q: float = 2.0        # cosine edge envelope vanishes at r = cutoff_q * h
    output_init: float = 1e-4
    # ablations and variants used in the paper
    exchange: str = "antisymmetric"   # "antisymmetric" | "signflip" | "eps"
    eps: float = 0.0                  # momentum violation of the "eps" exchange (see eps_split)
    eps_split: str = "symmetric"      # "symmetric": (1-eps/2, 1+eps/2); "receiver": (1, 1+eps)
    central: bool = False             # project every force onto r_hat (angular-momentum variant)
    # rod models (Taylor rod-on-rod) were trained without the two plate perception inputs
    # and with an extra l=2 (shear) input to the direction head
    mach: bool = True                 # node input |v| / c
    body: bool = True                 # node inputs: motion relative to the body's centre of mass
    l2_direction: bool = False        # direction head also sees r_hat, v_hat coupled through l=2 tensors
    # non-equivariant variant: the direction coefficients also read the raw (lab-frame)
    # components of r_hat and v_hat; momentum stays exact, equivariance does not
    lab_frame_direction: bool = False

    @property
    def edge_dim(self):
        return 23

    @property
    def node_dim(self):
        return 3 + self.mach + 3 * self.body + self.history + self.memory


@dataclass
class Graph:
    """Neighbour graph. Padded edges/nodes carry mask 0."""
    senders: jax.Array      # (E,)
    receivers: jax.Array    # (E,)
    rij: jax.Array          # (E, 3)  (x_s - x_r) in cut-off units
    rij_mag: jax.Array      # (E, 1)
    edge_mask: jax.Array    # (E, 1)
    node_mask: jax.Array    # (N, 1)


@dataclass
class State:
    pos: jax.Array          # (N, 3) normalised
    vel: jax.Array          # (N, 3) normalised
    mass: jax.Array         # (N, 1) normalised
    part: jax.Array         # (N, 1) body label (1 = projectile, >= 2 plates)
    sound_speed: jax.Array  # (N, 1) [m/s], from the data
    memory: jax.Array       # (N, memory)
    past_vel: jax.Array     # (history, N, 3) oldest first
    past_mask: jax.Array    # (history,) 1 where the past frame is real
    internal_energy: jax.Array = None  # (N, 1) [J/kg] ground truth; read only by the energy-oracle baselines


jax.tree_util.register_dataclass(Graph, data_fields=list(Graph.__dataclass_fields__), meta_fields=[])
jax.tree_util.register_dataclass(State, data_fields=list(State.__dataclass_fields__), meta_fields=[])


# ----------------------------------------------------------------------------- features
# The published runs counted padded edge slots in the neighbour sums (and in SEGNN's message sums and
# norms), and the released checkpoints were trained that way, so we keep it to reproduce the paper.
# Set SHIELD_MASK_PADDING=1 to mask padding correctly, e.g. when training new models.
COUNT_PADDING = os.environ.get("SHIELD_MASK_PADDING", "0") != "1"


def sum_mask(g: Graph):
    """Which edge slots enter the neighbour sums: all of them (published runs) or only real edges."""
    if COUNT_PADDING:
        return jnp.ones_like(g.edge_mask)
    return (g.edge_mask > 0).astype(g.rij.dtype)


def segsum(x, idx, n):
    return jax.ops.segment_sum(x, idx, num_segments=n)


def kinematic_features(g: Graph, s: State):
    """12 rotation-invariant scalars per edge, in normalised units."""
    snd, rcv, n, valid = g.senders, g.receivers, s.pos.shape[0], sum_mask(g)
    rij, r = g.rij, g.rij_mag + 1e-5
    vij = s.vel[snd] - s.vel[rcv]
    v2 = jnp.sum(vij * vij, -1, keepdims=True)
    v = jnp.sqrt(v2 + 1e-5)
    r_hat = rij / r
    v_rad = jnp.sum(vij * r_hat, -1, keepdims=True)
    v_perp = jnp.sqrt(jnp.maximum(v2 - v_rad**2, 0.0) + 1e-5)
    m_i, m_j = s.mass[snd], s.mass[rcv]
    ke = 0.5 * m_i * m_j / (m_i + m_j + 1e-5) * v2
    count = segsum(valid, snd, n) + 1e-5
    mean_inflow = segsum(-vij * valid, snd, n) / count
    flow_align = jnp.sum(r_hat * mean_inflow[snd], -1, keepdims=True)
    curl = norm(segsum(jnp.cross(rij, vij) * valid, snd, n) / count)
    return jnp.concatenate([
        r, v, v_perp, v_rad / (v + 1e-5), jnp.maximum(0.0, -v_rad), jnp.maximum(0.0, v_rad),
        s.part[snd], s.part[rcv], jnp.maximum(0.0, 1.0 - r), ke, flow_align, curl[snd]], -1)


def sph_features(g: Graph, s: State, scales, cfg: ShieldConfig):
    """11 per-edge SPH scalars: density, compression, pressure, divergence, density gradient."""
    snd, rcv, n = g.senders, g.receivers, s.pos.shape[0]
    valid = sum_mask(g)[:, 0]
    x, v, m = s.pos * scales["pos"], s.vel * scales["vel"], s.mass[:, 0] * scales["m"]
    # padded edges get an out-of-range receiver, so the sums below drop them
    snd_m = jnp.where(valid > 0, snd, 0)
    rcv_m = jnp.where(valid > 0, rcv, n)
    rho = sph.density(x, m, snd_m, rcv_m, cfg.h, n)
    rho_norm = rho / cfg.rho0
    p = sph.mie_gruneisen_pressure(rho, cfg.rho0, cfg.c0, cfg.gamma0, cfg.s1, cfg.p_min) / cfg.p_scale
    div_v = sph.velocity_divergence(x, v, m, rho, snd_m, rcv_m, cfg.h, n, cfg.dt)
    grad = sph.density_gradient(x, m, snd_m, rcv_m, cfg.h, n)
    grad_mag = jnp.sqrt(jnp.sum(grad * grad, -1) + 1e-12)
    grad_unit = grad / grad_mag[:, None]
    dx = x[snd] - x[rcv]
    edge_dot = jnp.sum(0.5 * (grad_unit[snd] + grad_unit[rcv]) * (dx / safe_norm(dx)), -1, keepdims=True)
    per_node = [rho_norm, jnp.tanh(rho_norm - 1.0), 2.0 * jnp.tanh(p / 2.0),
                2.0 * jnp.tanh(div_v / 2.0), grad_mag * cfg.h / cfg.rho0]
    cols = [c[idx][:, None] for c in per_node for idx in (snd, rcv)]
    return jnp.concatenate(cols + [edge_dot], -1)


def node_features(g: Graph, s: State, scales, cfg: ShieldConfig):
    """[|v|, m, part, Mach, body-relative motion (3), past speeds (history)] per particle.

    Mach and the body-relative motion are left out when `cfg.mach` / `cfg.body` is off.
    """
    mask = g.node_mask
    vel = s.vel * mask
    speed = safe_norm(vel)
    feats = [jnp.concatenate([speed, s.mass, s.part], -1) * mask]
    if cfg.mach:
        mach = speed * scales["vel"] / (jnp.where(s.sound_speed > 0, s.sound_speed, cfg.c0) + 1e-6)
        feats.append(mach * mask)
    if cfg.body:
        x, v, m = s.pos * scales["pos"], s.vel * scales["vel"], s.mass[:, 0] * scales["m"]
        feats.append(body_motion(x, v, m, s.part, cfg.c0) * mask)
    past = safe_norm(s.past_vel * s.past_mask[:, None, None])          # (history, N, 1)
    past = jnp.transpose(past, (1, 0, 2)).reshape(s.pos.shape[0], -1)
    return jnp.concatenate(feats + [past], -1)


def body_motion(x, v, m, part, c0, max_bodies=8, eps=1e-6):
    """Each particle's motion relative to its body's centre of mass: |v_rel|/c, |r_rel|/R_g, v_rel.r_hat/c."""
    valid = (part[:, 0] >= 1).astype(x.dtype)[:, None]
    body = jnp.clip(part[:, 0].astype(jnp.int32), 0, max_bodies - 1)
    w = m[:, None] * valid
    total = segsum(w, body, max_bodies) + eps
    r_rel = (x - (segsum(w * x, body, max_bodies) / total)[body]) * valid
    v_rel = (v - (segsum(w * v, body, max_bodies) / total)[body]) * valid
    r_mag = safe_norm(r_rel)
    gyration = jnp.sqrt((segsum(w * jnp.sum(r_rel**2, -1, keepdims=True), body, max_bodies) / total)[body] + 1e-12)
    radial = jnp.sum(v_rel * r_rel / r_mag, -1, keepdims=True) / c0
    return jnp.concatenate([safe_norm(v_rel) / c0, r_mag / (gyration + eps), radial], -1) * valid


def cosine_envelope(g: Graph, scales, cfg: ShieldConfig):
    """Smooth edge weight phi(q) = (cos(pi q / q_max) + 1) / 2 that reaches zero at q = q_max."""
    q = safe_norm(g.rij) * scales["pos"] / cfg.h
    return jnp.where(q < cfg.cutoff_q, 0.5 * (jnp.cos(jnp.pi * q / cfg.cutoff_q) + 1.0), 0.0)


# ----------------------------------------------------------------------------- layers
class FiLM(nnx.Module):
    """Scale and shift the encoded edge latents from six kinematic scalars; identity at init."""

    def __init__(self, latent, *, rngs):
        zeros = nnx.initializers.zeros
        self.mlp = MLPNorm(len(FILM_COLUMNS), latent, latent, rngs=rngs)
        self.out = nnx.Linear(latent, 2 * latent, kernel_init=zeros, bias_init=zeros, rngs=rngs)

    def __call__(self, e, phys, mask):
        gamma, beta = jnp.split(self.out(self.mlp(phys[:, FILM_COLUMNS])), 2, -1)
        return (e * (1.0 + gamma) + beta) * mask


class MessagePassing(nnx.Module):
    """One interaction step, applied `steps` times with shared weights (residual updates)."""

    def __init__(self, d, *, rngs):
        he = nnx.initializers.variance_scaling(1.0, "fan_in", "truncated_normal")
        lin = lambda bias: nnx.Linear(d, d, use_bias=bias, kernel_init=he, rngs=rngs)
        self.edge_self, self.edge_snd, self.edge_rcv = lin(True), lin(False), lin(False)
        self.edge_mlp = MLPNorm(d, d, d, rngs=rngs)
        self.node_self, self.node_agg = lin(True), lin(False)
        self.node_mlp = MLPNorm(d, d, d, rngs=rngs)

    def __call__(self, n, e, snd, rcv, edge_mask, node_mask):
        de = self.edge_mlp(self.edge_self(e) + self.edge_snd(n)[snd] + self.edge_rcv(n)[rcv]) * edge_mask
        agg = segsum(de, rcv, n.shape[0])
        dn = self.node_mlp(self.node_self(n) + self.node_agg(agg))
        return (n + dn) * node_mask, (e + de) * edge_mask


class Expert(nnx.Module):
    """LayerNorm then a gated MLP with a small output initialisation."""

    def __init__(self, d_in, d_hidden, *, rngs):
        self.norm = nnx.LayerNorm(d_in, rngs=rngs)
        small = nnx.initializers.variance_scaling(0.01, "fan_in", "truncated_normal")
        self.mlp = GatedMLP(d_in, d_hidden, 1, out_init=small, rngs=rngs)

    def __call__(self, x, dropout_key=None, rate=0.1):
        """dropout_key: training only; inverted dropout on the normalised input, as published."""
        y = self.norm(x)
        if dropout_key is not None:
            keep = jax.random.bernoulli(dropout_key, 1.0 - rate, y.shape)
            y = jnp.where(keep, y / (1.0 - rate), 0.0)
        return self.mlp(y)


class Magnitude(nnx.Module):
    """Signed force magnitude s_ij: a background term plus an activity-gated term."""

    def __init__(self, d, edge_dim, *, rngs):
        d_full = edge_dim + 3 * d + 2
        d_act = len(ACTIVITY_COLUMNS) + 3 * d + 2
        self.background = Expert(d_full, d, rngs=rngs)
        self.background_log_scale = nnx.Param(jnp.log(0.5))
        self.active = Expert(d_full, d, rngs=rngs)
        self.activity_norm = nnx.LayerNorm(d_act, rngs=rngs)
        self.activity_mlp = MLPNorm(d_act, d, d, rngs=rngs)
        self.activity_out = nnx.Linear(d, 1, rngs=rngs)
        self.activity_bias = nnx.Param(jnp.array(0.0))

    def __call__(self, phys, e, ctx, part, snd, rcv, dropout_key=None):
        shared = [e, ctx[snd], ctx[rcv], part[snd], part[rcv]]
        k_bg = k_act = None
        if dropout_key is not None:      # the published key derivation for the two experts
            k_bg = jax.random.fold_in(dropout_key, 401)
            k_act = jax.random.fold_in(jax.random.fold_in(dropout_key, 700), 401)
        full = jnp.concatenate([phys] + shared, -1)
        act_in = jnp.concatenate([phys[:, ACTIVITY_COLUMNS]] + shared, -1)
        activity = nnx.softplus(self.activity_out(self.activity_mlp(self.activity_norm(act_in))) + self.activity_bias)
        # quiet edges (no compression, no relative motion) lean on the background term
        quiet = 1.0 / (1.0 + 2.0 * phys[:, 8:9] + phys[:, 1:2] + phys[:, 2:3] + phys[:, 4:5] + phys[:, 5:6])
        gate = activity / (activity + quiet + 1e-6)
        return (self.background(full, k_bg) * jnp.exp(self.background_log_scale)
                + gate * self.active(full, k_act))


def shear_coupling(r_hat, v_soft):
    """Six vectors from r_hat and v_hat coupled through l=2 (shear) tensors.

    The traceless symmetric parts of r r, v v and r v (three l=2 tensors) are each contracted
    with r_hat and with v_hat, keeping the l=1 output. A direction built from r_hat and v_hat
    alone can only lie in their plane through linear maps; these terms let the shear
    orientation tilt it. They flip sign under i <-> j like r_hat, so momentum stays exact.
    """
    r, v = e3nn.IrrepsArray("1x1o", r_hat), e3nn.IrrepsArray("1x1o", v_soft)
    shear = e3nn.concatenate([e3nn.tensor_product(a, b, filter_ir_out=["2e"]) for a, b in ((r, r), (v, v), (r, v))], -1)
    coupled = e3nn.tensor_product(shear, e3nn.concatenate([r, v], -1), filter_ir_out=["1o"], regroup_output=False)
    return coupled.regroup().array                                      # (E, 18) = 6 x 1o


class Direction(nnx.Module):
    """Unit direction d_ij in span{r_hat, v_hat}, plus a small learned E(3)-equivariant correction."""

    def __init__(self, edge_dim, hidden, channels, beta, l2=False, lab_frame=False, *, rngs):
        self.lab_frame = lab_frame
        if lab_frame:      # non-equivariant variant: a deeper MLP that also reads raw r_hat, v_hat
            self.w1 = nnx.Linear(edge_dim + 6, hidden, rngs=rngs)
            self.w2 = nnx.Linear(hidden, hidden, rngs=rngs)
            self.w3 = nnx.Linear(hidden, 2, rngs=rngs)
        else:
            self.w1 = nnx.Linear(edge_dim, hidden, rngs=rngs)
            self.w2 = nnx.Linear(hidden, 2, rngs=rngs)
        self.l2 = l2
        self.irreps_in = e3nn.Irreps("2x0e + 8x1o" if l2 else "2x0e + 2x1o")
        self.lin1 = e3nn.flax.Linear(e3nn.Irreps(f"{channels}x0e + {channels}x1o"), biases=True)
        self.lin2 = e3nn.flax.Linear(e3nn.Irreps("1x1o"))
        key1, key2 = jax.random.split(rngs.params())
        x0 = e3nn.IrrepsArray(self.irreps_in, jnp.zeros((1, self.irreps_in.dim)))
        p1 = self.lin1.init(key1, x0)
        p2 = self.lin2.init(key2, e3nn.gate(self.lin1.apply(p1, x0)))
        self.e3nn_params = nnx.Param({"lin1": p1, "lin2": p2})
        self.beta = nnx.Param(jnp.array(beta))

    def __call__(self, phys, r_hat, vij):
        v_soft = vij * jax.lax.rsqrt(jnp.sum(vij * vij, -1, keepdims=True) + V_REF**2)
        if self.lab_frame:   # w_r, w_v now change under a rotation of the input
            h = jax.nn.silu(self.w2(jax.nn.silu(self.w1(jnp.concatenate([phys, r_hat, v_soft], -1)))))
            w_r, w_v = jnp.split(self.w3(h), 2, -1)
        else:
            w_r, w_v = jnp.split(self.w2(jax.nn.silu(self.w1(phys))), 2, -1)
        d = normalize(w_r * r_hat + w_v * v_soft)
        # equivariant correction from the same two vectors (stays in the r-v plane)
        x = jnp.concatenate([jnp.sqrt(jnp.sum(vij * vij, -1, keepdims=True) + 1e-12),
                             jnp.sum(r_hat * v_soft, -1, keepdims=True), r_hat, v_soft]
                            + ([shear_coupling(r_hat, v_soft)] if self.l2 else []), -1)
        p = self.e3nn_params.value
        h = e3nn.gate(self.lin1.apply(p["lin1"], e3nn.IrrepsArray(self.irreps_in, x)))
        correction = normalize(self.lin2.apply(p["lin2"], h).array)
        return normalize(d + self.beta.value * correction)


def normalize(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, -1, keepdims=True) + 1e-12)


# ----------------------------------------------------------------------------- model
def apply_forces(f, g: Graph, s: State, log_scale, on_snd=1.0, on_rcv=-1.0):
    """Scatter per-edge forces (+f on the sender, -f on the receiver by default), a = F / m,
    then one semi-implicit Euler step. Returns (acceleration, new position, new velocity)."""
    n = s.pos.shape[0]
    force = on_snd * segsum(f, g.senders, n) + on_rcv * segsum(f, g.receivers, n)
    acc = force / (s.mass + 1e-5) * jnp.exp(log_scale)
    acc = acc * (s.part != -1) * g.node_mask
    vel = s.vel + acc
    return acc, s.pos + vel, vel


class Backbone(nnx.Module):
    """SHIELD's perception and message passing, up to the post-processor edge latents.
    Shared with the energy baselines that run on the same backbone (shield.baselines.energy)."""

    def __init__(self, cfg: ShieldConfig, *, rngs: nnx.Rngs):
        d = cfg.latent
        self.cfg = cfg
        self.memory = nnx.GRUCell(4, cfg.memory, rngs=rngs)
        self.encode_node = MLPNorm(cfg.node_dim, d, d, rngs=rngs)
        self.encode_edge = MLPNorm(cfg.edge_dim, d, d, rngs=rngs)
        self.film = FiLM(d, rngs=rngs)
        self.processor = MessagePassing(d, rngs=rngs)

    def edge_film(self, e, phys, phi, g: Graph, s: State):
        """Gate the encoded edge latents (shield.multimat adds a material gate after this one)."""
        return self.film(e, phys, phi)

    def latents(self, g: Graph, s: State, scales):
        """(edge features, edge weight phi, node inputs, node latents, edge latents, new memory)."""
        cfg, snd, rcv, n = self.cfg, g.senders, g.receivers, s.pos.shape[0]
        phi = cosine_envelope(g, scales, cfg) * g.edge_mask
        phys = jnp.concatenate([kinematic_features(g, s), sph_features(g, s, scales, cfg)], -1) * phi
        # per-particle GRU memory, updated from four local scalars before encoding
        speed = safe_norm(s.vel)
        n_neigh = segsum(sum_mask(g), snd, n) / 30.0
        mem_in = jnp.concatenate([speed, 0.5 * s.mass * speed**2, s.part, n_neigh], -1)
        memory, _ = self.memory(s.memory, mem_in)
        memory = memory * g.node_mask + s.memory * (1.0 - g.node_mask)
        node_in = jnp.concatenate([node_features(g, s, scales, cfg), memory], -1)
        # encode, gate, interact
        nodes = self.encode_node(node_in)
        edges = self.edge_film(self.encode_edge(phys), phys, phi, g, s)
        for _ in range(cfg.steps):
            nodes, edges = self.processor(nodes, edges, snd, rcv, phi, g.node_mask)
        return phys, phi, node_in, nodes, edges, memory


class SHIELD(Backbone):
    def __init__(self, cfg: ShieldConfig = ShieldConfig(), *, rngs: nnx.Rngs):
        super().__init__(cfg, rngs=rngs)
        d = cfg.latent
        self.context = MLPNorm(d, d, d, rngs=rngs)
        self.context_skip = MLPNorm(cfg.node_dim, d, d, rngs=rngs)
        self.magnitude = Magnitude(d, cfg.edge_dim, rngs=rngs)
        self.direction = Direction(cfg.edge_dim, cfg.direction_hidden, cfg.e3nn_channels, cfg.e3nn_beta_init,
                                   cfg.l2_direction, cfg.lab_frame_direction, rngs=rngs)
        self.log_output_scale = nnx.Param(jnp.log(jnp.asarray(cfg.output_init)))

    def edge_forces(self, g: Graph, s: State, scales, dropout_key=None):
        """Per-edge force vectors f_ij (E, 3) and the new memory."""
        cfg, snd, rcv = self.cfg, g.senders, g.receivers
        phys, phi, node_in, nodes, edges, memory = self.latents(g, s, scales)
        ctx = self.context(nodes) + self.context_skip(node_in)
        # force = magnitude x direction
        mag = self.magnitude(phys, edges, ctx, s.part, snd, rcv, dropout_key)
        r_hat = g.rij / (g.rij_mag + 1e-5)
        f = mag * self.direction(phys, r_hat, s.vel[snd] - s.vel[rcv])
        if cfg.central:
            f = jnp.sum(f * r_hat, -1, keepdims=True) * r_hat
        return f * phi, memory

    def __call__(self, g: Graph, s: State, scales, dropout_key=None):
        """Return (acceleration, new position, new velocity, new memory), all normalised.
        dropout_key: training only (dropout in the magnitude head, rate 0.1)."""
        cfg = self.cfg
        f, memory = self.edge_forces(g, s, scales, dropout_key)
        on_snd, on_rcv = {"antisymmetric": (1.0, -1.0), "signflip": (1.0, 1.0),
                          "eps": ((1.0 - cfg.eps / 2, -(1.0 + cfg.eps / 2)) if cfg.eps_split == "symmetric"
                                  else (1.0, -(1.0 + cfg.eps)))}[cfg.exchange]
        acc, pos, vel = apply_forces(f, g, s, self.log_output_scale.value, on_snd, on_rcv)
        return acc, pos, vel, memory


class FreeAccel(Backbone):
    """Per-particle-decoder control: SHIELD's backbone with a GNS-style decoder instead of pair forces.

    Each particle's acceleration is decoded on its own from its latent and the sum of its incoming
    edge latents, a_i = MLP([n_i, sum_j phi_ij e_ji]). Same features, memory and message passing as
    SHIELD; momentum is not conserved (no pair forces to cancel)."""

    def __init__(self, cfg: ShieldConfig = ShieldConfig(), *, rngs: nnx.Rngs):
        assert cfg.exchange == "antisymmetric" and not (cfg.central or cfg.l2_direction or cfg.lab_frame_direction), \
            "the force-head options do not exist on the per-particle decoder"
        super().__init__(cfg, rngs=rngs)
        d, init = cfg.latent, nnx.initializers.variance_scaling
        self.decode_hidden = nnx.Linear(2 * d, d, kernel_init=init(2.0, "fan_in", "truncated_normal"), rngs=rngs)
        self.decode_out = nnx.Linear(d, 3, kernel_init=init(0.01, "fan_in", "truncated_normal"), rngs=rngs)
        self.log_output_scale = nnx.Param(jnp.log(jnp.asarray(cfg.output_init)))

    def __call__(self, g: Graph, s: State, scales, dropout_key=None):
        """Return (acceleration, new position, new velocity, new memory); dropout_key is unused."""
        _, phi, _, nodes, edges, memory = self.latents(g, s, scales)
        incoming = segsum(edges * phi, g.receivers, s.pos.shape[0])
        acc = self.decode_out(nnx.gelu(self.decode_hidden(jnp.concatenate([nodes, incoming], -1))))
        acc = acc * jnp.exp(self.log_output_scale.value) * (s.part != -1) * g.node_mask
        vel = s.vel + acc
        return acc, s.pos + vel, vel, memory
