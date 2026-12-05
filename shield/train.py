"""Train SHIELD (or a baseline) with the recipe of the published runs.

    python -m shield.train OUT_DIR --train A.h5part B.h5part C.h5part --val V.h5part [--seed 23]

The objective is a one-step position loss. Each sample is a window of 5 input frames and
the frame that follows (shield.windows). Before the model sees it:

  1. positions are normalised (x / (scale + 1e-8), see shield.rollout.to_model);
  2. random-walk noise is added to the input positions (Sanchez-Gonzalez et al. 2020):
     Gaussian steps of std sigma/sqrt(5) are summed once into velocity noise and again
     into position noise; the target frame is shifted by the last input frame's position
     noise, so the model is asked to undo the noise in its velocity, not in its position;
  3. velocities are differences of the (noisy) positions, v_t = (x_t - x_{t-1}) / dt, with
     the first frame extrapolated (2 v_1 - v_2);
  4. the neighbour graph is built on the last input frame (shield.graph.radius_graph).

The model then takes one step from the last input frame, with zero GRU memory and the
four earlier velocities as history (never masked, as published: see shield.windows), and the loss is
the mean squared error of the predicted next position over real particles, in units of
(pos_scale + 1e-5):  L = sum_i m_i |dx_i|^2 / (3 sum_i m_i + 1e-5),  m_i the particle mask.

Dropout: in training, the inputs of SHIELD's two magnitude experts are dropped out with
rate 0.1 after their LayerNorm (the published heads ran in training mode; see Expert).

Optimiser: global-norm clipping at 1.0, then AdamW (weight decay 1e-4, every parameter),
learning rate 1e-4 -> 1e-3 over the first 1% of steps, cosine decay to 1e-5 (see
`lr_schedule` for the exact shape). One optimiser step per batch of 4 windows; batches are
reshuffled every epoch. (The published runs grouped two batches per compiled call,
`multi_step: 2`; each batch still got its own optimiser step, so the arithmetic is the same.)

Checkpoint selection: every 10 epochs the model is rolled out 30 frames on the validation
simulation and scored by the ejecta sliced-Wasserstein distance over frames 16-30 (particles
above the initial top of the projectile); the lowest finite score is kept as `best.npz`. On
the plate runs that score is NaN until a rollout throws at least 10 particles above that
height (the ground truth itself only does so from frame 23), and with no finite score the
published code kept the last epoch, so `final.npz` is then the result. (The released SHIELD
checkpoints are the epoch-100 weights.)
"""
import argparse, json, os, time
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from shield import checkpoint
from shield.data import load_trajectory
from shield.graph import radius_graph
from shield.model import SHIELD, ShieldConfig, State
from shield.models import FAMILIES, step as model_step
from shield.rollout import rollout, to_model
from shield.windows import collate, read_window, window_index


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 4
    lr: float = 1e-3
    warmup_fraction: float = 0.01
    clip_norm: float = 1.0
    weight_decay: float = 1e-4
    noise: float = 6.7e-4            # random-walk std, normalised units
    dropout: float = 0.1             # SHIELD magnitude-head dropout (training only; 0 for baselines)
    momentum_weight: float = 0.0     # soft-momentum arm (with exchange="signflip"): weight of momentum_penalty
    history: int = 5                 # input frames per window (current + 4 past)
    frame_range: tuple = (0, 25)     # frames used for training
    dt: float = 2e-7                 # frame interval [s]
    h_ref: float = 1e-3              # length scale [m] (dataset h)
    rho0: float = 2703.0             # mass scale = rho0 (h_ref / mass_eta)^3
    mass_eta: float = 2.0
    r_cut_scale: float = 1.5         # graph cut-off = r_cut_scale * h_ref
    max_neighbors: int = 64
    bucket: int = 256                # particle-count padding granularity
    select_every: int = 10           # epochs between checkpoint-selection rollouts
    select_steps: int = 30
    seed: int = 0

    @property
    def scales(self):
        return {"pos": self.h_ref, "vel": self.h_ref / self.dt, "m": self.rho0 * (self.h_ref / self.mass_eta) ** 3}

    @property
    def r_cut(self):
        return self.r_cut_scale * self.h_ref


def lr_schedule(peak, total_steps, warmup_fraction=0.01):
    """The published schedule, arguments included.

    optax counts `decay_steps` from step 0 (warmup included), and the published code passed
    total_steps - warmup_steps: the cosine therefore reaches 1e-2 * peak `warmup_steps`
    steps early and stays there for the last 1% of training.
    """
    warmup = int(warmup_fraction * total_steps)
    return optax.warmup_cosine_decay_schedule(init_value=0.1 * peak, peak_value=peak, warmup_steps=warmup,
                                              decay_steps=max(1, total_steps - warmup), end_value=0.01 * peak)


def optimizer(cfg: TrainConfig, total_steps):
    return optax.chain(optax.clip_by_global_norm(cfg.clip_norm),
                       optax.adamw(lr_schedule(cfg.lr, total_steps, cfg.warmup_fraction), weight_decay=cfg.weight_decay))


# ----------------------------------------------------------------------------- samples
def noisy_frames(w, key, cfg: TrainConfig):
    """Normalised positions and finite-difference velocities of one window, (history + 1, N, 3) each."""
    scales, T = cfg.scales, cfg.history
    pos = to_model(jnp.asarray(w["pos"]), scales["pos"])
    if cfg.noise > 0:
        _, key = jax.random.split(key)            # the published key chain: one split in the
        _, key = jax.random.split(key)            # graph builder, one in the noise function
        steps = jax.random.normal(key, (T,) + pos.shape[1:]) * (cfg.noise / T**0.5) * w["node_mask"]
        vel_noise = jnp.cumsum(steps, axis=0)
        pos_noise = jnp.concatenate([jnp.zeros_like(steps[:1]), jnp.cumsum(vel_noise[:-1], axis=0)])
        pos = jnp.concatenate([pos[:T] + pos_noise, pos[T:] + pos_noise[T - 1]])
    x = pos * scales["pos"]
    v = (x[1:] - x[:-1]) / (cfg.dt + 1e-12)
    v = jnp.concatenate([(2 * v[0] - v[1])[None], v])
    return pos, to_model(v, scales["vel"])


def make_sample(w, key, cfg: TrainConfig, memory_dim):
    """(graph, state, target position) for one window; the model steps from the last input frame."""
    T, scales = cfg.history, cfg.scales
    pos, vel = noisy_frames(w, key, cfg)
    g = radius_graph(pos[T - 1] * scales["pos"], w["node_mask"], cfg.r_cut, cfg.max_neighbors, 64)
    s = State(pos=pos[T - 1], vel=vel[T - 1], mass=to_model(w["mass"], scales["m"]), part=w["part"],
              sound_speed=w["sound_speed"], memory=jnp.zeros((pos.shape[1], memory_dim), pos.dtype),
              past_vel=vel[:T - 1], past_mask=jnp.ones((T - 1,), pos.dtype))
    return g, s, pos[T]


def position_loss(pred, target, mask, pos_scale):
    """Masked MSE of the next position, in units of (pos_scale + 1e-5) as published."""
    d = (pred * pos_scale - target * pos_scale) / (pos_scale + 1e-5)
    return jnp.sum(d * d * mask) / (jnp.sum(mask) * d.shape[-1] + 1e-5)


def momentum_penalty(vel, vel_in, mass, mask):
    """Soft-momentum arm: |P' - P|^2 / (sum m |v|)^2 with P = sum m v over the step (normalised units)."""
    drift = jnp.sum(mask * mass * vel, 0) - jnp.sum(mask * mass * vel_in, 0)
    scale = jnp.sum(mask * mass * jnp.sqrt(jnp.sum(vel_in * vel_in, -1, keepdims=True) + 1e-6)) ** 2 + 1e-6
    loss = jnp.sum(drift**2) / scale
    return jnp.where(jnp.isfinite(loss), loss, 0.0)        # as published


def make_loss(graphdef, rest, cfg: TrainConfig):
    scales = cfg.scales

    def sample_loss(params, g, s, target, key):
        model = nnx.merge(graphdef, params, rest)
        if cfg.dropout > 0:      # SHIELD was trained with dropout in its magnitude head
            assert isinstance(model, SHIELD) and cfg.dropout == 0.1, "published dropout: SHIELD, rate 0.1"
            _, pred, vel, _ = model(g, s, scales, dropout_key=key)
        else:
            _, pred, vel, _ = model_step(model, g, s, scales)
        loss = position_loss(pred, target, g.node_mask, scales["pos"])
        if cfg.momentum_weight:
            loss = loss + cfg.momentum_weight * momentum_penalty(vel, s.vel, s.mass, g.node_mask)
        return loss

    def batch_loss(params, g, s, target, keys):
        return jnp.mean(jax.vmap(sample_loss, in_axes=(None, 0, 0, 0, 0))(params, g, s, target, keys))

    return batch_loss


def make_train_step(graphdef, rest, tx, cfg: TrainConfig, memory_dim):
    loss_fn = make_loss(graphdef, rest, cfg)

    @jax.jit
    def train_step(params, opt_state, batch, key):
        n = batch["pos"].shape[0]
        data_key, train_key = jax.random.split(key)      # as published: inputs/noise, then dropout
        g, s, target = jax.vmap(lambda w, k: make_sample(w, k, cfg, memory_dim))(batch, jax.random.split(data_key, n))
        loss, grads = jax.value_and_grad(loss_fn)(params, g, s, target, jax.random.split(train_key, n))
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    return train_step


# ----------------------------------------------------------------------------- selection
def ejecta_swd(pred, gt, z_top0, extent, n_proj=40, seed=0):
    """Sliced-Wasserstein distance between predicted and true particles above the initial plate top."""
    pe, ge = pred[pred[:, 2] > z_top0 + 1e-4], gt[gt[:, 2] > z_top0 + 1e-4]
    if len(pe) < 10 or len(ge) < 10:
        return np.nan
    dirs = np.random.default_rng(seed).normal(size=(n_proj, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    total = 0.0
    for d in dirs:
        a, b = np.sort(pe @ d), np.sort(ge @ d)
        n = max(len(a), len(b))
        total += np.abs(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a)), a)
                        - np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(b)), b)).mean()
    return float(total / n_proj / (extent + 1e-12))


def selection_score(model, val, cfg: TrainConfig, first=16):
    """Mean ejecta SWD over frames first..select_steps of a rollout on the validation simulation."""
    pos, _ = rollout(model, val, cfg.scales, cfg.r_cut, steps=cfg.select_steps, dt=cfg.dt, history=cfg.history - 1)
    gt = val.pos.astype(np.float64)
    z_top0, extent = gt[0][:, 2].max(), np.std(gt[cfg.select_steps], axis=0).sum()
    vals = [ejecta_swd(pos[t].astype(np.float64), gt[t], z_top0, extent) for t in range(first, cfg.select_steps + 1)]
    return float(np.nanmean(vals))


# ----------------------------------------------------------------------------- loop
def train(out_dir, train_paths, val_path, cfg: TrainConfig, family="strainrate_shield", model_cfg=None, log=print,
          stop_after=None):
    """Train and write checkpoints to out_dir; `stop_after` ends early (the schedule stays that of cfg.epochs)."""
    os.makedirs(out_dir, exist_ok=True)
    cls, cfg_cls = FAMILIES[family]
    model_cfg = model_cfg or cfg_cls()
    if family == "strainrate_shield":
        assert isinstance(model_cfg, ShieldConfig) and model_cfg.history == cfg.history - 1
        assert model_cfg.dt == cfg.dt
    else:
        assert cfg.dropout == 0, "set --dropout 0: only SHIELD's magnitude head has the published dropout"
    model = cls(model_cfg, rngs=nnx.Rngs(cfg.seed))
    memory_dim = getattr(model_cfg, "memory", 0)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    trajs = [load_trajectory(p, max_frames=cfg.frame_range[1]) for p in train_paths]
    samples = [(i, s, n) for i, t in enumerate(trajs) for s, n in window_index(len(t.pos), cfg.history, cfg.frame_range)]
    steps_per_epoch = len(samples) // cfg.batch_size                     # the last partial batch is dropped
    total = cfg.epochs * steps_per_epoch
    tx = optimizer(cfg, total)
    opt_state = tx.init(params)
    train_step = make_train_step(graphdef, rest, tx, cfg, memory_dim)
    val = load_trajectory(val_path, max_frames=cfg.select_steps + 1) if val_path else None
    meta = {"family": family, "config": asdict(model_cfg), "scales": cfg.scales, "r_cut": cfg.r_cut,
            "train": asdict(cfg), "train_paths": list(train_paths), "val_path": val_path}
    log(f"{len(samples)} windows, {steps_per_epoch} steps/epoch, {total} steps, "
        f"{sum(x.size for x in jax.tree.leaves(params))} parameters")

    def save(name, epoch, **extra):
        checkpoint.save(nnx.merge(graphdef, params, rest), os.path.join(out_dir, name), {**meta, "epoch": epoch, **extra})

    key, best, step = jax.random.PRNGKey(cfg.seed), np.inf, 0
    for epoch in range(stop_after or cfg.epochs):
        order = np.random.default_rng(cfg.seed + epoch).permutation(len(samples))
        t0, losses = time.time(), []
        for b in range(steps_per_epoch):
            batch = collate([read_window(trajs[i], s, n, cfg.history, cfg.dt)
                             for i, s, n in (samples[j] for j in order[b * cfg.batch_size:(b + 1) * cfg.batch_size])],
                            cfg.bucket)
            key, sub = jax.random.split(key)
            params, opt_state, loss = train_step(params, opt_state, batch, sub)
            losses.append(float(loss))
            step += 1
            log(json.dumps({"step": step, "epoch": epoch + 1, "loss": losses[-1]}))
        log(json.dumps({"epoch": epoch + 1, "mean_loss": float(np.mean(losses)), "seconds": time.time() - t0}))
        if (epoch + 1) % cfg.select_every == 0:
            save(f"epoch_{epoch + 1}.npz", epoch + 1)
            if val is not None:
                score = selection_score(nnx.merge(graphdef, params, rest), val, cfg)
                log(json.dumps({"epoch": epoch + 1, "ejecta_swd": score}))
                if score < best:                                          # NaN never wins
                    best = score
                    save("best.npz", epoch + 1, ejecta_swd=score)
    save("final.npz", stop_after or cfg.epochs)
    return nnx.merge(graphdef, params, rest)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val")
    ap.add_argument("--family", default="strainrate_shield", choices=sorted(FAMILIES))
    ap.add_argument("--stop-after", type=int, help="stop after this many epochs (smoke tests)")
    for f, default in asdict(TrainConfig()).items():
        if not isinstance(default, tuple):
            ap.add_argument("--" + f.replace("_", "-"), type=type(default), default=default)
    a = vars(ap.parse_args())
    cfg = TrainConfig(**{f: a[f] for f in asdict(TrainConfig()) if f in a})
    os.makedirs(a["out"], exist_ok=True)
    logf = open(os.path.join(a["out"], "train.log"), "a")

    def log(line):
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    train(a["out"], a["train"], a["val"], cfg, a["family"], log=log, stop_after=a["stop_after"])


if __name__ == "__main__":
    main()
