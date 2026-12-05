"""LagrangeBench fluids, GNS with and without the momentum-conserving decoder (main §6.5, Fig. 4;
supplement Table 19, absolute errors).

    python scripts/eval/fluid.py DATASETS_ROOT OUT_DIR CKPT.npz [CKPT.npz ...]

DATASETS_ROOT holds the LagrangeBench datasets 2D_TGV_2500_10kevery100, 2D_RPF_3200_20kevery100,
2D_DAM_5740_20kevery100 (public download) and 2D_DRAGTGV_ON_2500_10kevery100 (released with the
paper's data). Each checkpoint's meta names its dataset and evaluation protocol.

Protocol (published: ood_extrap_2x2.py + ood_analyze_2x2.py). Test split, LagrangeBench windows of
6 input frames + `gt_steps` frames; 25 trajectories evenly strided over the split (indices
0, 2, 4, ... on a 50-trajectory split); roll out from the 6 input frames with walls following the
ground truth; squared position error of fluid particles averaged over the first `gt_steps`
predicted frames (TGV-2D, RPF, drag-TGV: 119, periodic minimum image; DAM2D: 395, no wrap), then
over trajectories. Table 19 = 1e3 x mean +- sd over seeds; Fig. 4 ratio = mean(GNS + momentum) /
mean(GNS).

drag-TGV used its own run (Table 19 caption: 8 trajectories for GNS, 11 to 12 for GNS + momentum).
Its published rollouts are test trajectories 0, 6, ..., 42 for both arms plus, for GNS + momentum,
16, 18, 20 (seed 2 also 22) left over from an earlier run, so trajectory 18 counts twice; the
driver scores exactly that list (DRAG_TRAJS; --all-drag scores the standard 25). The published
rollouts ran 150 or 400 steps; only the first 119 enter the error.

Paper checkpoints (ckpts/fluid_*.npz):
  TGV-2D    fluid_p2_gns_{base,cons}_s{1,3}_lb500k
  RPF       fluid_p2_gns_rpf2d_{base,cons}_s{1..5}_lb100000
  drag-TGV  fluid_p2_gns_drag_tgv_on_{base,cons}_s{1,2,3}
  DAM2D     fluid_p2_gns_dam2d_{base,cons}_s{1,2,3}_lb500k
"""
import argparse
import json
import os
import sys

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import h5py  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from flax import nnx  # noqa: E402

from shield import checkpoint  # noqa: E402
from shield.baselines.fluid_gns import Box, FluidGNS, FluidGNSConfig, position_mse, rollout, stats_from_metadata  # noqa: E402

# drag-TGV trajectories in the published rollouts: an 8-trajectory run (stride 6) for both arms, plus,
# for GNS + momentum only, rollouts 8-10 (seed 2: 8-11) left over from an earlier stride-2 run;
# trajectory 18 therefore counts twice there, as it did in the published mean
_DRAG8 = [0, 6, 12, 18, 24, 30, 36, 42]
DRAG_TRAJS = {("base", 1): _DRAG8, ("base", 2): _DRAG8, ("base", 3): _DRAG8, ("cons", 1): _DRAG8 + [16, 18, 20],
              ("cons", 2): _DRAG8 + [16, 18, 20, 22], ("cons", 3): _DRAG8 + [16, 18, 20]}
ORDER = ["tgv2d", "rpf2d", "drag_tgv_on", "dam2d"]
LABEL = {"tgv2d": "TGV-2D", "rpf2d": "RPF", "drag_tgv_on": "drag-TGV", "dam2d": "DAM2D"}


def test_windows(path, frames, gt_steps, n_trajs):
    """Yield (index, positions (N, frames + gt_steps, dim), particle types) for LagrangeBench's
    test split with extra_seq_length = gt_steps, n_trajs windows evenly strided."""
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        length = f[keys[0]]["position"].shape[0]
        sub = frames + gt_steps
        per = length // sub                     # long test trajectories are cut into windows
        assert per >= 1
        total = per * len(keys)
        for idx in list(range(0, total, max(total // n_trajs, 1)))[:n_trajs]:
            t = f[keys[idx // per]]
            lo, hi = ((idx % per) * sub, (idx % per) * sub + sub) if per > 1 else (0, length)
            yield idx, np.asarray(t["position"][lo:hi]).transpose(1, 0, 2).astype(np.float32), \
                np.asarray(t["particle_type"][:])


def evaluate(path, root, trajs=None):
    """Mean rollout MSE over the strided test trajectories, or over the list `trajs` of indices
    (with repeats) when given."""
    raw = json.loads(str(np.load(path)["__meta__"]))
    model = FluidGNS(FluidGNSConfig(**raw["config"]), rngs=nnx.Rngs(0))
    meta = checkpoint.load(model, path)
    ev, frames = meta["eval"], model.cfg.frames
    ds = os.path.join(root, meta["dataset_dir"])
    stats = stats_from_metadata(json.load(open(os.path.join(ds, "metadata.json"))), meta["eval_noise_std"])
    box = Box(meta["box"], meta["periodic"])
    force_fn = None
    if meta["force_fn"]:                       # the dataset's external force (DAM2D gravity), shipped in the meta
        scope = {}
        exec(meta["force_fn"], scope)
        force_fn = scope["force_fn"]
    errs, cap = {}, 32
    for idx, pos, ptype in test_windows(os.path.join(ds, "test.h5"), frames, ev["gt_steps"], ev["n_trajs"]):
        if trajs is not None and idx not in trajs:
            continue
        gt = np.transpose(pos[:, frames - 1:], (1, 0, 2))           # (gt + 1, N, dim), from the last input frame
        steps = min(ev["gt_steps"], gt.shape[0] - 1)
        while True:                            # grow the neighbour list on overflow, as LagrangeBench does
            try:
                pred = rollout(model, jnp.asarray(pos[:, :frames]), jnp.asarray(ptype), stats, box, meta["r_cut"],
                               steps, force_fn, kinematic_path=jnp.asarray(gt[1:steps + 1]), max_neighbors=cap)
                break
            except AssertionError:
                cap *= 2
        errs[idx] = position_mse(pred, gt[1:steps + 1], ptype, meta["box"] if ev["min_image"] else None)
        print(f"  {os.path.basename(path)} traj {idx}: mse {errs[idx]:.4e}", flush=True)
    per_traj = [errs[i] for i in (trajs if trajs is not None else errs)]
    arm = "cons" if model.cfg.momentum else "base"
    return {"ckpt": os.path.basename(path), "dataset": meta["dataset"], "arm": arm, "seed": meta["train"]["seed"],
            "trajs": list(trajs if trajs is not None else errs), "n": len(per_traj), "mse": float(np.mean(per_traj)),
            "per_traj": per_traj}


def table(results):
    """Table 19 rows and Fig. 4 ratios from per-checkpoint results."""
    print(f"\n{'dataset':<10} {'GNS (x1e3)':>16} {'GNS + momentum':>16} {'ratio':>6} {'seeds':>6}")
    for d in ORDER:
        arm = {a: np.array([r["mse"] for r in results if r["dataset"] == d and r["arm"] == a]) for a in ("base", "cons")}
        if not len(arm["base"]) or not len(arm["cons"]):
            continue
        f = lambda x: f"{1e3 * x.mean():.3g} +- {1e3 * x.std(ddof=1):.2g}" if len(x) > 1 else f"{1e3 * x.mean():.3g}"
        print(f"{LABEL[d]:<10} {f(arm['base']):>16} {f(arm['cons']):>16} {arm['cons'].mean() / arm['base'].mean():>6.2f} "
              f"{len(arm['base'])}/{len(arm['cons'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--all-drag", action="store_true", help="score all 25 drag-TGV trajectories")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    results = []
    for path in a.ckpts:
        res_path = os.path.join(a.out, os.path.basename(path)[:-4] + ".json")
        if os.path.exists(res_path):
            results.append(json.load(open(res_path)))
            continue
        meta = json.loads(str(np.load(path)["__meta__"]))
        trajs = None
        if meta["dataset"] == "drag_tgv_on" and not a.all_drag:
            trajs = DRAG_TRAJS[("cons" if meta["config"]["momentum"] else "base", meta["train"]["seed"])]
        r = evaluate(path, a.root, trajs)
        print(f"== {r['ckpt']}: mse {r['mse']:.6e} over {r['n']} trajectories", flush=True)
        json.dump(r, open(res_path, "w"), indent=1)
        results.append(r)
    table(results)


if __name__ == "__main__":
    main()
