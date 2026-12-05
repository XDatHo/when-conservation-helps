"""Roll out a checkpoint on one simulation and score it against the ground truth.

python scripts/evaluate.py CHECKPOINT.npz GT.h5part OUT.h5part [--steps 50]
"""
import argparse, json, os, sys
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shield.data import load_trajectory
from shield.metrics import score_rollout
from shield import models
from shield.rollout import rollout, save_h5part

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("gt"); ap.add_argument("out")
ap.add_argument("--steps", type=int, default=50)
a = ap.parse_args()
model, meta = models.load(a.ckpt)
traj = load_trajectory(a.gt, max_frames=a.steps + 1)
pos, vel = rollout(model, traj, meta["scales"], meta["r_cut"], steps=a.steps,
                   fill_history=meta.get("fill_history", False))
save_h5part(a.out, pos, vel, traj)
print(json.dumps(score_rollout(a.out, a.gt), indent=1))
