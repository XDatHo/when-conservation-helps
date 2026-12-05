"""Taylor rod-on-rod test battery: Chamfer distance to the ground truth while the mushroom cap
forms (frame 22) and once the rod has settled (frame 50), one JSON line per impact.

python scripts/rod_battery.py CHECKPOINT.npz ROD_ROOT OUT_DIR
ROD_ROOT holds dump_tror_<k>/volume.h5part. The 20 battery impacts never enter training or validation.
"""
import json, os, sys
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shield import models
from shield.data import load_trajectory
from shield.metrics import load_frames, symmetric_chamfer
from shield.rollout import rollout, save_h5part

BATTERY = [3, 5, 6, 10, 13, 15, 17, 20] + list(range(21, 33))
FRAMES = {"cap": 22, "settle": 50}

if __name__ == "__main__":
    ckpt, root, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    model, meta = models.load(ckpt)
    log = os.path.join(out, "cells.jsonl")
    done = {json.loads(l)["case"] for l in open(log)} if os.path.exists(log) else set()
    for k in BATTERY:
        case = f"dump_tror_{k}"
        if case in done:
            continue
        gt = os.path.join(root, case, "volume.h5part")
        traj = load_trajectory(gt, max_frames=51)
        pos, vel = rollout(model, traj, meta["scales"], meta["r_cut"], steps=50,
                           fill_history=meta.get("fill_history", False))
        roll = os.path.join(out, case + ".h5part")
        save_h5part(roll, pos, vel, traj)
        P, G = load_frames(roll), load_frames(gt)
        res = {"case": case, **{f"chamfer_{name}_mm": round(1e3 * symmetric_chamfer(P[f]["pos"], G[f]["pos"]), 2)
                                for name, f in FRAMES.items()}}
        print(json.dumps(res), flush=True)
        with open(log, "a") as fh:
            fh.write(json.dumps(res) + "\n")
