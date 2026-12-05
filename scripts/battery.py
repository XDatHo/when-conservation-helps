"""Evaluate one checkpoint on the paper's 14 held-out plate impacts and write one JSON line per case.

python scripts/battery.py CHECKPOINT.npz DATA_ROOT OUT_DIR
DATA_ROOT holds plate_2/{1_plate,2_plate,3_plate,plate_geom}/<case>/volume.h5part.
"""
import json, os, sys
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shield.data import load_trajectory
from shield.metrics import score_rollout
from shield import models
from shield.rollout import rollout, save_h5part

VELOCITY = ["dump_plate_1_21", "dump_plate_1_22", "dump_plate_1_23", "dump_plate_1_24", "dump_plate_1_25"]
GEOMETRY = ["dump_plate_2_21", "dump_plate_2_22", "dump_plate_3_21", "dump_plate_3_22", "dump_plate_geom_4",
            "dump_plate_geom_39", "dump_plate_geom_11", "dump_plate_geom_27", "dump_plate_geom_38"]
FOLDER = {"1": "1_plate", "2": "2_plate", "3": "3_plate", "g": "plate_geom"}


def case_path(root, case):
    return os.path.join(root, "plate_2", FOLDER[case.split("_")[2][0]], case, "volume.h5part")


if __name__ == "__main__":
    ckpt, root, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    model, meta = models.load(ckpt)
    log = os.path.join(out, "cells.jsonl")
    done = {json.loads(l)["case"] for l in open(log)} if os.path.exists(log) else set()
    for case in VELOCITY + GEOMETRY:
        if case in done:
            continue
        gt = case_path(root, case)
        traj = load_trajectory(gt, max_frames=51)
        pos, vel = rollout(model, traj, meta["scales"], meta["r_cut"], steps=50,
                           fill_history=meta.get("fill_history", False))
        roll = os.path.join(out, case + ".h5part")
        save_h5part(roll, pos, vel, traj)
        res = {"case": case, **score_rollout(roll, gt)}
        print(json.dumps(res), flush=True)
        with open(log, "a") as f:
            f.write(json.dumps(res) + "\n")
