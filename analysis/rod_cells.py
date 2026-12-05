"""Score stored rod rollouts into the cell format of `scripts/rod_battery.py`.

Writes one JSON line per impact, {"case", "chamfer_cap_mm", "chamfer_settle_mm"}: the symmetric
Chamfer distance to the ground truth at frame 22 (cap formation) and frame 50 (settling), in mm,
rounded to 0.01 mm as the published scorer did. Use it to turn the published rollouts into the
input of `analysis/rod_battery_stats.py`; new rollouts from `scripts/rod_battery.py` already are.

  python analysis/rod_cells.py ROD_ROOT OUT.jsonl ROLLOUT.h5part [...]
ROD_ROOT holds dump_tror_<k>/volume.h5part; the case is read from the rollout file name
(dump_tror_<k>...). If several rollouts name the same case, the newest file wins.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shield.metrics import load_frames, symmetric_chamfer  # noqa: E402

FRAMES = {"cap": 22, "settle": 50}

if __name__ == "__main__":
    root, out, *rolls = sys.argv[1:]
    newest = {}
    for r in rolls:
        case = re.search(r"(dump_tror_\d+)", os.path.basename(r)).group(1)
        if case not in newest or os.path.getmtime(r) > os.path.getmtime(newest[case]):
            newest[case] = r
    with open(out, "w") as fh:
        for case in sorted(newest, key=lambda c: int(c.split("_")[-1])):
            P = load_frames(newest[case])
            G = load_frames(os.path.join(root, case, "volume.h5part"))
            res = {"case": case, "rollout": os.path.basename(newest[case]),
                   **{f"chamfer_{k}_mm": round(1e3 * symmetric_chamfer(P[f]["pos"], G[f]["pos"]), 2)
                      for k, f in FRAMES.items()}}
            fh.write(json.dumps(res) + "\n")
            print(json.dumps(res), flush=True)
