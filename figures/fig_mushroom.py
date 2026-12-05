"""Supp. Fig. 9: rod width R(z) at each height, every model (tror_4, frame 25).

Data: data/mushroom.dat and the per-model deltas in data/manifest.json["mushroom"], byte
copies of jax-ngnn docs/paper/figures/data/ (made by scripts/dump_pgfplots_data.py
lines 210-267: 90th-percentile radius in 16 z-bins; delta = mean |R - R_GT| in mm). Transolver
is left out, as in the published figure. The GNS curve is job 3391080 (epoch 300); its delta
is 4.2 mm (the published legend said 7.2, the delta of job 3405117).
Drawn for 0.8 of the supplement's 6.5 in text width, at the published figure's height.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "fig_mushroom.pdf"
style.use(main=True)  # text >= 9 pt at printed size

d = np.genfromtxt(HERE / "data/mushroom.dat", names=True)
delta = {s["col"]: s["delta"] for s in json.loads((HERE / "data/manifest.json").read_text())["mushroom"]["series"]}
# .dat column, palette key, label; legend order as published
SERIES = [("gt", "gt", "ground truth"), ("shieldblue", "shield", "SHIELD"),
          ("angmomteal", "angmom", "+ ang. mom."), ("segnnpurple", "segnn", "SEGNN"),
          ("genericpink", "generic", "GENERIC"), ("gnsorange", "gns", "GNS"),
          ("hnnred", "hnn", "cons. HNN"), ("dissipbrown", "dhnn", "dissip. HNN")]

fig, ax = style.figure(0.8 * 6.5, 0.8 * 6.5 * 265.46 / 329.52)
for col, pk, lab in SERIES:
    if col != "gt":  # the printed delta must be what this curve gives
        assert abs(np.nanmean(np.abs(d[col] - d["gt"])) - delta[col]) < 0.05, col
        lab = f"{lab} ($\\Delta${delta[col]:.1f})"
    big = pk in ("gt", "shield")
    ls, mk = style.SERIES[pk]   # own line style and marker per model (HNNs dashed, + ang. mom. dotted)
    ax.plot(d[col], d["z"], color=style.C[pk], lw=1.5 if big else 1.0, ls=ls,
            marker=mk, ms=3,
            zorder=3 if big else 2, label=lab)
ax.set_xlim(0, 52)
ax.set_xlabel("radial extent $R(z)$ (mm)")
ax.set_ylabel("height $z$ (mm)")
fig.legend(loc="outside right upper", handlelength=2.8)
style.save(fig, out)
print("wrote", out)
