"""Supp. Fig. 5: velocity-test KEwCD against the number of training simulations.

Data: data/data_scaling.dat, a byte copy of jax-ngnn docs/paper/figures/data/data_scaling.dat,
which the paper's fig_data_scaling_r.pdf was drawn from; same numbers as jax-ngnn
scripts/fig_data_scaling.py lines 120-123 (per-seed mean over three seeds).
Drawn for 0.8 of the supplement's 6.5 in text width.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "fig_data_scaling.pdf"
style.use(main=True)  # kit rule for every figure: text >= 9 pt at printed size

d = np.genfromtxt(HERE / "data/data_scaling.dat", names=True)
N = d["N"]
series = [("shield", "SHIELD"), ("gns", "GNS"), ("segnn", "SEGNN")]

fig, ax = style.figure(0.8 * 6.5, 2.5)
# SHIELD's own min..max across N: the plateau band
# opaque 15% teal, edged in SHIELD teal so the band itself clears 4.5:1 (kit)
ax.axhspan(d["shield"].min(), d["shield"].max(), facecolor="#D9ECEE", edgecolor=style.C["shield"], lw=0.6, zorder=0)
for key, name in series:
    c = style.C[key]
    ls, mk = style.SERIES[key]
    ax.plot(N, d[key], color=c, marker=mk, ls=ls, lw=1.4 if key == "shield" else 1.1,
            ms=4, zorder=3 if key == "shield" else 2)
    ax.annotate(name, (N[-1], d[key][-1]), xytext=(7, 0), textcoords="offset points",
                va="center", fontsize=style.FS, annotation_clip=False)

ax.set_xscale("log")
ax.set_xticks(N, [f"{n:g}" for n in N])
ax.minorticks_off()
ax.set_xlim(2.7, 22)
ax.set_ylim(0, 20)
ax.set_yticks([0, 5, 10, 15, 20])
ax.set_xlabel("training simulations $N$")
ax.set_ylabel("velocity-test KEwCD (\\%)")
style.save(fig, out)
print("wrote", out)
