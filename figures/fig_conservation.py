"""Supp. Figs. 11-12: linear-momentum drift and kinetic-energy ratio over the plate and the
rod rollouts, every model.

Data: data/conservation_{plate,rod}_{mom,ke}.dat, byte copies of jax-ngnn
docs/paper/figures/data/, which the published fig_conservation_{plate,rod}_r.pdf were drawn
from (made by jax-ngnn scripts/dump_pgfplots_data.py lines 112-208; momentum floored at
1e-9 and KE at 1e-4 there, step 0 of the momentum series dropped).
Usage: python fig_conservation.py plate|rod [out.pdf]. Drawn for 0.78 of the 6.5 in text width.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

key = sys.argv[1]
out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / f"fig_conservation_{key}.pdf"
style.use(main=True)  # text >= 9 pt at printed size

mom = np.genfromtxt(HERE / f"data/conservation_{key}_mom.dat", names=True)
ke = np.genfromtxt(HERE / f"data/conservation_{key}_ke.dat", names=True)
# column name in the .dat (old colour names) -> palette key, label; drawn back to front
SERIES = [("gnsorange", "gns", "GNS"), ("segnnpurple", "segnn", "SEGNN"),
          ("genericpink", "generic", "GENERIC"), ("dissipbrown", "dhnn", "dissip. HNN"),
          ("hnnred", "hnn", "cons. HNN"), ("angmomteal", "angmom", "+ ang. mom."),
          ("shieldblue", "shield", "SHIELD"), ("gtblack", "gt", "ground truth")]
LW = {"shield": 1.4, "gt": 1.4, "angmom": 1.0}

fig, (a, b) = style.figure(0.78 * 6.5, 2.45, 1, 2)
for i, (col, pk, _) in enumerate(SERIES):
    ls, mk = style.SERIES[pk]   # own line style and marker per model, so greyscale separates them
    for ax, d in ((a, mom), (b, ke)):
        ax.plot(d["step"], d[col], color=style.C[pk], lw=LW.get(pk, 0.8), ls=ls,
                marker=mk, ms=3, markevery=(i, 8))
for ax in (a, b):
    ax.set_yscale("log")
a.set_ylim(1e-9, 2e1)
a.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
a.set_ylabel("$\\|P(t)-P(0)\\|\\,/\\,\\Sigma m\\|v_0\\|$")
b.set_ylim(1e-3, 1e2)
b.set_yticks([1e-2, 1e-1, 1, 1e1, 1e2])
b.set_ylabel("KE$(t)\\,/\\,$KE$(0)$")
for ax in (a, b):
    ax.minorticks_off()
    ax.set_xlim(0, 50)
    ax.set_xlabel("rollout step")

order = [SERIES[i] for i in (7, 6, 5, 0, 1, 4, 3, 2)]  # legend reads GT, SHIELD, variant, baselines
handles = [Line2D([], [], color=style.C[pk], lw=LW.get(pk, 0.8), ls=style.SERIES[pk][0],
                  marker=style.SERIES[pk][1], ms=3, label=lab) for _, pk, lab in order]
fig.legend(handles=handles, loc="outside lower center", ncol=4, handlelength=2.6, columnspacing=1.0)
style.save(fig, out)
print("wrote", out)
