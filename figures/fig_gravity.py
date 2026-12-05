"""Supp. Fig. 10: N-body gravity control. (a) body trajectories on sim_10, (b) energy drift
on both held-out sims (solid sim_10, dashed sim_11).

Data: data/gravity_traj.dat and data/gravity_drift.dat, written by extract_gravity.py from
the stored rollouts with the scoring of jax-ngnn scripts/make_fig_gravity_control.py
(camera-ready branch), which drew the published fig_gravity_control_r.pdf.
Drawn for 0.8 of the supplement's 6.5 in text width.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "fig_gravity_control.pdf"
style.use(main=True)  # text >= 9 pt at printed size

traj = np.genfromtxt(HERE / "data/gravity_traj.dat", names=True)
dr = np.genfromtxt(HERE / "data/gravity_drift.dat", names=True)
MODELS = [("gt", 0, "ground truth", style.C["gt"]),
          ("hnn", 1, "conservative HNN", style.C["hnn"]),
          ("gns", 2, "GNS", style.C["gns"])]

fig, (a, b) = style.figure(0.8 * 6.5, 2.3, 1, 2, gridspec_kw={"width_ratios": [1, 1.25]})

# (a) trajectories, every body, display sim
for key, code, _, c in MODELS:
    t = traj[traj["model"] == code]
    for body in np.unique(t["body"]):
        tb = t[t["body"] == body]
        # models drawn over the truth; each model also carries its marker (greyscale)
        a.plot(tb["x"], tb["y"], color=c, lw=1.8 if key == "gt" else 0.8,
               marker=None if key == "gt" else style.SERIES[key][1], ms=3, markevery=20,
               zorder=1 if key == "gt" else 2)
g0 = traj[(traj["model"] == 0) & (traj["step"] == 0)]
a.plot(g0["x"], g0["y"], "o", color=style.C["gt"], ms=2.5, zorder=4)  # start positions
a.set_aspect("equal")
a.set_xlabel("$x$")
a.set_ylabel("$y$")
a.set_title("(a)", loc="left")

# (b) energy drift, both held-out sims
for key, _, name, c in MODELS:
    for sim, ls in (("sim_10", "-"), ("sim_11", (0, (3, 1.5)))):
        b.plot(dr["step"], dr[f"{key}_{sim}"], color=c, ls=ls, lw=1.0,
               marker=None if key == "gt" else style.SERIES[key][1], ms=3, markevery=(5, 10))
b.set_yscale("log")
b.set_xlim(0, 100)
b.set_ylim(1e-8, 1)
b.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
b.minorticks_off()
b.set_xlabel("rollout step")
b.set_ylabel("$|E(t)-E(0)|\\,/\\,|E(0)|$")
b.set_title("(b)", loc="left")

handles = [Line2D([], [], color=c, lw=1.8 if k == "gt" else 1.0, marker=None if k == "gt" else style.SERIES[k][1],
                  ms=3, label=n) for k, _, n, c in MODELS]
handles += [Line2D([], [], color=style.MUTED, lw=1.0, ls=ls, label=lab)
            for ls, lab in (("-", "trajectory 1"), ((0, (3, 1.5)), "trajectory 2"))]
fig.legend(handles=handles, loc="outside lower center", ncol=3, handlelength=2.2, columnspacing=1.2)
style.save(fig, out)
print("wrote", out)
