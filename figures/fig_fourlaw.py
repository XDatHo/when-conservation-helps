"""Main Fig. 4: conserved / free rollout-error ratio on four regimes (closed vs open).

Data: data/law4x4.dat (ratios) and data/manifest.json["law4x4"] (labels, regimes), byte
copies of jax-ngnn docs/paper/figures/data/, which the paper's fig_4x4_law_r.pdf was drawn
from. Same numbers as jax-ngnn scripts/make_fig_4x4_law.py lines 4-9.
Drawn for a full column (include with width=\\columnwidth).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "fig_fourlaw.pdf"
style.use(main=True)  # every text >= 9 pt at the printed 3.3 in

ratio = np.loadtxt(HERE / "data/law4x4.dat", skiprows=1)[:, 1]
bars = json.loads((HERE / "data/manifest.json").read_text())["law4x4"]["bars"]
assert [b["ratio"] for b in bars] == list(ratio)
# "TGV (periodic)" -> "TGV\nperiodic"; un-escape the LaTeX space in "rev.\ Poiseuille"
names = [b["label"].replace("\\ ", " ").replace(" (", "\n").rstrip(")") for b in bars]
# shortened as in the published PGF version, so 9 pt labels fit their 0.7 in columns
names = [n.replace("rev. Poiseuille", "rev. Pois.").replace("gravity+walls", "grav+walls") for n in names]
# closed regimes teal (conservation helps), open dark red (hurts; also darker in greyscale)
closed = np.array([b["regime"] == "closed" for b in bars])
colour = np.where(closed, style.C["shield"], style.C["signflip"])

fig, ax = style.figure(style.COL, 1.4)
x = np.arange(len(ratio))
ax.bar(x, ratio, width=0.56, color=colour, zorder=2)
ax.axhline(1.0, color=style.MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)  # ratio 1: no effect
for xi, r in zip(x, ratio):
    ax.text(xi, r + 0.03, f"{r:.2f}$\\times$", ha="center", va="bottom", fontsize=9)

ax.set_xticks(x, names)
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.5, 3.5)
ax.set_ylim(0, 1.65)
ax.set_yticks([0, 0.5, 1.0, 1.5])
ax.set_ylabel("cons./free error")
style.save(fig, out)
print("wrote", out)
