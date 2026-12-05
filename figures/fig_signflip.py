"""Supp. Fig. 8: SHIELD vs its sign-flipped twin (momentum off).

Data: data/signflip_paired.dat (per-seed median KEwCD, 12 paired seeds) and
data/manifest.json["signflip"] (blow-up counts 18/88 and 43/84), byte copies of jax-ngnn
docs/paper/figures/data/, which the paper's fig_signflip_r.pdf was drawn from. The per-seed
values were made by jax-ngnn scripts/make_fig_signflip.py lines 25-38 (medians of the
cells_bl / cells_abl_momsym battery files), the counts by lines 43-47.
Drawn for 0.75 of the supplement's 6.5 in text width.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "fig_signflip.pdf"
style.use(main=True)  # text >= 9 pt at printed size

_, on, off = np.loadtxt(HERE / "data/signflip_paired.dat", skiprows=1).T
meta = json.loads((HERE / "data/manifest.json").read_text())["signflip"]
assert len(on) == meta["n_seeds"] and round(on.mean(), 3) == meta["on_mean"]
assert round(off.mean(), 3) == meta["off_mean"]
blow = [meta["det_on"], meta["det_off"]]  # [blown up, total]
assert sum(n for _, n in blow) == meta["n_rollouts"]

TEAL, CORAL = style.C["shield"], style.C["signflip"]
names = ["SHIELD", "sign-flipped\ntwin"]
fig, (a, b) = style.figure(0.75 * 6.5, 1.9, 1, 2, gridspec_kw={"width_ratios": [1.5, 1]})

# (a) paired per-seed slope plot
for y0, y1 in zip(on, off):
    a.plot([0, 1], [y0, y1], color=style.LINK, lw=0.5, zorder=1)
a.scatter(np.zeros_like(on), on, s=12, color=TEAL, zorder=3, linewidths=0)
a.scatter(np.ones_like(off), off, s=9, color=CORAL, marker="s", zorder=3, linewidths=0)
for xi, v, ha, dx in ((0, on, "right", -0.14), (1, off, "left", 0.14)):
    m = v.mean()
    a.plot([xi - 0.1, xi + 0.1], [m, m], color=style.INK, lw=1.2, zorder=4)
    a.text(xi + dx, m, f"{m:.2f}", ha=ha, va="center", fontsize=style.FS)  # mean, printed as before
a.set_xticks([0, 1], names)
a.tick_params(axis="x", length=0)
a.set_xlim(-0.6, 1.6)
a.set_ylim(2, 10.5)
a.set_ylabel("median KEwCD per seed (\\%)")

# (b) pooled blow-up rate
pct = [100 * k / n for k, n in blow]
b.bar([0, 1], pct, width=0.5, color=[TEAL, CORAL])
for xi, p, (k, n) in zip((0, 1), pct, blow):
    b.text(xi, p + 1.5, f"{p:.0f}\\%  ({k}/{n})", ha="center", va="bottom", fontsize=style.FS)
b.set_xticks([0, 1], names)
b.tick_params(axis="x", length=0)
b.set_xlim(-0.55, 1.55)
b.set_ylim(0, 60)
b.set_yticks([0, 20, 40, 60])
b.set_ylabel("rollouts that blow up (\\%)")

style.save(fig, out)
print("wrote", out)
