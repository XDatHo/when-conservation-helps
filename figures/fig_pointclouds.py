"""Point-cloud figures, re-rendered from the stored published rollouts (no model is run).

  arms_selective  main Fig. 2   3 OOD cases x (GT + 5 models), frame 50 (mpmp: last frame)
  rod_arms        main Fig. 3   rod-on-rod tror_4, GT + 7 models, frame 25
  gns_scaling     supp Fig. 6   plate_1_21, GT, SHIELD, GNS at N=3/10/20, GNS-big, frame 50
  all_arms        supp Fig. 13  plate_1_21, GT + 7 models, frame 50
  impact_process  supp Fig. 7   GT vs SHIELD at three steps, plate and rod

Cases, frames, files and the outcome tags follow the jax-ngnn scripts (camera-ready branch)
make_fig_arms_selective.py, make_fig_rod_arms.py, make_fig_gns_scaling.py,
make_fig_all_arms.py, make_fig_impact_process_3d.py. Where those scripts point at an
eval symlink, the table below names the file it resolves to; where they pick the newest
rollout of a run, it names the file that was newest when the figure was published.
Every 3D panel uses the same camera; the multi-plate rows of arms_selective and the plate
half of impact_process are side views (x-z), as in the originals. Marker sizes and colours
come from style.py; one box per
row sized to the ground truth. Output size = the published PNG's size on the page.

  python figures/fig_pointclouds.py NAME OUT.png ROOT [ROOT ...]

Every input path below is relative and is looked up under each ROOT in turn: ground truth under
`ABSTRAO/` (the data release, see DATA.md, unpacked as ROOT/ABSTRAO/), stored rollouts under
`jax-ngnn/` (the published rollouts; not part of the release).
"""
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

if len(sys.argv) < 4:  # usage (exit 0 for -h/--help)
    print(__doc__)
    sys.exit(0 if sys.argv[1:] in (["-h"], ["--help"]) else 2)
name, out = sys.argv[1], Path(sys.argv[2])
ROOTS = [Path(r) for r in sys.argv[3:]]  # searched in order for every relative path below
FS = 9  # AAAI-27 kit: text >= 9 pt at printed size (every figure is drawn at its printed size)
style.use(main=True)
# raster figure: no LaTeX needed (fonts are not embedded in a PNG); Times-design system font
plt.rcParams.update({"text.usetex": False, "font.serif": ["Nimbus Roman", "STIXGeneral"],
                     "mathtext.fontset": "stix"})

AB = "ABSTRAO/"
O = "jax-ngnn/output/"
GT_PLATE = AB + "plate_2/1_plate/dump_plate_1_21/volume.h5part"
GT_ROD = AB + "taylor_rod_on_rod/simple/dump_tror_4/volume.h5part"
SHIELD_PLATE = O + "bodylevel_stab_s1/seed_1/3028366/rollouts/dump_plate_1_21_epoch_100_3028366_20260627-194131.h5part"
SHIELD_ROD = O + "rod_mp9_fb_L/seed_3/3371661/rollouts/dump_tror_4_epoch_100_3371661_20260712-041448.h5part"
ROD = {  # the rollout each published rod panel shows (newest of its run at the 2026-07-29 render)
    "angmom": O + "angmom_rod_central/seed_3/3399324/rollouts/dump_tror_4_3399324_20260715-021804.h5part",
    # GNS: the published panel (and the rod conservation curve) is job 3391080 epoch 300, not
    # the matched job 3405117 recorded in the research notes as the paper's rod GNS
    "gns": O + "ror_gns_match/seed_3/3391080/rollouts/dump_tror_4_epoch_300_3391080_20260713-101137.h5part",
    "segnn": O + "ror_segnn_match_bs4/seed_3/3405151/rollouts/dump_tror_4_epoch_150_3405151_20260715-201934.h5part",
    "hnn": O + "ror_hnn_match/seed_3/3405490/rollouts/dump_tror_4_3405490_20260715-192417.h5part",
    "dhnn": O + "ror_dissip_hnn_match/seed_3/3406482/rollouts/dump_tror_4_3406482_20260716-025729.h5part",
    "generic": O + "onsager_var_rod/seed_3/3401517/rollouts/dump_tror_4_3401517_20260715-083542.h5part",
}
PLATE_1_21 = {  # _matched_seed/eval_*/rollouts/dump_plate_1_21.h5part, resolved
    "angmom": O + "angmom_plate_s42/seed_42/3447933/rollouts/dump_plate_1_21_epoch_100_3447933_20260723-234447.h5part",
    "gns": O + "plate_lite3_ood_gns_match_s1/seed_1/2921166/rollouts/dump_plate_1_21_final_2921166_20260627-194826.h5part",
    "segnn": O + "plate_lite3_ood_segnn_match_s1/seed_1/2921169/rollouts/dump_plate_1_21_final_2921169_20260627-195148.h5part",
    "hnn": O + "hnn_capmatch_s3/seed_3/3443495/rollouts/dump_plate_1_21_epoch_300_3443495_20260721-084608.h5part",
    "dhnn": O + "portham_capmatch_s3/seed_3/3446526/rollouts/dump_plate_1_21_epoch_300_3446526_20260723-011105.h5part",
    "generic": O + "onsager_capmatch_s3/seed_3/3447500/rollouts/dump_plate_1_21_epoch_300_3447500_20260723-203347.h5part",
}
SEL = {  # arms_selective: (row label, GT, {model: rollout}, ledger prefix, case id, last frame?)
    "geom": ("new\ngeometry", AB + "plate_2/plate_geom/dump_plate_geom_27/volume.h5part", {
        "shield": O + "_matched_seed/eval_bl_s42/rollouts/dump_plate_geom_27.h5part",
        "gns": O + "plate_lite3_ood_gns_match_s1/seed_1/2921166/rollouts/dump_plate_geom_27_final_2921166_20260627-200827.h5part",
        "segnn": O + "plate_lite3_ood_segnn_match_s1/seed_1/2921169/rollouts/dump_plate_geom_27_final_2921169_20260627-212329.h5part",
        "generic": O + "onsager_capmatch_s3/seed_3/3447500/rollouts/dump_plate_geom_27_epoch_300_3447500_20260724-005320.h5part",
        "angmom": O + "angmom_plate_s42/seed_42/3447933/rollouts/dump_plate_geom_27_epoch_100_3447933_20260724-001550.h5part",
    }, "matchedseed", "dump_plate_geom_27", False),
    "2plate": ("two\nplates", AB + "plate_2/2_plate/dump_plate_2_21/volume.h5part", {
        "shield": O + "_matched_seed/eval_bl_s42/rollouts/dump_plate_2_21.h5part",
        "gns": O + "plate_lite3_ood_gns_match_s1/seed_1/2921166/rollouts/dump_plate_2_21_final_2921166_20260627-195357.h5part",
        "segnn": O + "plate_lite3_ood_segnn_match_s1/seed_1/2921169/rollouts/dump_plate_2_21_final_2921169_20260627-201606.h5part",
        "generic": O + "onsager_capmatch_s3/seed_3/3447500/rollouts/dump_plate_2_21_epoch_300_3447500_20260723-214640.h5part",
        "angmom": O + "angmom_plate_s42/seed_42/3447933/rollouts/dump_plate_2_21_epoch_100_3447933_20260723-235310.h5part",
    }, "matchedseed", "dump_plate_2_21", False),
    "mpmp": ("multi-proj.\nmulti-plate", O + "_multiproj_ood/remap/mpmp_3/volume.h5part", {
        "shield": O + "_multiproj_ood/eval_shield_s2/rollouts/mpmp_3.h5part",
        "gns": O + "plate_lite3_ood_gns_match_s1/seed_1/2921166/rollouts/mpmp_3_final_2921166_20260716-001633.h5part",
        "segnn": O + "plate_lite3_ood_segnn_match_s1/seed_1/2921169/rollouts/mpmp_3_final_2921169_20260716-145225.h5part",
        "generic": O + "_multiproj_ood/eval_onsager_s3/rollouts/mpmp_3.h5part",
        "angmom": O + "_multiproj_ood/eval_angmom_s42/rollouts/mpmp_3.h5part",
    }, "multiprojood", "mpmp_3", True),
}
LEDGER = {"matchedseed": {"shield": "cells_bl_s42", "gns": "cells_gns_s1", "segnn": "cells_segnn_s1",
                          "generic": "cells_e_onsager_capmatch_s3", "angmom": "cells_angmom_plate_s42"},
          "multiprojood": {"shield": "cells_shield_s2", "gns": "cells_gns_s1", "segnn": "cells_segnn_s1",
                           "generic": "cells_onsager_s3", "angmom": "cells_angmom_s42"}}
LABEL = {"gt": "ground truth", "shield": "SHIELD", "angmom": "+ ang. mom.", "gns": "GNS",
         "segnn": "SEGNN", "hnn": "cons. HNN", "dhnn": "dissip. HNN", "generic": "GENERIC"}


def find(rel):
    for r in ROOTS:
        p = r / rel
        if p.exists():
            return p
    raise FileNotFoundError(rel)


def load(rel, frame, last=False):
    with h5py.File(find(rel), "r") as f:
        S = sorted([k for k in f if k.startswith("Step")], key=lambda s: int(s.split("#")[1]))
        if name == "arms_selective":     # make_fig_arms_selective.py: Step#<frame> by name, else last
            key = S[-1] if (last or "Step#%d" % frame not in f) else "Step#%d" % frame
        else:
            key = S[min(frame, len(S) - 1)]  # the other scripts index the sorted step list
        g = f[key]
        X = np.stack([g["x"][:], g["y"][:], g["z"][:]], 1) * 1e3
        part = g["part"][:].astype(int) if "part" in g else np.full(len(X), 2, int)
    return X, part


def box(X, pad):
    lo, hi = np.percentile(X, 1, 0), np.percentile(X, 99, 0)
    c, r = 0.5 * (lo + hi), 0.5 * float(np.max(hi - lo)) * (1 + pad)
    return c - r, c + r


def panel(ax, X, part, lims):
    plates = sorted(set(part[part >= 2]))
    for i, pid in enumerate(plates):
        m = part == pid
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=style.PLATE_S, c=style.PLATE,
                   linewidths=0, depthshade=False, rasterized=True, antialiased=False)
    m = part == 1
    ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=style.PROJ_S, c=style.PROJ, linewidths=0,
               depthshade=False, rasterized=True, antialiased=False)
    lo, hi = lims
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect((1, 1, 1), zoom=1.3)
    ax.view_init(elev=style.ELEV, azim=style.AZIM)
    ax.set_axis_off()


def side_panel(ax, X, part, lims):
    """Side view (x-z) for the multi-plate stacks, where an oblique camera hides the debris
    behind the upper plate; the originals drew these rows the same way."""
    for i, pid in enumerate(sorted(set(part[part >= 2]))):
        m = part == pid
        ax.scatter(X[m, 0], X[m, 2], s=style.PLATE_S, c=style.PLATE, linewidths=0, rasterized=True, antialiased=False)
    m = part == 1
    ax.scatter(X[m, 0], X[m, 2], s=style.PROJ_S, c=style.PROJ, linewidths=0, rasterized=True, antialiased=False)
    lo, hi = lims
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal"); ax.set_axis_off()


def side_box(X, pad, square=False):
    P = X[:, [0, 2]]
    lo, hi = np.percentile(P, 1, 0), np.percentile(P, 99, 0)
    if square:
        c, r = 0.5 * (lo + hi), 0.5 * float(np.max(hi - lo)) * (1 + pad)
        return c - r, c + r
    d = pad * (hi - lo)
    return lo - d, hi + d


def grid(nr, nc, w, h, left=0.0, right=1.0, top=1.0, bottom=0.0, ws=0.0, hs=0.0, side=lambda r, c: False):
    fig = plt.figure(figsize=(w, h))
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=ws, hspace=hs)
    axes = [[fig.add_subplot(nr, nc, r * nc + c + 1, projection=None if side(r, c) else "3d")
             for c in range(nc)] for r in range(nr)]
    return fig, axes


def text(ax, *a, **k):
    (ax.text2D if hasattr(ax, "text2D") else ax.text)(*a, **k)


def label_below(ax, t):
    """Per-panel tag or value, centred under the panel box (nothing is drawn inside it)."""
    text(ax, 0.5, -0.02, t, transform=ax.transAxes, ha="center", va="top", fontsize=FS)


def label_above(ax, t):
    text(ax, 0.5, 1.0, t, transform=ax.transAxes, ha="center", va="bottom", fontsize=FS)


def borders(fig, axes):
    for ax in axes:
        bb = ax.get_position()
        fig.add_artist(Rectangle((bb.x0, bb.y0), bb.width, bb.height, transform=fig.transFigure,
                                 fill=False, ec="#767676", lw=0.5))  # 4.54:1 on white, >= 0.5 pt (AAAI-27 kit)


def verdict(kew, vel, ked):
    """Outcome classes, as make_fig_arms_selective.py lines 106-115."""
    if not np.isnan(vel) and vel > 2.0:
        return "explodes"
    if not np.isnan(ked) and ked > 100.0:
        return "under-reacts"
    if (not np.isnan(vel) and vel < 0.5) or (not np.isnan(ked) and ked < -50.0):
        return "collapses"
    if not np.isnan(kew) and kew >= 8.0:
        return "shape lost"
    return "holds"


# visual-inspection override of make_fig_arms_selective.py lines 122-124
OVERRIDE = {("matchedseed", "generic", "dump_plate_2_21"): "collapses"}


def tag(source, model, case):
    fp = HERE / "data/ledgers" / f"{source}__{LEDGER[source][model]}.txt"
    pat = re.compile(rf"\| {re.escape(case)} \|.*?kew_cd=([\d.naN]+).*?vel_ratio=([\-\d.naN]+).*?ke_drift=([\+\-\d.naN]+)")
    for ln in fp.read_text().splitlines():
        m = pat.search(ln)
        if m:
            def fl(s):
                try:
                    return float(s)
                except ValueError:
                    return float("nan")
            return OVERRIDE.get((source, model, case), verdict(*map(fl, m.groups())))
    return None


def save(fig):
    """Opaque RGB PNG (no alpha channel / SMask), >= 300 dpi."""
    from PIL import Image
    fig.savefig(out, dpi=style.PNG_DPI, facecolor="white")
    Image.open(out).convert("RGB").save(out, dpi=(style.PNG_DPI, style.PNG_DPI))
    print("wrote", out)


if name == "arms_selective":
    cols = ["gt", "shield", "gns", "segnn", "generic", "angmom"]
    fig, axes = grid(3, 6, 0.72 * 7.0, 2.437, left=0.075, right=0.995, top=0.925, bottom=0.07, ws=0.05, hs=0.34,
                     side=lambda r, c: r > 0)   # multi-plate rows: side view, as the original
    for r, key in enumerate(["geom", "2plate", "mpmp"]):
        rowlab, gt, models, src, case, last = SEL[key]
        Xg, pg = load(gt, 50, last)
        lims = box(Xg, 0.22) if r == 0 else side_box(Xg, 0.22)
        for c, mk in enumerate(cols):
            ax = axes[r][c]
            X, part = (Xg, pg) if mk == "gt" else load(models[mk], 50, last)
            (panel if r == 0 else side_panel)(ax, X, part, lims)
            if mk != "gt":
                t = tag(src, mk, case)
                if t:
                    label_below(ax, t)
            if r == 0:
                label_above(ax, LABEL[mk])
            if c == 0:
                text(ax, -0.04, 0.5, rowlab, transform=ax.transAxes, rotation=90, ha="right",
                     va="center", fontsize=FS)
    borders(fig, [a for row in axes for a in row])
    save(fig)

elif name in ("rod_arms", "all_arms"):
    rod = name == "rod_arms"
    keys = ["gt", "shield", "angmom", "gns", "segnn", "hnn", "dhnn", "generic"]
    paths = dict(ROD if rod else PLATE_1_21, gt=GT_ROD if rod else GT_PLATE,
                 shield=SHIELD_ROD if rod else SHIELD_PLATE)
    frame = 25 if rod else 50
    # rod: full column width (3.31 in) at the published height, so 9 pt labels fit
    w, h = (238.5 / 72, 1.650) if rod else (6.5, 3.306)
    top, hs = (0.88, 0.24) if rod else (0.94, 0.12)
    fig, axes = grid(2, 4, w, h, top=top, ws=0.02, hs=hs)
    Xg, _ = load(paths["gt"], frame)
    lims = box(Xg, 0.12)
    for i, k in enumerate(keys):
        ax = axes[i // 4][i % 4]
        panel(ax, *load(paths[k], frame), lims)
        label_above(ax, LABEL[k])
    borders(fig, [a for row in axes for a in row])
    save(fig)

elif name == "gns_scaling":
    O1 = O
    PANELS = [  # make_fig_gns_scaling.py (camera-ready) lines 22-29; KEwCD as printed there
        ("ground truth", GT_PLATE, ""),
        ("SHIELD\n$N$=3, 65k", SHIELD_PLATE, "KEwCD 3.4%"),
        ("GNS\n$N$=3, 84k", O1 + "plate_lite3_ood_gns_match_s1/seed_1/2921166/rollouts/dump_plate_1_21_final_2921166_20260619-231755.h5part", "KEwCD 18.8%"),
        ("GNS\n$N$=10, 84k", O1 + "gns_n10_s1/seed_1/3089538/rollouts/dump_plate_1_21_final_3089538_20260624-220313.h5part", "KEwCD 7.2%"),
        ("GNS\n$N$=20, 84k", O1 + "gns_n20_s1/seed_1/3088468/rollouts/dump_plate_1_21_final_3088468_20260624-055200.h5part", "KEwCD 7.5%"),
        ("GNS-big\n$N$=20, 1.5M", O1 + "gnsbig_n20_s1/seed_1/3447312/rollouts/dump_plate_1_21_epoch_300_3447312_20260723-195226.h5part", "KEwCD 5.7%"),
    ]
    fig, axes = grid(1, 6, 6.5, 1.294, top=0.74, bottom=0.15, ws=0.04)
    Xg, _ = load(GT_PLATE, 50)
    lims = box(Xg, 0.12)
    for ax, (lab, fp, sub) in zip(axes[0], PANELS):
        panel(ax, *load(fp, 50), lims)
        label_above(ax, lab)
        if sub:
            label_below(ax, sub)
    borders(fig, axes[0])
    save(fig)

elif name == "impact_process":
    GROUPS = [("(a)", GT_PLATE, SHIELD_PLATE, [0, 10, 30]),
              ("(b)", GT_ROD, SHIELD_ROD, [0, 10, 25])]
    fig, axes = grid(2, 6, 6.5, 2.532, left=0.045, top=0.86, ws=0.02, hs=0.04,
                     side=lambda r, c: c < 3)   # plate group: side view, as the original
    for gi, (glab, gt, sh, steps) in enumerate(GROUPS):
        allX = np.concatenate([load(fp, s)[0] for fp in (gt, sh) for s in steps])
        # one box per group over both rows and all steps (as the original)
        lims = side_box(allX, 0.08, square=True) if gi == 0 else box(allX, 0.08)
        for ri, fp in enumerate((gt, sh)):
            for ci, s in enumerate(steps):
                ax = axes[ri][gi * 3 + ci]
                (side_panel if gi == 0 else panel)(ax, *load(fp, s), lims)
                if ri == 0:
                    label_above(ax, f"step {s}")
        fig.canvas.draw()
        x0 = axes[0][gi * 3].get_position().x0
        fig.text(x0, 0.985, glab, ha="left", va="top", fontsize=FS)
    for ri, lab in enumerate(("ground truth", "SHIELD")):
        text(axes[ri][0], -0.04, 0.5, lab, transform=axes[ri][0].transAxes, rotation=90,
                           ha="right", va="center", fontsize=FS)
    borders(fig, [a for row in axes for a in row])
    save(fig)
else:
    raise SystemExit(f"unknown figure {name}")
