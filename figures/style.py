"""Shared look for every chart in the paper.

Import it, call ``use()``, make the figure with ``figure()`` at final size, save with ``save()``.
Sizes are final print sizes: include the PDF at its natural width, never rescaled.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Final widths in inches (AAAI two-column: column 3.3 in, page 7.0 in).
COL = 3.3
FULL = 7.0

# One colour per model, the same in every figure. SHIELD keeps the paper's teal, darkened to
# 4.77:1 on white (AAAI-27 kit: every mark colour >= 4.5:1); the sign-flipped twin and the point-cloud
# projectile are dark red (13.0:1), so teal vs dark red also differ in greyscale (grey 90 vs 45
# of 255; 2.7:1 between them) and the closed/open, plate/projectile splits read without colour.
# GNS green and GENERIC plum were re-solved (dataviz validator) to clear 4.5:1 and
# normal-vision dE >= 15 against every other model colour. Colour-blind separation is not
# guaranteed at this contrast, hence the per-model line style and marker (SERIES below).
C = {
    "shield":   "#007F8A",  # teal (identity colour), 4.77:1
    "gns":      "#2D8810",  # green, 4.53:1
    "segnn":    "#8A5AC2",  # purple, 4.86:1
    "hnn":      "#A3203F",  # wine: conservative HNN, 7.41:1
    "dhnn":     "#8C601A",  # brown: dissipative HNN, 5.52:1
    "generic":  "#7C1986",  # plum: GENERIC, 8.97:1
    "angmom":   "#3C6FD0",  # blue: SHIELD + exact angular momentum (central forces), 4.80:1
    "signflip": "#5C1A12",  # dark red: momentum off (sign-flipped exchange), 13.0:1
    "gt":       "#1A1A1A",  # ground truth
}
FS = 9.04          # figure text size: 9.04 TeX pt = 9.00 bp (kit: >= 9 pt)
INK = "#1A1A1A"    # text, axes
MUTED = "#6B6B6B"  # secondary text, reference lines (5.33:1)
LINK = "#767676"   # per-seed links (4.54:1)

# Every model colour is >= 4.5:1 on white, so the hues cannot all be told apart in greyscale
# (grey levels 26-116 of 255). Each model therefore also has its own line style and marker,
# used wherever several models share a plot: (linestyle, marker).
SERIES = {
    "gt":       ("-", "o"),
    "shield":   ("-", "s"),
    "angmom":   (":", "^"),
    "gns":      ((0, (6, 2)), "D"),
    "segnn":    ((0, (6, 2, 1, 2)), "v"),
    "generic":  ((0, (1, 1.5)), "x"),
    "hnn":      ((0, (3, 1.5)), "+"),
    "dhnn":     ((0, (3, 1.5, 1, 1.5, 1, 1.5)), "*"),
}

# Text is set by LaTeX with the paper's fonts (newtx, loaded over mathptmx), so the PDFs
# embed Type 1 fonts: no Type 3, no CID/Identity-H (AAAI-27 kit). Needs latex on PATH (and the
# type1cm package, which matplotlib loads). In labels write % as \%.
RC = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Times"],          # -> \usepackage{mathptmx}
    "font.sans-serif": ["Helvetica"],  # -> helvet (unused; avoids the cm-super default)
    "font.monospace": ["Courier"],     # -> courier (unused; same reason)
    # the paper's fonts, over mathptmx; math sub/superscripts kept at 9 pt (kit: every glyph >= 9 pt)
    "text.latex.preamble": r"\usepackage{newtxtext}\usepackage{newtxmath}\DeclareMathSizes{9.04}{9.04}{9.04}{9.04}",
    "font.size": 8,             # body text at final size
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.6,      # thin axes
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 0,
    "ytick.minor.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "lines.markeredgewidth": 0.6,  # marker outlines >= 0.5 pt, never hairlines (AAAI-27 kit)
    "patch.linewidth": 0,
    "savefig.dpi": 600,
    "savefig.pad_inches": 0.02,
}


def use(main=False):
    """main=True: main-paper figure, every text >= 9 pt at final size (AAAI-27 kit)."""
    plt.rcParams.update(RC)
    if main:
        # 9.04 so LaTeX's 9.04 TeX pt prints at >= 9.00 PostScript pt (9 TeX pt is 8.97 bp)
        plt.rcParams.update({k: 9.04 for k in ("font.size", "axes.labelsize", "axes.titlesize",
                                            "xtick.labelsize", "ytick.labelsize", "legend.fontsize")})


def figure(width, height, nrows=1, ncols=1, **kw):
    """Figure at exact final size; constrained layout keeps the page width fixed."""
    return plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", **kw)


def save(fig, path):
    """Save at the exact figsize (no tight bbox), so the PDF is the final print size."""
    fig.savefig(path)


# ---- point-cloud panels (all particle figures share these) ----
PLATE = C["shield"]                          # plates teal (every layer), opaque
PROJ = C["signflip"]                         # projectiles dark red, opaque
PLATE_S, PROJ_S = 0.6, 1.1                   # marker area (pt^2) at final print size (~ the published
                                             # main-paper panels: 1.1 pt^2 drawn at 7 in, shown at 0.72)
ELEV, AZIM = 16, -72                         # one camera for every 3D panel
PNG_DPI = 500
