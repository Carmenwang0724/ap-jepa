"""
Three publication-quality CONCEPT figures for the paper (schematics, not data plots):

  fig_rotation.pdf  -- the rotation barrier: why a single coordinate can't read a
                       single factor under the identity predictor, but can under diagonal.
  fig_roadmap.pdf   -- the 2x2 failure-mode map (wrong frame x wrong function) and the
                       two fixes (diagonal predictor; full Gaussianity).
  fig_hermite.pdf   -- the He2 spoiler: a harmonic of the slow factor is slower than the
                       true second factor (slowness ladder) + the sharp threshold rho1^2=rho2.

Style: STIX (Times-like, bundled with matplotlib so always available) + a restrained,
colour-blind-safe palette consistent with the paper's Fig.1 (blue = baseline/limited,
red = our fix). Vector PDF for LaTeX + PNG for inspection.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.colors import LinearSegmentedColormap

FIGDIR = str(REPO_ROOT / "figs")
os.makedirs(FIGDIR, exist_ok=True)

# ----- palette (colour-blind safe; consistent with paper Fig.1) -----
BLUE   = "#4477AA"   # identity / baseline / true sources
RED    = "#CC3311"   # diagonal / our fix
GREEN  = "#2E8B57"   # "solved" state
ORANGE = "#EE7733"   # He2 spoiler (intruder / caution)
INK    = "#1a1a1a"
INK2   = "#55534f"
MUTED  = "#8a8880"
GRID   = "#e2e1da"
PANEL  = "#fbfbf9"

BLUES = LinearSegmentedColormap.from_list("paperblues", ["#f2f6fb", "#c5d8ee", "#7fa8d4", "#3c6fb0", "#1d3f6b"])

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.edgecolor": INK,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
})


# =====================================================================
# FIGURE 1 : the rotation barrier (readability of a single coordinate)
# =====================================================================
def fig_rotation():
    fig = plt.figure(figsize=(7.0, 3.5))

    def frame_glyph(ax, angles, color, tight):
        ax.set_aspect("equal"); ax.set_xlim(-1.18, 1.18); ax.set_ylim(-1.18, 1.18)
        ax.axis("off")
        for (dx, dy) in [(1, 0), (0, 1)]:
            ax.annotate("", xy=(dx, dy), xytext=(-dx, -dy),
                        arrowprops=dict(arrowstyle="-", color=GRID, lw=1.3))
        ax.text(1.14, 0.02, r"$z_1$", color=MUTED, fontsize=8, va="center", ha="left")
        ax.text(0.02, 1.12, r"$z_2$", color=MUTED, fontsize=8, va="bottom", ha="center")
        ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=0.8, color=GRID, zorder=0))
        for a in angles:
            r = np.deg2rad(a)
            ax.annotate("", xy=(np.cos(r), np.sin(r)), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8,
                                        alpha=0.92 if tight else 0.40, mutation_scale=11))

    def heat(ax, M, r2, accent, readable):
        ax.imshow(M, cmap=BLUES, vmin=0, vmax=1, aspect="equal")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels([r"$z_1$", r"$z_2$"], fontsize=8.5)
        ax.set_yticklabels([r"$h_1$", r"$h_2$"], fontsize=8.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(r"$|\mathrm{corr}(h_i, z_j)|$", fontsize=8.2, color=INK2, pad=3)
        for i in range(2):
            for j in range(2):
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.8,
                        color="white" if v > 0.55 else INK)
        tag = ("readable  " + r"$\checkmark$") if readable else ("smeared  " + r"$\times$")
        ax.text(0.5, -0.46, tag + "  |  " + rf"single-coord $R^2={r2:.2f}$",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.6, color=accent)

    # column headers (bold title + subtitle) placed in figure space
    heads = [
        (0.285, "Identity predictor  (LeJEPA)", r"recovered up to an $\it{arbitrary\ rotation}$",
         "the frame differs every run"),
        (0.775, "Diagonal predictor  (ours)", r"recovered up to a $\it{signed\ permutation}$",
         "the axes are pinned every run"),
    ]
    for x, t, s1, s2 in heads:
        fig.text(x, 0.885, t, ha="center", fontsize=9.8, fontweight="bold", color=INK)
        fig.text(x, 0.828, s1, ha="center", fontsize=8.3, color=INK2)
        fig.text(x, 0.775, s2, ha="center", fontsize=8.3, color=INK2)

    # glyph row
    axL = fig.add_axes([0.11, 0.40, 0.33, 0.34]); frame_glyph(axL, [8, 24, 41, 58, 74], BLUE, False)
    axR = fig.add_axes([0.58, 0.40, 0.33, 0.34]); frame_glyph(axR, [-2, 2], RED, True)
    # heatmap row
    axLh = fig.add_axes([0.205, 0.12, 0.145, 0.20])
    heat(axLh, np.array([[0.889, 0.458], [0.458, 0.889]]), 0.79, BLUE, readable=False)
    axRh = fig.add_axes([0.675, 0.12, 0.145, 0.20])
    heat(axRh, np.array([[0.96, 0.10], [0.10, 0.95]]), 0.92, RED, readable=True)

    # subtle vertical divider between the two cards
    fig.add_artist(plt.Line2D([0.5, 0.5], [0.06, 0.80], color=GRID, lw=0.9))
    fig.suptitle("Can one coordinate read one factor?", x=0.51, y=0.965,
                 fontsize=11, fontweight="bold", color=INK)
    _save(fig, "fig_rotation")


# =====================================================================
# FIGURE 2 : the 2x2 failure-mode roadmap
# =====================================================================
def fig_roadmap():
    fig, ax = plt.subplots(figsize=(6.7, 4.7))
    ax.set_xlim(0, 10.4); ax.set_ylim(0, 10.2); ax.axis("off")

    def cell(x, y, w, h, face, edge, title, body):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.16",
                     linewidth=1.5, edgecolor=edge, facecolor=face, zorder=1))
        ax.text(x + w / 2, y + h - 0.55, title, ha="center", va="top",
                fontsize=9.9, fontweight="bold", color=INK, zorder=2)
        ax.text(x + w / 2, y + h - 1.42, body, ha="center", va="top",
                fontsize=8.2, color=INK2, zorder=2, linespacing=1.35)

    # geometry: generous gaps so the fix-arrows live cleanly between cells
    x0, x1 = 1.75, 6.35
    y0, y1 = 1.35, 6.05
    w = h = 3.4
    gx_mid = (x0 + w + x1) / 2      # centre of the vertical gap between columns
    gy_mid = (y0 + h + y1) / 2      # centre of the horizontal gap between rows

    cell(x1, y0, w, h, "#f4ecea", "#d3b7b0",
         "Rotated  +  He$_2$", "worst case:\nwrong frame and\nwrong function")
    cell(x0, y0, w, h, "#fdeee9", RED,
         "Rotated frame", "rotation barrier (§4)\nfactors smeared across\nall coordinates")
    cell(x1, y1, w, h, "#fdf1e7", ORANGE,
         "He$_2$ spoiler", "dangerous regime (§5)\nright frame, but a\nharmonic beats $z_2$")
    cell(x0, y1, w, h, "#e9f5ee", GREEN,
         "Readable factors  " + r"$\checkmark$", "axis-aligned AND\ntrue linear sources\n= full recovery")

    # ---- side (frame) axis: labels centred on their rows ----
    ax.text(x0 - 0.55, y1 + h / 2, "axis-\naligned", ha="right", va="center", fontsize=8.8,
            color=INK, linespacing=1.1, fontweight="bold")
    ax.text(x0 - 0.55, y0 + h / 2, "rotated", ha="right", va="center", fontsize=8.8,
            color=INK, fontweight="bold")
    ax.annotate("", xy=(x0 - 1.02, y1 + h), xytext=(x0 - 1.02, y0),
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.0))
    ax.text(x0 - 1.42, gy_mid, "which frame?", rotation=90, ha="center",
            va="center", fontsize=9.4, color=INK, fontweight="bold")

    # ---- bottom (function) axis ----
    ax.text(x0 + w / 2, y0 - 0.62, "true source $z_j$", ha="center", va="top", fontsize=8.8,
            color=INK, fontweight="bold")
    ax.text(x1 + w / 2, y0 - 0.62, "harmonic He$_2(z_1)$", ha="center", va="top", fontsize=8.8,
            color=INK, fontweight="bold")
    ax.annotate("", xy=(x1 + w, y0 - 0.9), xytext=(x0, y0 - 0.9),
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.0))
    ax.text((x0 + x1 + w) / 2, y0 - 1.34, "which function does each coordinate encode?",
            ha="center", va="top", fontsize=9.4, color=INK, fontweight="bold")

    # ---- the two fixes, as arrows sitting in the gaps ----
    ax.annotate("", xy=(x0 + w / 2, y1 - 0.04), xytext=(x0 + w / 2, y0 + h + 0.04),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.6, mutation_scale=17), zorder=5)
    ax.text(x0 + w / 2 + 0.28, gy_mid, "diagonal\npredictor\n(Thm 1)", ha="left", va="center",
            fontsize=8.0, color=RED, fontweight="bold", linespacing=1.12, zorder=6)

    ax.annotate("", xy=(x0 + w + 0.04, y1 + h / 2), xytext=(x1 - 0.04, y1 + h / 2),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.6, mutation_scale=17), zorder=5)
    ax.text(gx_mid, y1 + h / 2 + 0.30, "full\nGaussianity\n(SIGReg §5)", ha="center", va="bottom",
            fontsize=8.0, color=RED, fontweight="bold", linespacing=1.12, zorder=6)

    fig.suptitle("Two things can go wrong; two fixes put them right", x=0.55, y=0.975,
                 fontsize=11, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.015, right=0.99, top=0.93, bottom=0.01)
    _save(fig, "fig_roadmap")


# =====================================================================
# FIGURE 3 : the He2 spoiler (slowness ladder + threshold)
# =====================================================================
def fig_hermite():
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.0, 3.05), gridspec_kw=dict(
        width_ratios=[1.02, 1.0], wspace=0.34, left=0.085, right=0.975, top=0.82, bottom=0.16))
    rho1, rho2 = 0.9, 0.6

    # ---- (a) slowness ladder in the dangerous regime ----
    modes = [(r"$z_1$" + "\n(true, deg 1)", 1 - rho1, BLUE),
             (r"He$_2(z_1)$" + "\n(harmonic, deg 2)", 1 - rho1**2, ORANGE),
             (r"$z_2$" + "\n(true, deg 1)", 1 - rho2, BLUE)]
    xs = [0, 1, 2]
    cutoff = (1 - rho1**2 + 1 - rho2) / 2  # between He2 and z2
    axL.axhspan(-0.02, cutoff, color="#eef1f6", zorder=0)
    axL.axhline(cutoff, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    axL.text(-0.42, cutoff + 0.012, "top-2 slowest = selected", ha="left", va="bottom",
             fontsize=7.5, color=INK2)
    for x, (lab, mu, col) in zip(xs, modes):
        axL.plot([x, x], [0, mu], color=col, lw=2.4, zorder=2, solid_capstyle="round")
        axL.scatter([x], [mu], s=100, color=col, zorder=3, edgecolor="white", linewidth=1.2)
        dx = -0.16 if x == 2 else 0.0                 # z2's value label to the left
        ha = "right" if x == 2 else "center"
        axL.annotate(rf"$\mu={mu:.2f}$", (x, mu), textcoords="offset points",
                     xytext=(dx * 60, 9), ha=ha, fontsize=8.2, color=col, fontweight="bold")
    # z2 is bumped OUT of the top-2 — callout to the upper right of its marker
    axL.annotate(r"true $z_2$ bumped out", xy=(2, 1 - rho2), xytext=(1.28, 0.485),
                 fontsize=7.6, color=BLUE, style="italic", va="center", ha="center",
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0, shrinkA=2, shrinkB=4))
    axL.set_xticks(xs)
    axL.set_xticklabels([m[0] for m in modes], fontsize=8.0, linespacing=1.15)
    axL.set_ylim(0, 0.54); axL.set_xlim(-0.5, 2.5)
    axL.set_ylabel(r"slowness  $\mu = 1-\rho^{\,k}$", fontsize=9)
    axL.spines[["top", "right"]].set_visible(False)
    axL.tick_params(length=0, axis="x")
    axL.set_title(r"(a) the harmonic cuts in line  ($\rho_1{=}0.9,\ \rho_2{=}0.6$)",
                  fontsize=9.0, pad=6)

    # ---- (b) the sharp threshold rho1^2 = rho2 ----
    r1 = np.linspace(0.5, 0.99, 300)
    mu_he2 = 1 - r1**2
    mu_z2 = (1 - rho2) * np.ones_like(r1)
    thr = np.sqrt(rho2)
    axR.fill_between(r1, 0, 0.6, where=(r1 >= thr), color=ORANGE, alpha=0.09, zorder=0)
    axR.plot(r1, mu_he2, color=ORANGE, lw=2.2, label=r"He$_2(z_1)$:  $\mu=1-\rho_1^2$")
    axR.plot(r1, mu_z2, color=BLUE, lw=2.2, ls="--", label=r"$z_2$:  $\mu=1-\rho_2$")
    axR.axvline(thr, color=MUTED, lw=1.0, ls=(0, (4, 3)))
    axR.scatter([thr], [1 - rho2], s=55, color=INK, zorder=5)
    axR.text(thr - 0.012, 0.585, r"$\rho_1^2=\rho_2$", ha="right", va="top", fontsize=8.6,
             color=INK)
    axR.text(0.88, 0.075, "dangerous:\nHe$_2$ slower\nthan $z_2$", ha="center", va="bottom",
             fontsize=7.5, color=ORANGE, linespacing=1.12, fontweight="bold")
    axR.text(0.585, 0.50, "safe", ha="center", fontsize=8.4, color=GREEN, fontweight="bold")
    axR.set_xlim(0.5, 0.99); axR.set_ylim(0, 0.6)
    axR.set_xlabel(r"slow-factor autocorrelation  $\rho_1$", fontsize=9)
    axR.set_ylabel(r"slowness  $\mu$", fontsize=9)
    axR.spines[["top", "right"]].set_visible(False)
    axR.legend(frameon=False, fontsize=7.7, loc="upper right", handlelength=1.6,
               bbox_to_anchor=(1.02, 1.03))
    axR.set_title("(b) a sharp threshold", fontsize=9.0, pad=6)

    fig.suptitle(r"When a harmonic of the slow factor outranks the true second factor",
                 x=0.53, y=0.975, fontsize=10.6, fontweight="bold", color=INK)
    _save(fig, "fig_hermite")


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


if __name__ == "__main__":
    fig_rotation()
    fig_roadmap()
    fig_hermite()
    print("-> all concept figures in", FIGDIR)
