"""
f4_aura_overview.py  (INS-D-26-9341 revision): Figure 1, overview of AURA.

Style follows the lab reference figures (conventional method-figure layout) and
topconf-paper-figure-gallery method figures: symbolic diagram with (a)-(d) stage titles, math-labelled
nodes, stacked modules for repetition, grey block arrows, a legend, Times New Roman.
No data plots inside the diagram.
Output: rev1_build/figures/fig_methodology_aura.pdf (+ _preview.png).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrow, FancyArrowPatch, FancyBboxPatch, Polygon, Ellipse

PJ = Path(__file__).resolve().parent
OUT = PJ / "figures"

mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 9, "pdf.fonttype": 42})

INK = "#262626"
GREY = "#8C8C8C"
T_AGG, T_INS = "#E2F1F0", "#FBF1E3"          # module tints
N_BLUE, N_PURP, N_SAND = "#CFE5EA", "#E2DCEE", "#F6E3C6"  # node fills
EMO = ["#8E7CC3", "#E6B455", "#A7B0B8"]       # surprise, joy, neutral
C_A, C_B = "#2F5D9B", "#B5483F"


class D:
    def __init__(self, ax):
        self.ax = ax

    def rrect(self, x, y, w, h, fc="white", ec=INK, lw=0.9, r=1.2, ls="-", z=2):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def stack(self, x, y, w, h, fc, n=2, dx=1.9, dy=-1.9, r=1.2, labels=None):
        for k in range(n, 0, -1):
            self.rrect(x + k * dx, y + k * dy, w, h, fc=fc, ec=GREY, lw=0.7, r=r, z=1)
        self.rrect(x, y, w, h, fc=fc, ec=INK, lw=0.9, r=r, z=2)
        if labels:
            for kk, lab in enumerate(labels):
                self.ax.text(x + w + kk * dx - 0.6, y + kk * dy + (0.35 if kk == 0 else 0.15), lab,
                             ha="right", va="bottom", fontsize=6.6, zorder=6)

    def node(self, x, y, lab, fc=N_BLUE, r=2.1, fs=9.5):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=INK, lw=0.9, zorder=4))
        self.ax.text(x, y - 0.1, lab, ha="center", va="center", fontsize=fs, zorder=5)

    def vec(self, x, y, probs, ec=INK, r=0.95, gap=2.15):
        """Distribution glyph: K stacked circles inside a capsule, fill strength = probability."""
        k = len(probs)
        self.rrect(x - 1.45, y - gap * (k - 1) / 2 - 1.45, 2.9, gap * (k - 1) + 2.9, fc="white", ec=ec, lw=0.9,
                   r=1.45, z=3)
        for j, p in enumerate(probs):
            self.ax.add_patch(Circle((x, y + gap * (k - 1) / 2 - j * gap), r, fc=EMO[j], alpha=0.25 + 0.75 * p,
                                     ec=INK, lw=0.5, zorder=4))

    def arr(self, p, q, c=INK, lw=0.9, ls="-", cs="arc3", ms=7, z=3):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls,
                                          connectionstyle=cs, zorder=z, shrinkA=0, shrinkB=0))

    def block(self, x, y, dx=4.2):
        self.ax.add_patch(FancyArrow(x, y, dx, 0, width=2.2, head_width=4.6, head_length=2.2,
                                     length_includes_head=True, fc="#D6D6D6", ec="#6E6E6E", lw=0.8, zorder=3))

    def vblock(self, x, y, w, h, text, fc, fs=8.8):
        self.rrect(x, y, w, h, fc=fc, ec=INK, lw=0.9, r=1.4, z=3)
        self.ax.text(x + w / 2, y + h / 2, text, rotation=90, ha="center", va="center", fontsize=fs, zorder=4,
                     linespacing=1.0)

    def t(self, x, y, s, **kw):
        kw.setdefault("ha", "center"); kw.setdefault("va", "center"); kw.setdefault("fontsize", 9)
        self.ax.text(x, y, s, zorder=6, **kw)


def main():
    W, H = 7.0, 3.75
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    XM, YM = 140.0, 140.0 * H / W
    ax.set_xlim(0, XM); ax.set_ylim(0, YM); ax.set_aspect("equal"); ax.axis("off")
    d = D(ax)
    bold = dict(fontsize=10, weight="bold")

    # ------------------------------------------------------------------ (a)
    d.t(13.5, 71.5, "(a) Multi-Annotator\nLabels", **bold, linespacing=1.0)
    d.rrect(2.5, 17.0, 22.0, 49.5, fc="none", ec=GREY, lw=0.9, r=1.6, ls=(0, (4, 3)), z=1)
    rows = [(60.0, "1", [0.6, 0.2, 0.2]), (49.0, "2", [0.2, 0.6, 0.2]), (38.0, "3", [0.4, 0.2, 0.4]),
            (22.5, "N", [0.8, 0.0, 0.2])]
    for y, k, p in rows:
        d.rrect(4.5, y - 3.6, 8.0, 7.2, fc=N_SAND, ec=INK, lw=0.9, r=0.6)
        ax.plot([4.5, 12.5], [y, y], color=INK, lw=0.7, zorder=3)
        d.t(8.5, y + 1.8, rf"$\boldsymbol{{x}}_{{{k}}}$", fontsize=9)
        d.t(8.5, y - 1.8, rf"$\boldsymbol{{c}}_{{{k}}}$", fontsize=9)
        d.arr((12.5, y), (16.6, y))
        d.vec(19.0, y, p)
    d.t(8.5, 31.0, r"$\vdots$", fontsize=11); d.t(19.0, 31.0, r"$\vdots$", fontsize=11)
    d.t(19.0, 67.5 - 0.0, r"$\hat{\boldsymbol{p}}_i$", fontsize=9.5)

    # legend
    lx, ly = 3.5, 13.0
    ax.add_patch(Circle((lx + 1.4, ly), 1.4, fc=N_BLUE, ec=INK, lw=0.8, zorder=4))
    d.t(lx + 4.0, ly, "per-instance quantity", ha="left", fontsize=8)
    d.vec(lx + 1.4, ly - 6.2, [0.9, 0.4, 0.1], r=0.7, gap=1.6)
    d.t(lx + 4.0, ly - 6.2, "label distribution", ha="left", fontsize=8)
    d.arr((lx, ly - 11.6), (lx + 3.0, ly - 11.6), ls=(0, (3, 2)))
    d.t(lx + 4.0, ly - 11.6, "held-out comparison", ha="left", fontsize=8)

    d.block(26.0, 52.0); d.block(26.0, 27.0)

    # ------------------------------------------------------------------ (b) aggregate level
    d.t(64.0, 71.5, "(b) Aggregate-Level Model Comparison", **bold)
    bx, by, bw, bh = 32.0, 40.0, 66.0, 27.5
    d.stack(bx, by, bw, bh, fc=T_AGG, n=2, labels=[r"$b = B$", r"$b = 2$", r"$b = 1$"])
    # model outputs
    d.t(37.8, 62.6, "model\noutputs", fontsize=8, linespacing=0.95)
    d.vec(35.6, 53.0, [0.6, 0.25, 0.15], ec=C_A); d.t(35.6, 46.0, r"$\hat{\boldsymbol{q}}^{A}_i$", fontsize=9, color=C_A)
    d.vec(40.0, 53.0, [0.15, 0.25, 0.6], ec=C_B); d.t(40.0, 46.0, r"$\hat{\boldsymbol{q}}^{B}_i$", fontsize=9, color=C_B)
    # alignment block
    d.vblock(44.5, 43.5, 6.0, 20.5, "JS Alignment", fc="white")
    d.arr((41.6, 53.0), (44.5, 53.0))
    d.node(56.0, 58.0, r"$s^{A}_i$", fc=N_BLUE); d.node(56.0, 48.0, r"$s^{B}_i$", fc=N_PURP)
    d.arr((50.5, 58.0), (53.9, 58.0)); d.arr((50.5, 48.0), (53.9, 48.0))
    # paired difference
    ax.add_patch(Circle((63.0, 53.0), 1.3, fc="white", ec=INK, lw=0.9, zorder=4))
    ax.plot([62.2, 63.8], [53.0, 53.0], color=INK, lw=0.9, zorder=5)
    d.arr((58.0, 57.2), (61.9, 53.8), cs="arc3,rad=-0.15"); d.arr((58.0, 48.8), (61.9, 52.2), cs="arc3,rad=0.15")
    d.node(69.5, 53.0, r"$\Delta_i$", fc=N_BLUE)
    d.arr((64.3, 53.0), (67.4, 53.0))
    # resampling block
    d.vblock(74.5, 43.5, 6.0, 20.5, "Resample Runs,\nthen Instances", fc="white", fs=8.2)
    d.arr((71.6, 53.0), (74.5, 53.0))
    # mean node
    d.node(86.5, 53.0, r"$\bar{\Delta}^{(b)}$", fc=N_SAND, r=2.5, fs=9)
    d.arr((80.5, 53.0), (84.0, 53.0))
    d.t(33.5, 42.2, "Hierarchical Bootstrap over Runs and Instances", fontsize=8.4, ha="left")
    d.t(91.5, 61.5, r"$N$ instances", fontsize=7.4, ha="right")

    # ------------------------------------------------------------------ (c) instance level
    d.t(64.0, 33.7, "(c) Instance-Level Ambiguity Estimation", **bold)
    cx, cy, cw, ch = 32.0, 6.5, 66.0, 24.9
    d.stack(cx, cy, cw, ch, fc=T_INS, n=2, labels=[r"$n = 100$", r"$n = 5$", r"$n = 3$"])
    # split annotations: estimation and held-out grids
    def grid(x0, y0, cols, rows_, fills, ec=INK, s=1.5):
        k = 0
        for r_ in range(rows_):
            for c_ in range(cols):
                f = fills[k % len(fills)]; k += 1
                ax.add_patch(plt.Rectangle((x0 + c_ * s, y0 - r_ * s), s * 0.86, s * 0.86, fc=f, ec=ec, lw=0.4,
                                           zorder=4))
    grid(34.2, 24.8, 5, 1, [EMO[0], EMO[0], EMO[1], EMO[0], EMO[2]])
    d.t(37.9, 21.8, r"$\boldsymbol{c}^{\mathrm{est}}_i$ ($n_i$)", fontsize=8.2)
    grid(34.2, 16.2, 5, 3, ["white"], ec=GREY)
    d.t(37.9, 28.0, "split labels", fontsize=8)
    d.t(37.9, 10.9, r"$\boldsymbol{c}^{\mathrm{out}}_i$ (held out)", fontsize=8.0)
    # posterior block
    d.vblock(45.0, 10.8, 6.0, 18.8, "EB Dirichlet\nPosterior", fc="white", fs=8.4)
    d.arr((42.0, 25.4), (45.0, 22.5))
    # simplex glyph
    tri = np.array([[54.5, 13.5], [63.5, 13.5], [59.0, 13.5 + 9 * np.sqrt(3) / 2]])
    ax.add_patch(Polygon(tri, closed=True, fc="white", ec=INK, lw=0.9, zorder=4))
    for sc, a_ in ((1.0, 0.22), (0.55, 0.5)):
        ax.add_patch(Ellipse((59.4, 18.6), 4.6 * sc, 3.4 * sc, angle=20, fc="#C98A3D", alpha=a_, ec="none", zorder=5))
    ax.plot([59.3], [18.9], "o", ms=2.4, color=INK, zorder=6)
    d.arr((51.0, 19.5), (54.6, 19.5))
    # functional + interval node
    d.node(69.0, 25.0, r"$f(\cdot)$", fc=N_SAND)
    d.arr((61.8, 20.5), (66.9, 24.2), cs="arc3,rad=-0.1")
    d.rrect(65.0, 14.2, 8.0, 5.0, fc="white", ec=INK, lw=0.9, r=0.8, z=4)
    d.t(69.0, 16.7, r"$[\ell_i, u_i]$", fontsize=9)
    d.arr((69.0, 22.9), (69.0, 19.2))
    # coverage comparison with held-out value
    ax.add_patch(Circle((78.5, 16.7), 1.4, fc="white", ec=INK, lw=0.9, zorder=4))
    d.t(78.5, 16.6, r"$\in$", fontsize=9)
    d.arr((73.0, 16.7), (77.1, 16.7))
    d.node(78.5, 9.4, r"$\tilde{f}_i$", fc=N_PURP, r=2.0, fs=9)
    d.arr((78.5, 11.4), (78.5, 15.3), ls=(0, (3, 2)))
    d.arr((37.9, 9.3), (76.5, 9.0), ls=(0, (3, 2)), cs="arc3,rad=0.0", c=GREY)
    # reliability block
    d.vblock(83.0, 10.8, 6.0, 18.8, r"Reliability $\rho(n)$", fc="white", fs=8.6)
    d.arr((79.9, 16.7), (83.0, 16.7))
    d.arr((71.1, 25.0), (83.0, 25.0))

    # ------------------------------------------------------------------ (d) outputs
    d.block(101.5, 53.0, dx=4.6); d.block(101.5, 19.5, dx=4.6)
    d.t(124.0, 71.5, "(d) Evaluation\nOutputs", **bold, linespacing=1.0)
    d.rrect(108.0, 6.0, 30.5, 61.0, fc="none", ec=GREY, lw=0.9, r=1.6, ls=(0, (4, 3)), z=1)
    outs = [(60.0, r"$\Delta_{AB}$ [95% CI]", "paired difference", N_BLUE),
            (50.0, r"$p_{\mathrm{Holm}}$,  $d_{\mathrm{av}}$ [CI]", "decision and effect size", N_BLUE),
            (26.5, r"coverage $\geq 0.93$", "calibration", N_SAND),
            (16.5, r"$n^{*}$:  $\rho(n^{*}) \geq 0.8$", "annotation budget", N_SAND)]
    for y, s1, s2, fc in outs:
        d.rrect(110.0, y - 3.8, 26.5, 7.6, fc=fc, ec=INK, lw=0.9, r=0.8, z=3)
        d.t(123.25, y + 1.3, s1, fontsize=9)
        d.t(123.25, y - 2.0, s2, fontsize=7.4, style="italic")
    d.t(123.25, 39.0, r"$\vdots$  all model pairs", fontsize=8)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_methodology_aura.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fig_methodology_aura_preview.png", dpi=240, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
