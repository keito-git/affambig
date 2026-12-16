"""
f4_aura_overview.py: Figure 1 (overview of AURA).

Symbolic method diagram with (a)-(d) stage titles, math-labelled nodes, stacked modules for repetition,
orthogonal connectors only, and a legend. Notation follows Section 3 of the paper. Times New Roman.
Output: figures/fig_methodology_aura_v4.pdf (+ _preview.png). Set AURA_FIG_OUT to write elsewhere.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrow, FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(os.environ.get("AURA_FIG_OUT", Path(__file__).resolve().parent / "figures"))

mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 9, "pdf.fonttype": 42})

INK = "#262626"
GREY = "#8C8C8C"
T_AGG, T_INS = "#E2F1F0", "#FBF1E3"          # module tints
N_BLUE, N_PURP, N_SAND = "#CFE5EA", "#E2DCEE", "#F6E3C6"  # node fills
EMO = ["#8E7CC3", "#E6B455", "#A7B0B8"]       # three example classes
C_A, C_B = "#2F5D9B", "#B5483F"


class D:
    def __init__(self, ax):
        self.ax = ax

    def rrect(self, x, y, w, h, fc="white", ec=INK, lw=0.9, r=1.2, ls="-", z=2):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def stack(self, x, y, w, h, fc, labels, dx=2.5, dy=-2.5, r=1.2, front_dy=0.0):
        """Front module plus offset copies behind it; labels[k] sits in the visible strip of layer k."""
        n = len(labels) - 1
        for k in range(n, 0, -1):
            self.rrect(x + k * dx, y + k * dy, w, h, fc=fc, ec=GREY, lw=0.7, r=r, z=1)
        self.rrect(x, y, w, h, fc=fc, ec=INK, lw=0.9, r=r, z=2)
        for k, lab in enumerate(labels):
            if k == 0:   # front layer: inside its lower-right corner
                self.ax.text(x + w - 1.2, y + h - 0.9 + front_dy, lab, ha="right", va="top", fontsize=6.4, zorder=6)
            else:        # back layers: centred in the strip that shows below the layer in front
                self.ax.text(x + w + k * dx - 1.4, y + k * dy + dx / 2 - 0.05, lab, ha="right", va="center",
                             fontsize=6.0, zorder=6)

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

    def path(self, pts, c=INK, lw=0.9, ls="-", ms=7, z=3):
        """Orthogonal connector: every segment must be horizontal or vertical; arrow head on the last one."""
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            assert abs(x0 - x1) < 1e-9 or abs(y0 - y1) < 1e-9, f"non-orthogonal segment {pts}"
        if len(pts) > 2:
            xs, ys = zip(*pts[:-1])
            self.ax.plot(xs, ys, color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="butt",
                         solid_joinstyle="miter")
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw,
                                          ls=ls, zorder=z, shrinkA=0, shrinkB=0))

    def block(self, x, y, dx=4.2):
        self.ax.add_patch(FancyArrow(x, y, dx, 0, width=2.2, head_width=4.6, head_length=2.2,
                                     length_includes_head=True, fc="#D6D6D6", ec="#6E6E6E", lw=0.8, zorder=3))

    def vblock(self, x, y, w, h, text, fc="white", fs=8.6):
        self.rrect(x, y, w, h, fc=fc, ec=INK, lw=0.9, r=1.4, z=3)
        self.ax.text(x + w / 2, y + h / 2, text, rotation=90, ha="center", va="center", fontsize=fs, zorder=4,
                     linespacing=1.05)

    def t(self, x, y, s, **kw):
        kw.setdefault("ha", "center"); kw.setdefault("va", "center"); kw.setdefault("fontsize", 9)
        self.ax.text(x, y, s, zorder=6, **kw)

    def grid(self, x0, y0, cols, rows_, fills, ec=INK, s=1.6):
        k = 0
        for r_ in range(rows_):
            for c_ in range(cols):
                f = fills[k % len(fills)]; k += 1
                self.ax.add_patch(plt.Rectangle((x0 + c_ * s, y0 - r_ * s), s * 0.86, s * 0.86, fc=f, ec=ec,
                                                lw=0.4, zorder=4))


def main():
    W, H = 7.0, 3.75
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    XM, YM = 140.0, 140.0 * H / W
    ax.set_xlim(0, XM); ax.set_ylim(0, YM); ax.set_aspect("equal"); ax.axis("off")
    d = D(ax)
    bold = dict(fontsize=10, weight="bold")

    # ------------------------------------------------------------------ (a) annotations
    d.t(14.0, 71.5, "(a) Multi-Annotator\nLabels", **bold, linespacing=1.0)
    d.rrect(3.0, 17.0, 22.0, 50.0, fc="none", ec=GREY, lw=0.9, r=1.6, ls=(0, (4, 3)), z=1)
    d.t(19.5, 64.3, r"$\boldsymbol{r}_i$", fontsize=9.5)
    rows = [(58.0, "1", [0.6, 0.2, 0.2]), (47.5, "2", [0.2, 0.6, 0.2]), (37.0, "3", [0.4, 0.2, 0.4]),
            (22.5, "N", [0.8, 0.0, 0.2])]
    for y, k, p in rows:
        d.rrect(5.0, y - 3.6, 8.0, 7.2, fc=N_SAND, ec=INK, lw=0.9, r=0.6)
        ax.plot([5.0, 13.0], [y, y], color=INK, lw=0.7, zorder=3)
        d.t(9.0, y + 1.8, rf"$\boldsymbol{{x}}_{{{k}}}$", fontsize=9)
        d.t(9.0, y - 1.8, rf"$\boldsymbol{{c}}_{{{k}}}$", fontsize=9)
        d.path([(13.0, y), (17.0, y)])
        d.vec(19.5, y, p)
    d.t(9.0, 30.2, r"$\vdots$", fontsize=11); d.t(19.5, 30.2, r"$\vdots$", fontsize=11)

    # legend
    lx, ly = 4.0, 13.0
    ax.add_patch(Circle((lx + 1.4, ly), 1.4, fc=N_BLUE, ec=INK, lw=0.8, zorder=4))
    d.t(lx + 4.0, ly, "per-instance quantity", ha="left", fontsize=8)
    d.vec(lx + 1.4, ly - 6.2, [0.9, 0.4, 0.1], r=0.7, gap=1.6)
    d.t(lx + 4.0, ly - 6.2, "label distribution", ha="left", fontsize=8)
    d.path([(lx, ly - 11.6), (lx + 3.0, ly - 11.6)], ls=(0, (3, 2)))
    d.t(lx + 4.0, ly - 11.6, "held-out comparison", ha="left", fontsize=8)

    d.block(26.6, 52.0); d.block(26.6, 18.0)

    # ------------------------------------------------------------------ (b) aggregate level
    bx, by, bw, bh = 33.0, 41.5, 66.0, 26.0
    d.t(bx + bw / 2, 71.5, "(b) Aggregate-Level Model Comparison", **bold)
    d.stack(bx, by, bw, bh, fc=T_AGG, labels=[r"$b = 1$", r"$b = 2$", r"$b = B$"])
    d.t(bx + bw / 2, 65.2, r"Hierarchical bootstrap replicate $b$", fontsize=8.4)
    yA, yB, yM = 58.0, 48.0, 53.0
    # model outputs
    d.t(36.3, yA, r"$\hat{\boldsymbol{p}}^{A}_i$", fontsize=9, color=C_A)
    d.t(36.3, yB, r"$\hat{\boldsymbol{p}}^{B}_i$", fontsize=9, color=C_B)
    d.vec(40.4, yA, [0.6, 0.25, 0.15], ec=C_A)
    d.vec(40.4, yB, [0.15, 0.25, 0.6], ec=C_B)
    # resampling block
    d.vblock(45.0, 43.6, 6.8, 19.6, "Resample Runs,\nthen Instances", fs=8.2)
    d.path([(41.85, yA), (45.0, yA)]); d.path([(41.85, yB), (45.0, yB)])
    # alignment block
    d.vblock(55.6, 43.6, 7.6, 19.6, "", fs=8.4)
    d.t(58.0, 53.4, "Shell Alignment", rotation=90, fontsize=8.4)
    d.t(61.2, 53.4, r"$S^{\mathrm{shell}}_i$", rotation=90, fontsize=8.4)
    d.path([(51.8, yA), (55.6, yA)]); d.path([(51.8, yB), (55.6, yB)])
    # per-instance scores
    d.node(67.0, yA, r"$s^{A}_i$", fc=N_BLUE); d.node(67.0, yB, r"$s^{B}_i$", fc=N_PURP)
    d.path([(63.2, yA), (64.9, yA)]); d.path([(63.2, yB), (64.9, yB)])
    # paired difference (elbow connectors into the minus node)
    xm = 74.5
    ax.add_patch(Circle((xm, yM), 1.4, fc="white", ec=INK, lw=0.9, zorder=4))
    ax.plot([xm - 0.8, xm + 0.8], [yM, yM], color=INK, lw=0.9, zorder=5)
    d.path([(69.1, yA), (xm, yA), (xm, yM + 1.4)])
    d.path([(69.1, yB), (xm, yB), (xm, yM - 1.4)])
    # mean over instances
    d.node(91.0, yM, r"$\Delta^{(b)}_{AB}$", fc=N_SAND, r=3.0, fs=9)
    d.path([(xm + 1.4, yM), (88.0, yM)])
    d.t(81.9, yM + 1.7, r"mean over $i$", fontsize=7.6)

    # ------------------------------------------------------------------ (c) instance level
    cx, cy, cw, ch = 33.0, 6.0, 66.0, 24.8
    d.t(cx + cw / 2, 33.4, "(c) Instance-Level Ambiguity Estimation", **bold)
    d.stack(cx, cy, cw, ch, fc=T_INS, labels=[r"$n = 3$", r"$n = 5$", r"$n = 100$"], front_dy=0.45)
    # split of the labels of one instance
    d.t(39.5, 28.4, "split labels", fontsize=8)
    d.grid(35.6, 25.7, 5, 1, [EMO[0], EMO[0], EMO[1], EMO[0], EMO[2]])
    d.t(39.5, 22.7, r"$\boldsymbol{c}_i$ ($n$ labels)", fontsize=8.2)
    d.grid(35.6, 17.6, 5, 2, ["white"], ec=GREY)
    d.t(39.5, 12.6, "reference\n" + r"labels ($M_i$)", fontsize=8.0, linespacing=1.0)
    # posterior block
    d.vblock(47.5, 11.0, 6.8, 18.0, "Empirical-Bayes\nDirichlet Posterior", fs=8.0)
    d.path([(43.6, 26.3), (47.5, 26.3)])
    # simplex glyph
    ys = 17.0
    tri = np.array([[57.4, 12.6], [66.4, 12.6], [61.9, 12.6 + 9 * np.sqrt(3) / 2]])
    ax.add_patch(Polygon(tri, closed=True, fc="white", ec=INK, lw=0.9, zorder=4))
    for sc, a_ in ((1.0, 0.22), (0.55, 0.5)):
        ax.add_patch(Ellipse((62.2, 17.3), 4.4 * sc, 3.2 * sc, angle=20, fc="#C98A3D", alpha=a_, ec="none",
                             zorder=5))
    ax.plot([62.1], [17.6], "o", ms=2.4, color=INK, zorder=6)
    d.path([(54.3, ys), (59.3, ys)])
    # ambiguity functional
    xf = 71.6
    d.node(xf, ys, r"$f(\boldsymbol{p}_i)$", fc=N_SAND, r=3.0, fs=8.6)
    d.path([(64.6, ys), (xf - 3.0, ys)])
    # 95% interval and coverage check against the disjoint-pool target
    d.rrect(76.2, ys - 2.5, 12.4, 5.0, fc="white", ec=INK, lw=0.9, r=0.8, z=4)
    d.t(82.4, ys, "95% interval", fontsize=7.6)
    d.path([(xf + 3.0, ys), (76.2, ys)])
    xe = 92.0
    ax.add_patch(Circle((xe, ys), 1.4, fc="white", ec=INK, lw=0.9, zorder=4))
    d.t(xe, ys - 0.1, r"$\in$", fontsize=9)
    d.path([(88.6, ys), (xe - 1.4, ys)])
    d.rrect(86.0, 7.2, 12.0, 5.6, fc=N_PURP, ec=INK, lw=0.9, r=0.8, z=4)
    d.t(xe, 10.0, "disjoint-pool\ntarget", fontsize=7.6, linespacing=1.0)
    d.path([(xe, 12.8), (xe, ys - 1.4)], ls=(0, (3, 2)))
    d.path([(43.6, 16.8), (45.3, 16.8), (45.3, 9.0), (86.0, 9.0)], ls=(0, (3, 2)), c=GREY)
    # reliability
    d.rrect(78.4, 23.4, 17.6, 5.0, fc="white", ec=INK, lw=0.9, r=0.8, z=4)
    d.t(87.2, 25.9, r"Reliability $\rho_f(n)$", fontsize=8.4)
    d.path([(xf, ys + 3.0), (xf, 25.9), (78.4, 25.9)])

    # ------------------------------------------------------------------ (d) outputs
    d.block(104.6, 54.5, dx=4.2); d.block(104.6, 18.0, dx=4.2)
    d.t(124.8, 71.5, "(d) Evaluation\nOutputs", **bold, linespacing=1.0)
    d.rrect(109.8, 6.0, 30.0, 61.5, fc="none", ec=GREY, lw=0.9, r=1.6, ls=(0, (4, 3)), z=1)
    outs = [(60.0, r"$\Delta_{AB}$ [95% CI]", "paired difference", N_BLUE),
            (49.5, r"Holm-adjusted $p$,  $d_{\mathrm{av}}$", "decision and effect size", N_BLUE),
            (25.0, r"min coverage $\geq 0.93$", "calibration", N_SAND),
            (14.5, r"$\rho_f(n) \geq 0.80$", "smallest annotation budget", N_SAND)]
    for y, s1, s2, fc in outs:
        d.rrect(111.6, y - 3.9, 26.4, 7.8, fc=fc, ec=INK, lw=0.9, r=0.8, z=3)
        d.t(124.8, y + 1.4, s1, fontsize=8.8)
        d.t(124.8, y - 2.0, s2, fontsize=7.4, style="italic")
    d.t(117.6, 37.6, r"$\vdots$", fontsize=13)
    d.t(119.6, 37.2, "all model pairs", fontsize=8, ha="left")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_methodology_aura_v4.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fig_methodology_aura_preview.png", dpi=240, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
