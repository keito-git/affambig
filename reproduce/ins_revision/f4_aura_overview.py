"""
f4_aura_overview.py  (INS-D-26-9341 revision): Figure 1, overview of the AURA evaluation pipeline.

Conceptual figure: the small glyphs are schematic sketches, not experimental results.
Output: rev1_build/figures/fig_methodology_aura.pdf (the submitted figure is kept as
figures/fig_methodology_aura_submitted.pdf).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

PJ = Path(__file__).resolve().parent
OUT = PJ / "figures"

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 8, "pdf.fonttype": 42,
})
BLUE, ORANGE, GREEN, GREY = "#0F4D92", "#D9822B", "#3B7D3B", "#6B6B6B"
LBLUE, LORANGE, LGREEN, LGREY = "#E6EEF7", "#FBEBDD", "#E5F0E5", "#F2F2F2"
EMO = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def box(ax, x, y, w, h, fc="white", ec=GREY, lw=0.8, r=0.012, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(ax, p, q, c=GREY, lw=1.0, ls="-", cs="arc3"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=c, lw=lw,
                                 ls=ls, connectionstyle=cs, zorder=3, shrinkA=0, shrinkB=0))


def inset(ax, x, y, w, h):
    a = ax.inset_axes([x, y, w, h], transform=ax.transData)
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.patch.set_alpha(0)
    return a


def stacked(a, props, y0=0.0):
    for j, p in enumerate(props):
        left = 0.0
        for k, v in enumerate(p):
            a.barh(y0 + j, v, left=left, color=EMO[k], height=0.62, lw=0)
            left += v
    a.set_xlim(0, 1); a.set_ylim(-0.6, len(props) - 0.4)


def step(ax, x, y, w, h, title, sub, c, fc):
    box(ax, x, y, w, h, fc="white", ec=c, lw=0.9)
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=8, weight="bold", color="black")
    ax.text(x + w / 2, y + 0.012, sub, ha="center", va="bottom", fontsize=6.6, color="#333333", linespacing=1.05)


def main():
    fig = plt.figure(figsize=(7.2, 3.35))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    rng = np.random.default_rng(3)

    # ---------- Input ----------
    box(ax, 0.008, 0.06, 0.135, 0.88, fc=LGREY, ec=GREY, lw=0.8)
    ax.text(0.0755, 0.905, "Input", ha="center", va="center", fontsize=9.5, weight="bold")
    ax.text(0.0755, 0.845, "Annotator labels", ha="center", fontsize=7.5)
    # annotator vote grid: n annotators x instances
    a = inset(ax, 0.022, 0.58, 0.107, 0.24)
    votes = rng.choice(4, size=(4, 7), p=[0.45, 0.25, 0.2, 0.1])
    for i in range(4):
        for j in range(7):
            a.add_patch(Rectangle((j, 3 - i), 0.86, 0.86, color=EMO[votes[i, j]], lw=0))
    a.set_xlim(-0.1, 7); a.set_ylim(-0.1, 4); a.set_aspect("equal")
    ax.text(0.0755, 0.555, r"instance $i$, $n_i$ labels", ha="center", fontsize=6.5, color="#333333")
    ax.plot([0.025, 0.126], [0.505, 0.505], ls=(0, (2, 2)), color=GREY, lw=0.6)
    ax.text(0.0755, 0.465, "Model outputs", ha="center", fontsize=7.5)
    a = inset(ax, 0.03, 0.20, 0.09, 0.24)
    stacked(a, [[.55, .2, .15, .1], [.3, .4, .2, .1], [.7, .1, .1, .1]])
    ax.text(0.0755, 0.165, r"distribution $\hat{q}_i$" "\nper instance", ha="center", va="top", fontsize=6.5, color="#333333")

    # ---------- Pipeline frame ----------
    box(ax, 0.16, 0.06, 0.635, 0.88, fc="white", ec=GREY, lw=0.8)
    ax.text(0.4775, 0.095, "AURA evaluation pipeline", ha="center", va="center", fontsize=9.5, weight="bold")

    # Aggregate row
    box(ax, 0.172, 0.53, 0.611, 0.385, fc=LBLUE, ec=BLUE, lw=0.6, r=0.01)
    ax.text(0.182, 0.888, "Aggregate level: do two models differ?", ha="left", va="center", fontsize=8,
            weight="bold", color=BLUE)
    xs, w, h, y = [0.185, 0.385, 0.585], 0.185, 0.29, 0.548
    step(ax, xs[0], y, w, h, "Alignment scoring", r"$s_i = 1 - \mathrm{JSD}(p_i, \hat{q}_i)/\log 2$" "\n" r"$S^{\mathrm{shell}}$, $S^{\mathrm{JS}}$, L1, KL", BLUE, LBLUE)
    a = inset(ax, xs[0] + 0.03, y + 0.11, w - 0.06, 0.13)
    stacked(a, [[.5, .25, .15, .1], [.55, .2, .15, .1]])
    a.text(1.03, 1, r"$p_i$", va="center", fontsize=7); a.text(1.03, 0, r"$\hat{q}_i$", va="center", fontsize=7)
    step(ax, xs[1], y, w, h, "Paired comparison", "hierarchical bootstrap\nover runs and instances; Holm", BLUE, LBLUE)
    a = inset(ax, xs[1] + 0.025, y + 0.095, w - 0.05, 0.12)
    d = rng.normal(0.08, 0.17, 400)
    a.hist(d, bins=28, color=BLUE, alpha=0.35, lw=0)
    a.axvline(0, color="black", lw=0.6, ls=(0, (2, 2)))
    a.errorbar([d.mean()], [a.get_ylim()[1] * 0.85], xerr=[[0.03], [0.03]], fmt="o", ms=2.5, color=BLUE, capsize=1.5, lw=0.9)
    a.text(d.mean(), a.get_ylim()[1] * 1.0, r"$\Delta_{AB}$ [CI]", ha="center", fontsize=6.5)
    step(ax, xs[2], y, w, h, "Effect size", r"$d_{\mathrm{av}}$, $d_z$ with intervals;" "\n" "robustness across metrics", BLUE, LBLUE)
    a = inset(ax, xs[2] + 0.03, y + 0.105, w - 0.06, 0.14)
    for k, (m, e) in enumerate([(0.9, .07), (0.6, .06), (0.3, .06)]):
        a.errorbar([m], [k], xerr=[[e], [e]], fmt="s", ms=2.5, color=BLUE, capsize=1.5, lw=0.9)
    a.axvline(0, color="black", lw=0.6, ls=(0, (2, 2))); a.set_xlim(-0.1, 1.1); a.set_ylim(-0.6, 2.6)
    for x0 in xs[:2]:
        arrow(ax, (x0 + w, y + h / 2), (x0 + w + 0.015, y + h / 2), c=BLUE)

    # Instance row
    box(ax, 0.172, 0.13, 0.611, 0.385, fc=LORANGE, ec=ORANGE, lw=0.6, r=0.01)
    ax.text(0.182, 0.488, r"Instance level: can $f(p_i)$ be estimated from $n_i$ labels?", ha="left", va="center",
            fontsize=8, weight="bold", color="#9A5410")
    y = 0.148
    step(ax, xs[0], y, w, h, "Empirical-Bayes posterior", r"Dirichlet$(\mathbf{c}_i + s\mu)$;" "\n" "Gini–Simpson, entropy", ORANGE, LORANGE)
    a = inset(ax, xs[0] + 0.03, y + 0.105, w - 0.06, 0.14)
    g = np.linspace(0, 1, 200)
    for sd, al in [(0.14, 0.25), (0.07, 0.55)]:
        pdf = np.exp(-0.5 * ((g - 0.55) / sd) ** 2)
        a.fill_between(g, pdf / pdf.max(), color=ORANGE, alpha=al, lw=0)
    a.plot([0.41, 0.69], [-0.08, -0.08], color="#9A5410", lw=1.6)
    a.set_ylim(-0.15, 1.1)
    step(ax, xs[1], y, w, h, "Calibration check", "coverage against held-out\nannotators (Wilson CI)", ORANGE, LORANGE)
    a = inset(ax, xs[1] + 0.03, y + 0.105, w - 0.06, 0.14)
    cov = [0.6, 0.78, 0.9, 0.95, 0.94, 0.955]
    a.axhspan(0.93, 1.0, color=GREEN, alpha=0.18, lw=0)
    a.plot(range(6), cov, "-o", ms=2.2, color=ORANGE, lw=0.9)
    a.text(0.0, 0.965, "target 0.95", fontsize=6, ha="left", va="center", color=GREEN)
    a.set_ylim(0.5, 1.02); a.set_xlim(-0.3, 5.6)
    step(ax, xs[2], y, w, h, "Reliability check", r"$\rho(n) = 1 - E[\mathrm{Var}(f|\mathbf{c})]/\mathrm{Var}(f)$" "\nannotation budget for $\\rho \\geq 0.8$", ORANGE, LORANGE)
    a = inset(ax, xs[2] + 0.03, y + 0.105, w - 0.06, 0.14)
    nn = np.linspace(1, 100, 200)
    a.plot(np.log(nn), nn / (nn + 12), color=ORANGE, lw=1.0)
    a.axhline(0.8, color="black", lw=0.6, ls=(0, (2, 2)))
    a.text(np.log(100), 0.84, r"$\rho = 0.8$", fontsize=6, ha="right", va="bottom")
    a.set_ylim(0, 1.05)
    for x0 in xs[:2]:
        arrow(ax, (x0 + w, y + h / 2), (x0 + w + 0.015, y + h / 2), c=ORANGE)

    # input -> rows (annotations feed both levels; model outputs feed the aggregate level)
    ax.plot([0.143, 0.152], [0.70, 0.70], color=ORANGE, lw=1.0, zorder=3)
    ax.plot([0.152, 0.152], [0.70, 0.25], color=ORANGE, lw=1.0, zorder=3)
    arrow(ax, (0.152, 0.25), (xs[0], 0.25), c=ORANGE)
    arrow(ax, (0.143, 0.735), (xs[0], 0.735), c=BLUE)
    ax.plot([0.143, 0.168], [0.33, 0.33], color=BLUE, lw=1.0, ls=(0, (2, 1.5)), zorder=3)
    ax.plot([0.168, 0.168], [0.33, 0.62], color=BLUE, lw=1.0, ls=(0, (2, 1.5)), zorder=3)
    arrow(ax, (0.168, 0.62), (xs[0], 0.62), c=BLUE, ls=(0, (2, 1.5)))

    # ---------- Output ----------
    box(ax, 0.812, 0.06, 0.18, 0.88, fc=LGREY, ec=GREY, lw=0.8)
    ax.text(0.902, 0.905, "Output", ha="center", va="center", fontsize=9.5, weight="bold")
    # ranking
    a = inset(ax, 0.835, 0.68, 0.135, 0.17)
    for k, (m, e) in enumerate([(0.70, .012), (0.58, .01), (0.52, .012), (0.37, .015)]):
        a.errorbar([m], [3 - k], xerr=[[e * 3], [e * 3]], fmt="o", ms=2.5, color=BLUE, capsize=1.5, lw=0.9)
        a.text(0.20, 3 - k, "ABCD"[k], ha="left", va="center", fontsize=6.5)
    a.set_xlim(0.18, 0.78); a.set_ylim(-0.6, 3.6)
    ax.text(0.902, 0.655, "Model ranking\nwith intervals", ha="center", va="top", fontsize=7.2, linespacing=1.05)
    arrow(ax, (xs[2] + w, 0.69), (0.835, 0.76), c=BLUE)
    # budget map
    a = inset(ax, 0.845, 0.37, 0.115, 0.15)
    M = np.array([[20, 20, 50], [20, 50, 100], [50, 100, 150]])
    a.imshow(M, cmap="Oranges", vmin=0, vmax=180)
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=5.5)
    ax.text(0.902, 0.355, "Annotation budget\nmap", ha="center", va="top", fontsize=7.2, linespacing=1.05)
    arrow(ax, (xs[2] + w, 0.30), (0.845, 0.44), c=ORANGE)
    # simplex
    tri = Polygon([[0.862, 0.13], [0.942, 0.13], [0.902, 0.235]], closed=True, fc="white", ec=GREY, lw=0.8, zorder=2)
    ax.add_patch(tri)
    ax.add_patch(mpl.patches.Ellipse((0.905, 0.165), 0.03, 0.028, fc=ORANGE, alpha=0.35, ec=ORANGE, lw=0.6, zorder=3))
    ax.plot([0.905], [0.165], "o", ms=2, color="black", zorder=4)
    ax.plot([0.895], [0.175], "^", ms=2.6, color=BLUE, zorder=4)
    ax.text(0.902, 0.115, "Simplex visualization", ha="center", va="top", fontsize=7.2)
    arrow(ax, (xs[2] + w, 0.25), (0.868, 0.18), c=ORANGE, ls=(0, (2, 1.5)))

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_methodology_aura.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / "fig_methodology_aura_preview.png", dpi=220, bbox_inches="tight", pad_inches=0.01)


if __name__ == "__main__":
    main()
