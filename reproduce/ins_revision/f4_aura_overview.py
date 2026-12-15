"""
f4_aura_overview.py  (INS-D-26-9341 revision): Figure 1, overview of AURA.

Redesign following top-venue method figures (topconf-paper-figure-gallery): one running example
flows through numbered stages, each stage shows a concrete, labelled object.
All plotted values are schematic (illustrative), not experimental results.
Output: rev1_build/figures/fig_methodology_aura.pdf (+ _preview.png).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from scipy.stats import gaussian_kde

PJ = Path(__file__).resolve().parent
OUT = PJ / "figures"

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 9, "pdf.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8.5,
})

# palette (figures4papers-style, muted)
EMO = {"surprise": "#7E5AA6", "joy": "#E3A33B", "neutral": "#8C96A0"}
MA, MB = "#1F5A99", "#C0504D"          # model A / model B
AGG, INS = "#1F5A99", "#2E7D6B"        # stage accents
TXT, GRID = "#222222", "#BBBBBB"
TINT_A, TINT_I, TINT_0 = "#EEF3F9", "#EDF5F2", "#F6F6F6"


def rbox(ax, x, y, w, h, fc, ec, lw=0.7, ls="-", r=0.012, z=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, transform=ax.transAxes))


def badge(ax, x, y, k, c):
    ax.add_patch(Circle((x, y), 0.0135, transform=ax.transAxes, fc=c, ec="none", zorder=5))
    ax.text(x, y - 0.001, str(k), transform=ax.transAxes, ha="center", va="center", color="white",
            fontsize=8, weight="bold", zorder=6)


def arrow(ax, p, q, c="#555555", lw=1.1, cs="arc3", ms=8):
    ax.add_patch(FancyArrowPatch(p, q, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=ms,
                                 color=c, lw=lw, connectionstyle=cs, zorder=4, shrinkA=0, shrinkB=0))


def pill(ax, x, y, text, c, w=0.062, h=0.034, fs=7.3):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.016",
                                fc=c, ec="none", transform=ax.transAxes, zorder=3))
    ax.text(x + w / 2, y - 0.001, text, transform=ax.transAxes, ha="center", va="center", fontsize=fs,
            color="white", zorder=4)


def sub(fig, rect):
    a = fig.add_axes(rect)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    return a


def bare(fig, rect):
    a = fig.add_axes(rect)
    a.axis("off")
    return a


def to_xy(p):
    """Barycentric (surprise, joy, neutral) -> Cartesian; surprise at the top."""
    p = np.atleast_2d(p)
    x = p[:, 2] + 0.5 * p[:, 0]
    y = np.sqrt(3) / 2 * p[:, 0]
    return x, y


def main():
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=(6.6, 3.95))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    classes = ["surprise", "joy", "neutral"]
    short = ["sur.", "joy", "neu."]

    # ======================= (1) annotated instance =======================
    X0, X1 = 0.006, 0.212
    rbox(ax, X0, 0.02, X1 - X0, 0.96, TINT_0, "#9A9A9A", lw=0.7)
    badge(ax, X0 + 0.022, 0.948, 1, "#555555")
    ax.text(X0 + 0.04, 0.948, "Annotated instance", ha="left", va="center", fontsize=9, weight="bold")
    rbox(ax, X0 + 0.012, 0.815, X1 - X0 - 0.024, 0.095, "white", "#9A9A9A", lw=0.6, r=0.008, z=1)
    ax.text((X0 + X1) / 2, 0.862, "“Wow, I did not see\nthat coming.”", ha="center", va="center",
            fontsize=8, style="italic", zorder=2, linespacing=1.1)
    labs = ["surprise", "surprise", "joy", "surprise", "neutral"]
    ax.text((X0 + X1) / 2, 0.775, r"five annotators ($n_i = 5$)", ha="center", va="center", fontsize=7.6, color="#444444")
    for k, lab in enumerate(labs):
        yy = 0.735 - k * 0.039
        ax.text(X0 + 0.04, yy, f"$a_{k + 1}$", ha="left", va="center", fontsize=7.6)
        pill(ax, X0 + 0.07, yy, lab, EMO[lab], w=0.08)
    arrow(ax, ((X0 + X1) / 2, 0.53), ((X0 + X1) / 2, 0.49), lw=0.9, ms=6)
    a = sub(fig, [X0 + 0.05, 0.27, 0.12, 0.17])
    a.bar(range(3), np.array([3, 1, 1]) / 5, color=[EMO[c] for c in classes], width=0.68)
    for k, v in enumerate([3, 1, 1]):
        a.text(k, v / 5 + 0.02, f"{v}/5", ha="center", va="bottom", fontsize=6.6)
    a.set_xticks(range(3)); a.set_xticklabels(short, fontsize=6.8)
    a.set_yticks([0, 0.5]); a.set_ylim(0, 0.8)
    a.set_title(r"vote share $\hat{p}_i$", fontsize=7.8, pad=2)
    ax.text((X0 + X1) / 2, 0.13, "The reference is the\ndistribution of annotator\nlabels, not one gold label.",
            ha="center", va="center", fontsize=7.2, color="#444444", linespacing=1.12)

    # ======================= (2) aggregate level =======================
    AX0, AX1, AY0, AY1 = 0.226, 0.994, 0.525, 0.98
    rbox(ax, AX0, AY0, AX1 - AX0, AY1 - AY0, TINT_A, AGG, lw=0.8)
    badge(ax, AX0 + 0.02, AY1 - 0.032, 2, AGG)
    ax.text(AX0 + 0.038, AY1 - 0.032, "Aggregate level: does model A align better with the annotators than model B?",
            ha="left", va="center", fontsize=8.8, weight="bold", color=AGG)
    yb, hb = AY0 + 0.085, 0.235
    # (a) model outputs
    for j, (q, nm, c) in enumerate([([0.55, 0.25, 0.20], "A", MA), ([0.20, 0.25, 0.55], "B", MB)]):
        a = sub(fig, [AX0 + 0.03 + j * 0.075, yb, 0.06, hb])
        a.bar(range(3), q, color=[EMO[cl] for cl in classes], width=0.7, edgecolor=c, lw=1.0)
        a.set_xticks(range(3)); a.set_xticklabels(short, fontsize=6.2, rotation=90)
        a.set_ylim(0, 0.62); a.set_yticks([0, 0.5] if j == 0 else []); a.tick_params(axis="y", labelsize=6.5)
        if j == 1:
            a.spines["left"].set_visible(False)
        a.set_title(rf"$\hat{{q}}_i^{{\,{nm}}}$", fontsize=8.5, pad=2, color=c)
    ax.text(AX0 + 0.098, yb + hb + 0.06, "model outputs", ha="center", va="center", fontsize=7.6)
    # (b) per-instance alignment
    a = sub(fig, [AX0 + 0.245, yb, 0.10, hb])
    n = 14
    sa = np.clip(rng.normal(0.74, 0.10, n), 0.4, 0.98)
    sb = np.clip(sa - rng.normal(0.09, 0.07, n), 0.25, 0.98)
    for u, v in zip(sa, sb):
        a.plot([0, 1], [u, v], color="#A9B4C0", lw=0.6, zorder=1)
    a.scatter(np.zeros(n), sa, s=8, color=MA, zorder=2, lw=0)
    a.scatter(np.ones(n), sb, s=8, color=MB, zorder=2, lw=0)
    a.set_xlim(-0.4, 1.4); a.set_xticks([0, 1]); a.set_xticklabels(["A", "B"], fontsize=7.5)
    a.set_ylim(0.2, 1.02); a.set_yticks([0.3, 0.6, 0.9]); a.tick_params(axis="y", labelsize=6.5)
    ax.text(AX0 + 0.29, yb + hb + 0.06, "per-instance alignment", ha="center", va="center", fontsize=7.6)
    ax.text(AX0 + 0.29, yb + hb + 0.025, r"$s_i = 1 - \mathrm{JSD}(\hat{p}_i, \hat{q}_i)/\log 2$", ha="center",
            va="center", fontsize=7.3)
    # (c) bootstrap of the paired difference
    a = sub(fig, [AX0 + 0.40, yb, 0.135, hb])
    boot = rng.normal(0.075, 0.017, 5000)
    a.hist(boot, bins=40, color=AGG, alpha=0.30, lw=0)
    lo, hi = np.percentile(boot, [2.5, 97.5]); top = a.get_ylim()[1]
    a.plot([lo, hi], [top * 0.92] * 2, color=AGG, lw=1.6, solid_capstyle="butt")
    a.plot([boot.mean()], [top * 0.92], "o", ms=3.4, color=AGG)
    a.axvline(0, color=TXT, lw=0.7, ls=(0, (3, 2)))
    a.set_xlim(-0.03, 0.14); a.set_ylim(0, top * 1.05); a.set_yticks([])
    a.spines["left"].set_visible(False); a.set_xticks([0, 0.1]); a.tick_params(axis="x", labelsize=6.8)
    a.set_xlabel(r"paired difference $\Delta_{AB}$", labelpad=1, fontsize=7.4)
    a.text(hi + 0.003, top * 0.92, "95%\nCI", va="center", ha="left", fontsize=6.4, color=AGG, linespacing=0.9)
    ax.text(AX0 + 0.4675, yb + hb + 0.06, "hierarchical bootstrap", ha="center", va="center", fontsize=7.6)
    ax.text(AX0 + 0.4675, yb + hb + 0.025, "runs, then instances; Holm", ha="center", va="center", fontsize=7.0,
            color="#444444")
    # (d) effect sizes across metrics
    a = sub(fig, [AX0 + 0.62, yb, 0.13, hb])
    mets = [r"$S^{\mathrm{shell}}$", r"$S^{\mathrm{JS}}$", "L1", "KL"]
    for k, e in enumerate([0.62, 0.58, 0.55, 0.47]):
        a.plot([e - 0.07, e + 0.07], [3 - k] * 2, color=AGG, lw=1.2)
        a.plot([e], [3 - k], "s", ms=3.0, color=AGG)
    a.axvline(0, color=TXT, lw=0.7, ls=(0, (3, 2)))
    a.set_yticks(range(4)); a.set_yticklabels(mets[::-1], fontsize=7)
    a.set_xlim(-0.08, 0.85); a.set_ylim(-0.6, 3.6); a.set_xticks([0, 0.4, 0.8]); a.tick_params(axis="x", labelsize=6.8)
    a.set_xlabel(r"effect size $d_{\mathrm{av}}$", labelpad=1, fontsize=7.4)
    ax.text(AX0 + 0.685, yb + hb + 0.06, "effect size with interval", ha="center", va="center", fontsize=7.6)
    ax.text(AX0 + 0.685, yb + hb + 0.025, "four alignment metrics", ha="center", va="center", fontsize=7.0,
            color="#444444")
    for x0 in (AX0 + 0.176, AX0 + 0.352, AX0 + 0.55):
        arrow(ax, (x0, yb + hb / 2), (x0 + 0.028, yb + hb / 2), c=AGG)

    # ======================= (3) instance level =======================
    IX0, IX1, IY0, IY1 = 0.226, 0.994, 0.02, 0.505
    rbox(ax, IX0, IY0, IX1 - IX0, IY1 - IY0, TINT_I, INS, lw=0.8)
    badge(ax, IX0 + 0.02, IY1 - 0.032, 3, INS)
    ax.text(IX0 + 0.038, IY1 - 0.032, r"Instance level: can the ambiguity $f(p_i)$ of one instance be estimated from $n_i$ labels?",
            ha="left", va="center", fontsize=8.8, weight="bold", color=INS)
    yb, hb = IY0 + 0.135, 0.215
    # (a) split annotations
    a = bare(fig, [IX0 + 0.02, yb - 0.02, 0.13, hb + 0.04])
    a.set_xlim(0, 5); a.set_ylim(0, 5)
    est_l = ["surprise", "surprise", "joy", "surprise", "neutral"]
    a.scatter(np.arange(5) + 0.5, [4.3] * 5, s=46, c=[EMO[l] for l in est_l], lw=0)
    held = rng.choice(classes, size=15, p=[0.55, 0.25, 0.20])
    for k, lab in enumerate(held):
        r_, c_ = divmod(k, 5)
        a.scatter([c_ + 0.5], [2.2 - r_ * 0.95], s=34, facecolor="white", edgecolor=EMO[lab], lw=1.1)
    a.text(2.5, 3.35, r"estimation sample ($n_i$)", ha="center", va="center", fontsize=7)
    a.text(2.5, -0.35, "held-out annotators", ha="center", va="center", fontsize=7)
    a.plot([0.1, 4.9], [2.95, 2.95], color="#9A9A9A", lw=0.5, ls=(0, (2, 2)))
    ax.text(IX0 + 0.085, yb + hb + 0.06, "split annotations", ha="center", va="center", fontsize=7.6)
    # (b) Dirichlet posterior on the simplex
    a = bare(fig, [IX0 + 0.19, yb - 0.035, 0.15, hb + 0.06])
    a.set_aspect("equal")
    tri = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    for t in (0.25, 0.5, 0.75):
        for p0, p1 in (([t, 1 - t, 0], [t, 0, 1 - t]), ([0, t, 1 - t], [1 - t, t, 0]), ([1 - t, 0, t], [0, 1 - t, t])):
            xa, ya = to_xy(p0); xb, yb2 = to_xy(p1)
            a.plot([xa[0], xb[0]], [ya[0], yb2[0]], color="#E2E2E2", lw=0.4, zorder=0)
    a.add_patch(Polygon(tri, closed=True, fc="none", ec="#777777", lw=0.7, zorder=1))
    alpha = np.array([3, 1, 1]) + 2.0 * np.ones(3) / 3
    smp = rng.dirichlet(alpha, 6000)
    sx, sy = to_xy(smp)
    kde = gaussian_kde(np.vstack([sx, sy]), bw_method=0.22)
    gx, gy = np.meshgrid(np.linspace(0, 1, 180), np.linspace(0, 0.87, 160))
    zz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    inside = (gy <= np.sqrt(3) * gx) & (gy <= np.sqrt(3) * (1 - gx))
    zz = np.where(inside, zz, np.nan)
    dens = np.sort(kde(np.vstack([sx, sy])))[::-1]
    l90, l50 = dens[int(0.9 * len(dens))], dens[int(0.5 * len(dens))]
    a.contourf(gx, gy, zz, levels=[l90, l50], colors=[INS], alpha=0.18, zorder=2)
    a.contourf(gx, gy, zz, levels=[l50, np.nanmax(zz)], colors=[INS], alpha=0.42, zorder=2)
    vx, vy = to_xy([0.6, 0.2, 0.2]); a.plot(vx, vy, "o", ms=3.2, color=TXT, zorder=5)
    px, py = to_xy([0.47, 0.31, 0.22]); a.plot(px, py, "*", ms=7, color="#D9822B", mec="white", mew=0.4, zorder=6)
    a.text(0.5, 0.90, "surprise", ha="center", va="bottom", fontsize=7, color=EMO["surprise"])
    a.text(-0.03, -0.04, "joy", ha="right", va="top", fontsize=7, color=EMO["joy"])
    a.text(1.03, -0.04, "neutral", ha="left", va="top", fontsize=7, color=EMO["neutral"])
    a.set_xlim(-0.14, 1.14); a.set_ylim(-0.14, 1.0)
    ax.text(IX0 + 0.265, yb + hb + 0.06, "empirical-Bayes Dirichlet posterior", ha="center", va="center", fontsize=7.6)
    # (c) posterior of the Gini-Simpson index
    a = sub(fig, [IX0 + 0.40, yb, 0.135, hb])
    gs = 1 - (smp ** 2).sum(1)
    g = np.linspace(0, 0.72, 300); d = gaussian_kde(gs)(g)
    lo, hi = np.percentile(gs, [2.5, 97.5]); m = (g >= lo) & (g <= hi)
    a.fill_between(g, d, color=INS, alpha=0.15, lw=0)
    a.fill_between(g[m], d[m], color=INS, alpha=0.42, lw=0)
    a.plot(g, d, color=INS, lw=0.9)
    hv = 1 - ((np.array([8, 4, 3]) / 15) ** 2).sum()
    a.axvline(hv, color="#D9822B", lw=1.2)
    a.text(hv - 0.015, d.max() * 1.02, "held-out", ha="right", va="bottom", fontsize=6.6, color="#B5651D")
    a.set_yticks([]); a.spines["left"].set_visible(False)
    a.set_xlim(0, 0.72); a.set_ylim(0, d.max() * 1.18); a.set_xticks([0, 0.3, 0.6]); a.tick_params(axis="x", labelsize=6.8)
    a.set_xlabel(r"Gini–Simpson index $f$", labelpad=1, fontsize=7.4)
    ax.text(IX0 + 0.4675, yb + hb + 0.06, "calibration check", ha="center", va="center", fontsize=7.6)
    ax.text(IX0 + 0.4675, yb + hb + 0.025, "does the 95% interval cover it?", ha="center", va="center", fontsize=7.0,
            color="#444444")
    # (d) reliability vs budget
    a = sub(fig, [IX0 + 0.615, yb, 0.135, hb])
    nn = np.logspace(np.log10(2), np.log10(200), 200); rho = nn / (nn + 6.0)
    a.plot(nn, rho, color=INS, lw=1.2)
    a.axhline(0.8, color=TXT, lw=0.7, ls=(0, (3, 2)))
    a.plot([5], [5 / 11], "o", ms=3.4, color=INS)
    a.annotate(r"$n_i = 5$", (5, 5 / 11), xytext=(9, 0.1), fontsize=6.8, color="#333333",
               arrowprops=dict(arrowstyle="-", lw=0.5, color="#666666"))
    a.plot([24, 24], [0, 0.8], color="#D9822B", lw=1.0, ls=(0, (2, 1.5)))
    a.text(28, 0.56, r"$n^{*}$", fontsize=7.6, color="#B5651D", va="bottom")
    a.set_xscale("log"); a.set_xlim(2, 200); a.set_ylim(0, 1.02)
    a.set_xticks([3, 10, 30, 100]); a.set_xticklabels(["3", "10", "30", "100"]); a.minorticks_off()
    a.tick_params(labelsize=6.8)
    a.set_yticks([0, 0.4, 0.8]); a.yaxis.set_label_text("")
    a.set_xlabel(r"labels per instance $n$", labelpad=1, fontsize=7.4)
    ax.text(IX0 + 0.6825, yb + hb + 0.06, r"reliability check ($\rho$)", ha="center", va="center", fontsize=7.6)
    ax.text(IX0 + 0.6825, yb + hb + 0.025, r"budget $n^{*}$ for $\rho \geq 0.8$", ha="center", va="center",
            fontsize=7.0, color="#444444")
    for x0 in (IX0 + 0.155, IX0 + 0.345, IX0 + 0.548):
        arrow(ax, (x0, yb + hb / 2), (x0 + 0.028, yb + hb / 2), c=INS)
    # legend strip
    ly = IY0 + 0.028
    ax.plot([IX0 + 0.17], [ly], "o", ms=3.2, color=TXT)
    ax.text(IX0 + 0.18, ly, r"vote share $\hat{p}_i$", va="center", fontsize=7)
    ax.plot([IX0 + 0.32], [ly], "*", ms=7, color="#D9822B", mec="white", mew=0.4)
    ax.text(IX0 + 0.332, ly, r"population $p_i$ / held-out value", va="center", fontsize=7)
    ax.add_patch(FancyBboxPatch((IX0 + 0.54, ly - 0.011), 0.02, 0.022, boxstyle="square,pad=0",
                                fc=INS, alpha=0.42, ec="none", transform=ax.transAxes))
    ax.text(IX0 + 0.567, ly, "posterior region / 95% interval", va="center", fontsize=7)

    # ---- links from stage 1 ----
    arrow(ax, (X1, 0.70), (AX0, 0.70), c=AGG, lw=1.3)
    arrow(ax, (X1, 0.35), (IX0, 0.35), c=INS, lw=1.3)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_methodology_aura.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / "fig_methodology_aura_preview.png", dpi=240, bbox_inches="tight", pad_inches=0.01)


if __name__ == "__main__":
    main()
