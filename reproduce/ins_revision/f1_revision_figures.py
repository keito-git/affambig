"""
f1_revision_figures.py  (INS-D-26-9341 revision figures)

Style follows the figures4papers house style (semantic palette, top/right spines off,
frameless legends, compact analytic panels at 15-16 pt) with the lab rule of Times New Roman.
All numbers are read from data/processed/rev1/*.csv.

  fig_rev_estimators.pdf   coverage and width of six interval estimators (synthetic, n = 5)
  fig_rev_reference.pdf    coverage on real data by target and interval type
  fig_rev_reliability.pdf  instance-level reliability rho(n), synthetic and real
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PJ = Path(".")
D = PJ / "data/processed/rev1"
FIG = PJ / "figures"

PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_3": "#8BCF8B",
           "red_strong": "#B64342", "red_2": "#E9A6A1", "teal": "#42949E", "violet": "#9A4D8E",
           "neutral": "#767676", "dark": "#272727"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 15,
    "axes.linewidth": 1.6, "axes.spines.right": False, "axes.spines.top": False,
    "legend.frameon": False, "lines.linewidth": 2.2, "lines.markersize": 6,
})
EST = {  # estimator -> (label, colour, marker)
    "indep_beta": ("Independent Beta", PALETTE["red_strong"], "o"),
    "dir_jeffreys": ("Dirichlet, Jeffreys", PALETTE["teal"], "s"),
    "dir_perks": ("Dirichlet, Perks", PALETTE["violet"], "D"),
    "dir_eb": ("Dirichlet, empirical Bayes", PALETTE["blue_main"], "^"),
    "boot_plugin": ("Bootstrap, plug-in", PALETTE["neutral"], "v"),
    "boot_bc": ("Bootstrap, bias-corrected", PALETTE["green_3"], "P"),
}


def wilson(p, n, z=1.959964):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def log_ticks(ax, ticks):
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])


def ref_lines(ax):
    ax.axhline(0.95, color=PALETTE["dark"], lw=1.2, ls="--")
    ax.axhline(0.93, color=PALETTE["neutral"], lw=1.2, ls=":")


def fig_estimators():
    d = pd.read_csv(D / "e1_estimator_comparison_raw.csv")
    g = d.groupby(["conc", "K", "n", "estimator"], as_index=False).agg(
        cov_gini=("cov_gini", "mean"), cov_entropy=("cov_entropy", "mean"),
        width_gini=("width_gini", "mean"), n_inst=("n_inst", "sum"))
    g["cov_min"] = g[["cov_gini", "cov_entropy"]].min(axis=1)
    g = g[g.n == 5]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, conc, title in ((axes[0], 0.3, "(a) Coverage, peaked ($\\mathrm{conc}=0.3$)"),
                            (axes[1], 1.0, "(b) Coverage, flat ($\\mathrm{conc}=1.0$)")):
        for e, (lab, col, mk) in EST.items():
            s = g[(g.conc == conc) & (g.estimator == e)].sort_values("K")
            lo, hi = wilson(s.cov_min.values, s.n_inst.values)
            ax.plot(s.K, s.cov_min, color=col, marker=mk, label=lab)
            ax.fill_between(s.K, lo, hi, color=col, alpha=0.15, lw=0)
        ref_lines(ax)
        log_ticks(ax, [2, 3, 5, 10, 28])
        ax.set_ylim(-0.02, 1.02); ax.set_xlabel("Label granularity $K$"); ax.set_ylabel("Coverage (min of GS, $H$)")
        ax.set_title(title, fontsize=15)
    ax = axes[2]
    for e, (lab, col, mk) in EST.items():
        s = g[(g.conc == 1.0) & (g.estimator == e)].sort_values("K")
        ax.plot(s.K, s.width_gini / (1 - 1 / s.K), color=col, marker=mk, label=lab)
    log_ticks(ax, [2, 3, 5, 10, 28])
    ax.set_xlabel("Label granularity $K$"); ax.set_ylabel("Width / range of GS")
    ax.set_title("(c) Interval width, flat ($\\mathrm{conc}=1.0$)", fontsize=15)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "fig_rev_estimators.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_reference():
    s = pd.read_csv(D / "e3_reference_pool_summary.csv")
    s = s[s.source != "synthetic"]
    w = s.pivot_table(index=["source", "n_sub", "estimator", "target", "interval"], columns="functional",
                      values=["coverage", "total"]).reset_index()
    w["cov_min"] = np.minimum(w[("coverage", "gini")], w[("coverage", "entropy")])
    w["tot"] = w[("total", "gini")]
    cases = [("overlap", "credible", "Overlapping pool, credible interval", "--"),
             ("disjoint", "credible", "Disjoint pool, credible", ":"),
             ("disjoint", "predictive", "Disjoint pool, posterior predictive", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, src, title in ((axes[0], "ChaosNLI", "(a) ChaosNLI ($K=3$, 100 annotators)"),
                           (axes[1], "CREMA-D", "(b) CREMA-D audio ($K=6$, 9.2 annotators)")):
        for e in ("indep_beta", "dir_eb"):
            lab, col, mk = EST[e]
            for tgt, itv, clab, ls in cases:
                x = w[(w.source == src) & (w.estimator == e) & (w.target == tgt) & (w.interval == itv)].sort_values("n_sub")
                if x.empty:
                    continue
                lo, hi = wilson(x.cov_min.values, x.tot.values)
                ax.plot(x.n_sub, x.cov_min, color=col, ls=ls, marker=mk)
                ax.fill_between(x.n_sub, lo, hi, color=col, alpha=0.12, lw=0)
        ref_lines(ax)
        ax.set_xlabel("Annotations used for estimation $n$"); ax.set_ylabel("Coverage (min of GS, $H$)")
        ax.set_title(title, fontsize=15)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=EST[e][1], marker=EST[e][2], label=EST[e][0]) for e in ("indep_beta", "dir_eb")]
    h2 = [Line2D([], [], color=PALETTE["dark"], ls=ls, label=clab) for _, _, clab, ls in cases]
    fig.legend(handles=h1, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.13), fontsize=12)
    fig.legend(handles=h2, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.21), fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig_rev_reference.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_reliability():
    s = pd.read_csv(D / "e5_reliability_synthetic.csv")
    r = pd.read_csv(D / "e5_reliability_real.csv")
    s = s[s.functional == "gini"].groupby(["conc", "K", "n"], as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    cols = {3: PALETTE["blue_main"], 6: PALETTE["teal"], 10: PALETTE["violet"], 28: PALETTE["red_strong"]}
    ax = axes[0]
    for K, col in cols.items():
        x = s[(s.conc == 0.3) & (s.K == K)].sort_values("n")
        ax.plot(x.n, x.rho_true, color=col, marker="o", label=f"$K={K}$")
        ax.fill_between(x.n, x.rho_true_lo, x.rho_true_hi, color=col, alpha=0.15, lw=0)
    ax.set_title("(a) Synthetic, peaked ($\\mathrm{conc}=0.3$)", fontsize=15)
    ax = axes[1]
    for src, col, mk in (("ChaosNLI", PALETTE["blue_main"], "o"), ("CREMA-D", PALETTE["red_strong"], "s")):
        x = r[(r.source == src) & (r.functional == "gini")].sort_values("n")
        ax.errorbar(x.n, x.rho, yerr=[x.rho - x.rho_lo, x.rho_hi - x.rho], color=col, marker=mk, capsize=3, label=src)
    ax.set_title("(b) Real data", fontsize=15)
    for ax in axes:
        ax.axhline(0.80, color=PALETTE["dark"], lw=1.2, ls="--")
        log_ticks(ax, [3, 5, 10, 20, 50, 100])
        ax.set_ylim(0, 1); ax.set_xlabel("Annotations per instance $n$"); ax.set_ylabel("Reliability $\\rho_{G}(n)$")
        ax.legend(fontsize=13, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_rev_reliability.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_estimators()
    fig_reference()
    fig_reliability()
    print("figures written to", FIG)
