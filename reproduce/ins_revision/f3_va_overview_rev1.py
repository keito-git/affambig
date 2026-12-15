# rev1 copy (INS-D-26-9341): legend terms changed to high/low consensus, Times New Roman, output to rev1_build/figures
"""
Figure: overview of the simplex visualization on GoEmotions instances.
Output: figures/
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd
import ternary
from scipy.stats import gaussian_kde

# ── Paths ──────────────────────────────────────────────────────────────────
PJ         = Path(".")
FIG_DIR    = Path("./figures")
SUBMIT_DIR = Path("./figures")
DATA_DIR   = PJ / "data" / "processed"

FIG_DIR.mkdir(parents=True, exist_ok=True)
SUBMIT_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
FONT_FAMILY = "Times New Roman"
try:
    import matplotlib.font_manager as fm
    avail = [f.name for f in fm.fontManager.ttflist]
    if "Times New Roman" in avail:
        FONT_FAMILY = "Times New Roman"
    elif "Times" in avail:
        FONT_FAMILY = "Times"
except Exception:
    pass

plt.rcParams.update({
    "font.family":      FONT_FAMILY,
    "font.serif":       ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size":        13,
    "axes.titlesize":   14,
    "axes.labelsize":   13,
    "xtick.labelsize":  11,
    "ytick.labelsize":  11,
    "legend.fontsize":  11,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
})

CB_BLUE   = "#648FFF"
CB_RED    = "#DC143C"
CB_GOLD   = "#E69F00"
CB_PURPLE = "#785EF0"
CB_ORANGE = "#FE6100"
CB_GREEN  = "#009E73"
CB_GRAY   = "#AAAAAA"

PANELB_COLORS = [CB_BLUE, CB_ORANGE, CB_GREEN, CB_RED, CB_PURPLE, CB_GRAY]

GOEMOTIONS_LABELS: List[str] = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]

ALPHA_JEFFREYS = 0.5
N_MCMC         = 4000
RNG_SEED       = 42






def barycentric_to_cartesian(soft: np.ndarray, scale: float = 1.0) -> Tuple[float, float]:
    """
    Barycentric (p0, p1, p2) → Cartesian (x, y).
    Same transform as python-ternary project_point((p0, p1, p2)).
      x = (p0 + p1/2) * scale
      y = (sqrt(3)/2 * p1) * scale
    p[1] is the top vertex, p[0] bottom right, p[2] bottom left.
    """
    p0, p1 = float(soft[0]), float(soft[1])
    x = (p0 + p1 / 2.0) * scale
    y = (np.sqrt(3) / 2.0 * p1) * scale
    return x, y


def barycentric_to_cartesian_batch(
    samples: np.ndarray, scale: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert N x 3 barycentric samples to Cartesian coordinates (batch version).
    Uses exactly the same transform as barycentric_to_cartesian.
    """
    x_s = (samples[:, 0] + samples[:, 1] / 2.0) * scale
    y_s = (np.sqrt(3) / 2.0 * samples[:, 1]) * scale
    return x_s, y_s


def validate_conversion() -> None:
    """Check the transform at start-up."""
    try:
        import ternary.helpers as h
        tests = [
            (np.array([1.0, 0.0, 0.0]), 1.0, 0.0),
            (np.array([0.0, 1.0, 0.0]), 0.5, np.sqrt(3) / 2),
            (np.array([0.0, 0.0, 1.0]), 0.0, 0.0),
        ]
        for soft, ex, ey in tests:
            gx, gy = barycentric_to_cartesian(soft, scale=1.0)
            ref = h.project_point(tuple(soft))
            assert abs(gx - ref[0]) < 1e-9 and abs(gy - ref[1]) < 1e-9, (
                f"transform mismatch: soft={soft}, got=({gx},{gy}), ref={ref}")
            assert abs(gx - ex) < 1e-9 and abs(gy - ey) < 1e-9, (
                f"transform error: soft={soft}, got=({gx},{gy}), expected=({ex},{ey})")
        print("[VALIDATE] barycentric_to_cartesian == project_point : OK (3 vertices)")
    except ImportError:
        print("[VALIDATE] ternary.helpers not found; skipping cross-check")


# ── Helpers ────────────────────────────────────────────────────────────────

def posterior_alpha(counts: np.ndarray, alpha: float = ALPHA_JEFFREYS) -> np.ndarray:
    return counts + alpha


def posterior_mean(counts: np.ndarray, alpha: float = ALPHA_JEFFREYS) -> np.ndarray:
    a = posterior_alpha(counts, alpha)
    return a / a.sum()


def hdr_contour_mcmc(
    ax_mpl: plt.Axes, scale: float, alpha_vec: np.ndarray,
    color: str, linestyle: str = "-", linewidth: float = 1.5,
    label: str = "", n_samples: int = N_MCMC, level: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Plot HDR contours from the posterior Dirichlet.
    Converted with barycentric_to_cartesian_batch, the same coordinate system as the markers.
    Returns the Cartesian sample coordinates (x_s, y_s) for the assertion.
    """
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    a_safe  = np.maximum(alpha_vec, 1e-6)
    samples = rng.dirichlet(a_safe, size=n_samples)




    x_s, y_s = barycentric_to_cartesian_batch(samples, scale=scale)

    try:
        kde = gaussian_kde(np.vstack([x_s, y_s]), bw_method="scott")
    except np.linalg.LinAlgError:
        return None
    kde_vals  = kde(np.vstack([x_s, y_s]))
    threshold = np.quantile(kde_vals, 1.0 - level)

    n_g = 200
    xs  = np.linspace(0.0, scale, n_g)
    ys  = np.linspace(0.0, scale * np.sqrt(3) / 2, n_g)
    Xg, Yg = np.meshgrid(xs, ys)


    p1_g = Yg / (scale * np.sqrt(3) / 2)
    p0_g = Xg / scale - p1_g / 2
    p2_g = 1.0 - p0_g - p1_g
    inside = (p0_g >= -0.01) & (p1_g >= -0.01) & (p2_g >= -0.01)

    Zg = np.full(Xg.shape, np.nan)
    xi = Xg[inside]; yi = Yg[inside]
    if xi.size > 0:
        Zg[inside] = kde(np.vstack([xi, yi]))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = ax_mpl.contour(Xg, Yg, Zg, levels=[threshold],
                                colors=[color], linestyles=[linestyle],
                                linewidths=[linewidth])
            if label and cs.collections:
                cs.collections[0].set_label(label)
    except Exception:
        pass

    return x_s, y_s


def assert_marker_in_contour(
    panel_id: str,
    marker_xy: Tuple[float, float],
    kde_samples_xy: Tuple[np.ndarray, np.ndarray],
    scale: float,
    tol_fraction: float = 0.25,
) -> None:
    """Assert that the marker is within tolerance of the KDE centroid."""
    x_s, y_s = kde_samples_xy
    cx = float(np.mean(x_s))
    cy = float(np.mean(y_s))
    mx, my = marker_xy
    dist = np.sqrt((mx - cx)**2 + (my - cy)**2)
    tol  = tol_fraction * scale
    if dist > tol:
        raise AssertionError(
            f"[ASSERT FAIL] {panel_id}: marker=({mx:.3f},{my:.3f}), "
            f"KDE centroid=({cx:.3f},{cy:.3f}), dist={dist:.4f} > tol={tol:.4f}"
        )
    print(f"  [ASSERT OK] {panel_id}: dist={dist:.4f} <= tol={tol:.4f}")


def global_top3_idx(counts_matrix: np.ndarray) -> np.ndarray:
    totals = counts_matrix.sum(axis=0).copy()
    totals[27] = 0
    return np.argsort(totals)[::-1][:3]


def reducibility_marker(counts3: np.ndarray, threshold_frac: float = 0.8) -> str:
    total = counts3.sum()
    if total == 0:
        return "o"
    return "o" if (counts3.max() / total) >= threshold_frac else "X"


def remove_ax_frame(ax: plt.Axes) -> None:
    """Remove the rectangular axes frame."""
    ax.set_frame_on(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def setup_ternary(ax: plt.Axes, scale: int,
                  label_bottom: str, label_left: str, label_right: str,
                  fontsize_label: int = 12,
                  offset_bottom: float = 0.07,
                  offset_lr: float = 0.14):
    """Common ternary-plot setup without the rectangular frame."""
    _, tax = ternary.figure(ax=ax, scale=scale)
    tax.boundary(linewidth=1.5)
    tax.gridlines(color=CB_GRAY, multiple=scale / 5, linewidth=0.4, alpha=0.35)
    tax.left_axis_label(label_left,     fontsize=fontsize_label, offset=offset_lr)
    tax.right_axis_label(label_right,   fontsize=fontsize_label, offset=offset_lr)
    tax.bottom_axis_label(label_bottom, fontsize=fontsize_label, offset=offset_bottom)
    tax.ticks(axis="lbr", multiple=scale / 5, linewidth=1,
              tick_formats="%.1f", offset=0.022, fontsize=9)
    tax.clear_matplotlib_ticks()
    remove_ax_frame(ax)
    return tax


# ── Panel A ────────────────────────────────────────────────────────────────

def plot_panel_a(
    ax: plt.Axes, df: pd.DataFrame, top3_idx: np.ndarray,
    n_samples: int = 30, rng: Optional[np.random.Generator] = None, scale: int = 1,
) -> None:
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    label_a = GOEMOTIONS_LABELS[top3_idx[0]].capitalize()
    label_b = GOEMOTIONS_LABELS[top3_idx[1]].capitalize()
    label_c = GOEMOTIONS_LABELS[top3_idx[2]].capitalize()
    counts_matrix = np.stack(df["counts"].values)
    irr_mask = np.array([
        reducibility_marker(counts_matrix[i][top3_idx]) == "X"
        for i in range(len(df))
    ])
    red_mask = ~irr_mask
    irr_idx  = np.where(irr_mask)[0]
    red_idx  = np.where(red_mask)[0]
    n_irr = min(int(n_samples * 0.6), len(irr_idx))
    n_red = min(n_samples - n_irr, len(red_idx))
    chosen = np.concatenate([
        rng.choice(irr_idx, size=n_irr, replace=False),
        rng.choice(red_idx, size=n_red, replace=False),
    ])
    rng.shuffle(chosen)

    # label_bottom=p[0], label_left=p[2], label_right=p[1]
    tax = setup_ternary(ax, scale,
                        label_bottom=label_a, label_left=label_c, label_right=label_b,
                        fontsize_label=13, offset_bottom=0.07, offset_lr=0.14)

    ax.text(-0.04, 1.05, "(a)", transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top", ha="left")

    for row_i in chosen:
        c28    = counts_matrix[row_i]
        c3     = c28[top3_idx].astype(float)
        total3 = c3.sum()
        if total3 == 0:
            continue
        soft      = c3 / total3
        alpha_vec = posterior_alpha(c3, ALPHA_JEFFREYS)
        marker    = reducibility_marker(c3)
        color     = CB_BLUE if marker == "o" else CB_RED

        point = (float(soft[0]) * scale, float(soft[1]) * scale, float(soft[2]) * scale)
        tax.scatter([point], marker=marker, color=color, s=45, alpha=0.75, zorder=5)

        hdr_contour_mcmc(ax, scale, alpha_vec, color=color, linewidth=1.0,
                         level=0.95, n_samples=N_MCMC, rng=rng)

    leg_r = mlines.Line2D([], [], color=CB_BLUE, marker="o", linestyle="None",
                          markersize=8, label=r"High consensus ($\geq$80%)")
    leg_i = mlines.Line2D([], [], color=CB_RED,  marker="X", linestyle="None",
                          markersize=8, label="Low consensus (<80%)")
    leg_c = mlines.Line2D([], [], color=CB_GRAY, linestyle="-", linewidth=1.5,
                          label="95% HDR")
    ax.legend(handles=[leg_r, leg_i, leg_c], loc="upper right",
              fontsize=11, framealpha=0.9, handlelength=1.8)


# ── Panel B ────────────────────────────────────────────────────────────────

def plot_panel_b(
    axes: List[plt.Axes], df: pd.DataFrame, top3_idx: np.ndarray,
    n_sub_list: Optional[List[int]] = None, n_examples: int = 5,
    rng: Optional[np.random.Generator] = None, scale: int = 1,
) -> None:
    if n_sub_list is None:
        n_sub_list = [5, 10, 20]
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    counts_matrix = np.stack(df["counts"].values)
    irr_mask = np.array([
        reducibility_marker(counts_matrix[i][top3_idx]) == "X"
        for i in range(len(df))
    ])
    irr_idx    = np.where(irr_mask)[0]
    chosen_idx = rng.choice(irr_idx, size=min(n_examples, len(irr_idx)), replace=False)
    label_a    = GOEMOTIONS_LABELS[top3_idx[0]].capitalize()
    label_b    = GOEMOTIONS_LABELS[top3_idx[1]].capitalize()
    label_c    = GOEMOTIONS_LABELS[top3_idx[2]].capitalize()

    for ax, n_sub, panel_label in zip(axes, n_sub_list, ["(b1)", "(b2)", "(b3)"]):
        tax = setup_ternary(ax, scale,
                            label_bottom=label_a, label_left=label_c, label_right=label_b,
                            fontsize_label=12, offset_bottom=0.07, offset_lr=0.14)

        ax.text(-0.05, 1.08, panel_label, transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="top", ha="left")
        ax.text(0.5, 1.07, f"$n_{{\\mathrm{{sub}}}}$ = {n_sub}",
                transform=ax.transAxes, fontsize=12, ha="center", va="top")

        for k, row_i in enumerate(chosen_idx):
            c28     = counts_matrix[row_i]
            c3_real = c28[top3_idx].astype(float)
            pm      = posterior_mean(c3_real, ALPHA_JEFFREYS)
            c3_sim  = (c3_real.copy() if n_sub == 5
                       else rng.multinomial(n_sub, pm).astype(float))
            total3  = c3_sim.sum()
            if total3 == 0:
                continue
            soft      = c3_sim / total3
            alpha_vec = posterior_alpha(c3_sim, ALPHA_JEFFREYS)
            color     = PANELB_COLORS[k % len(PANELB_COLORS)]
            point     = (float(soft[0]) * scale, float(soft[1]) * scale, float(soft[2]) * scale)
            tax.scatter([point], marker="o", color=color, s=30, alpha=0.9, zorder=5)

            result = hdr_contour_mcmc(ax, scale, alpha_vec, color=color, linewidth=1.1,
                                      level=0.95, n_samples=N_MCMC, rng=rng)

            if result is not None:
                mx, my = barycentric_to_cartesian(soft, scale)
                try:
                    assert_marker_in_contour(
                        f"{panel_label}-k{k}", (mx, my), result,
                        scale=scale, tol_fraction=0.30
                    )
                except AssertionError as e:
                    print(f"  [WARN] {e}")


# ── Panel C ────────────────────────────────────────────────────────────────

def load_chaosnli_panel_c(chaosnli_path: str, n_samples: int = 15,
                           rng: Optional[np.random.Generator] = None) -> List[dict]:
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    N_EST = 5
    records = []
    with open(chaosnli_path) as f:
        data = [json.loads(line) for line in f]
    data    = [d for d in data if sum(v > 0 for v in d["label_count"]) >= 2]
    chosen  = rng.choice(len(data), size=min(n_samples, len(data)), replace=False)
    for idx in chosen:
        d           = data[idx]
        true_counts = np.array(d["label_count"], dtype=float)
        true_soft   = true_counts / true_counts.sum()
        est_counts  = rng.multinomial(N_EST, true_soft).astype(float)
        est_soft    = est_counts / est_counts.sum() if est_counts.sum() > 0 else true_soft
        records.append(dict(
            true_counts = true_counts, true_soft  = true_soft,
            est_counts  = est_counts,  est_soft   = est_soft,
            true_alpha  = posterior_alpha(true_counts, ALPHA_JEFFREYS),
            est_alpha   = posterior_alpha(est_counts,  ALPHA_JEFFREYS),
        ))
    return records


def plot_panel_c(ax: plt.Axes, chaosnli_path: str,
                 rng: Optional[np.random.Generator] = None,
                 scale: int = 1, n_samples: int = 15) -> None:
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    samples = load_chaosnli_panel_c(chaosnli_path, n_samples=n_samples, rng=rng)

    tax = setup_ternary(ax, scale,
                        label_bottom="Entailment",
                        label_left="Contradiction",
                        label_right="Neutral",
                        fontsize_label=13, offset_bottom=0.07, offset_lr=0.14)

    ax.text(-0.04, 1.05, "(c)", transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top", ha="left")

    n_assert_ok = 0
    for k, s in enumerate(samples):

        tp = tuple(float(v) * scale for v in s["true_soft"])
        ep = tuple(float(v) * scale for v in s["est_soft"])
        tax.scatter([tp], marker="*", color=CB_GOLD, s=110, zorder=6, alpha=0.9)
        tax.scatter([ep], marker="o", color=CB_BLUE, s=25, zorder=5, alpha=0.7)

        result = hdr_contour_mcmc(ax, scale, s["est_alpha"], color=CB_BLUE,
                                  linewidth=0.9, level=0.95, n_samples=N_MCMC, rng=rng)

        if result is not None:
            mx, my = barycentric_to_cartesian(s["est_soft"], scale)
            try:
                assert_marker_in_contour(
                    f"panel_c-k{k}", (mx, my), result,
                    scale=scale, tol_fraction=0.30
                )
                n_assert_ok += 1
            except AssertionError as e:
                print(f"  [WARN] {e}")

    print(f"  panel(c): {n_assert_ok}/{len(samples)} assertions OK")




    n_gold_ok = 0
    for k, s in enumerate(samples):
        rng2 = np.random.default_rng(RNG_SEED + 1000 + k)
        a_safe  = np.maximum(s["est_alpha"], 1e-6)
        samps   = rng2.dirichlet(a_safe, size=500)
        xs, ys  = barycentric_to_cartesian_batch(samps, scale)
        gx, gy  = barycentric_to_cartesian(s["true_soft"], scale)
        cx, cy  = float(np.mean(xs)), float(np.mean(ys))
        dist    = np.sqrt((gx - cx)**2 + (gy - cy)**2)
        tol     = 0.35 * scale
        if dist <= tol:
            n_gold_ok += 1
    print(f"  panel(c) gold star near HDR centroid: {n_gold_ok}/{len(samples)}")

    leg_true = mlines.Line2D([], [], color=CB_GOLD, marker="*", linestyle="None",
                             markersize=11, label="True soft label ($n$=100, real)")
    leg_est  = mlines.Line2D([], [], color=CB_BLUE, marker="o", linestyle="None",
                             markersize=7,  label="$n$=5 estimate (simulated)")
    leg_ci   = mlines.Line2D([], [], color=CB_BLUE, linestyle="-", linewidth=1.5,
                             label="$n$=5 95% HDR")
    ax.legend(handles=[leg_true, leg_est, leg_ci], loc="upper right",
              fontsize=11, framealpha=0.9, handlelength=1.8)


# ── Panel D ────────────────────────────────────────────────────────────────

def plot_panel_d(ax: plt.Axes, df: pd.DataFrame, top3_idx: np.ndarray,
                 n_samples: int = 8, rng: Optional[np.random.Generator] = None,
                 scale: int = 1) -> None:
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    counts_matrix = np.stack(df["counts"].values)
    sparse_mask   = np.array([
        (counts_matrix[i][top3_idx] == 0).any()
        for i in range(len(df))
    ])
    sparse_idx  = np.where(sparse_mask)[0]
    if len(sparse_idx) == 0:
        sparse_idx = np.arange(len(df))
    chosen_idx  = rng.choice(sparse_idx, size=min(n_samples, len(sparse_idx)), replace=False)

    label_a = GOEMOTIONS_LABELS[top3_idx[0]].capitalize()
    label_b = GOEMOTIONS_LABELS[top3_idx[1]].capitalize()
    label_c = GOEMOTIONS_LABELS[top3_idx[2]].capitalize()

    tax = setup_ternary(ax, scale,
                        label_bottom=label_a, label_left=label_c, label_right=label_b,
                        fontsize_label=12, offset_bottom=0.07, offset_lr=0.14)

    ax.text(-0.05, 1.08, "(d)", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")

    for row_i in chosen_idx:
        c28    = counts_matrix[row_i]
        c3     = c28[top3_idx].astype(float)
        total3 = c3.sum()
        if total3 == 0:
            continue
        alpha_jeffreys = posterior_alpha(c3, 0.5)
        alpha_plugin   = posterior_alpha(c3, 1.0)
        soft_j = alpha_jeffreys / alpha_jeffreys.sum()
        soft_p = alpha_plugin   / alpha_plugin.sum()
        tax.scatter([tuple(float(v) * scale for v in soft_j)], marker="o",
                    color=CB_PURPLE, s=30, alpha=0.8, zorder=5)
        hdr_contour_mcmc(ax, scale, alpha_jeffreys, color=CB_PURPLE,
                         linestyle="-", linewidth=1.1, level=0.95,
                         n_samples=N_MCMC, rng=rng)
        tax.scatter([tuple(float(v) * scale for v in soft_p)], marker="s",
                    color=CB_ORANGE, s=30, alpha=0.8, zorder=5)
        hdr_contour_mcmc(ax, scale, alpha_plugin, color=CB_ORANGE,
                         linestyle="--", linewidth=1.1, level=0.95,
                         n_samples=N_MCMC, rng=rng)

    leg_jeff   = mlines.Line2D([], [], color=CB_PURPLE, marker="o",
                               linestyle="-", markersize=7,
                               label="Jeffreys ($\\alpha$=0.5)")
    leg_plugin = mlines.Line2D([], [], color=CB_ORANGE, marker="s",
                               linestyle="--", markersize=7,
                               label="Laplace ($\\alpha$=1)")
    ax.legend(handles=[leg_jeff, leg_plugin], loc="upper right",
              fontsize=11, framealpha=0.9, handlelength=1.8)


# ── Main ───────────────────────────────────────────────────────────────────

def main(data_path: str, chaosnli_path: str) -> None:
    validate_conversion()

    rng = np.random.default_rng(RNG_SEED)

    df            = pd.read_parquet(data_path)
    counts_matrix = np.stack(df["counts"].values)
    top3_idx      = global_top3_idx(counts_matrix)
    label_a       = GOEMOTIONS_LABELS[top3_idx[0]]
    label_b       = GOEMOTIONS_LABELS[top3_idx[1]]
    label_c       = GOEMOTIONS_LABELS[top3_idx[2]]
    print(f"[P1-VA-v7] Top-3: {label_a} / {label_b} / {label_c}")
    print(f"  coordinates: p[0]={label_a}->bottom right, p[1]={label_b}->top, p[2]={label_c}->bottom left")


    fig_all = plt.figure(figsize=(16, 20))

    gs = fig_all.add_gridspec(
        3, 2,
        hspace=0.38,
        wspace=0.22,
        height_ratios=[1.0, 1.0, 1.0],
        left=0.04,
        right=0.98,
        bottom=0.03,
        top=0.98,
    )

    ax_a  = fig_all.add_subplot(gs[0, 0])
    ax_c  = fig_all.add_subplot(gs[0, 1])
    ax_b1 = fig_all.add_subplot(gs[1, 0])
    ax_b2 = fig_all.add_subplot(gs[1, 1])
    ax_b3 = fig_all.add_subplot(gs[2, 0])
    ax_d  = fig_all.add_subplot(gs[2, 1])

    rng_ov = np.random.default_rng(RNG_SEED)
    print("\n--- panel (a) ---")
    plot_panel_a(ax=ax_a, df=df, top3_idx=top3_idx, n_samples=28,
                 rng=rng_ov, scale=1)
    print("\n--- panel (c) ---")
    plot_panel_c(ax=ax_c, chaosnli_path=chaosnli_path,
                 rng=rng_ov, scale=1, n_samples=14)
    print("\n--- panel (b1, b2) ---")
    plot_panel_b([ax_b1, ax_b2], df, top3_idx,
                 n_sub_list=[5, 10], n_examples=5,
                 rng=rng_ov, scale=1)
    print("\n--- panel (b3) ---")
    plot_panel_b([ax_b3], df, top3_idx,
                 n_sub_list=[20], n_examples=5,
                 rng=rng_ov, scale=1)
    print("\n--- panel (d) ---")
    plot_panel_d(ax=ax_d, df=df, top3_idx=top3_idx, n_samples=7,
                 rng=rng_ov, scale=1)

    for out_dir in (FIG_DIR, SUBMIT_DIR):
        for ext in ("png", "pdf"):
            p = out_dir / f"p1_va_overview.{ext}"
            fig_all.savefig(str(p), dpi=300, bbox_inches="tight", pad_inches=0.3)
            print(f"  Saved: {p}")
    plt.close(fig_all)


    import subprocess
    result = subprocess.run(
        ["find",
         "./mcmc_predictions",
         "-newermt", "2026-06-22 00:00", "-type", "f",
         "!", "-name", ".DS_Store"],
        capture_output=True, text=True
    )
    new_files = result.stdout.strip()
    if new_files:
        print(f"\n[WARNING] unexpected new files in the source folder:\n{new_files}")
    else:
        print("\n[OK] no new files in the source folder")
    print("\n[p1_va_overview] done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",     type=str,
                        default=str(DATA_DIR / "goemotions_5ann_subset.parquet"))
    parser.add_argument("--chaosnli_path", type=str,
                        default=str(PJ / "data" / "raw" / "chaosNLI" / "chaosNLI_v1.0" / "chaosNLI_snli.jsonl"))
    args = parser.parse_args()
    main(args.data_path, args.chaosnli_path)
