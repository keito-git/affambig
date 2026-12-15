# rev1 copy (INS-D-26-9341): legend terms changed to high/low consensus, Times New Roman, output to rev1_build/figures
"""
Figure: how to read the simplex visualization (worked example instances).
Output: figures/
"""

from __future__ import annotations

import warnings
from pathlib import Path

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
    "font.size":        14,
    "axes.titlesize":   15,
    "axes.labelsize":   14,
    "xtick.labelsize":  12,
    "ytick.labelsize":  12,
    "legend.fontsize":  12,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
})

# IBM / Wong colorblind-safe
CB_BLUE   = "#648FFF"
CB_RED    = "#DC143C"
CB_GREEN  = "#009E73"
CB_GOLD   = "#E69F00"
CB_GRAY   = "#AAAAAA"

ALPHA_JEFFREYS = 0.5
N_MCMC         = 3000
RNG_SEED       = 42

GOEMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]







def barycentric_to_cartesian(soft: np.ndarray, scale: float = 1.0) -> tuple[float, float]:
    """
    Barycentric (p0, p1, p2) → Cartesian (x, y).
    Same transform as python-ternary project_point((p0, p1, p2)).
      x = (p0 + p1/2) * scale
      y = (sqrt(3)/2 * p1) * scale
    p[1] is the top vertex, p[0] bottom right, p[2] bottom left.
    """
    p0, p1, p2 = soft[0], soft[1], soft[2]
    x = (p0 + p1 / 2.0) * scale
    y = (np.sqrt(3) / 2.0 * p1) * scale
    return x, y


def barycentric_to_cartesian_batch(samples: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert N x 3 barycentric samples to Cartesian coordinates (batch version).
    Array version of barycentric_to_cartesian.
    """
    x_s = (samples[:, 0] + samples[:, 1] / 2.0) * scale
    y_s = (np.sqrt(3) / 2.0 * samples[:, 1]) * scale
    return x_s, y_s


def validate_conversion():
    """
    Assert at start-up that the transform matches python-ternary.
    Checked at all three vertices.
    """
    try:
        import ternary.helpers as h
        tests = [
            (np.array([1.0, 0.0, 0.0]), 1.0, 0.0),
            (np.array([0.0, 1.0, 0.0]), 0.5, np.sqrt(3)/2),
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


# ── Dirichlet helpers ──────────────────────────────────────────────────────

def posterior_alpha(counts: np.ndarray, alpha: float = ALPHA_JEFFREYS) -> np.ndarray:
    return counts + alpha


def hdr_contour_mcmc(
    ax_mpl: plt.Axes,
    scale: float,
    alpha_vec: np.ndarray,
    color: str,
    linestyle: str = "-",
    linewidth: float = 2.0,
    level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> np.ndarray | None:
    """
    Draw samples from the posterior Dirichlet and plot HDR contours.
    Converted with barycentric_to_cartesian_batch,
    the same function as the markers, so both share one coordinate system.
    Returns the Cartesian sample coordinates (x_s, y_s) for the assertion.
    """
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    a_safe  = np.maximum(alpha_vec, 1e-6)
    samples = rng.dirichlet(a_safe, size=N_MCMC)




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


    # y = sqrt(3)/2 * p1 → p1 = y / (sqrt(3)/2)
    # x = p0 + p1/2     → p0 = x - p1/2
    # p2 = 1 - p0 - p1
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
            ax_mpl.contour(Xg, Yg, Zg, levels=[threshold],
                           colors=[color], linestyles=[linestyle], linewidths=[linewidth])
    except Exception:
        pass

    return x_s, y_s


def assert_marker_in_contour(
    inst_id: str,
    marker_xy: tuple[float, float],
    kde_samples_xy: tuple[np.ndarray, np.ndarray],
    scale: float,
    tol_fraction: float = 0.20,
) -> None:
    """
    Assert that the marker lies near the peak of the KDE density.
    The distance between the KDE centroid and the marker must be within tol_fraction of the side length.
    Side length = scale.
    """
    x_s, y_s = kde_samples_xy
    centroid_x = float(np.mean(x_s))
    centroid_y = float(np.mean(y_s))
    mx, my = marker_xy
    dist = np.sqrt((mx - centroid_x)**2 + (my - centroid_y)**2)
    tol  = tol_fraction * scale
    if dist > tol:
        msg = (
            f"[ASSERT FAIL] Inst {inst_id}: "
            f"marker ({mx:.3f},{my:.3f}) and KDE centroid ({centroid_x:.3f},{centroid_y:.3f}) "
            f"distance {dist:.4f} > tolerance {tol:.4f}; possible coordinate mismatch."
        )
        raise AssertionError(msg)
    print(f"  [ASSERT OK] Inst {inst_id}: marker=({mx:.3f},{my:.3f}), "
          f"KDE centroid=({centroid_x:.3f},{centroid_y:.3f}), dist={dist:.4f} <= tol={tol:.4f}")


# ── Frame removal helper ──────────────────────────────────────────────────

def remove_ax_frame(ax: plt.Axes) -> None:
    """Remove the rectangular matplotlib axes frame."""
    ax.set_frame_on(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


# ── Instance selection ─────────────────────────────────────────────────────

def select_instances(parquet_path: Path, rng: np.random.Generator):
    df = pd.read_parquet(parquet_path)
    counts_matrix = np.stack(df["counts"].values)

    totals = counts_matrix.sum(axis=0).copy()
    totals[27] = 0
    top3_idx = np.argsort(totals)[::-1][:3]

    c3_mat = counts_matrix[:, top3_idx].astype(float)
    tot3   = c3_mat.sum(axis=1)
    valid  = tot3 > 0
    c3_mat = c3_mat[valid]; tot3 = tot3[valid]
    frac_max = c3_mat.max(axis=1) / tot3

    mask_A = (frac_max >= 0.80) & (tot3 >= 4)
    idx_A  = np.where(mask_A)[0]
    if len(idx_A) == 0:
        mask_A = (frac_max >= 0.70) & (tot3 >= 3)
        idx_A  = np.where(mask_A)[0]
    iA = rng.choice(idx_A); counts_A = c3_mat[iA].copy()

    mask_B = frac_max <= 0.40
    idx_B  = np.where(mask_B)[0]
    if len(idx_B) == 0:
        mask_B = frac_max <= 0.50; idx_B = np.where(mask_B)[0]
    iB = rng.choice(idx_B); counts_B = c3_mat[iB].copy()

    is_3_2 = (
        (np.round(c3_mat.max(axis=1)).astype(int) == 3) &
        (np.round(c3_mat.sum(axis=1)).astype(int) == 5)
    )
    idx_C = np.where(is_3_2)[0]
    if len(idx_C) > 0:
        iC = rng.choice(idx_C); counts_C = c3_mat[iC].copy()
        source_C = "real (3/5 split)"
    else:
        mask_C = (frac_max >= 0.50) & (frac_max < 0.70)
        idx_C  = np.where(mask_C)[0]
        if len(idx_C) > 0:
            iC = rng.choice(idx_C); counts_C = c3_mat[iC].copy()
            source_C = "real (near 3-2 split)"
        else:
            counts_C = np.array([3.0, 2.0, 0.0])
            source_C = "synthetic (Dirichlet params: [3,2,0])"

    labels_top3 = [GOEMOTIONS_LABELS[i].capitalize() for i in top3_idx]
    print(f"  Top-3 classes (p0, p1, p2): {labels_top3}")
    print(f"  Top-3 vertices: p0={labels_top3[0]}->bottom right, p1={labels_top3[1]}->top, p2={labels_top3[2]}->bottom left")
    print(f"  inst_A (high consensus): counts={counts_A}")
    print(f"  inst_B (low consensus):  counts={counts_B}")
    print(f"  inst_C (3-2 split):      counts={counts_C}  [{source_C}]")

    return counts_A, counts_B, counts_C, labels_top3


# ── Main figure ────────────────────────────────────────────────────────────

def make_howto_figure(parquet_path: Path, out_dir: Path, submit_dir: Path,
                      rng: np.random.Generator):
    """
    Notes:
    - a single transform, barycentric_to_cartesian, is used
    - an assertion checks that each marker matches its contour centroid
    - layout: no triangle frame, letter labels A/B/C
    """
    counts_A, counts_B, counts_C, labels_top3 = select_instances(parquet_path, rng)
    SCALE = 1

    fig = plt.figure(figsize=(9, 9))
    ax_tern = fig.add_axes([0.08, 0.14, 0.86, 0.82])

    _, tax = ternary.figure(ax=ax_tern, scale=SCALE)
    tax.boundary(linewidth=2.0)
    tax.gridlines(color=CB_GRAY, multiple=SCALE / 5, linewidth=0.5, alpha=0.35)


    tax.left_axis_label(labels_top3[2], fontsize=15, offset=0.14)
    tax.right_axis_label(labels_top3[1], fontsize=15, offset=0.14)
    tax.bottom_axis_label(labels_top3[0], fontsize=15, offset=0.06)
    tax.ticks(axis="lbr", multiple=SCALE / 5, linewidth=1,
              tick_formats="%.1f", offset=0.022, fontsize=11)
    tax.clear_matplotlib_ticks()

    remove_ax_frame(ax_tern)


    #   o = High consensus   (m_i >= 0.80)
    #   X = Low consensus (m_i <  0.80)
    instance_specs = [
        (counts_A, "A", CB_BLUE,  "o", "High consensus ($m_i \\geq 0.80$)"),
        (counts_B, "B", CB_RED,   "X", "Low consensus ($m_i < 0.80$)"),
        (counts_C, "C", CB_GREEN, "X", "Low consensus ($m_i < 0.80$)"),
    ]

    annotation_positions = {}
    for counts, inst_id, color, marker, desc in instance_specs:
        tot = counts.sum()
        if tot == 0:
            continue
        soft      = counts / tot
        alpha_vec = posterior_alpha(counts, ALPHA_JEFFREYS)


        # point = (soft[0], soft[1], soft[2]) = (p0, p1, p2)
        point = tuple(soft * SCALE)
        tax.scatter([point], marker=marker, color=color, s=180,
                    alpha=0.9, zorder=5, edgecolors="black", linewidths=0.9)


        result = hdr_contour_mcmc(ax_tern, SCALE, alpha_vec, color=color,
                                  linewidth=2.5, level=0.95, rng=rng)


        mx, my = barycentric_to_cartesian(soft, SCALE)
        annotation_positions[inst_id] = (mx, my, color, soft)
        print(f"  [{inst_id}] marker at cart=({mx:.4f}, {my:.4f}), soft={soft.round(3)}")


        if result is not None:
            assert_marker_in_contour(inst_id, (mx, my), result, scale=SCALE, tol_fraction=0.25)


    label_offsets = {
        "A": ( 0.05,  0.06),
        "B": (-0.08,  0.02),
        "C": ( 0.05,  0.05),
    }
    label_ha = {"A": "left", "B": "right", "C": "left"}

    for inst_id, (mx, my, color, soft) in annotation_positions.items():
        dx, dy = label_offsets[inst_id]
        ha = label_ha[inst_id]
        ax_tern.text(
            mx + dx, my + dy,
            inst_id,
            fontsize=18,
            fontweight="bold",
            color=color,
            ha=ha,
            va="center",
            zorder=20,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
        )
        print(f"  [{inst_id}] label placed at ({mx+dx:.4f}, {my+dy:.4f}), ha={ha}")


    leg_handles = [
        mlines.Line2D([], [], color=CB_GRAY,  marker="o", linestyle="none",
                      markersize=11, markeredgecolor="black", markeredgewidth=0.9,
                      label=r"$\circ$ = High consensus ($m_i \geq 0.80$)"),
        mlines.Line2D([], [], color=CB_GRAY,  marker="X", linestyle="none",
                      markersize=11, markeredgecolor="black", markeredgewidth=0.9,
                      label=r"$\times$ = Low consensus ($m_i < 0.80$)"),
        mlines.Line2D([], [], color=CB_BLUE,  linestyle="-", linewidth=2.2,
                      label="95% HDR (instance A)"),
        mlines.Line2D([], [], color=CB_RED,   linestyle="-", linewidth=2.2,
                      label="95% HDR (instance B)"),
        mlines.Line2D([], [], color=CB_GREEN, linestyle="-", linewidth=2.2,
                      label="95% HDR (instance C)"),
    ]

    fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.00),
        ncol=3,
        fontsize=11,
        framealpha=0.9,
        handlelength=1.8,
        columnspacing=1.5,
        borderpad=0.7,
    )

    for d in (out_dir, submit_dir):
        for ext in ("png", "pdf"):
            out_path = d / f"fig_va_howto.{ext}"
            fig.savefig(str(out_path), dpi=300, bbox_inches="tight", pad_inches=0.3)
            print(f"  Saved: {out_path}")

    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("f2_va_howto_rev1.py")
    print("=" * 60)


    validate_conversion()

    parquet_path = DATA_DIR / "goemotions_5ann_subset.parquet"
    if not parquet_path.exists():
        print(f"[ERROR] Data not found: {parquet_path}")
        return

    rng = np.random.default_rng(RNG_SEED)
    make_howto_figure(parquet_path, FIG_DIR, SUBMIT_DIR, rng)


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

    print("\nfig_va_howto: done")


if __name__ == "__main__":
    main()
