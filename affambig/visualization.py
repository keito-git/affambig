"""
visualization.py - Annotation ambiguity and uncertainty visualization.

Provides publication-ready figures for annotation diversity and
uncertainty decomposition analysis.

Functions
---------
- ``plot_annotation_simplex``       : Bootstrap CI-annotated simplex plot.
- ``plot_uncertainty_decomposition``: V-A scatter of epistemic vs ambiguity.

CLI
---
    python -m affambig.visualization --count-csv data.csv --out fig.pdf
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Matplotlib initialisation helper
# ---------------------------------------------------------------------------


def _get_plt_and_sns():
    """Import matplotlib (Agg backend) and optionally seaborn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import]

    sns = None
    try:
        import seaborn as sns_mod  # type: ignore[import]
        sns_mod.set_theme(style="whitegrid", context="paper")
        sns = sns_mod
    except Exception:
        pass
    return plt, sns


# ---------------------------------------------------------------------------
# plot_annotation_simplex
# ---------------------------------------------------------------------------


def plot_annotation_simplex(
    count_matrix: np.ndarray,
    *,
    labels: Optional[list[str]] = None,
    out_path: Optional[pathlib.Path | str] = None,
    ci_level: float = 0.95,
    n_bootstrap: int = 1000,
    rng: Optional[np.random.Generator] = None,
) -> Optional[pathlib.Path]:
    """Plot per-item label distribution with bootstrap CI bars.

    Given an (N_items x N_labels) count matrix, computes the mean label
    frequency vector across items and visualises it as a bar chart with
    bootstrap percentile confidence intervals.

    Parameters
    ----------
    count_matrix:
        2D non-negative integer (or float) array of shape
        ``(N_items, N_labels)``.  Each row is the count of annotators
        who assigned each label to that item.
    labels:
        Optional list of N_labels label names.  If ``None``, labels are
        ``["L0", "L1", ...]``.
    out_path:
        If given, save the figure to this path and return the resolved
        ``pathlib.Path``.  If ``None``, display the figure interactively
        and return ``None``.  The parent directory is created if needed.
    ci_level:
        Two-sided confidence level for the bootstrap bars.  Default 0.95.
    n_bootstrap:
        Number of bootstrap resamples.  Default 1000.
    rng:
        ``numpy.random.Generator`` for reproducibility.

    Returns
    -------
    pathlib.Path | None
        Resolved path where the figure was saved, or ``None`` if displayed.

    Notes
    -----
    The CI bars reflect uncertainty in the *mean* label frequency across
    items, not the uncertainty in a single annotator's label.  For large
    N_items the CI will be very narrow regardless of within-item diversity.
    """
    M = np.asarray(count_matrix, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError(
            f"count_matrix must be 2D (N_items, N_labels), got shape {M.shape}"
        )
    N_items, N_labels = M.shape
    if N_items == 0 or N_labels == 0:
        raise ValueError("count_matrix must not be empty")
    if (M < 0.0).any():
        raise ValueError("count_matrix must not contain negative values")

    if labels is None:
        labels = [f"L{i}" for i in range(N_labels)]
    if len(labels) != N_labels:
        raise ValueError(
            f"labels length ({len(labels)}) must match N_labels ({N_labels})"
        )

    if rng is None:
        rng = np.random.default_rng()

    # Normalise each row to a frequency vector.
    row_sums = M.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    freq_matrix = M / row_sums  # (N_items, N_labels)

    # Point estimate: mean frequency across items.
    mean_freq = freq_matrix.mean(axis=0)

    # Bootstrap CI on mean frequency for each label.
    alpha = 1.0 - ci_level
    ci_lo = np.empty(N_labels)
    ci_hi = np.empty(N_labels)
    for j in range(N_labels):
        col = freq_matrix[:, j]
        boot_means = np.empty(n_bootstrap)
        for i in range(n_bootstrap):
            idx = rng.integers(0, N_items, size=N_items)
            boot_means[i] = col[idx].mean()
        ci_lo[j] = float(np.quantile(boot_means, alpha / 2.0))
        ci_hi[j] = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    err_lo = np.maximum(mean_freq - ci_lo, 0.0)
    err_hi = np.maximum(ci_hi - mean_freq, 0.0)

    plt, _ = _get_plt_and_sns()
    fig, ax = plt.subplots(figsize=(max(4.0, N_labels * 0.8), 3.6))
    x = np.arange(N_labels)
    bars = ax.bar(x, mean_freq, color="#4C72B0", alpha=0.85)
    ax.errorbar(
        x, mean_freq,
        yerr=[err_lo, err_hi],
        fmt="none", color="black", capsize=4, linewidth=1.2,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45 if N_labels > 6 else 0, ha="right")
    ax.set_ylabel(f"Mean label frequency (N={N_items} items)")
    ax.set_ylim(0.0, min(1.05, ci_hi.max() * 1.15))
    ax.set_title(f"Annotation distribution ({int(ci_level * 100)}% bootstrap CI)")
    fig.tight_layout()

    if out_path is not None:
        p = pathlib.Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p)
        plt.close(fig)
        return p.resolve()
    else:
        plt.show()
        plt.close(fig)
        return None


# ---------------------------------------------------------------------------
# plot_uncertainty_decomposition
# ---------------------------------------------------------------------------


def plot_uncertainty_decomposition(
    epistemic: np.ndarray,
    aleatoric: np.ndarray,
    ambiguity: np.ndarray,
    *,
    out_path: Optional[pathlib.Path | str] = None,
    rho: Optional[float] = None,
) -> Optional[pathlib.Path]:
    """Plot uncertainty decomposition V-A scatter.

    Renders a scatter of epistemic uncertainty vs. annotator ambiguity
    proxy, colouring points by aleatoric uncertainty.  The function is
    self-contained and requires only matplotlib.

    Parameters
    ----------
    epistemic:
        1D array of per-sample epistemic uncertainty values.
    aleatoric:
        1D array of per-sample aleatoric uncertainty values (used for
        colour mapping).
    ambiguity:
        1D array of per-sample annotator ambiguity proxy values.
    out_path:
        If given, save the figure.  If ``None``, display interactively.
    rho:
        Optional pre-computed Spearman rho to annotate.  If ``None``,
        computed from ``epistemic`` and ``ambiguity`` via rank correlation.

    Returns
    -------
    pathlib.Path | None

    Notes
    -----
    Produces the second-order uncertainty visualization described in the
    accompanying paper, with no dependency on any external research codebase.
    """
    e = np.asarray(epistemic, dtype=np.float64)
    a = np.asarray(aleatoric, dtype=np.float64)
    amb = np.asarray(ambiguity, dtype=np.float64)
    if not (e.shape == a.shape == amb.shape):
        raise ValueError(
            f"epistemic, aleatoric, ambiguity must have the same shape; "
            f"got {e.shape}, {a.shape}, {amb.shape}"
        )
    if e.ndim != 1:
        raise ValueError(f"expected 1D arrays, got shape {e.shape}")

    # Compute Spearman rho if not provided.
    if rho is None:
        rho = _spearman_rho(e, amb)

    # Thin large arrays for visual clarity.
    MAX_POINTS = 5000
    if e.size > MAX_POINTS:
        seed_rng = np.random.default_rng(20260424)
        idx = seed_rng.permutation(e.size)[:MAX_POINTS]
        e_plot, a_plot, amb_plot = e[idx], a[idx], amb[idx]
    else:
        e_plot, a_plot, amb_plot = e, a, amb

    plt, _ = _get_plt_and_sns()
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    sc = ax.scatter(e_plot, amb_plot, c=a_plot, s=10, cmap="viridis", alpha=0.6)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.8)
    cbar.set_label("Aleatoric (nats)")
    ax.set_xlabel("Epistemic uncertainty (nats)")
    ax.set_ylabel("Annotator ambiguity proxy")
    ax.text(
        0.02, 0.97,
        f"Spearman rho = {rho:+.3f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "grey", "alpha": 0.85, "pad": 3},
    )
    fig.tight_layout()

    if out_path is not None:
        p = pathlib.Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p)
        plt.close(fig)
        return p.resolve()
    else:
        plt.show()
        plt.close(fig)
        return None


# ---------------------------------------------------------------------------
# Internal rank correlation (avoids scipy dependency)
# ---------------------------------------------------------------------------


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (average-rank for ties)."""
    import math
    xr = _rankdata(x)
    yr = _rankdata(y)
    xm = xr - xr.mean()
    ym = yr - yr.mean()
    denom = math.sqrt(float((xm ** 2).sum()) * float((ym ** 2).sum()))
    if denom == 0.0:
        return 0.0
    return float((xm * ym).sum() / denom)


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-rank utility."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Plot annotation simplex from a count CSV. "
            "Each row = one item, each column = one label class."
        )
    )
    parser.add_argument(
        "--count-csv", type=pathlib.Path, required=True,
        help="CSV file of shape (N_items, N_labels). No index column.",
    )
    parser.add_argument(
        "--out", type=pathlib.Path, required=True,
        help="Output figure path (e.g. fig.pdf or fig.png).",
    )
    parser.add_argument(
        "--ci-level", type=float, default=0.95,
        help="Bootstrap CI confidence level.  Default 0.95.",
    )
    parser.add_argument(
        "--n-bootstrap", type=int, default=1000,
        help="Number of bootstrap resamples.  Default 1000.",
    )
    args = parser.parse_args(argv)

    try:
        import pandas as pd  # type: ignore[import]
        df = pd.read_csv(args.count_csv, header=0)
        labels = list(df.columns)
        M = df.values.astype(np.float64)
    except Exception as exc:
        # Fallback to numpy loadtxt if pandas is not installed.
        M = np.loadtxt(args.count_csv, delimiter=",", skiprows=1)
        labels = None

    out = plot_annotation_simplex(
        M,
        labels=labels,
        out_path=args.out,
        ci_level=args.ci_level,
        n_bootstrap=args.n_bootstrap,
    )
    if out is not None:
        print(f"Saved figure to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
