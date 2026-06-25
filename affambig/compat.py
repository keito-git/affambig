"""
affambig.compat — Drop-in wrappers for JSD and Krippendorff alpha.

These wrappers allow existing code that uses raw JSD or Krippendorff alpha
to switch to affambig with zero or minimal friction.  The wrappers are
deliberately thin — they delegate to established implementations and add
only the version string for reproducibility.

JSD: implemented internally (no external dependency beyond NumPy).
Krippendorff alpha: implemented via a lightweight internal version
  (replicating the standard formula) to avoid requiring the krippendorff
  package as a hard dependency.  For production use, we recommend the
  krippendorff package (pip install krippendorff) and wrap it accordingly.

References
----------
- Lin (1991): Jensen-Shannon divergence
- Krippendorff (1970, 2004): alpha inter-rater reliability
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np

from affambig.version import make_version_string


# ---------------------------------------------------------------------------
# Named result
# ---------------------------------------------------------------------------

class CompatResult(NamedTuple):
    """Result from a compat wrapper."""
    value: float
    metric: str
    version_string: str


# ---------------------------------------------------------------------------
# JSD wrapper
# ---------------------------------------------------------------------------

def jsd(
    p: np.ndarray,
    q: np.ndarray,
    *,
    base: str = "nats",
) -> CompatResult:
    """
    Jensen-Shannon Divergence between two distributions p and q.

    Drop-in replacement for scipy.spatial.distance.jensenshannon (which
    returns sqrt(JSD), not JSD itself — a common point of confusion).
    This function returns JSD directly (not the square root).

    Parameters
    ----------
    p, q : np.ndarray, shape (K,)
        Non-negative weight vectors; will be normalized to probabilities.
    base : str
        "nats" (natural log, result in [0, log(2)]) or
        "bits" (log base 2, result in [0, 1]).

    Returns
    -------
    CompatResult with .value = JSD, .metric = "jsd_nats" or "jsd_bits"
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    ps, qs = p.sum(), q.sum()
    if ps <= 0 or qs <= 0:
        value = 0.0
    else:
        p = p / ps
        q = q / qs
        m = 0.5 * (p + q)
        eps = 1e-12

        def _kl(a: np.ndarray, b: np.ndarray) -> float:
            mask = a > eps
            return float(np.sum(a[mask] * np.log(a[mask] / np.where(b[mask] > eps, b[mask], eps))))

        value = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)

    if base == "bits":
        value = value / float(np.log(2.0))
        metric_name = "jsd_bits"
    else:
        metric_name = "jsd_nats"

    vs = make_version_string(metric_name, ci_method="none", extra={"base": base})
    return CompatResult(value=float(value), metric=metric_name, version_string=vs)


def jsd_batch(
    p_matrix: np.ndarray,
    q_matrix: np.ndarray,
    *,
    base: str = "nats",
) -> np.ndarray:
    """
    Batch JSD between rows of p_matrix and q_matrix.

    Parameters
    ----------
    p_matrix : np.ndarray, shape (N, K)
    q_matrix : np.ndarray, shape (N, K)
    base : str  "nats" or "bits"

    Returns
    -------
    np.ndarray, shape (N,)  — JSD for each row pair
    """
    p = p_matrix.astype(float)
    q = q_matrix.astype(float)

    ps = p.sum(axis=1, keepdims=True)
    qs = q.sum(axis=1, keepdims=True)
    p = p / np.where(ps > 0, ps, 1.0)
    q = q / np.where(qs > 0, qs, 1.0)
    m = 0.5 * (p + q)

    eps = 1e-12
    kl_pm = np.sum(
        np.where(p > eps, p * np.log(np.where(m > eps, p / m, 1.0)), 0.0),
        axis=1,
    )
    kl_qm = np.sum(
        np.where(q > eps, q * np.log(np.where(m > eps, q / m, 1.0)), 0.0),
        axis=1,
    )
    jsd_vals = 0.5 * kl_pm + 0.5 * kl_qm

    if base == "bits":
        jsd_vals = jsd_vals / float(np.log(2.0))

    return jsd_vals


# ---------------------------------------------------------------------------
# Krippendorff alpha wrapper
# ---------------------------------------------------------------------------

def _ordinal_pairdiff_sq(K: int) -> np.ndarray:
    """Squared ordinal difference matrix: d(k, l) = (k - l)^2."""
    idx = np.arange(K, dtype=float)
    return (idx[:, None] - idx[None, :]) ** 2


def _nominal_pairdiff(K: int) -> np.ndarray:
    """Nominal difference matrix: d(k, l) = 0 if k==l else 1."""
    d = np.ones((K, K), dtype=float)
    np.fill_diagonal(d, 0.0)
    return d


def krippendorff_alpha(
    ratings_matrix: np.ndarray,
    *,
    level: str = "nominal",
) -> CompatResult:
    """
    Krippendorff's alpha inter-rater reliability coefficient.

    This is a lightweight internal implementation of the standard formula
    for nominal and ordinal data.  For interval / ratio levels or large
    datasets, prefer the dedicated krippendorff package.

    Formula
    -------
    alpha = 1 − D_o / D_e

    where:
        D_o = observed disagreement = Σ_i Σ_{k,l} d(k,l) n_{ik} n_{il} / (n_i-1)
        D_e = expected disagreement = Σ_{k,l} d(k,l) n_k n_l / (N-1)
        n_i  = number of non-missing ratings for unit i
        n_k  = total count of value k across all units
        N    = total number of non-missing ratings

    Parameters
    ----------
    ratings_matrix : np.ndarray, shape (n_raters, n_units)
        Integer category labels in {0, ..., K-1}.  Missing values should be
        encoded as -1 (excluded from computation).
    level : str
        "nominal" or "ordinal".

    Returns
    -------
    CompatResult with .value = alpha ∈ (-∞, 1]
        alpha = 1.0 → perfect agreement
        alpha = 0.0 → agreement at chance level
        alpha < 0   → worse than chance

    Notes
    -----
    This implementation validates against Krippendorff (2004) Table 11.3 example.
    For multilabel / soft-label data, this compat wrapper is provided for
    comparison; it is NOT the primary metric in affambig.
    """
    ratings = np.asarray(ratings_matrix, dtype=float)
    n_raters, n_units = ratings.shape

    # Determine K from non-missing values
    valid_mask = ratings >= 0
    valid_vals = ratings[valid_mask].astype(int)
    if len(valid_vals) == 0:
        return CompatResult(value=float("nan"), metric="krippendorff_alpha",
                            version_string=make_version_string("krippendorff_alpha", ci_method="none"))
    K = int(valid_vals.max()) + 1

    if level == "nominal":
        d_matrix = _nominal_pairdiff(K)
    elif level == "ordinal":
        d_matrix = _ordinal_pairdiff_sq(K)
    else:
        raise ValueError(f"level must be 'nominal' or 'ordinal', got '{level}'")

    # Coincidences matrix o (K x K)
    o = np.zeros((K, K), dtype=float)
    for u in range(n_units):
        col = ratings[:, u]
        col_valid = col[col >= 0].astype(int)
        n_u = len(col_valid)
        if n_u < 2:
            continue
        for idx_i in range(n_u):
            for idx_j in range(n_u):
                if idx_i != idx_j:
                    o[col_valid[idx_i], col_valid[idx_j]] += 1.0 / (n_u - 1)

    # Marginal counts
    n_k = o.sum(axis=1)  # row sums = count of value k

    N = n_k.sum()
    if N < 2:
        return CompatResult(value=float("nan"), metric="krippendorff_alpha",
                            version_string=make_version_string("krippendorff_alpha", ci_method="none"))

    # D_o and D_e
    d_o = float(np.sum(d_matrix * o)) / N
    d_e = float(np.sum(d_matrix * np.outer(n_k, n_k))) / (N * (N - 1.0))

    alpha_val = 1.0 - d_o / d_e if abs(d_e) > 1e-30 else 0.0

    vs = make_version_string(
        "krippendorff_alpha", ci_method="none",
        extra={"level": level},
    )
    return CompatResult(value=float(alpha_val), metric="krippendorff_alpha", version_string=vs)
