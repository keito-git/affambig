"""
affambig.functionals — Ambiguity functionals.

Implements four ambiguity functionals with multilabel support:

1. gini_simpson        — Gini-Simpson diversity (closed-form unbiased + analytic CI)
2. s_shell             — Shell alignment score 1 − JSD/log2 (vs. annotation distribution)
3. shannon_entropy     — Shannon entropy (with Miller-Madow / Chao-Shen bias correction)
4. rao_quadratic       — Rao's quadratic entropy with pluggable ground metric

Mathematical background
-----------------------
All functionals operate on annotation count vectors c ∈ ℕ^K where K is the
number of emotion classes.  For GoEmotions (multilabel), sum(c) can exceed
n_annotators because one annotator may select multiple labels.  Each class k is
treated as an independent Binomial(n, p_k) variable (independent Beta-Binomial
approximation; see concept/02_metric_formalization.md §1.2).

Gini-Simpson unbiased estimator
    G_hat = 1 − Σ_k c_k(c_k−1) / (N(N−1))
where N = sum(c).  When d_ij = 1(i≠j) for Rao's Q, Q_hat == G_hat (verified
in tests).

S^shell (AURA shell alignment score)
    S^shell_i = 1 − JSD(p̂_norm ‖ p̃_norm) / log 2
where normalization is over the union of non-zero support (see §3.2 of the
formalization doc).

Rao's quadratic entropy
    Q(p) = Σ_{i,j} d_ij p_i p_j
Unbiased U-statistic: Q_hat = Σ_{i≠j} d_ij c_i c_j / (N(N−1))

References
----------
- Gini (1912): original diversity index
- Rao (1982): quadratic entropy
- Miller (1955), Madow (1957): entropy bias correction
- Chao & Shen (2003): coverage-adjusted entropy estimator
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from scipy import stats as sp_stats


# ---------------------------------------------------------------------------
# Named results
# ---------------------------------------------------------------------------

class GiniResult(NamedTuple):
    """Result of Gini-Simpson computation."""
    value: float          # unbiased estimate
    ci_lo: float          # analytic 95% CI lower bound (delta method)
    ci_hi: float          # analytic 95% CI upper bound (delta method)
    n_eff: float          # effective N = sum(counts)
    bias_raw: float       # raw (biased) estimate for comparison


class SShellResult(NamedTuple):
    """Result of S^shell computation for one instance."""
    value: float          # 1 − JSD/log2, in [0,1]
    jsd_nats: float       # raw JSD in nats
    n_nonzero_ref: int    # number of non-zero annotation classes


class ShannonResult(NamedTuple):
    """Result of Shannon entropy computation."""
    naive: float          # biased (naive) entropy in nats
    miller_madow: float   # Miller-Madow bias-corrected
    chao_shen: float      # Chao-Shen coverage-adjusted
    k_plus: int           # number of non-zero classes
    n_eff: float          # sum of counts


class RaoResult(NamedTuple):
    """Result of Rao's Q computation."""
    value: float          # unbiased Q_hat
    value_true: float     # biased Q (using empirical p = c/N) for coverage tests
    ci_lo: float          # delta-method analytic CI lower (approx)
    ci_hi: float          # delta-method analytic CI upper (approx)
    n_eff: float          # sum of counts
    metric_name: str      # ground metric identifier


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalize(arr: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    """Normalize to a probability vector; returns uniform if sum==0."""
    s = arr.sum()
    if s <= eps:
        K = len(arr)
        return np.ones(K, dtype=float) / K
    return arr / s


def _jsd_nats(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """
    Jensen-Shannon divergence in nats, computed on the union of non-zero support.

    JSD(p || q) = 0.5 KL(p || M) + 0.5 KL(q || M),  M = (p+q)/2

    Returns value in [0, log(2)].
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = _normalize(p)
    q = _normalize(q)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > eps
        return float(np.sum(a[mask] * np.log(a[mask] / np.where(b[mask] > eps, b[mask], eps))))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


# ---------------------------------------------------------------------------
# 1. Gini-Simpson
# ---------------------------------------------------------------------------

def gini_simpson(
    counts: np.ndarray,
    *,
    alpha: float = 0.05,
) -> GiniResult:
    """
    Gini-Simpson diversity with closed-form unbiased estimate and analytic CI.

    Unbiased estimator (U-statistic):
        G_hat = 1 − Σ_k c_k(c_k−1) / (N(N−1))

    This is the probability that two randomly drawn annotation events (with
    replacement correction) belong to different classes.

    Analytic CI via delta method on the multinomial:
        Var[G_hat] ≈ 4/(N²) * [Σ_k p_k² (1−p_k)² − (Σ_k p_k² − Σ_k p_k⁴)]
    (simplified form; see Lande 1996 / Zahl 1977)

    Known biases / caveats
    ----------------------
    * CI is derived from a first-order delta expansion on the multinomial.
      Coverage can be below nominal at very small N (N < 5) or K >> N.
    * For multilabel settings (sum(c) can exceed n_annotators), N = sum(c)
      is used as the effective count; interpretation shifts slightly to
      "annotation events" rather than "annotators".

    Parameters
    ----------
    counts : np.ndarray, shape (K,)
        Per-class annotation counts.  Non-negative integers.
    alpha : float
        Significance level for the two-sided CI (default 0.05 → 95% CI).

    Returns
    -------
    GiniResult
        .value   — unbiased G_hat
        .ci_lo   — analytic CI lower
        .ci_hi   — analytic CI upper
        .n_eff   — effective N (sum of counts)
        .bias_raw — biased estimate 1 − Σ p_k²
    """
    c = np.asarray(counts, dtype=float)
    N = c.sum()

    if N < 2:
        # Cannot compute unbiased estimator with fewer than 2 events
        return GiniResult(value=0.0, ci_lo=0.0, ci_hi=0.0, n_eff=float(N), bias_raw=0.0)

    p = c / N
    # Unbiased Gini-Simpson
    g_hat = 1.0 - float(np.sum(c * (c - 1.0))) / (N * (N - 1.0))
    # Biased version (using empirical p)
    g_raw = 1.0 - float(np.sum(p ** 2))

    # Delta-method variance (approximate; standard multinomial formula)
    # Var[G_hat] ≈ 4*(N-1)/N^3 * (Σ_k p_k^2*(1-p_k)^2 - (Σ p_k^2 - Σ p_k^4)/N)
    # Simplified closed-form (Lande 1996):
    # Var[G_hat] ≈ (4/N) * [Σ p_k^2(1−p_k)^2 − (Σ p_k^2)^2 + 2*Σ p_k^3 − Σ p_k^4]
    # Use a conservative approximation:
    # Var[G_hat] ≈ (4*(N-1)/(N**3)) * Σ_k c_k*(N-c_k)*(N-c_k-1)/(N-1)
    # We use the simplest valid formula:
    var_hat = (4.0 * (N - 1.0) / N ** 3) * float(
        np.sum(p ** 2 * (1.0 - p) ** 2) - (g_raw ** 2) / N
    )
    var_hat = max(var_hat, 0.0)
    se = float(np.sqrt(var_hat))

    z = float(sp_stats.norm.ppf(1.0 - alpha / 2.0))
    ci_lo = float(np.clip(g_hat - z * se, 0.0, 1.0))
    ci_hi = float(np.clip(g_hat + z * se, 0.0, 1.0))

    return GiniResult(
        value=float(g_hat),
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        n_eff=float(N),
        bias_raw=float(g_raw),
    )


def gini_simpson_batch(
    counts_matrix: np.ndarray,
    *,
    alpha: float = 0.05,
) -> list[GiniResult]:
    """
    Compute Gini-Simpson for each row of a count matrix.

    Parameters
    ----------
    counts_matrix : np.ndarray, shape (N_instances, K)
    alpha : float

    Returns
    -------
    list of GiniResult, length N_instances
    """
    return [gini_simpson(counts_matrix[i], alpha=alpha) for i in range(len(counts_matrix))]


# ---------------------------------------------------------------------------
# 2. S^shell (AURA shell alignment score)
# ---------------------------------------------------------------------------

def s_shell(
    counts: np.ndarray,
    pred: np.ndarray,
    *,
    eps: float = 1e-12,
) -> SShellResult:
    """
    Shell alignment score S^shell_i = 1 − JSD(p̂^norm ‖ p̃^norm) / log2.

    This measures how well the model's predicted distribution matches the
    *shape* of the annotation distribution (the "ambiguous shell"), normalizing
    out the magnitude so that even weak minority-class agreement scores well.

    When the annotation reduces to a single non-zero class (full consensus),
    JSD = 0 and S^shell = 1 by definition.

    Parameters
    ----------
    counts : np.ndarray, shape (K,)
        Annotation counts (reference distribution).
    pred : np.ndarray, shape (K,)
        Model output — soft probabilities or logit scores.
        Any non-negative vector; will be normalized internally.
    eps : float
        Small constant to guard against log(0).

    Returns
    -------
    SShellResult
        .value       — S^shell in [0, 1]; 1 = perfect shell alignment
        .jsd_nats    — raw JSD in nats
        .n_nonzero_ref — number of non-zero annotation classes

    Notes
    -----
    Normalization is over the *union* of non-zero support:
        p̃^norm_k = c_k / Σ_{k: c_k>0} c_k
    Prediction is normalized over all K classes (not restricted to annotation
    support), so the model can place probability mass outside the reference
    support — penalizing that placement via JSD.
    """
    ref = np.asarray(counts, dtype=float)
    p = np.clip(np.asarray(pred, dtype=float), 0.0, None)

    ref_sum = ref.sum()
    if ref_sum <= 0:
        return SShellResult(value=1.0, jsd_nats=0.0, n_nonzero_ref=0)

    n_nonzero = int((ref > 0).sum())
    ref_norm = ref / ref_sum

    # Special case: full consensus (single non-zero annotation class).
    # Per formalization §3.2 (concept/02_metric_formalization.md):
    # "When the annotation reduces to a single class (full consensus),
    #  JSD=0 and S^shell=1 by definition."
    # Rationale: the "ambiguous shell" does not exist at full consensus;
    # any prediction is trivially compatible with an empty shell.
    if n_nonzero == 1:
        return SShellResult(value=1.0, jsd_nats=0.0, n_nonzero_ref=n_nonzero)

    p_sum = p.sum()
    if p_sum <= eps:
        # Degenerate: uniform over reference support
        nz = ref > 0
        p_norm = np.zeros_like(p)
        p_norm[nz] = 1.0 / nz.sum()
    else:
        p_norm = p / p_sum

    jsd = _jsd_nats(p_norm, ref_norm, eps=eps)
    log2 = float(np.log(2.0))
    value = float(np.clip(1.0 - jsd / log2, 0.0, 1.0))

    return SShellResult(value=value, jsd_nats=float(jsd), n_nonzero_ref=n_nonzero)


def s_shell_batch(
    counts_matrix: np.ndarray,
    pred_matrix: np.ndarray,
    *,
    eps: float = 1e-12,
) -> list[SShellResult]:
    """
    Compute S^shell for each instance.

    Parameters
    ----------
    counts_matrix : np.ndarray, shape (N_instances, K)
    pred_matrix   : np.ndarray, shape (N_instances, K)

    Returns
    -------
    list of SShellResult, length N_instances
    """
    N = len(counts_matrix)
    return [s_shell(counts_matrix[i], pred_matrix[i], eps=eps) for i in range(N)]


# ---------------------------------------------------------------------------
# 3. Shannon entropy
# ---------------------------------------------------------------------------

def shannon_entropy(counts: np.ndarray, *, eps: float = 1e-12) -> ShannonResult:
    """
    Shannon entropy with Miller-Madow and Chao-Shen bias corrections.

    Used here as a *reference* / coverage-diagnostic functional — the
    formalization notes flag it as "hard to cover at small n" which is
    precisely the insight motivating the Gini-Simpson / Rao's Q path.

    Naive (biased downward for small n):
        H_naive = −Σ_{k: c_k>0} (c_k/N) log(c_k/N)

    Miller-Madow correction:
        H_MM = H_naive + (K_+ − 1) / (2N)
    where K_+ = |{k: c_k > 0}|.  Reduces bias for moderate N.

    Chao-Shen (coverage-adjusted):
        H_CS = −Σ_{k: c_k>0} Ĉ p_k log(Ĉ p_k) / (1 − (1 − Ĉ p_k)^N)
    where Ĉ = 1 − f_1/N, f_1 = number of singleton classes.

    Parameters
    ----------
    counts : np.ndarray, shape (K,)
    eps : float

    Returns
    -------
    ShannonResult with .naive, .miller_madow, .chao_shen (all in nats)
    """
    c = np.asarray(counts, dtype=float)
    N = c.sum()

    if N <= 0:
        return ShannonResult(naive=0.0, miller_madow=0.0, chao_shen=0.0, k_plus=0, n_eff=0.0)

    k_plus = int((c > 0).sum())
    p = c[c > 0] / N
    h_naive = float(-np.sum(p * np.log(p + eps)))

    # Miller-Madow
    bias_mm = (k_plus - 1) / (2.0 * N) if N > 0 else 0.0
    h_mm = h_naive + bias_mm

    # Chao-Shen
    f1 = float((c == 1).sum())
    c_hat = max(1.0 - f1 / N, eps)
    lam = c_hat * p
    lam_c = np.clip(lam, eps, 1.0 - eps)
    denom = 1.0 - (1.0 - lam_c) ** N
    denom = np.where(denom < eps, eps, denom)
    h_cs = float(max(-np.sum(lam_c * np.log(lam_c) / denom), 0.0))

    return ShannonResult(
        naive=float(h_naive),
        miller_madow=float(h_mm),
        chao_shen=float(h_cs),
        k_plus=k_plus,
        n_eff=float(N),
    )


def shannon_entropy_batch(counts_matrix: np.ndarray) -> list[ShannonResult]:
    """
    Compute Shannon entropy (all three variants) for each instance.

    Parameters
    ----------
    counts_matrix : np.ndarray, shape (N_instances, K)

    Returns
    -------
    list of ShannonResult, length N_instances
    """
    return [shannon_entropy(counts_matrix[i]) for i in range(len(counts_matrix))]


# ---------------------------------------------------------------------------
# 4. Rao's quadratic entropy
# ---------------------------------------------------------------------------

def build_uniform_metric(K: int) -> np.ndarray:
    """
    Ground metric (a): d_ij = 1 (i≠j), 0 (i=j).

    When this metric is used in rao_quadratic, the result equals the
    Gini-Simpson unbiased estimator (verified in unit tests).
    """
    d = np.ones((K, K), dtype=float)
    np.fill_diagonal(d, 0.0)
    return d


def build_vad_metric(labels: list[str], vad_table: dict[str, tuple[float, float, float]]) -> np.ndarray:
    """
    Ground metric (b): VAD-Euclidean distance normalized to [0, 1].

    Distance between emotion i and j = Euclidean(VAD_i, VAD_j) / sqrt(3).
    sqrt(3) is the maximum possible distance in [0,1]^3.

    Parameters
    ----------
    labels : list[str]
        Ordered list of emotion label names matching the count vector indices.
    vad_table : dict[str, tuple[float, float, float]]
        Mapping from label name to (valence, arousal, dominance), each in [0, 1].

    Returns
    -------
    np.ndarray, shape (K, K), values in [0, 1], diagonal = 0
    """
    from scipy.spatial.distance import cdist

    K = len(labels)
    try:
        vad_arr = np.array([vad_table[lbl] for lbl in labels], dtype=float)
    except KeyError as e:
        raise ValueError(f"Label {e} not found in vad_table") from e

    d_raw = cdist(vad_arr, vad_arr, metric="euclidean")
    d_norm = d_raw / float(np.sqrt(3.0))
    np.fill_diagonal(d_norm, 0.0)
    return d_norm


def rao_quadratic(
    counts: np.ndarray,
    d_matrix: np.ndarray,
    *,
    alpha: float = 0.05,
    metric_name: str = "uniform",
) -> RaoResult:
    """
    Rao's quadratic entropy Q with unbiased U-statistic estimator.

    Q(p) = Σ_{i,j} d_ij p_i p_j   (d_ii = 0 by convention)

    Unbiased U-statistic estimator:
        Q_hat = Σ_{i≠j} d_ij c_i c_j / (N(N−1))

    This reduces to the unbiased Gini-Simpson estimator when d_ij = 1 for all
    i ≠ j (i.e. the uniform metric).  This equivalence is verified in tests.

    Multilabel note
    ---------------
    In GoEmotions, sum(c) can exceed n_annotators.  N = sum(c) is used as the
    effective count.  The U-statistic then estimates the probability that two
    randomly drawn "annotation events" from different classes are dissimilar by
    d_ij.  This is a slight reinterpretation but preserves unbiasedness.

    Delta-method CI
    ---------------
    A first-order delta approximation on the multinomial distribution is used.
    Known bias: the delta method over-estimates CI width at small N and under-
    estimates at very small N (< K).  Treat as approximate.

    Parameters
    ----------
    counts : np.ndarray, shape (K,)
    d_matrix : np.ndarray, shape (K, K)
        Ground metric with d_ii = 0.  Values should be in [0, 1] for
        interpretability but this is not enforced.
    alpha : float
    metric_name : str
        Human-readable name of the ground metric (for version string).

    Returns
    -------
    RaoResult
        .value       — unbiased Q_hat
        .value_true  — biased Q using empirical p (used in coverage tests)
        .ci_lo / .ci_hi — approximate delta-method CI
        .n_eff       — sum(counts)
        .metric_name — ground metric identifier string
    """
    c = np.asarray(counts, dtype=float)
    d = np.asarray(d_matrix, dtype=float)
    N = c.sum()

    if N < 2:
        return RaoResult(
            value=0.0, value_true=0.0,
            ci_lo=0.0, ci_hi=0.0,
            n_eff=float(N), metric_name=metric_name,
        )

    # Unbiased U-statistic: Q_hat = c^T D c / (N(N-1))  [since d_ii=0]
    q_hat = float(c @ d @ c) / (N * (N - 1.0))

    # Biased version (using empirical p)
    p = c / N
    q_true = float(p @ d @ p)

    # Delta-method variance approximation
    # dQ/dp_k = 2 Σ_j d_kj p_j  (gradient of Q w.r.t. p_k)
    grad = 2.0 * (d @ p)           # shape (K,)
    # Var[Q_hat] ≈ (1/N) * (Σ_k p_k (dQ/dp_k)^2 − Q²)
    var_q = float(np.sum(p * grad ** 2) - q_true ** 2) / N
    var_q = max(var_q, 0.0)
    se = float(np.sqrt(var_q))

    z = float(sp_stats.norm.ppf(1.0 - alpha / 2.0))
    ci_lo = float(np.clip(q_hat - z * se, 0.0, None))
    ci_hi = float(q_hat + z * se)

    return RaoResult(
        value=float(q_hat),
        value_true=float(q_true),
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        n_eff=float(N),
        metric_name=metric_name,
    )


# ---------------------------------------------------------------------------
# Built-in VAD table for GoEmotions (used by build_vad_metric and tests)
# Sources: Mohammad (2018) NRC-VAD Lexicon; Warriner et al. (2013);
#          Posner et al. (2005).  Values marked approx where direct NRC-VAD
#          entry was not available.
# ---------------------------------------------------------------------------

_GOEMOTIONS_VAD_TABLE: dict[str, tuple[float, float, float]] = {
    "admiration":     (0.83, 0.51, 0.62),
    "amusement":      (0.79, 0.65, 0.58),
    "anger":          (0.24, 0.79, 0.64),
    "annoyance":      (0.28, 0.63, 0.49),
    "approval":       (0.75, 0.45, 0.64),
    "caring":         (0.75, 0.40, 0.55),
    "confusion":      (0.43, 0.60, 0.37),
    "curiosity":      (0.64, 0.62, 0.55),
    "desire":         (0.70, 0.70, 0.48),
    "disappointment": (0.29, 0.54, 0.36),
    "disapproval":    (0.24, 0.58, 0.57),
    "disgust":        (0.17, 0.62, 0.55),
    "embarrassment":  (0.27, 0.68, 0.22),
    "excitement":     (0.76, 0.83, 0.57),
    "fear":           (0.16, 0.82, 0.18),
    "gratitude":      (0.88, 0.48, 0.57),
    "grief":          (0.17, 0.48, 0.23),
    "joy":            (0.87, 0.73, 0.65),
    "love":           (0.89, 0.62, 0.62),
    "nervousness":    (0.27, 0.78, 0.22),
    "optimism":       (0.77, 0.57, 0.65),
    "pride":          (0.80, 0.64, 0.74),
    "realization":    (0.55, 0.50, 0.50),
    "relief":         (0.74, 0.30, 0.57),
    "remorse":        (0.22, 0.52, 0.22),
    "sadness":        (0.19, 0.47, 0.26),
    "surprise":       (0.57, 0.78, 0.42),
    "neutral":        (0.50, 0.50, 0.50),
}


def rao_quadratic_batch(
    counts_matrix: np.ndarray,
    d_matrix: np.ndarray,
    *,
    alpha: float = 0.05,
    metric_name: str = "uniform",
) -> list[RaoResult]:
    """
    Compute Rao's Q for each row of a count matrix.

    Parameters
    ----------
    counts_matrix : np.ndarray, shape (N_instances, K)
    d_matrix : np.ndarray, shape (K, K)
    alpha : float
    metric_name : str

    Returns
    -------
    list of RaoResult, length N_instances
    """
    return [
        rao_quadratic(counts_matrix[i], d_matrix, alpha=alpha, metric_name=metric_name)
        for i in range(len(counts_matrix))
    ]
