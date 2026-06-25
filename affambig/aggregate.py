"""
affambig.aggregate — Aggregate evaluation protocol.

This module implements the aggregate-level evaluation protocol that is the
core positive contribution of the AURA / P1 paper.  While per-instance
ambiguity CIs fail at typical budgets (n≈5, K=28), the *aggregate* protocol
robustly distinguishes models.

Protocol
--------
Given two models A and B with per-instance soft predictions pred_a[i] and
pred_b[i], and reference annotation count vectors counts[i]:

1. Compute per-instance scores (e.g. S^shell, Gini-Simpson of predictions).
2. Compute aggregate scores as the mean over all instances.
3. Test whether the aggregate difference is significant via:
   a. Welch t-test on per-seed aggregate values (n_seeds groups).
   b. Per-instance Welch t-test on pooled per-seed instance scores.
   c. Bootstrap percentile CI on the aggregate difference.
4. Report Cohen's d (effect size) at the per-instance level.

The combination of (a)+(b)+(c) provides a conservative multi-pronged test.
A pair is considered "distinguishable" when the Welch t-test on aggregate
values is significant at alpha (primary), confirmed by (c) excluding zero.

References
----------
- Welch (1947): t-test for unequal variances
- Cohen (1988): effect sizes
- Efron (1979): bootstrap
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np
from scipy import stats as sp_stats

from affambig.functionals import s_shell_batch, gini_simpson_batch
from affambig.version import make_version_string


# ---------------------------------------------------------------------------
# Named results
# ---------------------------------------------------------------------------

class WelchResult(NamedTuple):
    """Welch t-test result with Cohen's d."""
    t_stat: float
    p_value: float
    cohen_d: float
    mean_a: float
    mean_b: float
    diff_a_minus_b: float
    std_a: float
    std_b: float
    n_a: int
    n_b: int


class BootstrapCIDiff(NamedTuple):
    """Bootstrap CI on the difference of means."""
    observed_diff: float
    ci_lo: float
    ci_hi: float
    excludes_zero: bool
    n_boot: int
    seed: int


class PairComparisonResult(NamedTuple):
    """Full result for one model pair comparison."""
    label_a: str
    label_b: str
    metric: str
    # Welch t on aggregate scores (n_seeds per group)
    aggregate_welch: WelchResult
    # Per-instance Welch t (pooled across seeds/instances)
    perinstance_welch: WelchResult
    # Bootstrap CI on aggregate difference
    boot_ci: BootstrapCIDiff
    # Mean per-instance scores
    mean_score_a: float
    mean_score_b: float
    distinguishable: bool    # p < alpha (aggregate Welch) AND boot CI excludes 0
    alpha: float
    version_string: str


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _welch(a: np.ndarray, b: np.ndarray) -> WelchResult:
    """Welch t-test + Cohen's d on two 1-D arrays."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)

    if na < 2 or nb < 2:
        return WelchResult(
            t_stat=float("nan"), p_value=float("nan"), cohen_d=float("nan"),
            mean_a=float(a.mean()) if na else float("nan"),
            mean_b=float(b.mean()) if nb else float("nan"),
            diff_a_minus_b=float(a.mean() - b.mean()) if (na and nb) else float("nan"),
            std_a=0.0, std_b=0.0, n_a=na, n_b=nb,
        )

    t, p = sp_stats.ttest_ind(a, b, equal_var=False)
    # Pooled std for Cohen's d
    s_pooled = float(np.sqrt(
        ((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2)
    ))
    d = float((a.mean() - b.mean()) / s_pooled) if s_pooled > 1e-30 else 0.0

    return WelchResult(
        t_stat=float(t), p_value=float(p), cohen_d=d,
        mean_a=float(a.mean()), mean_b=float(b.mean()),
        diff_a_minus_b=float(a.mean() - b.mean()),
        std_a=float(a.std(ddof=1)), std_b=float(b.std(ddof=1)),
        n_a=na, n_b=nb,
    )


def _bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 0,
    alpha: float = 0.05,
) -> BootstrapCIDiff:
    """Bootstrap percentile CI on mean(a) − mean(b)."""
    rng = np.random.default_rng(seed)
    obs = float(a.mean() - b.mean())
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(a, size=len(a), replace=True).mean() - \
                   rng.choice(b, size=len(b), replace=True).mean()
    lo = float(np.percentile(diffs, 100.0 * alpha / 2.0))
    hi = float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0)))
    return BootstrapCIDiff(
        observed_diff=obs, ci_lo=lo, ci_hi=hi,
        excludes_zero=(lo > 0 or hi < 0),
        n_boot=n_boot, seed=seed,
    )


# ---------------------------------------------------------------------------
# Per-instance score computation
# ---------------------------------------------------------------------------

def compute_per_instance_s_shell(
    counts_matrix: np.ndarray,
    pred_matrix: np.ndarray,
) -> np.ndarray:
    """
    Compute per-instance S^shell scores.

    Parameters
    ----------
    counts_matrix : np.ndarray, shape (N, K)
    pred_matrix : np.ndarray, shape (N, K)

    Returns
    -------
    np.ndarray, shape (N,)
    """
    results = s_shell_batch(counts_matrix, pred_matrix)
    return np.array([r.value for r in results])


def compute_per_instance_gini(counts_matrix: np.ndarray) -> np.ndarray:
    """
    Compute per-instance Gini-Simpson of annotation distributions.

    Parameters
    ----------
    counts_matrix : np.ndarray, shape (N, K)

    Returns
    -------
    np.ndarray, shape (N,)
    """
    results = gini_simpson_batch(counts_matrix)
    return np.array([r.value for r in results])


# ---------------------------------------------------------------------------
# Core: compare two models
# ---------------------------------------------------------------------------

def compare_models(
    counts_matrix: np.ndarray,
    pred_a_seeds: Sequence[np.ndarray],
    pred_b_seeds: Sequence[np.ndarray],
    *,
    label_a: str = "model_a",
    label_b: str = "model_b",
    metric: str = "s_shell",
    alpha: float = 0.05,
    n_boot: int = 5000,
    boot_seed: int = 0,
) -> PairComparisonResult:
    """
    Compare two models on aggregate ambiguity-aware scores.

    This is the main function of the aggregate evaluation protocol.

    Protocol steps
    --------------
    1. For each seed in pred_a_seeds / pred_b_seeds, compute the per-instance
       scores and then the aggregate (mean) score.
    2. Welch t-test on the aggregate scores (one value per seed per model).
       This is the primary significance test.
    3. Welch t-test on all pooled per-instance scores (across seeds).
       Provides Cohen's d at the per-instance level (more stable effect size
       than aggregate Cohen's d with only n_seeds values).
    4. Bootstrap CI on the difference in aggregate scores.

    A pair is "distinguishable" when:
      * aggregate Welch t-test p < alpha, AND
      * bootstrap CI on aggregate difference excludes zero.

    Parameters
    ----------
    counts_matrix : np.ndarray, shape (N, K)
        Annotation count vectors (reference).  Same for all seeds.
    pred_a_seeds : sequence of np.ndarray, each shape (N_i, K)
        Model A predictions, one array per seed.  N_i may be <= N.
    pred_b_seeds : sequence of np.ndarray, each shape (N_i, K)
        Model B predictions, one array per seed.
    label_a : str
    label_b : str
    metric : str
        "s_shell" or "gini_pred" (Gini-Simpson of prediction distribution).
        "s_shell" is the primary metric for ambiguity-aware evaluation.
    alpha : float
    n_boot : int
    boot_seed : int

    Returns
    -------
    PairComparisonResult
    """
    if metric == "s_shell":
        def _score_fn(counts_sub: np.ndarray, preds: np.ndarray) -> np.ndarray:
            return compute_per_instance_s_shell(counts_sub, preds)
    elif metric == "gini_pred":
        def _score_fn(counts_sub: np.ndarray, preds: np.ndarray) -> np.ndarray:
            # Gini-Simpson of prediction distribution
            preds_norm = preds / (preds.sum(axis=1, keepdims=True) + 1e-30)
            return 1.0 - np.sum(preds_norm ** 2, axis=1)
    else:
        raise ValueError(f"Unknown metric '{metric}'. Choose 's_shell' or 'gini_pred'.")

    # Per-seed aggregate scores
    agg_a: list[float] = []
    agg_b: list[float] = []
    pi_a_list: list[np.ndarray] = []
    pi_b_list: list[np.ndarray] = []

    N = len(counts_matrix)

    for preds in pred_a_seeds:
        preds = np.asarray(preds, dtype=float)
        n_i = min(N, len(preds))
        scores = _score_fn(counts_matrix[:n_i], preds[:n_i])
        agg_a.append(float(scores.mean()))
        pi_a_list.append(scores)

    for preds in pred_b_seeds:
        preds = np.asarray(preds, dtype=float)
        n_i = min(N, len(preds))
        scores = _score_fn(counts_matrix[:n_i], preds[:n_i])
        agg_b.append(float(scores.mean()))
        pi_b_list.append(scores)

    agg_a_arr = np.array(agg_a)
    agg_b_arr = np.array(agg_b)
    pi_a_arr = np.concatenate(pi_a_list) if pi_a_list else np.array([])
    pi_b_arr = np.concatenate(pi_b_list) if pi_b_list else np.array([])

    agg_welch = _welch(agg_a_arr, agg_b_arr)
    pi_welch = _welch(pi_a_arr, pi_b_arr)
    boot = _bootstrap_diff(agg_a_arr, agg_b_arr, n_boot=n_boot, seed=boot_seed, alpha=alpha)

    distinguishable = (
        not np.isnan(agg_welch.p_value)
        and agg_welch.p_value < alpha
        and boot.excludes_zero
    )

    vs = make_version_string(
        metric,
        ci_method="welch_t+bootstrap",
        alpha=alpha,
        n_boot=n_boot,
        seed=boot_seed,
    )

    return PairComparisonResult(
        label_a=label_a,
        label_b=label_b,
        metric=metric,
        aggregate_welch=agg_welch,
        perinstance_welch=pi_welch,
        boot_ci=boot,
        mean_score_a=float(agg_a_arr.mean()) if len(agg_a_arr) else float("nan"),
        mean_score_b=float(agg_b_arr.mean()) if len(agg_b_arr) else float("nan"),
        distinguishable=distinguishable,
        alpha=alpha,
        version_string=vs,
    )


def compare_models_multi(
    counts_matrix: np.ndarray,
    model_preds: dict[str, list[np.ndarray]],
    pairs: list[tuple[str, str]],
    *,
    metric: str = "s_shell",
    alpha: float = 0.05,
    n_boot: int = 5000,
    boot_seed: int = 0,
) -> list[PairComparisonResult]:
    """
    Run compare_models() for multiple model pairs.

    Parameters
    ----------
    counts_matrix : np.ndarray, shape (N, K)
    model_preds : dict mapping model name -> list of per-seed pred matrices
    pairs : list of (name_a, name_b) tuples
    metric : str
    alpha, n_boot, boot_seed : as in compare_models

    Returns
    -------
    list of PairComparisonResult, one per pair
    """
    results = []
    for name_a, name_b in pairs:
        if name_a not in model_preds or name_b not in model_preds:
            raise KeyError(f"Model '{name_a}' or '{name_b}' not in model_preds")
        r = compare_models(
            counts_matrix,
            model_preds[name_a],
            model_preds[name_b],
            label_a=name_a,
            label_b=name_b,
            metric=metric,
            alpha=alpha,
            n_boot=n_boot,
            boot_seed=boot_seed,
        )
        results.append(r)
    return results
