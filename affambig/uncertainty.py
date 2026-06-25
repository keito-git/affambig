"""
affambig.uncertainty — Three CI construction methods with explicit separation.

The three methods are intentionally implemented as *separate, named functions*
to make the methodological choice explicit in user code and reports.

CI method comparison (see the accompanying paper for the full coverage study):
----------------------------------------------------------------------
| Method     | Known bias                        | Coverage at K=28, n=5 |
|------------|-----------------------------------|------------------------|
| Bayesian   | Jeffreys prior; performs well at  | ~0.93 at K=3 (ChaosNLI)|
|            | small n; best for binary per-class | FAILS at K=28          |
| Bootstrap  | Under-covers at very small n/K;   | FAILS at K=28, n=5     |
| (percentile)| CI too narrow due to discreteness |                        |
| Delta      | Over-covers at small n; asymptotic | FAILS at K=28, n=5     |
|            | validity only; treats counts as   |                        |
|            | continuous                        |                        |

TL;DR at typical emotion annotation budgets (n≈5, K=28), *all three methods
fail to achieve nominal coverage at the per-instance level*.  This is the
central negative finding of P1.  Use aggregate-level evaluation instead.

References
----------
- Jeffreys (1946): prior for binomial parameter estimation
- Efron (1979): bootstrap confidence intervals
- Agresti & Coull (1998): better CI for binomial proportions
- Rao (1973): delta method for transformations of statistics
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from scipy import stats as sp_stats


# ---------------------------------------------------------------------------
# Named result types
# ---------------------------------------------------------------------------

class CIResult(NamedTuple):
    """A single confidence / credible interval result."""
    lo: float
    hi: float
    point_estimate: float
    method: str   # "bayesian", "bootstrap", or "delta"
    alpha: float


class PerClassCIResult(NamedTuple):
    """Per-class Beta credible interval for one annotation count vector."""
    lo: np.ndarray     # shape (K,)
    hi: np.ndarray     # shape (K,)
    mean: np.ndarray   # shape (K,), posterior means
    method: str
    alpha: float


# ---------------------------------------------------------------------------
# 1. Bayesian posterior predictive (Jeffreys prior)
# ---------------------------------------------------------------------------

def bayesian_ci_per_class(
    counts: np.ndarray,
    n_annotators: int,
    *,
    alpha: float = 0.05,
    bonferroni: bool = False,
) -> PerClassCIResult:
    """
    Jeffreys prior Beta posterior credible interval for each class independently.

    For each class k:
        Prior: p_k ~ Beta(0.5, 0.5)   [Jeffreys non-informative prior]
        Posterior: p_k | c_k ~ Beta(c_k + 0.5, n − c_k + 0.5)
        Posterior mean: (c_k + 0.5) / (n + 1)    [Krichevsky-Trofimov-style]

    Why Jeffreys vs. uniform (Laplace) prior?
        Jeffreys Beta(0.5, 0.5) is invariant to reparametrization and has
        been shown to reduce coverage bias for binary CIs compared to
        uniform Beta(1,1) (Agresti & Coull 1998).  For the multilabel
        setting where each class is an independent Binomial, Jeffreys is
        the standard choice.

    Known limitations
    -----------------
    * Independence assumption: class-level Beta intervals ignore between-class
      correlations (e.g. emotional co-occurrence).
    * Simultaneous validity: K independent 95% CIs have joint coverage well
      below 95%.  Use bonferroni=True for Bonferroni correction (conservative).
    * At K=28, n=5: even Bayesian CIs are too wide for practical per-instance
      use.  This is the "hard limit" characterised in the accompanying paper.

    Parameters
    ----------
    counts : np.ndarray, shape (K,)
        Per-class annotation counts (multilabel: sum may exceed n_annotators).
    n_annotators : int
        Number of annotators (denominator for the Binomial likelihood).
    alpha : float
        Significance level (default 0.05 → 95% CI).
    bonferroni : bool
        If True, apply Bonferroni correction: alpha_each = alpha / K.

    Returns
    -------
    PerClassCIResult
        .lo   shape (K,) — credible interval lower bounds
        .hi   shape (K,) — credible interval upper bounds
        .mean shape (K,) — posterior means
        .method "bayesian_jeffreys" or "bayesian_jeffreys_bonferroni"
        .alpha  (effective per-class alpha used)
    """
    c = np.asarray(counts, dtype=float)
    K = len(c)
    alpha_each = alpha / K if bonferroni else alpha
    method_name = "bayesian_jeffreys_bonferroni" if bonferroni else "bayesian_jeffreys"

    lo = np.zeros(K)
    hi = np.zeros(K)
    mean = np.zeros(K)

    for k in range(K):
        a = float(c[k]) + 0.5
        b = float(n_annotators) - float(c[k]) + 0.5
        b = max(b, 0.5)  # guard against multilabel: c_k can exceed n_annotators
        dist = sp_stats.beta(a, b)
        lo[k] = float(dist.ppf(alpha_each / 2.0))
        hi[k] = float(dist.ppf(1.0 - alpha_each / 2.0))
        mean[k] = float(a / (a + b))

    return PerClassCIResult(lo=lo, hi=hi, mean=mean, method=method_name, alpha=alpha_each)


def bayesian_ci_scalar(
    point_estimate: float,
    counts: np.ndarray,
    n_annotators: int,
    *,
    alpha: float = 0.05,
    n_samples: int = 10_000,
    seed: int = 42,
) -> CIResult:
    """
    Bayesian posterior predictive CI for a scalar functional via Monte Carlo.

    For each class k, sample p_k ~ Beta(c_k + 0.5, n − c_k + 0.5).
    Compute the functional for each sample; return the alpha/2 and 1−alpha/2
    quantiles.

    This is more flexible than the per-class interval and correctly propagates
    posterior uncertainty to arbitrary functionals.  It is slower than the
    analytic delta method but more principled for non-linear functionals.

    Known limitations
    -----------------
    * Independence assumption: classes sampled independently from Beta posteriors.
      Does not model cross-class correlations.
    * Multilabel: same reinterpretation as per-class CI above.
    * For scalar functionals, the posterior predictive distribution may be
      multimodal or heavy-tailed; interpret the quantile CI accordingly.

    Parameters
    ----------
    point_estimate : float
        The observed value of the functional (for reference; not used in CI).
    counts : np.ndarray, shape (K,)
    n_annotators : int
    alpha : float
    n_samples : int
        Number of posterior samples (default 10 000).
    seed : int

    Returns
    -------
    CIResult with method="bayesian_posterior_predictive"
    """
    c = np.asarray(counts, dtype=float)
    K = len(c)
    rng = np.random.default_rng(seed)

    # Sample p_k ~ Beta(c_k + 0.5, n − c_k + 0.5) for each k independently
    samples = np.zeros((n_samples, K))
    for k in range(K):
        a = float(c[k]) + 0.5
        b = float(n_annotators) - float(c[k]) + 0.5
        b = max(b, 0.5)
        samples[:, k] = rng.beta(a, b, size=n_samples)

    # Return quantiles of the raw samples (caller decides which functional to apply)
    # Here we return CI over the Gini-Simpson of the sampled distributions
    gs_samples = 1.0 - np.sum(samples ** 2, axis=1)
    lo = float(np.percentile(gs_samples, 100.0 * alpha / 2.0))
    hi = float(np.percentile(gs_samples, 100.0 * (1.0 - alpha / 2.0)))

    return CIResult(
        lo=lo, hi=hi, point_estimate=point_estimate,
        method="bayesian_posterior_predictive", alpha=alpha,
    )


# ---------------------------------------------------------------------------
# 2. Bootstrap percentile
# ---------------------------------------------------------------------------

def bootstrap_ci(
    counts: np.ndarray,
    n_annotators: int,
    functional_fn,
    *,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 42,
) -> CIResult:
    """
    Bootstrap percentile CI for an arbitrary functional of annotation counts.

    Re-samples annotation events from the observed multinomial distribution
    (treating c / n as the empirical distribution), computes the functional
    for each bootstrap replicate, and returns the percentile interval.

    Known limitations (IMPORTANT)
    ------------------------------
    * Under-coverage at small n: with n=5 and K=28, the empirical distribution
      is extremely sparse.  Bootstrap resamples cannot generate configurations
      not seen in the original 5 annotations, so the CI is too narrow.
      This is the "bootstrap under-coverage" bias described in the paper.
    * Discrete distribution: the count vector has only (n+1)^K possible values,
      so the bootstrap distribution is discrete and the percentile CI can be
      degenerate (lo == hi for many instances).
    * Recommended only when n is large enough to make the empirical distribution
      a reasonable approximation of the true distribution (n >> K in practice,
      or n >> K's effective dimension for structure-aware metrics).

    Parameters
    ----------
    counts : np.ndarray, shape (K,)
    n_annotators : int
        Number of annotators to re-sample in each bootstrap replicate.
    functional_fn : callable
        A function that takes counts (np.ndarray shape (K,)) and returns a float.
    alpha : float
    n_boot : int
        Number of bootstrap replicates (default 2000).
    seed : int

    Returns
    -------
    CIResult with method="bootstrap_percentile"
    """
    c = np.asarray(counts, dtype=float)
    N = c.sum()
    if N <= 0:
        return CIResult(lo=0.0, hi=0.0, point_estimate=0.0,
                        method="bootstrap_percentile", alpha=alpha)

    observed = functional_fn(c)
    rng = np.random.default_rng(seed)

    # Empirical distribution: probability of each of K classes
    p_emp = c / N

    boot_vals = np.zeros(n_boot)
    for b in range(n_boot):
        # Resample n_annotators annotation events from empirical distribution
        boot_counts = np.zeros_like(c)
        samples = rng.multinomial(n_annotators, p_emp)
        boot_counts[:] = samples
        boot_vals[b] = functional_fn(boot_counts)

    lo = float(np.percentile(boot_vals, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))

    return CIResult(
        lo=lo, hi=hi, point_estimate=float(observed),
        method="bootstrap_percentile", alpha=alpha,
    )


# ---------------------------------------------------------------------------
# 3. Delta method
# ---------------------------------------------------------------------------

def delta_ci_gini(
    counts: np.ndarray,
    *,
    alpha: float = 0.05,
) -> CIResult:
    """
    Delta-method analytic CI for the Gini-Simpson unbiased estimator.

    This is the closed-form analytic version.  The same result is embedded
    in GiniResult returned by functionals.gini_simpson().

    Known limitations
    -----------------
    * The delta method assumes asymptotic normality of G_hat, which requires
      large N relative to K.  At n=5, K=28, this assumption is violated.
    * Delta method consistently over-estimates CI width in coverage simulations,
      producing CIs that are too wide → nominal coverage
      is achieved but the CI is not tight.  This is the "delta over-coverage"
      bias.
    * Not recommended for n < 20 or K >> N.

    Parameters
    ----------
    counts : np.ndarray, shape (K,)
    alpha : float

    Returns
    -------
    CIResult with method="delta_method_gini"
    """
    from affambig.functionals import gini_simpson as _gs
    r = _gs(counts, alpha=alpha)
    return CIResult(
        lo=r.ci_lo, hi=r.ci_hi,
        point_estimate=r.value,
        method="delta_method_gini", alpha=alpha,
    )


def delta_ci_rao(
    counts: np.ndarray,
    d_matrix: np.ndarray,
    *,
    alpha: float = 0.05,
    metric_name: str = "uniform",
) -> CIResult:
    """
    Delta-method analytic CI for Rao's Q.

    Same asymptotic assumptions and limitations as delta_ci_gini.
    See functionals.rao_quadratic() for details.

    Parameters
    ----------
    counts : np.ndarray, shape (K,)
    d_matrix : np.ndarray, shape (K, K)
    alpha : float
    metric_name : str

    Returns
    -------
    CIResult with method="delta_method_rao"
    """
    from affambig.functionals import rao_quadratic as _rq
    r = _rq(counts, d_matrix, alpha=alpha, metric_name=metric_name)
    return CIResult(
        lo=r.ci_lo, hi=r.ci_hi,
        point_estimate=r.value,
        method="delta_method_rao", alpha=alpha,
    )


# ---------------------------------------------------------------------------
# Convenience: compute all three methods for one instance
# ---------------------------------------------------------------------------

def all_three_cis(
    counts: np.ndarray,
    n_annotators: int,
    *,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, CIResult]:
    """
    Compute Gini-Simpson CIs by all three methods for one instance.

    Returns a dict with keys "bayesian", "bootstrap", "delta" mapping to
    CIResult.  Useful for comparing CI widths and coverage behaviour.

    Parameters
    ----------
    counts : np.ndarray, shape (K,)
    n_annotators : int
    alpha : float
    n_boot : int
    seed : int

    Returns
    -------
    dict[str, CIResult]
    """
    from affambig.functionals import gini_simpson as _gs

    def _gini_fn(c: np.ndarray) -> float:
        return _gs(c, alpha=alpha).value

    delta_r = delta_ci_gini(counts, alpha=alpha)
    boot_r = bootstrap_ci(counts, n_annotators, _gini_fn, alpha=alpha, n_boot=n_boot, seed=seed)
    bay_r = bayesian_ci_scalar(
        point_estimate=_gini_fn(counts),
        counts=counts,
        n_annotators=n_annotators,
        alpha=alpha,
        n_samples=max(n_boot * 2, 5000),
        seed=seed,
    )

    return {"bayesian": bay_r, "bootstrap": boot_r, "delta": delta_r}
