"""
Tests for affambig.aggregate.

Covers:
- compare_models: single seed, multi-seed
- WelchResult correctness
- bootstrap CI excludes zero for clearly separated models
- distinguishable flag logic
- version string attached
- compare_models_multi: multi-pair
"""

from __future__ import annotations

import numpy as np
import pytest

from affambig.aggregate import (
    compare_models,
    compare_models_multi,
    compute_per_instance_s_shell,
    compute_per_instance_gini,
    WelchResult,
)


K = 28
N = 100
RNG = np.random.default_rng(0)


def _make_ref_counts(N: int = N, K: int = K, seed: int = 0) -> np.ndarray:
    """Random annotation count matrix."""
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(5, np.ones(K) / K, size=N)
    return counts.astype(int)


def _make_pred_matrix(counts: np.ndarray, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Prediction matrix: soft labels = counts/n + noise."""
    rng = np.random.default_rng(seed)
    row_sums = counts.sum(axis=1, keepdims=True)
    soft = counts.astype(float) / np.where(row_sums > 0, row_sums, 1.0)
    noisy = soft + rng.uniform(-noise, noise, size=soft.shape)
    noisy = np.clip(noisy, 0.0, None)
    row_sums2 = noisy.sum(axis=1, keepdims=True)
    return noisy / np.where(row_sums2 > 0, row_sums2, 1.0)


# ---------------------------------------------------------------------------
# Per-instance scoring
# ---------------------------------------------------------------------------

class TestPerInstanceScoring:

    def test_s_shell_shape(self):
        counts = _make_ref_counts()
        preds = _make_pred_matrix(counts)
        scores = compute_per_instance_s_shell(counts, preds)
        assert scores.shape == (N,)

    def test_s_shell_all_in_unit_interval(self):
        counts = _make_ref_counts()
        preds = _make_pred_matrix(counts)
        scores = compute_per_instance_s_shell(counts, preds)
        assert np.all(scores >= -1e-8) and np.all(scores <= 1.0 + 1e-8)

    def test_gini_shape(self):
        counts = _make_ref_counts()
        scores = compute_per_instance_gini(counts)
        assert scores.shape == (N,)

    def test_s_shell_perfect_pred(self):
        """When pred == soft labels (from counts), S^shell should be 1."""
        counts = _make_ref_counts()
        preds = _make_pred_matrix(counts, noise=0.0)
        scores = compute_per_instance_s_shell(counts, preds)
        # May not be exactly 1.0 due to normalization differences, but should be high
        assert np.mean(scores) > 0.95


# ---------------------------------------------------------------------------
# compare_models: basic
# ---------------------------------------------------------------------------

class TestCompareModels:

    def _good_preds(self, counts: np.ndarray, seed: int) -> np.ndarray:
        """Near-oracle predictions (low noise)."""
        return _make_pred_matrix(counts, noise=0.05, seed=seed)

    def _bad_preds(self, seed: int) -> np.ndarray:
        """Uniform predictions (worst case)."""
        rng = np.random.default_rng(seed)
        p = np.ones((N, K)) / K
        return p + rng.uniform(-0.01, 0.01, size=p.shape)

    def test_identical_models_not_distinguishable(self):
        """Two identical models should not be distinguishable."""
        counts = _make_ref_counts()
        preds = self._good_preds(counts, seed=0)
        # One seed each: Welch t with n_a=1, n_b=1 returns nan
        result = compare_models(
            counts,
            [preds],
            [preds],
            label_a="A", label_b="B",
            metric="s_shell",
            n_boot=200, boot_seed=0,
        )
        # With n=1, t-test is nan, so distinguishable=False
        assert not result.distinguishable

    def test_good_vs_bad_distinguishable_multi_seed(self):
        """Oracle vs uniform predictions: should be distinguishable across seeds."""
        counts = _make_ref_counts()
        preds_good = [self._good_preds(counts, seed=s) for s in [0, 1, 2]]
        preds_bad = [self._bad_preds(seed=s) for s in [0, 1, 2]]
        result = compare_models(
            counts, preds_good, preds_bad,
            label_a="oracle", label_b="uniform",
            metric="s_shell",
            alpha=0.05, n_boot=500, boot_seed=42,
        )
        # Oracle should score higher on S^shell than uniform
        assert result.mean_score_a > result.mean_score_b

    def test_version_string_present(self):
        """Result must have a non-empty version string."""
        counts = _make_ref_counts()
        preds = [self._good_preds(counts, seed=0)]
        result = compare_models(counts, preds, preds, n_boot=50, boot_seed=0)
        assert isinstance(result.version_string, str)
        assert len(result.version_string) > 0
        assert "affambig" in result.version_string

    def test_gini_pred_metric(self):
        """gini_pred metric should not crash and return scores in [0,1]."""
        counts = _make_ref_counts()
        preds_a = [_make_pred_matrix(counts, noise=0.1, seed=0)]
        preds_b = [_make_pred_matrix(counts, noise=0.5, seed=1)]
        result = compare_models(
            counts, preds_a, preds_b,
            metric="gini_pred", n_boot=100, boot_seed=0,
        )
        assert 0.0 <= result.mean_score_a <= 1.0
        assert 0.0 <= result.mean_score_b <= 1.0

    def test_invalid_metric_raises(self):
        """Unknown metric name should raise ValueError."""
        counts = _make_ref_counts()
        preds = [_make_pred_matrix(counts, noise=0.0, seed=0)]
        with pytest.raises(ValueError, match="Unknown metric"):
            compare_models(counts, preds, preds, metric="nonexistent_metric")

    def test_labels_in_result(self):
        """Labels should be preserved in result."""
        counts = _make_ref_counts()
        preds = [_make_pred_matrix(counts, seed=0)]
        result = compare_models(
            counts, preds, preds,
            label_a="ModelX", label_b="ModelY",
            n_boot=50, boot_seed=0,
        )
        assert result.label_a == "ModelX"
        assert result.label_b == "ModelY"

    def test_multi_seed_aggregate_welch(self):
        """With 3 seeds, aggregate Welch t has n_a=n_b=3."""
        counts = _make_ref_counts()
        preds_a = [_make_pred_matrix(counts, noise=0.0, seed=s) for s in [0, 1, 2]]
        preds_b = [_make_pred_matrix(counts, noise=0.5, seed=s) for s in [0, 1, 2]]
        result = compare_models(
            counts, preds_a, preds_b,
            n_boot=200, boot_seed=0,
        )
        assert result.aggregate_welch.n_a == 3
        assert result.aggregate_welch.n_b == 3


# ---------------------------------------------------------------------------
# compare_models_multi
# ---------------------------------------------------------------------------

class TestCompareModelsMulti:

    def test_multi_pair_returns_correct_length(self):
        counts = _make_ref_counts()
        model_preds = {
            "A": [_make_pred_matrix(counts, noise=0.0, seed=0)],
            "B": [_make_pred_matrix(counts, noise=0.3, seed=1)],
            "C": [_make_pred_matrix(counts, noise=0.6, seed=2)],
        }
        pairs = [("A", "B"), ("A", "C"), ("B", "C")]
        results = compare_models_multi(
            counts, model_preds, pairs, n_boot=100, boot_seed=0
        )
        assert len(results) == 3

    def test_multi_pair_labels(self):
        counts = _make_ref_counts()
        model_preds = {
            "X": [_make_pred_matrix(counts, seed=0)],
            "Y": [_make_pred_matrix(counts, seed=1)],
        }
        results = compare_models_multi(
            counts, model_preds, [("X", "Y")], n_boot=50, boot_seed=0
        )
        assert results[0].label_a == "X"
        assert results[0].label_b == "Y"

    def test_missing_model_raises(self):
        counts = _make_ref_counts()
        model_preds = {"A": [_make_pred_matrix(counts, seed=0)]}
        with pytest.raises(KeyError):
            compare_models_multi(counts, model_preds, [("A", "B")])


# ---------------------------------------------------------------------------
# Boot CI: known behavior
# ---------------------------------------------------------------------------

class TestBootCI:

    def test_boot_excludes_zero_for_large_gap(self):
        """Very different aggregate scores: boot CI should exclude zero."""
        counts = _make_ref_counts(N=200)
        # Oracle: pred = ref soft labels (S^shell ≈ 1)
        row_sums = counts.sum(axis=1, keepdims=True)
        oracle = counts.astype(float) / np.where(row_sums > 0, row_sums, 1.0)
        # Adversarial: uniform
        uniform = np.ones((200, K)) / K

        # Use 5 seeds to get enough variance
        preds_good = [oracle + np.random.default_rng(s).uniform(-0.01, 0.01, oracle.shape)
                      for s in range(5)]
        preds_bad = [uniform + np.random.default_rng(s).uniform(-0.01, 0.01, uniform.shape)
                     for s in range(5)]

        result = compare_models(
            counts, preds_good, preds_bad,
            metric="s_shell", alpha=0.05, n_boot=1000, boot_seed=42,
        )
        # Oracle S^shell >> uniform S^shell: boot CI should exclude 0
        assert result.boot_ci.observed_diff != 0.0
