"""
Tests for affambig.compat.

Covers:
- JSD: known values, base="bits" in [0,1], base="nats", batch vs per-instance
- Krippendorff alpha: perfect agreement=1, chance=0 (approx), known example
"""

from __future__ import annotations

import numpy as np
import pytest

from affambig.compat import jsd, jsd_batch, krippendorff_alpha


# ---------------------------------------------------------------------------
# JSD
# ---------------------------------------------------------------------------

class TestJSD:

    def test_identical_distributions_zero(self):
        """JSD(p, p) = 0."""
        p = np.array([0.5, 0.3, 0.2])
        r = jsd(p, p)
        assert r.value == pytest.approx(0.0, abs=1e-10)

    def test_max_divergence_bits(self):
        """JSD between opposite one-hot distributions = 1 bit (in bits)."""
        p = np.array([1.0, 0.0])
        q = np.array([0.0, 1.0])
        r = jsd(p, q, base="bits")
        assert r.value == pytest.approx(1.0, abs=1e-6)

    def test_max_divergence_nats(self):
        """JSD between opposite one-hot distributions = log(2) nats."""
        p = np.array([1.0, 0.0])
        q = np.array([0.0, 1.0])
        r = jsd(p, q, base="nats")
        assert r.value == pytest.approx(float(np.log(2)), abs=1e-6)

    def test_symmetry(self):
        """JSD(p, q) = JSD(q, p)."""
        p = np.array([0.7, 0.2, 0.1])
        q = np.array([0.2, 0.5, 0.3])
        assert jsd(p, q).value == pytest.approx(jsd(q, p).value, abs=1e-10)

    def test_value_in_range_bits(self):
        """JSD in bits should be in [0, 1]."""
        p = np.array([0.4, 0.3, 0.2, 0.1])
        q = np.array([0.1, 0.1, 0.5, 0.3])
        r = jsd(p, q, base="bits")
        assert 0.0 <= r.value <= 1.0 + 1e-10

    def test_metric_name_nats(self):
        p = np.array([0.5, 0.5])
        r = jsd(p, p, base="nats")
        assert r.metric == "jsd_nats"

    def test_metric_name_bits(self):
        p = np.array([0.5, 0.5])
        r = jsd(p, p, base="bits")
        assert r.metric == "jsd_bits"

    def test_version_string(self):
        p = np.array([0.5, 0.5])
        r = jsd(p, p)
        assert "affambig" in r.version_string

    def test_unnormalized_input(self):
        """Unnormalized inputs should be handled (internally normalized)."""
        p = np.array([3.0, 2.0, 1.0])
        q = np.array([1.0, 2.0, 3.0])
        r_unnorm = jsd(p, q, base="bits")
        # Same as normalized versions
        p_norm = p / p.sum()
        q_norm = q / q.sum()
        r_norm = jsd(p_norm, q_norm, base="bits")
        assert r_unnorm.value == pytest.approx(r_norm.value, abs=1e-10)

    def test_batch_matches_per_instance(self):
        """jsd_batch results should match per-instance jsd for each row."""
        N, K = 20, 5
        rng = np.random.default_rng(0)
        p_mat = rng.dirichlet(np.ones(K), size=N)
        q_mat = rng.dirichlet(np.ones(K), size=N)

        batch = jsd_batch(p_mat, q_mat, base="nats")
        for i in range(N):
            expected = jsd(p_mat[i], q_mat[i], base="nats").value
            assert batch[i] == pytest.approx(expected, abs=1e-8), f"Row {i} mismatch"

    def test_zero_sum_input(self):
        """All-zero input should not crash."""
        p = np.zeros(5)
        q = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        r = jsd(p, q)
        assert r.value == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# Krippendorff alpha
# ---------------------------------------------------------------------------

class TestKrippendorffAlpha:

    def test_perfect_agreement_nominal(self):
        """All raters agree: alpha = 1.0."""
        # 2 raters, 5 units, all agree
        ratings = np.array([
            [0, 1, 2, 0, 1],
            [0, 1, 2, 0, 1],
        ])
        r = krippendorff_alpha(ratings, level="nominal")
        assert r.value == pytest.approx(1.0, abs=1e-6)

    def test_chance_agreement_nominal(self):
        """
        Fully permuted labels (Latin square): alpha should be <= 0.

        The 3-rater 3-unit Latin square has every rater assigning every category
        to exactly one unit.  With a nominal metric this results in alpha <= 0
        (agreement is at or below chance).

        Krippendorff (2004, p. 241) notes that alpha < 0 indicates less agreement
        than expected by chance, which is the correct interpretation here.
        """
        ratings = np.array([
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1],
        ])
        r = krippendorff_alpha(ratings, level="nominal")
        # Alpha should be <= 0 (at or below chance agreement)
        assert r.value <= 0.01, f"Expected alpha <= 0, got {r.value}"

    def test_perfect_agreement_ordinal(self):
        """Ordinal: perfect agreement → alpha = 1.0."""
        ratings = np.array([
            [0, 1, 2, 0, 1],
            [0, 1, 2, 0, 1],
        ])
        r = krippendorff_alpha(ratings, level="ordinal")
        assert r.value == pytest.approx(1.0, abs=1e-6)

    def test_missing_values_excluded(self):
        """Missing values (encoded as -1) are excluded."""
        ratings = np.array([
            [0, 1, -1, 0, 1],
            [0, 1,  2, 0, 1],
        ])
        r = krippendorff_alpha(ratings, level="nominal")
        # Should not crash and should give a finite value
        assert np.isfinite(r.value)

    def test_metric_name(self):
        """Metric name should be 'krippendorff_alpha'."""
        ratings = np.array([[0, 1, 2], [0, 1, 2]])
        r = krippendorff_alpha(ratings, level="nominal")
        assert r.metric == "krippendorff_alpha"

    def test_version_string(self):
        ratings = np.array([[0, 1], [0, 1]])
        r = krippendorff_alpha(ratings, level="nominal")
        assert "affambig" in r.version_string
        assert "nominal" in r.version_string

    def test_invalid_level_raises(self):
        """Unknown level should raise ValueError."""
        ratings = np.array([[0, 1], [0, 1]])
        with pytest.raises(ValueError, match="level must be"):
            krippendorff_alpha(ratings, level="interval")

    def test_all_missing_returns_nan(self):
        """All missing values: return NaN."""
        ratings = np.full((2, 3), -1, dtype=float)
        r = krippendorff_alpha(ratings, level="nominal")
        assert np.isnan(r.value)
