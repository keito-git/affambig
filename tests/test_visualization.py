"""Tests for affambig.visualization — smoke tests (matplotlib Agg backend)."""

import pathlib
import tempfile

import matplotlib
matplotlib.use("Agg")  # Must be set before importing pyplot.

import numpy as np
import pytest

from affambig.visualization import (
    plot_annotation_simplex,
    plot_uncertainty_decomposition,
)


# ---------------------------------------------------------------------------
# plot_annotation_simplex smoke tests
# ---------------------------------------------------------------------------


class TestPlotAnnotationSimplex:
    def test_pdf_file_created(self):
        """A count matrix should produce a PDF file at out_path."""
        count_matrix = np.array([
            [3, 1, 0],
            [2, 2, 0],
            [1, 2, 1],
            [0, 1, 3],
        ], dtype=float)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = pathlib.Path(tmpdir) / "test_simplex.pdf"
            result = plot_annotation_simplex(
                count_matrix,
                labels=["Anger", "Joy", "Sadness"],
                out_path=out,
                n_bootstrap=100,
                rng=np.random.default_rng(0),
            )
            assert result is not None
            assert result.exists()
            assert result.suffix == ".pdf"

    def test_png_file_created(self):
        """Same as above but PNG output."""
        count_matrix = np.ones((5, 4), dtype=float)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = pathlib.Path(tmpdir) / "test_simplex.png"
            result = plot_annotation_simplex(
                count_matrix,
                out_path=out,
                n_bootstrap=50,
                rng=np.random.default_rng(1),
            )
            assert result is not None
            assert result.exists()
            assert result.stat().st_size > 0

    def test_returns_none_when_no_out_path(self):
        """When out_path is None, function returns None (display mode)."""
        count_matrix = np.array([[2, 1], [1, 2]], dtype=float)
        result = plot_annotation_simplex(
            count_matrix,
            out_path=None,
            n_bootstrap=50,
            rng=np.random.default_rng(2),
        )
        assert result is None

    def test_invalid_2d_raises(self):
        with pytest.raises(ValueError):
            plot_annotation_simplex(np.ones(5))

    def test_label_length_mismatch_raises(self):
        count_matrix = np.ones((3, 3), dtype=float)
        with pytest.raises(ValueError):
            plot_annotation_simplex(
                count_matrix,
                labels=["A", "B"],  # wrong length
                out_path=None,
                n_bootstrap=50,
            )


# ---------------------------------------------------------------------------
# plot_uncertainty_decomposition smoke tests
# ---------------------------------------------------------------------------


class TestPlotUncertaintyDecomposition:
    def test_pdf_file_created(self):
        """Epistemic, aleatoric, ambiguity arrays should produce a PDF."""
        rng = np.random.default_rng(42)
        N = 100
        epistemic = rng.random(N) * 0.5
        aleatoric = rng.random(N) * 0.5
        ambiguity = rng.random(N)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = pathlib.Path(tmpdir) / "test_decomp.pdf"
            result = plot_uncertainty_decomposition(
                epistemic, aleatoric, ambiguity,
                out_path=out,
            )
            assert result is not None
            assert result.exists()
            assert result.stat().st_size > 0

    def test_returns_none_when_no_out_path(self):
        rng = np.random.default_rng(5)
        N = 20
        epistemic = rng.random(N)
        aleatoric = rng.random(N)
        ambiguity = rng.random(N)
        result = plot_uncertainty_decomposition(
            epistemic, aleatoric, ambiguity,
            out_path=None,
        )
        assert result is None

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            plot_uncertainty_decomposition(
                np.ones(10), np.ones(10), np.ones(11)
            )
