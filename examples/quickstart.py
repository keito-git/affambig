"""
quickstart.py — End-to-end demo of the AURA evaluation pipeline.

The paper's framework takes two inputs (multi-annotator label counts and model
predictions) and produces three outputs: a model ranking (aggregate level),
per-instance ambiguity with confidence/credible intervals (instance level), and
a simplex uncertainty visualization.

Run with:
    python examples/quickstart.py

Uses only numpy + affambig (the visualization example also needs matplotlib).
"""

import numpy as np

from affambig.functionals import s_shell, gini_simpson, shannon_entropy
from affambig.aggregate import compare_models
from affambig.uncertainty import all_three_cis


def example_1_instance_functionals():
    """Instance level: shell alignment score and ambiguity functionals."""
    print("=" * 64)
    print("Example 1: per-instance functionals (S^shell, Gini-Simpson, Shannon)")
    print("=" * 64)

    # count_matrix[i, k] = number of annotators who assigned label k to item i
    counts = np.array([
        [0, 0, 4],   # item 0: consensus on label 2
        [1, 1, 1],   # item 1: maximal disagreement
        [2, 0, 3],   # item 2: 2-vs-3 split
    ], dtype=float)

    # A model's predicted probability vector for item 0
    pred0 = np.array([0.05, 0.05, 0.90])
    print(f"S^shell(item 0) = {s_shell(counts[0], pred0).value:.3f}  (1.0 = perfect shape alignment)")

    for i, c in enumerate(counts):
        gs = gini_simpson(c).value
        H = shannon_entropy(c).miller_madow
        print(f"  item {i}: Gini-Simpson={gs:.3f}, Shannon(Miller-Madow)={H:.3f} nats")
    print()


def example_2_model_ranking():
    """Aggregate level: discriminate two models with S^shell + bootstrap CI."""
    print("=" * 64)
    print("Example 2: aggregate model ranking (compare_models)")
    print("=" * 64)

    rng = np.random.default_rng(0)
    N, K, n_seeds = 300, 6, 3

    # Multi-annotator counts (reference); shared across seeds
    counts = rng.integers(0, 6, size=(N, K)).astype(float)
    ref = counts / counts.sum(axis=1, keepdims=True)

    # Model A tracks the annotation shape; model B is diffuse. One array per seed.
    pred_a_seeds = [ref + 0.02 * rng.standard_normal((N, K)) for _ in range(n_seeds)]
    pred_a_seeds = [np.clip(p, 1e-6, None) for p in pred_a_seeds]
    pred_b_seeds = [rng.dirichlet(np.ones(K), size=N) for _ in range(n_seeds)]

    res = compare_models(
        counts, pred_a_seeds, pred_b_seeds,
        label_a="model_A", label_b="model_B", metric="s_shell",
    )
    print(f"  mean S^shell:  A = {res.mean_score_a:.3f},  B = {res.mean_score_b:.3f}")
    print(f"  Welch t-test:  p = {res.aggregate_welch.p_value:.4g},  |d| = {abs(res.aggregate_welch.cohen_d):.3f}")
    print(f"  bootstrap CI on (A-B): [{res.boot_ci.ci_lo:.3f}, {res.boot_ci.ci_hi:.3f}], "
          f"excludes 0 = {res.boot_ci.excludes_zero}")
    print(f"  distinguishable = {res.distinguishable}")
    print()


def example_3_intervals():
    """Instance level: the three CI constructions (Bayesian / bootstrap / delta)."""
    print("=" * 64)
    print("Example 3: confidence / credible intervals (all_three_cis)")
    print("=" * 64)

    counts = np.array([3, 1, 1], dtype=float)   # one instance, 5 annotators
    cis = all_three_cis(counts, n_annotators=5)
    for name, r in cis.items():
        print(f"  {name:9s}: point={r.point_estimate:.3f}  95% CI [{r.lo:.3f}, {r.hi:.3f}]")
    print()


def example_4_visualization():
    """Output: simplex-based annotation uncertainty visualization."""
    print("=" * 64)
    print("Example 4: simplex visualization (plot_annotation_simplex)")
    print("=" * 64)
    try:
        import tempfile, pathlib
        from affambig.visualization import plot_annotation_simplex
    except Exception as exc:  # matplotlib not installed
        print(f"  (skipped: {exc})")
        print()
        return

    rng = np.random.default_rng(0)
    count_matrix = rng.integers(0, 6, size=(200, 3)).astype(float)
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "annotation_simplex.pdf"
        path = plot_annotation_simplex(
            count_matrix, labels=["Entailment", "Neutral", "Contradiction"], out_path=out,
        )
        print(f"  figure written to: {path}  ({path.stat().st_size} bytes)")
    print()


if __name__ == "__main__":
    example_1_instance_functionals()
    example_2_model_ranking()
    example_3_intervals()
    example_4_visualization()
    print("All examples completed.")
