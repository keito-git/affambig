# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-06-18

### Added
- `affambig.functionals`: Annotation diversity functionals
  - `gini_simpson_unbiased`: Unbiased Gini-Simpson diversity index
  - `annotation_entropy`: Shannon entropy of label distribution
  - `rao_quadratic_diversity`: Rao's quadratic diversity
- `affambig.uncertainty`: Bayesian and frequentist uncertainty estimation
  - `bayesian_posterior_predictive`: MCMC sample summarization (mean_p, std_p, total/aleatoric/epistemic entropy)
  - `bootstrap_uncertainty_ci`: Percentile bootstrap confidence intervals
  - `delta_method_ci`: Delta-method normal-approximation CI
- `affambig.aggregate`: Model-level comparison utilities
  - `welch_t_compare`: Welch's t-test + Cohen's d
  - `bootstrap_diff_ci`: Paired bootstrap CI for mean difference
  - `per_instance_cohens_d`: Cohen's d from two arrays
- `affambig.compat`: Drop-in compatibility with standard JSD / alpha-divergence implementations
  - `jsd_mean`: Numerically identical to `jensen_shannon_divergence`
  - `alpha_drop_in`: Alpha-divergence
- `affambig.visualization`: Publication-ready figures
  - `plot_annotation_simplex`: Bootstrap CI-annotated simplex bar plot
  - `plot_uncertainty_decomposition`: V-A scatter of epistemic vs ambiguity
  - CLI: `python -m affambig.visualization --count-csv data.csv --out fig.pdf`
- `examples/quickstart.py`: Minimal usage examples
- Full test suite (pytest): 40+ tests covering all modules
