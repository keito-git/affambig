# **AURA: ambiguity-aware evaluation metrics and uncertainty visualization for emotion / subjective labels.**



`affambig` is the reference implementation of the **AURA** framework
(Ambiguity-aware Uncertainty-grounded Rating Assessment). Given two inputs
— multi-annotator label counts and model predictions — it produces the three
outputs described in the accompanying paper:

1. **Aggregate model ranking** — the shell alignment score `S^shell` plus a
   Welch *t*-test and bootstrap CI that reliably discriminate models.
2. **Instance-level ambiguity** — per-item functionals (Gini–Simpson, Shannon)
   with three confidence/credible interval constructions.
3. **Simplex uncertainty visualization** — the V-A annotation simplex.

It is pure NumPy / SciPy (GPU-free); the visualization needs matplotlib.

## Installation

```bash
# from the package/ directory
pip install -e .

# with visualization + data loaders
pip install -e ".[data]"     # pandas + pyarrow (parquet loaders)
```

## Quick start

The two inputs are an annotation **count matrix** `(N_items, K_labels)` and the
model's **predicted probability vectors**. See `examples/quickstart.py` for a
runnable end-to-end demo; the snippets below mirror it.

### 1. Instance-level functionals and the shell alignment score

```python
import numpy as np
from affambig.functionals import s_shell, gini_simpson, shannon_entropy

counts = np.array([[0, 0, 4],    # item 0: consensus on label 2
                   [1, 1, 1],    # item 1: maximal disagreement
                   [2, 0, 3]],   # item 2: 2-vs-3 split
                  dtype=float)

pred0 = np.array([0.05, 0.05, 0.90])          # a model's prediction for item 0
print(s_shell(counts[0], pred0).value)        # S^shell in [0, 1]; 1 = perfect shape alignment

for c in counts:
    print(gini_simpson(c).value, shannon_entropy(c).miller_madow)
```

### 2. Aggregate model ranking (the main protocol)

```python
from affambig.aggregate import compare_models

# pred_*_seeds: one (N, K) prediction array per random seed
res = compare_models(counts_matrix, pred_a_seeds, pred_b_seeds,
                     label_a="A", label_b="B", metric="s_shell")

print(res.mean_score_a, res.mean_score_b)     # mean S^shell per model
print(res.aggregate_welch.p_value, res.aggregate_welch.cohen_d)
print(res.boot_ci.ci_lo, res.boot_ci.ci_hi, res.boot_ci.excludes_zero)
print(res.distinguishable)                    # p < alpha AND bootstrap CI excludes 0
```

### 3. Instance-level confidence / credible intervals

```python
from affambig.uncertainty import all_three_cis

cis = all_three_cis(np.array([3, 1, 1], dtype=float), n_annotators=5)
for name, r in cis.items():                   # "bayesian", "bootstrap", "delta"
    print(name, r.point_estimate, r.lo, r.hi)
```

### 4. Simplex uncertainty visualization

```python
from affambig.visualization import plot_annotation_simplex

plot_annotation_simplex(count_matrix,
                        labels=["Entailment", "Neutral", "Contradiction"],
                        out_path="annotation_simplex.pdf")
```

## Data loaders

```python
from affambig.io import load_goemotions_parquet, load_chaosnli, load_emobank_csv
```

These return typed records (count matrices + metadata) for the datasets used in
the paper, so the same evaluation can be applied to your own multi-annotator data.

## Mapping to the paper

| Paper component | Module | Key function |
|---|---|---|
| Shell alignment score `S^shell` | `affambig.functionals` | `s_shell` |
| Ambiguity functionals (Gini–Simpson, Shannon) | `affambig.functionals` | `gini_simpson`, `shannon_entropy` |
| Aggregate model discrimination | `affambig.aggregate` | `compare_models` |
| Three CI constructions (Bayesian / bootstrap / delta) | `affambig.uncertainty` | `all_three_cis` |
| Simplex uncertainty visualization | `affambig.visualization` | `plot_annotation_simplex` |
| JSD / Krippendorff drop-in wrappers | `affambig.compat` | `jsd`, `krippendorff_alpha` |
| Dataset loaders | `affambig.io` | `load_goemotions_parquet`, `load_chaosnli`, `load_emobank_csv` |

## Notes and limitations

- **Instance-level coverage.** At typical annotation budgets (small `N` per item,
  few annotators), per-instance interval coverage is not guaranteed; aggregate
  (mean) comparisons are reliable, individual-instance intervals are indicative.
  This is the paper's central negative finding.
- **Welch independence.** `compare_models` treats seeds as independent samples;
  for deterministic models with a single seed the Welch test degenerates and the
  bootstrap CI is the operative criterion.
- **Bootstrap / delta intervals.** Percentile bootstrap is not BCa-corrected; the
  delta-method interval uses a normal approximation and may exceed the natural
  parameter range for bounded quantities.

## Citation

If you use `affambig`, please cite the accompanying paper,
*Evaluation Metrics and Visualization for Emotion Ambiguity* (to appear).

## License

MIT License. Copyright (c) 2026 Keito Inoshita. See [`LICENSE`](LICENSE).

## Reproducing the paper

`reproduce/ins_revision/` contains the analysis scripts for the revised Information Sciences manuscript. See its README for the mapping from each table and figure to its script.
