# AURA revision code (INS-D-26-9341)

Analysis code for the revised manuscript. Appendix A (audit trail) maps every table and figure to a script, its settings, and its random seeds.

| Script | Result |
|---|---|
| `e1_estimator_comparison.py` | Six interval estimators on the synthetic grid (Figure/Table of estimators) |
| `e2_paired_inference.py` | Model scores and 15 paired comparisons on the GoEmotions test split |
| `e3_reference_pool.py` | Coverage against independent, disjoint and overlapping reference pools; ChaosNLI and CREMA-D |
| `e4_emobank_ci.py` | EmoBank VAD regression with bootstrap intervals |
| `e5_reliability.py` | Reliability coefficient and required annotation budgets |
| `e6_extended_inference.py` | Qwen scoring rules, 2x2 adaptation design, SER models on CREMA-D |
| `e7_robustness.py` | Metric ablation and analysis without unanimous instances |
| `e8_effect_size_ci.py` | Bootstrap intervals for effect sizes |
| `f1`-`f4_*.py` | Figures |
| `gpu/g1-g3_*.py`, `gpu/run_queue.sh` | GPU inference and fine-tuning (Qwen2.5-7B, NLI, RoBERTa-base, SUPERB SER models) |

Paths are relative to the project root (`.`): raw data under `data/raw/`, outputs under `data/processed/rev1/`,
and the MCMC model predictions of the earlier study under `mcmc_predictions/`. Public datasets: GoEmotions, EmoBank, CREMA-D, ChaosNLI.
