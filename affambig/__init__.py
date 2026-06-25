"""
affambig — Ambiguity-Aware Evaluation Metrics for Subjective Emotion Classification
====================================================================================

A pip-installable reference implementation of ambiguity-aware evaluation
metrics, following the AURA (Ambiguity-aware Uncertainty-grounded Rating
Assessment) framework.

Design goals
------------
* sacreBLEU-style versioned score strings (config hash attached to every result)
* Drop-in compatibility with JSD / Krippendorff-alpha via thin wrappers
* Explicit separation of three CI construction methods (Bayesian posterior
  predictive, bootstrap percentile, delta method) with known biases documented
* Multilabel-compatible (GoEmotions-style where annotators can pick multiple labels)
* GPU-free: pure NumPy / SciPy

Public API
----------
affambig.functionals   — ambiguity functionals (Gini-Simpson, S^shell, Shannon,
                         Rao's Q)
affambig.uncertainty   — CI construction: Bayesian, bootstrap, delta method
affambig.aggregate     — aggregate evaluation protocol (Welch t / bootstrap CI /
                         effect size)
affambig.compat        — drop-in wrappers for JSD and Krippendorff alpha
affambig.io            — thin data loaders for GoEmotions / ChaosNLI / EmoBank
affambig.version       — version string + config hash generation
"""

from __future__ import annotations

from affambig import functionals, uncertainty, aggregate, compat, io, version

__version__ = "0.1.0"

__all__ = [
    "functionals",
    "uncertainty",
    "aggregate",
    "compat",
    "io",
    "version",
    "__version__",
]
