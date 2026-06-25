"""
affambig.version — sacreBLEU-style versioned score strings.

Motivation
----------
Reproducibility of metric scores requires knowing *exactly* which configuration
was used.  sacreBLEU attaches a short signature string to every BLEU score so
that results are self-describing.  We do the same: every aggregate score dict
returned by this package includes a `version_string` that encodes the relevant
configuration (metric name, CI method, alpha, n_boot, seed, package version).

Usage
-----
>>> from affambig.version import make_version_string, record_env
>>> vs = make_version_string("gini_simpson", ci_method="bootstrap", n_boot=5000)
>>> print(vs)
affambig|0.1.0|func=gini_simpson|ci=bootstrap|alpha=0.05|n_boot=5000|seed=42|sha=...

>>> env = record_env()  # dict: python, numpy, scipy, platform, timestamp
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from typing import Any

import numpy as np
import scipy

PACKAGE_VERSION = "0.1.0"


def _config_hash(config: dict[str, Any]) -> str:
    """Return a short SHA-256 hex digest of the config dict (first 8 chars)."""
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:8]


def make_version_string(
    functional: str,
    *,
    ci_method: str = "none",
    alpha: float = 0.05,
    n_boot: int = 0,
    seed: int = 42,
    extra: dict[str, Any] | None = None,
) -> str:
    """
    Build a sacreBLEU-style version string for a metric computation.

    Parameters
    ----------
    functional : str
        Name of the ambiguity functional used (e.g. "gini_simpson",
        "s_shell", "shannon", "rao_q").
    ci_method : str
        CI construction method: "bayesian", "bootstrap", "delta", or "none".
    alpha : float
        Significance level (default 0.05).
    n_boot : int
        Number of bootstrap replicates (0 if not applicable).
    seed : int
        Random seed used for bootstrap (ignored if n_boot=0).
    extra : dict | None
        Additional key-value pairs to include in the hash (e.g.
        ground_metric="vad" for Rao's Q).

    Returns
    -------
    str
        A pipe-separated version string that is self-describing.
        Format: affambig|<pkg_version>|func=...|ci=...|alpha=...|n_boot=...|
                seed=...[|<extra_k>=<extra_v>...]|sha=<8-char hash>
    """
    config: dict[str, Any] = {
        "package_version": PACKAGE_VERSION,
        "functional": functional,
        "ci_method": ci_method,
        "alpha": alpha,
        "n_boot": n_boot,
        "seed": seed,
    }
    if extra:
        config.update(extra)

    sha = _config_hash(config)

    parts = [
        "affambig",
        PACKAGE_VERSION,
        f"func={functional}",
        f"ci={ci_method}",
        f"alpha={alpha}",
        f"n_boot={n_boot}",
        f"seed={seed}",
    ]
    if extra:
        for k, v in sorted(extra.items()):
            parts.append(f"{k}={v}")
    parts.append(f"sha={sha}")

    return "|".join(parts)


def record_env() -> dict[str, str]:
    """
    Record the current Python / library environment for reproducibility.

    Returns
    -------
    dict with keys: timestamp, python, numpy, scipy, platform, pid
    """
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "pid": str(os.getpid()),
        "package_version": PACKAGE_VERSION,
    }
