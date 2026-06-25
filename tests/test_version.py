"""
Tests for affambig.version.

Covers:
- make_version_string: format, hash presence, determinism, sensitivity to config
- record_env: keys present, non-empty values
"""

from __future__ import annotations

import pytest
from affambig.version import make_version_string, record_env


class TestMakeVersionString:

    def test_starts_with_affambig(self):
        vs = make_version_string("gini_simpson")
        assert vs.startswith("affambig|")

    def test_contains_functional_name(self):
        vs = make_version_string("rao_q", ci_method="bootstrap", n_boot=5000)
        assert "func=rao_q" in vs

    def test_contains_ci_method(self):
        vs = make_version_string("s_shell", ci_method="bayesian")
        assert "ci=bayesian" in vs

    def test_contains_sha(self):
        vs = make_version_string("gini_simpson")
        assert "sha=" in vs

    def test_deterministic(self):
        """Same config always gives same string."""
        vs1 = make_version_string("gini_simpson", ci_method="bootstrap", n_boot=1000, seed=42)
        vs2 = make_version_string("gini_simpson", ci_method="bootstrap", n_boot=1000, seed=42)
        assert vs1 == vs2

    def test_different_config_different_sha(self):
        """Different config → different sha (hash sensitivity)."""
        vs1 = make_version_string("gini_simpson", n_boot=1000, seed=42)
        vs2 = make_version_string("gini_simpson", n_boot=2000, seed=42)
        # sha= part should differ
        sha1 = [p for p in vs1.split("|") if p.startswith("sha=")][0]
        sha2 = [p for p in vs2.split("|") if p.startswith("sha=")][0]
        assert sha1 != sha2

    def test_extra_kwargs_included(self):
        """Extra kwargs should appear in version string."""
        vs = make_version_string("rao_q", extra={"ground_metric": "vad"})
        assert "ground_metric=vad" in vs

    def test_n_boot_in_string(self):
        vs = make_version_string("s_shell", n_boot=9999)
        assert "n_boot=9999" in vs

    def test_alpha_in_string(self):
        vs = make_version_string("s_shell", alpha=0.01)
        assert "alpha=0.01" in vs


class TestRecordEnv:

    def test_required_keys_present(self):
        env = record_env()
        required = {"timestamp", "python", "numpy", "scipy", "platform", "pid", "package_version"}
        for key in required:
            assert key in env, f"Missing key: {key}"

    def test_values_non_empty(self):
        env = record_env()
        for key, val in env.items():
            assert val, f"Key '{key}' has empty value"

    def test_package_version_matches(self):
        from affambig.version import PACKAGE_VERSION
        env = record_env()
        assert env["package_version"] == PACKAGE_VERSION
