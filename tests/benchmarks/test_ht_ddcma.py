"""Tests for P35 Heavy-Tailed DDCMA (HT-DDCMA).

P35: Replace Gaussian sampling noise in DDCMA with a mixture of Gaussian
and Student-t distribution. The covariance update equations are unchanged;
only the sampling distribution and (optionally) CSA normalization are modified.

Uses small 5D Sphere problem with 3000 NFE to keep tests fast.
"""
import sys
from importlib import import_module
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

# Add benchmark directory to path so we can import _benchmark_worker
_benchmarks_dir = str(
    Path(__file__).resolve().parent.parent.parent / "examples" / "benchmarks"
)
if _benchmarks_dir not in sys.path:
    sys.path.insert(0, _benchmarks_dir)


# ---- Simple test fixtures ----

NDIM_TEST = 5


@dataclass
class SimpleBenchmarkFunction:
    """Minimal BenchmarkFunction for testing."""
    name: str = "Sphere"
    bbob_id: str = "test"
    difficulty_class: str = "Test"
    condition_number: str = "1"
    key_difficulty: str = "None"
    approx_slowdown_vs_cmaes: str = "1x"
    create_func: Callable = None
    notes: str = ""


class SimpleFunc:
    """Minimal opfunu-compatible function object for testing."""
    def __init__(self, ndim=NDIM_TEST):
        self.ndim = ndim
        self.lb = np.full(ndim, -5.0)
        self.ub = np.full(ndim, 5.0)
        self.f_global = 0.0

    def evaluate(self, x):
        return float(np.sum(x**2))


@pytest.fixture
def bf_and_func():
    """Create a simple Sphere benchmark function pair."""
    func = SimpleFunc()
    bf = SimpleBenchmarkFunction(create_func=lambda: func)
    return bf, func


_benchmark_worker = import_module("_benchmark_worker")


# ---- HT-DDCMA Tests ----

class TestHTDDCMA:
    """Tests for run_ht_ddcma() function."""

    def test_completes(self, bf_and_func):
        """Returns valid result dict with OK status."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ht_ddcma(
            bf, func, max_fe=3000, seed=42, ht_prob=0.1, ht_df=3,
        )
        assert result["status"] == "OK"
        assert "HT-DDCMA" in result["algorithm"]
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe."""
        bf, func = bf_and_func
        max_fe = 3000
        result = _benchmark_worker.run_ht_ddcma(
            bf, func, max_fe=max_fe, seed=42, ht_prob=0.1, ht_df=3,
        )
        assert result["nfe_used"] <= max_fe + 50, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 123, "ht_prob": 0.1, "ht_df": 3}
        r1 = _benchmark_worker.run_ht_ddcma(bf, func, **kwargs)
        r2 = _benchmark_worker.run_ht_ddcma(bf, func, **kwargs)
        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]

    def test_ht_prob_zero_matches_ddcma(self, bf_and_func):
        """With ht_prob=0, behavior should match standard DDCMA."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 42}
        r_ht = _benchmark_worker.run_ht_ddcma(
            bf, func, ht_prob=0.0, ht_df=3, **kwargs,
        )
        r_ddcma = _benchmark_worker.run_pypop7(
            bf, func, "DDCMA", **kwargs,
        )
        # With p=0, no heavy-tailed samples, so should match DDCMA exactly
        assert r_ht["best_fitness"] == pytest.approx(
            r_ddcma["best_fitness"], rel=1e-10,
        )

    def test_cauchy_no_crash(self, bf_and_func):
        """df=1 (Cauchy) doesn't produce NaN/Inf and completes OK."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ht_ddcma(
            bf, func, max_fe=3000, seed=42, ht_prob=0.2, ht_df=1,
        )
        assert result["status"] == "OK"
        assert np.isfinite(result["best_fitness"])

    def test_different_df_different_results(self, bf_and_func):
        """Different df values produce different optimization paths."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 42, "ht_prob": 0.2}
        r3 = _benchmark_worker.run_ht_ddcma(bf, func, ht_df=3, **kwargs)
        r5 = _benchmark_worker.run_ht_ddcma(bf, func, ht_df=5, **kwargs)
        # Different tail weights should produce different trajectories
        assert r3["best_fitness"] != r5["best_fitness"]

    def test_different_prob_different_results(self, bf_and_func):
        """Different ht_prob values produce different optimization paths."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 42, "ht_df": 3}
        r1 = _benchmark_worker.run_ht_ddcma(bf, func, ht_prob=0.05, **kwargs)
        r2 = _benchmark_worker.run_ht_ddcma(bf, func, ht_prob=0.20, **kwargs)
        assert r1["best_fitness"] != r2["best_fitness"]

    def test_fitness_improves(self, bf_and_func):
        """Best fitness should be much better than random init."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ht_ddcma(
            bf, func, max_fe=3000, seed=42, ht_prob=0.1, ht_df=3,
        )
        # Sphere at 5D: random in [-5,5]^5 has E[f] = 5*25/3 ≈ 41.7
        assert result["best_fitness"] < 20.0

    def test_metadata_fields(self, bf_and_func):
        """Result contains HT-DDCMA-specific metadata."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ht_ddcma(
            bf, func, max_fe=3000, seed=42, ht_prob=0.15, ht_df=5,
        )
        assert result["ht_prob"] == 0.15
        assert result["ht_df"] == 5
        assert "pop_size" in result

    def test_high_prob_still_converges(self, bf_and_func):
        """Even with ht_prob=1.0 (all heavy-tailed), algorithm converges."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ht_ddcma(
            bf, func, max_fe=3000, seed=42, ht_prob=1.0, ht_df=3,
        )
        assert result["status"] == "OK"
        assert np.isfinite(result["best_fitness"])
        # Should still improve over random (heavier tails slow convergence
        # but don't prevent it on Sphere)
        assert result["best_fitness"] < 50.0
