"""Tests for P36 Sample-Reuse DDCMA (SR-DDCMA).

P36: After each generation, store (x, y, distribution params) in a buffer of
past K generations. After the standard DDCMA covariance update, apply a
supplementary rank-mu-like update to the correlation accumulation matrix using
importance-weighted past samples.  This increases effective data for metric
learning per NFE without additional function evaluations.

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


# ---- SR-DDCMA Tests ----

class TestSRDDCMA:
    """Tests for run_sr_ddcma() function."""

    def test_completes(self, bf_and_func):
        """Returns valid result dict with OK status."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_sr_ddcma(
            bf, func, max_fe=3000, seed=42, buffer_k=3, weight_clip=10.0,
        )
        assert result["status"] == "OK"
        assert "SR-DDCMA" in result["algorithm"]
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe."""
        bf, func = bf_and_func
        max_fe = 3000
        result = _benchmark_worker.run_sr_ddcma(
            bf, func, max_fe=max_fe, seed=42, buffer_k=5, weight_clip=10.0,
        )
        assert result["nfe_used"] <= max_fe + 50, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 123, "buffer_k": 5, "weight_clip": 10.0}
        r1 = _benchmark_worker.run_sr_ddcma(bf, func, **kwargs)
        r2 = _benchmark_worker.run_sr_ddcma(bf, func, **kwargs)
        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]

    def test_k_zero_matches_ddcma(self, bf_and_func):
        """With buffer_k=0, behavior should match standard DDCMA."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 42}
        r_sr = _benchmark_worker.run_sr_ddcma(
            bf, func, buffer_k=0, weight_clip=10.0, **kwargs,
        )
        r_ddcma = _benchmark_worker.run_pypop7(
            bf, func, "DDCMA", **kwargs,
        )
        # With K=0, no samples are stored, so should match DDCMA exactly
        assert r_sr["best_fitness"] == pytest.approx(
            r_ddcma["best_fitness"], rel=1e-10,
        )

    def test_buffer_fills(self, bf_and_func):
        """Reuse update count should be positive with buffer_k > 0."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_sr_ddcma(
            bf, func, max_fe=3000, seed=42, buffer_k=5, weight_clip=10.0,
        )
        assert result["sr_reuse_updates"] > 0

    def test_different_k_different_results(self, bf_and_func):
        """Different buffer_k values produce different optimization paths."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 42, "weight_clip": 10.0}
        r3 = _benchmark_worker.run_sr_ddcma(bf, func, buffer_k=3, **kwargs)
        r10 = _benchmark_worker.run_sr_ddcma(bf, func, buffer_k=10, **kwargs)
        # Different buffer sizes should produce different trajectories
        assert r3["best_fitness"] != r10["best_fitness"]

    def test_different_clip_different_results(self, bf_and_func):
        """Different weight_clip values produce different results."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 42, "buffer_k": 5}
        r10 = _benchmark_worker.run_sr_ddcma(bf, func, weight_clip=10.0, **kwargs)
        r50 = _benchmark_worker.run_sr_ddcma(bf, func, weight_clip=50.0, **kwargs)
        assert r10["best_fitness"] != r50["best_fitness"]

    def test_fitness_improves(self, bf_and_func):
        """Best fitness should be much better than random init."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_sr_ddcma(
            bf, func, max_fe=3000, seed=42, buffer_k=5, weight_clip=10.0,
        )
        # Sphere at 5D: random in [-5,5]^5 has E[f] = 5*25/3 ≈ 41.7
        assert result["best_fitness"] < 20.0

    def test_metadata_fields(self, bf_and_func):
        """Result contains SR-DDCMA-specific metadata."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_sr_ddcma(
            bf, func, max_fe=3000, seed=42, buffer_k=5, weight_clip=10.0,
        )
        assert result["buffer_k"] == 5
        assert result["weight_clip"] == 10.0
        assert "sr_reuse_updates" in result
        assert "pop_size" in result
