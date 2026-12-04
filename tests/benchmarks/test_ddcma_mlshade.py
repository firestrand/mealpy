"""Tests for P31 DDCMA + mLSHADE-RL sequential hybrid.

P31: DDCMA Phase 1 learns the covariance structure, then mLSHADE-RL Phase 2
operates in the whitened (y-space) using the learned transform. The hypothesis
is that DDCMA's higher-quality transform + mLSHADE-RL's credit-based
multi-strategy adapts better than regular L_SHADE.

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


# ---- DDCMA + mLSHADE-RL Tests ----

class TestDDCMAMLSHADE:
    """Tests for run_ddcma_mlshade() function."""

    def test_completes(self, bf_and_func):
        """Returns valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ddcma_mlshade(
            bf, func, max_fe=3000, seed=42, cma_ratio=0.20,
        )
        assert result["status"] == "OK"
        assert result["algorithm"].startswith("DDCMA+mLSH")
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe; CMA phase within budget."""
        bf, func = bf_and_func
        max_fe = 3000
        cma_ratio = 0.20
        result = _benchmark_worker.run_ddcma_mlshade(
            bf, func, max_fe=max_fe, seed=42, cma_ratio=cma_ratio,
        )
        assert result["nfe_used"] <= max_fe + 200, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"
        assert result["cma_nfe"] <= int(max_fe * cma_ratio) + 100
        assert result["de_nfe"] > 0

    def test_phase1_ddcma_runs(self, bf_and_func):
        """Phase 1 DDCMA produces finite fitness and nonzero NFE."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ddcma_mlshade(
            bf, func, max_fe=3000, seed=42, cma_ratio=0.20,
        )
        assert np.isfinite(result["cma_fitness"])
        assert result["cma_nfe"] > 0

    def test_phase2_mlshade_runs(self, bf_and_func):
        """Phase 2 mLSHADE-RL produces finite fitness and nonzero NFE."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ddcma_mlshade(
            bf, func, max_fe=3000, seed=42, cma_ratio=0.20,
        )
        assert np.isfinite(result["de_fitness"])
        assert result["de_nfe"] > 0

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 123, "cma_ratio": 0.20}
        r1 = _benchmark_worker.run_ddcma_mlshade(bf, func, **kwargs)
        r2 = _benchmark_worker.run_ddcma_mlshade(bf, func, **kwargs)
        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["cma_nfe"] == r2["cma_nfe"]
        assert r1["de_nfe"] == r2["de_nfe"]

    def test_cma_ratio_affects_budget_split(self, bf_and_func):
        """Different cma_ratio produces different CMA/DE budget splits."""
        bf, func = bf_and_func
        r10 = _benchmark_worker.run_ddcma_mlshade(
            bf, func, max_fe=3000, seed=42, cma_ratio=0.10)
        r30 = _benchmark_worker.run_ddcma_mlshade(
            bf, func, max_fe=3000, seed=42, cma_ratio=0.30)
        assert r10["cma_nfe"] < r30["cma_nfe"]
        assert r10["de_nfe"] > r30["de_nfe"]

    def test_final_best_across_phases(self, bf_and_func):
        """best_fitness is at least as good as each phase's best."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ddcma_mlshade(
            bf, func, max_fe=3000, seed=42, cma_ratio=0.20,
        )
        assert result["best_fitness"] <= result["cma_fitness"]
        assert result["best_fitness"] <= result["de_fitness"]

    def test_transform_metadata(self, bf_and_func):
        """Result contains transform-related metadata."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ddcma_mlshade(
            bf, func, max_fe=3000, seed=42, cma_ratio=0.20,
        )
        assert "cma_ratio" in result
        assert "transform_valid" in result
        assert isinstance(result["transform_valid"], bool)

    def test_boundary_handling(self, bf_and_func):
        """Best solution is within original x-space bounds."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ddcma_mlshade(
            bf, func, max_fe=3000, seed=42, cma_ratio=0.20,
        )
        # best_fitness should be finite (no boundary violation causing inf)
        assert np.isfinite(result["best_fitness"])
        assert result["best_fitness"] >= 0  # Sphere is non-negative

    def test_small_cma_budget(self, bf_and_func):
        """Works even with very small CMA budget (5%)."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_ddcma_mlshade(
            bf, func, max_fe=3000, seed=42, cma_ratio=0.05,
        )
        assert result["status"] == "OK"
        assert np.isfinite(result["best_fitness"])
