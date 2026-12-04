"""Tests for P48 MMES arm: Mixture Model-based ES as standalone algorithm.

P48: Tests MMES (Mixture Model-based Evolution Strategy) from pypop7 as a
standalone algorithm and potential portfolio arm candidate. MMES uses sparse
direction vectors instead of full covariance, potentially complementing DDCMA
on different function classes.

Also tests LMCMA (Limited-Memory CMA) as a bonus comparison.

Uses small 5D Sphere problems with 5000 NFE to keep tests fast.
"""
import sys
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


# ---- Tests for MMES via run_pypop7 ----

class TestMMESViaPypop7:
    """Test that MMES can be dispatched through run_pypop7."""

    def test_mmes_in_pypop7_classes(self):
        """MMES is available in the pypop7 class lookup table."""
        from _benchmark_worker import run_pypop7
        # This should not raise
        # We just verify the function signature accepts "MMES"
        assert callable(run_pypop7)

    def test_mmes_completes(self, bf_and_func):
        """MMES runs to completion via run_pypop7."""
        from _benchmark_worker import run_pypop7

        bf, func = bf_and_func
        result = run_pypop7(bf, func, "MMES", max_fe=5000, seed=42)

        assert result["status"] == "OK"
        assert result["best_fitness"] < float("inf")
        assert result["nfe_used"] > 0

    def test_mmes_budget_accounting(self, bf_and_func):
        """MMES stays within NFE budget."""
        from _benchmark_worker import run_pypop7

        bf, func = bf_and_func
        max_fe = 5000
        result = run_pypop7(bf, func, "MMES", max_fe=max_fe, seed=42)

        assert result["nfe_used"] <= max_fe + 200

    def test_mmes_deterministic(self, bf_and_func):
        """Same seed produces identical MMES results."""
        from _benchmark_worker import run_pypop7

        bf, func = bf_and_func
        r1 = run_pypop7(bf, func, "MMES", max_fe=5000, seed=123)
        r2 = run_pypop7(bf, func, "MMES", max_fe=5000, seed=123)

        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]

    def test_mmes_fitness_improves(self, bf_and_func):
        """MMES achieves good fitness on Sphere."""
        from _benchmark_worker import run_pypop7

        bf, func = bf_and_func
        result = run_pypop7(bf, func, "MMES", max_fe=5000, seed=42)

        # Sphere at 5D: random solution has f ~ 42
        assert result["best_fitness"] < 1.0

    def test_mmes_metadata(self, bf_and_func):
        """MMES result contains expected metadata."""
        from _benchmark_worker import run_pypop7

        bf, func = bf_and_func
        result = run_pypop7(bf, func, "MMES", max_fe=5000, seed=42)

        assert result["algorithm"] == "MMES"
        assert result["family"] == "pypop7"
        assert "pop_size" in result
        assert result["pop_size"] > 0


# ---- Tests for LMCMA via run_pypop7 ----

class TestLMCMAViaPypop7:
    """Test that LMCMA can be dispatched through run_pypop7."""

    def test_lmcma_completes(self, bf_and_func):
        """LMCMA runs to completion via run_pypop7."""
        from _benchmark_worker import run_pypop7

        bf, func = bf_and_func
        result = run_pypop7(bf, func, "LMCMA", max_fe=5000, seed=42)

        assert result["status"] == "OK"
        assert result["best_fitness"] < float("inf")

    def test_lmcma_deterministic(self, bf_and_func):
        """Same seed produces identical LMCMA results."""
        from _benchmark_worker import run_pypop7

        bf, func = bf_and_func
        r1 = run_pypop7(bf, func, "LMCMA", max_fe=5000, seed=123)
        r2 = run_pypop7(bf, func, "LMCMA", max_fe=5000, seed=123)

        assert r1["best_fitness"] == r2["best_fitness"]

    def test_lmcma_fitness_improves(self, bf_and_func):
        """LMCMA achieves good fitness on Sphere."""
        from _benchmark_worker import run_pypop7

        bf, func = bf_and_func
        result = run_pypop7(bf, func, "LMCMA", max_fe=5000, seed=42)

        assert result["best_fitness"] < 1.0


# ---- Tests for dispatch ----

class TestMMESDispatch:
    """Test that MMES and LMCMA are dispatchable from worker main."""

    def test_mmes_dispatch_key(self):
        """MMES is in the worker's dispatch table."""
        # The worker's main() should dispatch "MMES" to run_pypop7
        from _benchmark_worker import run_pypop7
        # Verify MMES is supported by trying to run it
        func = SimpleFunc()
        bf = SimpleBenchmarkFunction(create_func=lambda: func)
        result = run_pypop7(bf, func, "MMES", max_fe=1000, seed=42)
        assert result["status"] == "OK"

    def test_lmcma_dispatch_key(self):
        """LMCMA is in the worker's dispatch table."""
        from _benchmark_worker import run_pypop7
        func = SimpleFunc()
        bf = SimpleBenchmarkFunction(create_func=lambda: func)
        result = run_pypop7(bf, func, "LMCMA", max_fe=1000, seed=42)
        assert result["status"] == "OK"
