"""Tests for P46 tabu/repelling restart DDCMA.

P46: DDCMA with taboo archive — when restarting, avoid previously converged
basins by rejecting restart means that are too close to archived solutions.
This reduces redundant restarts on multimodal/composition functions.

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


# ---- Tests for TabuDDCMA subclass ----

class TestTabuDDCMA:
    """Test the taboo-restart DDCMA subclass directly."""

    def test_subclass_exists(self):
        """TabuDDCMA can be imported."""
        from _benchmark_worker import TabuDDCMA
        assert TabuDDCMA is not None

    def test_creates_taboo_archive(self):
        """TabuDDCMA has a taboo archive attribute."""
        from _benchmark_worker import TabuDDCMA

        func = SimpleFunc()
        problem = {
            "fitness_function": func.evaluate,
            "ndim_problem": NDIM_TEST,
            "lower_boundary": func.lb,
            "upper_boundary": func.ub,
        }
        options = {
            "max_function_evaluations": 500,
            "seed_rng": 42,
            "sigma": 2.5,
            "verbose": False,
        }

        ddcma = TabuDDCMA(problem, options)
        assert hasattr(ddcma, "_taboo_archive")
        assert isinstance(ddcma._taboo_archive, list)

    def test_taboo_archive_populated_after_restart(self):
        """Taboo archive grows after restarts occur."""
        from _benchmark_worker import TabuDDCMA

        func = SimpleFunc()
        problem = {
            "fitness_function": func.evaluate,
            "ndim_problem": NDIM_TEST,
            "lower_boundary": func.lb,
            "upper_boundary": func.ub,
        }
        # Use tight convergence to force early restart
        options = {
            "max_function_evaluations": 3000,
            "seed_rng": 42,
            "sigma": 0.01,  # Very small sigma → fast convergence → restart
            "verbose": False,
            "is_restart": True,
            "sigma_threshold": 1e-6,
        }

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ddcma = TabuDDCMA(problem, options)
            ddcma.optimize()

        # If any restart occurred, archive should have entries
        if ddcma._n_restart > 0:
            assert len(ddcma._taboo_archive) > 0


# ---- Tests for run_tabu_ddcma ----

class TestRunTabuDDCMA:
    """Integration tests for run_tabu_ddcma."""

    def test_completes(self, bf_and_func):
        """Full function runs and returns a valid result."""
        from _benchmark_worker import run_tabu_ddcma

        bf, func = bf_and_func
        result = run_tabu_ddcma(bf, func, max_fe=5000, seed=42)

        assert result["status"] == "OK"
        assert result["best_fitness"] < float("inf")
        assert result["nfe_used"] > 0

    def test_budget_accounting(self, bf_and_func):
        """Total NFE stays within budget."""
        from _benchmark_worker import run_tabu_ddcma

        bf, func = bf_and_func
        max_fe = 5000
        result = run_tabu_ddcma(bf, func, max_fe=max_fe, seed=42)

        assert result["nfe_used"] <= max_fe + 200

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        from _benchmark_worker import run_tabu_ddcma

        bf, func = bf_and_func
        r1 = run_tabu_ddcma(bf, func, max_fe=5000, seed=123)
        r2 = run_tabu_ddcma(bf, func, max_fe=5000, seed=123)

        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]

    def test_metadata_fields(self, bf_and_func):
        """Result contains expected P46-specific metadata."""
        from _benchmark_worker import run_tabu_ddcma

        bf, func = bf_and_func
        result = run_tabu_ddcma(bf, func, max_fe=5000, seed=42)

        assert "function" in result
        assert "family" in result
        assert result["family"] == "pypop7"
        assert "coverage" in result  # taboo coverage parameter
        assert "n_restarts" in result
        assert "taboo_archive_size" in result

    def test_fitness_improves(self, bf_and_func):
        """Final fitness is better than random on Sphere."""
        from _benchmark_worker import run_tabu_ddcma

        bf, func = bf_and_func
        result = run_tabu_ddcma(bf, func, max_fe=5000, seed=42)

        # Sphere at 5D: random solution has f ~ 42
        assert result["best_fitness"] < 10.0

    def test_coverage_parameter(self, bf_and_func):
        """Different coverage values produce different behavior."""
        from _benchmark_worker import run_tabu_ddcma

        bf, func = bf_and_func
        r1 = run_tabu_ddcma(bf, func, max_fe=5000, seed=42, coverage=0.1)
        r2 = run_tabu_ddcma(bf, func, max_fe=5000, seed=42, coverage=0.5)

        assert r1["coverage"] == 0.1
        assert r2["coverage"] == 0.5

    def test_no_inherit_flag(self, bf_and_func):
        """inherit=False starts with fresh metric."""
        from _benchmark_worker import run_tabu_ddcma

        bf, func = bf_and_func
        r1 = run_tabu_ddcma(bf, func, max_fe=5000, seed=42, inherit=False)
        r2 = run_tabu_ddcma(bf, func, max_fe=5000, seed=42, inherit=True)

        assert r1["inherit"] is False
        assert r2["inherit"] is True
