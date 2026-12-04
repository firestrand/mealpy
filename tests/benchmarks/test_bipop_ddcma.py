"""Tests for P47 BIPOP-DDCMA: BIPOP-style restarts for DDCMA.

P47: Applies BIPOP's population scheduling strategy (alternating large and
small population restarts) to DDCMA. Large restarts use doubled population
for global exploration; small restarts use small population with random sigma
for local exploitation.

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


# ---- Tests for BipopDDCMA ----

class TestBipopDDCMA:
    """Test the BIPOP-DDCMA wrapper directly."""

    def test_class_exists(self):
        """BipopDDCMA can be imported."""
        from _benchmark_worker import BipopDDCMA
        assert BipopDDCMA is not None

    def test_creates_instance(self):
        """BipopDDCMA can be instantiated."""
        from _benchmark_worker import BipopDDCMA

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

        bipop = BipopDDCMA(problem, options)
        assert hasattr(bipop, "_large_nfe")
        assert hasattr(bipop, "_small_nfe")

    def test_runs_to_completion(self):
        """BipopDDCMA.optimize() completes without error."""
        from _benchmark_worker import BipopDDCMA

        func = SimpleFunc()
        problem = {
            "fitness_function": func.evaluate,
            "ndim_problem": NDIM_TEST,
            "lower_boundary": func.lb,
            "upper_boundary": func.ub,
        }
        options = {
            "max_function_evaluations": 2000,
            "seed_rng": 42,
            "sigma": 2.5,
            "verbose": False,
        }

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bipop = BipopDDCMA(problem, options)
            bipop.optimize()

        assert bipop.best_so_far_y < float("inf")


# ---- Tests for run_bipop_ddcma ----

class TestRunBipopDDCMA:
    """Integration tests for run_bipop_ddcma."""

    def test_completes(self, bf_and_func):
        """Full function runs and returns a valid result."""
        from _benchmark_worker import run_bipop_ddcma

        bf, func = bf_and_func
        result = run_bipop_ddcma(bf, func, max_fe=5000, seed=42)

        assert result["status"] == "OK"
        assert result["best_fitness"] < float("inf")
        assert result["nfe_used"] > 0

    def test_budget_accounting(self, bf_and_func):
        """Total NFE stays within budget."""
        from _benchmark_worker import run_bipop_ddcma

        bf, func = bf_and_func
        max_fe = 5000
        result = run_bipop_ddcma(bf, func, max_fe=max_fe, seed=42)

        assert result["nfe_used"] <= max_fe + 200

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        from _benchmark_worker import run_bipop_ddcma

        bf, func = bf_and_func
        r1 = run_bipop_ddcma(bf, func, max_fe=5000, seed=123)
        r2 = run_bipop_ddcma(bf, func, max_fe=5000, seed=123)

        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]

    def test_metadata_fields(self, bf_and_func):
        """Result contains expected P47-specific metadata."""
        from _benchmark_worker import run_bipop_ddcma

        bf, func = bf_and_func
        result = run_bipop_ddcma(bf, func, max_fe=5000, seed=42)

        assert "function" in result
        assert "family" in result
        assert result["family"] == "pypop7"
        assert "n_restarts" in result
        assert "n_large_restarts" in result
        assert "n_small_restarts" in result

    def test_fitness_improves(self, bf_and_func):
        """Final fitness is better than random on Sphere."""
        from _benchmark_worker import run_bipop_ddcma

        bf, func = bf_and_func
        result = run_bipop_ddcma(bf, func, max_fe=5000, seed=42)

        # Sphere at 5D: random solution has f ~ 42
        assert result["best_fitness"] < 10.0
