"""Tests for P29 adaptive pilot portfolio selection.

P29: Extends Portfolio-3 with adaptive pilot budgets. Instead of running each
pilot for a fixed 3000 NFE, runs them in 500-NFE batches (re-running from
scratch with increasing budget). After each round, checks if one algorithm has
a clear fitness lead and eliminates the worst. Saved pilot budget goes to the
main run.

Uses small 5D Sphere/EasyHard problems with 3000 NFE to keep tests fast.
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


# ---- Simple test fixtures (avoid 50D CEC functions for speed) ----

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


class BiasedFunc:
    """Function that strongly favors one algorithm via seed-dependent bias.

    Returns sphere + a large offset. The offset ensures all pilots produce
    similar fitness, making separation hard. Used to test "no early stop".
    """
    def __init__(self, ndim=NDIM_TEST, offset=1e6):
        self.ndim = ndim
        self.lb = np.full(ndim, -5.0)
        self.ub = np.full(ndim, 5.0)
        self.f_global = 0.0
        self.offset = offset

    def evaluate(self, x):
        return float(np.sum(x**2)) + self.offset


@pytest.fixture
def bf_and_func():
    """Create a simple Sphere benchmark function pair."""
    func = SimpleFunc()
    bf = SimpleBenchmarkFunction(create_func=lambda: func)
    return bf, func


@pytest.fixture
def bf_and_biased_func():
    """Create a biased function that makes pilots produce similar fitness."""
    func = BiasedFunc()
    bf = SimpleBenchmarkFunction(name="Biased", create_func=lambda: func)
    return bf, func


_benchmark_worker = import_module("_benchmark_worker")


# ---- Adaptive Pilot Portfolio Tests ----

class TestAdaptivePilotPortfolio3:
    """Tests for run_adaptive_pilot_portfolio_3() function."""

    def test_completes(self, bf_and_func):
        """Returns valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_adaptive_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42,
            min_pilot=100, max_pilot=500, step_size=100, stop_ratio=0.8,
        )
        assert result["status"] == "OK"
        assert result["algorithm"].startswith("AdaptPilot3")
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe; pilot NFE within expected range."""
        bf, func = bf_and_func
        max_fe = 3000
        result = _benchmark_worker.run_adaptive_pilot_portfolio_3(
            bf, func, max_fe=max_fe, seed=42,
            min_pilot=100, max_pilot=500, step_size=100, stop_ratio=0.8,
        )
        # Total pilot NFE = sum of actual pilot NFEs used
        total_pilot = result["pilot_a_nfe"] + result["pilot_b_nfe"] + result["pilot_c_nfe"]
        assert total_pilot <= 3 * 500 + 100, \
            f"Total pilot NFE {total_pilot} exceeds 3 * max_pilot"
        assert result["nfe_used"] <= max_fe + 200, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_three_pilots_reported(self, bf_and_func):
        """All three pilots produce finite fitness and nonzero NFE."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_adaptive_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42,
            min_pilot=100, max_pilot=500, step_size=100, stop_ratio=0.8,
        )
        for key in ("pilot_a_fitness", "pilot_b_fitness", "pilot_c_fitness"):
            assert np.isfinite(result[key]), f"{key} not finite"
        for key in ("pilot_a_nfe", "pilot_b_nfe", "pilot_c_nfe"):
            assert result[key] > 0, f"{key} is zero"

    def test_minimum_pilot_enforced(self, bf_and_func):
        """Each pilot gets at least min_pilot NFE."""
        bf, func = bf_and_func
        min_pilot = 200
        result = _benchmark_worker.run_adaptive_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42,
            min_pilot=min_pilot, max_pilot=500, step_size=100, stop_ratio=0.8,
        )
        assert result["pilot_a_nfe"] >= min_pilot - 50  # small tolerance for CMA
        assert result["pilot_b_nfe"] >= min_pilot - 50
        assert result["pilot_c_nfe"] >= min_pilot - 50

    def test_maximum_pilot_enforced(self, bf_and_func):
        """No pilot exceeds max_pilot NFE."""
        bf, func = bf_and_func
        max_pilot = 500
        result = _benchmark_worker.run_adaptive_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42,
            min_pilot=100, max_pilot=max_pilot, step_size=100, stop_ratio=0.8,
        )
        assert result["pilot_a_nfe"] <= max_pilot + 100  # tolerance for CMA overshoot
        assert result["pilot_b_nfe"] <= max_pilot + 100
        assert result["pilot_c_nfe"] <= max_pilot + 100

    def test_selection_valid(self, bf_and_func):
        """Result contains valid selected_algo."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_adaptive_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42,
            min_pilot=100, max_pilot=500, step_size=100, stop_ratio=0.8,
        )
        valid = {"BIPOP", "DDCMA", "mLSHADE-RL-lite"}
        assert result["selected_algo"] in valid

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        kwargs = {
            "max_fe": 3000, "seed": 123,
            "min_pilot": 100, "max_pilot": 500, "step_size": 100, "stop_ratio": 0.8,
        }
        r1 = _benchmark_worker.run_adaptive_pilot_portfolio_3(bf, func, **kwargs)
        r2 = _benchmark_worker.run_adaptive_pilot_portfolio_3(bf, func, **kwargs)
        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["selected_algo"] == r2["selected_algo"]
        assert r1["nfe_used"] == r2["nfe_used"]
        assert r1["pilot_rounds"] == r2["pilot_rounds"]

    def test_pilot_rounds_reported(self, bf_and_func):
        """Result contains pilot_rounds and early_stopped metadata."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_adaptive_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42,
            min_pilot=100, max_pilot=500, step_size=100, stop_ratio=0.8,
        )
        assert "pilot_rounds" in result
        assert isinstance(result["pilot_rounds"], int)
        assert result["pilot_rounds"] >= 1
        assert "early_stopped" in result
        assert isinstance(result["early_stopped"], bool)
        assert "stop_ratio" in result
        assert "min_pilot" in result
        assert "max_pilot" in result
        assert "step_size" in result

    def test_saved_budget_goes_to_main(self, bf_and_func):
        """When pilots stop early, main run gets more budget."""
        bf, func = bf_and_func
        max_fe = 3000
        # Run with very low max_pilot → more budget for main
        r_small = _benchmark_worker.run_adaptive_pilot_portfolio_3(
            bf, func, max_fe=max_fe, seed=42,
            min_pilot=100, max_pilot=200, step_size=100, stop_ratio=0.8,
        )
        # Run with high max_pilot → less budget for main
        r_large = _benchmark_worker.run_adaptive_pilot_portfolio_3(
            bf, func, max_fe=max_fe, seed=42,
            min_pilot=100, max_pilot=800, step_size=100, stop_ratio=0.8,
        )
        # Smaller max_pilot → more main budget → should have >= main NFE
        small_pilot_total = r_small["pilot_a_nfe"] + r_small["pilot_b_nfe"] + r_small["pilot_c_nfe"]
        large_pilot_total = r_large["pilot_a_nfe"] + r_large["pilot_b_nfe"] + r_large["pilot_c_nfe"]
        assert small_pilot_total <= large_pilot_total + 50

    def test_final_best_across_phases(self, bf_and_func):
        """best_fitness is at least as good as each individual pilot."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_adaptive_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42,
            min_pilot=100, max_pilot=500, step_size=100, stop_ratio=0.8,
        )
        assert result["best_fitness"] <= result["pilot_a_fitness"]
        assert result["best_fitness"] <= result["pilot_b_fitness"]
        assert result["best_fitness"] <= result["pilot_c_fitness"]
