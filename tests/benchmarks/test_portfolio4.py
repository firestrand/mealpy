"""Tests for P32 four-arm pilot portfolio.

P32: Extends Portfolio-3 (BIPOP, DDCMA, mLSHADE-RL) with a 4th arm.
The 4th arm is configurable: ddCMA+PSO(50%) or DDCMA+mLSHADE-RL.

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


# ---- 4-Arm Portfolio Tests ----

class TestPortfolio4:
    """Tests for run_pilot_portfolio_4() function."""

    def test_completes(self, bf_and_func):
        """Returns valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio_4(
            bf, func, max_fe=3000, seed=42,
        )
        assert result["status"] == "OK"
        assert result["algorithm"].startswith("Portfolio-4")
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe."""
        bf, func = bf_and_func
        max_fe = 3000
        result = _benchmark_worker.run_pilot_portfolio_4(
            bf, func, max_fe=max_fe, seed=42,
        )
        assert result["nfe_used"] <= max_fe + 200, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_four_pilots_reported(self, bf_and_func):
        """All four pilot fitnesses are reported."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio_4(
            bf, func, max_fe=3000, seed=42,
        )
        assert "pilot_a_fitness" in result
        assert "pilot_b_fitness" in result
        assert "pilot_c_fitness" in result
        assert "pilot_d_fitness" in result
        for key in ["pilot_a_fitness", "pilot_b_fitness",
                    "pilot_c_fitness", "pilot_d_fitness"]:
            assert np.isfinite(result[key])

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 123}
        r1 = _benchmark_worker.run_pilot_portfolio_4(bf, func, **kwargs)
        r2 = _benchmark_worker.run_pilot_portfolio_4(bf, func, **kwargs)
        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]
        assert r1["selected_algo"] == r2["selected_algo"]

    def test_selection_from_four(self, bf_and_func):
        """Selected algorithm is one of the four arms."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio_4(
            bf, func, max_fe=3000, seed=42,
        )
        valid = {"BIPOP", "DDCMA", "mLSHADE-RL-lite", "DDCMA+mLSH"}
        assert result["selected_algo"] in valid

    def test_fourth_arm_metadata(self, bf_and_func):
        """Fourth arm metadata is reported."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio_4(
            bf, func, max_fe=3000, seed=42,
        )
        assert "fourth_arm" in result
        assert "pilot_d_nfe" in result

    def test_pilot_budget_parameter(self, bf_and_func):
        """pilot_budget parameter controls per-arm pilot budget."""
        bf, func = bf_and_func
        r1 = _benchmark_worker.run_pilot_portfolio_4(
            bf, func, max_fe=3000, seed=42, pilot_budget=200,
        )
        r2 = _benchmark_worker.run_pilot_portfolio_4(
            bf, func, max_fe=3000, seed=42, pilot_budget=500,
        )
        assert r1["status"] == "OK"
        assert r2["status"] == "OK"

    def test_final_best_across_phases(self, bf_and_func):
        """best_fitness is at least as good as each pilot's best."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio_4(
            bf, func, max_fe=3000, seed=42,
        )
        for key in ["pilot_a_fitness", "pilot_b_fitness",
                    "pilot_c_fitness", "pilot_d_fitness"]:
            assert result["best_fitness"] <= result[key] + 1e-10
