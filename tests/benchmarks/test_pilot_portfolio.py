"""Tests for pilot-run portfolio selection and combined suite.

P24: Pilot-Run Portfolio Selection.
Uses small 5D Sphere problem with 2000 NFE to keep tests fast.
"""
import sys
from importlib import import_module
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

# Add benchmark directory to path so we can import _benchmark_worker
_benchmarks_dir = str(Path(__file__).resolve().parent.parent.parent / "examples" / "benchmarks")
if _benchmarks_dir not in sys.path:
    sys.path.insert(0, _benchmarks_dir)


# ---- Simple test fixtures (avoid 50D CEC functions for speed) ----

NDIM_TEST = 5
LB_TEST = np.full(NDIM_TEST, -5.0)
UB_TEST = np.full(NDIM_TEST, 5.0)
F_GLOBAL_TEST = 0.0  # Sphere minimum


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
    """Create a simple benchmark function and func pair."""
    func = SimpleFunc()
    bf = SimpleBenchmarkFunction(create_func=lambda: func)
    return bf, func


_benchmark_worker = import_module("_benchmark_worker")


# ---- Pilot Portfolio Tests ----

class TestPilotPortfolio:
    """Tests for run_pilot_portfolio() function."""

    def test_completes(self, bf_and_func):
        """Full function returns valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio(
            bf, func, max_fe=2000, seed=42, pilot_budget=200, margin=0.05
        )
        assert result["status"] == "OK"
        assert result["algorithm"].startswith("Portfolio")
        assert np.isfinite(result["best_fitness"])
        assert result["nfe_used"] <= 2000
        assert result["ndim"] == NDIM_TEST
        assert "selected_algo" in result
        assert "pilot_a_fitness" in result
        assert "pilot_b_fitness" in result
        assert "pilot_a_nfe" in result
        assert "pilot_b_nfe" in result
        assert "margin" in result
        assert "pilot_budget" in result

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe."""
        bf, func = bf_and_func
        max_fe = 2000
        result = _benchmark_worker.run_pilot_portfolio(
            bf, func, max_fe=max_fe, seed=42, pilot_budget=200, margin=0.05
        )
        assert result["nfe_used"] <= max_fe + 100, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"
        # Pilot NFE should not exceed pilot_budget each
        assert result["pilot_a_nfe"] <= 200 + 50, \
            f"Pilot A used {result['pilot_a_nfe']} NFE, budget was 200"
        assert result["pilot_b_nfe"] <= 200 + 50, \
            f"Pilot B used {result['pilot_b_nfe']} NFE, budget was 200"

    def test_selection_metadata(self, bf_and_func):
        """Result contains valid selection metadata."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio(
            bf, func, max_fe=2000, seed=42, pilot_budget=200, margin=0.05
        )
        assert result["selected_algo"] in ("BIPOP", "DDCMA")
        assert np.isfinite(result["pilot_a_fitness"])
        assert np.isfinite(result["pilot_b_fitness"])
        assert result["pilot_a_nfe"] > 0
        assert result["pilot_b_nfe"] > 0
        assert result["margin"] == 0.05
        assert result["pilot_budget"] == 200

    def test_seed_determinism(self, bf_and_func):
        """Same seed should produce identical results."""
        bf, func = bf_and_func
        r1 = _benchmark_worker.run_pilot_portfolio(
            bf, func, max_fe=2000, seed=123, pilot_budget=200, margin=0.05
        )
        r2 = _benchmark_worker.run_pilot_portfolio(
            bf, func, max_fe=2000, seed=123, pilot_budget=200, margin=0.05
        )
        assert r1["best_fitness"] == r2["best_fitness"], \
            f"Non-deterministic: {r1['best_fitness']} != {r2['best_fitness']}"
        assert r1["selected_algo"] == r2["selected_algo"]
        assert r1["nfe_used"] == r2["nfe_used"]

    def test_margin_zero_picks_better(self, bf_and_func):
        """With margin=0, should pick whichever pilot has better fitness."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio(
            bf, func, max_fe=2000, seed=42, pilot_budget=200, margin=0.0
        )
        # With margin=0: should pick the pilot with lower (better) fitness
        if result["pilot_a_fitness"] <= result["pilot_b_fitness"]:
            assert result["selected_algo"] == "BIPOP"
        else:
            assert result["selected_algo"] == "DDCMA"

    def test_high_margin_picks_default(self, bf_and_func):
        """With margin=1.0 (100%), should always select default (BIPOP)."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio(
            bf, func, max_fe=2000, seed=42, pilot_budget=200, margin=1.0
        )
        # With 100% margin, neither pilot can beat the other by that much
        # on a simple Sphere function, so default (BIPOP) is selected
        assert result["selected_algo"] == "BIPOP"


# ---- Combined Suite Tests ----

class TestCombinedSuite:
    """Tests for the combined standard + hard-mode function suite."""

    def test_combined_function_count(self):
        """Standard (12) + hard-mode (10) = 22 functions."""
        from pso_de_hard_functions import BENCHMARK_FUNCTIONS as STANDARD_FUNCS
        from hardmode_functions import create_hardmode_functions
        hardmode_funcs = create_hardmode_functions(50)
        combined = list(STANDARD_FUNCS) + list(hardmode_funcs)
        assert len(combined) == 22, \
            f"Expected 22 combined functions, got {len(combined)}"

    def test_no_duplicate_names(self):
        """All 22 function names should be unique."""
        from pso_de_hard_functions import BENCHMARK_FUNCTIONS as STANDARD_FUNCS
        from hardmode_functions import create_hardmode_functions
        hardmode_funcs = create_hardmode_functions(50)
        combined = list(STANDARD_FUNCS) + list(hardmode_funcs)
        names = [bf.name for bf in combined]
        assert len(names) == len(set(names)), \
            f"Duplicate names found: {[n for n in names if names.count(n) > 1]}"
