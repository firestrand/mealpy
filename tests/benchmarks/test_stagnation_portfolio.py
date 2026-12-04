"""Tests for P28 stagnation-switching portfolio selection.

P28: Extends Portfolio-3 with post-hoc stagnation detection. During the main
run, monitors improvement rate. If the selected algorithm stagnates, switches
to the second-best pilot candidate for the remaining budget.

Uses small 5D Sphere/Constant problem with 3000 NFE to keep tests fast.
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


class ConstantFunc:
    """Returns constant value — forces stagnation for any algorithm."""
    def __init__(self, ndim=NDIM_TEST, value=100.0):
        self.ndim = ndim
        self.lb = np.full(ndim, -5.0)
        self.ub = np.full(ndim, 5.0)
        self.f_global = 0.0
        self.value = value

    def evaluate(self, x):
        return self.value


@pytest.fixture
def bf_and_func():
    """Create a simple Sphere benchmark function pair."""
    func = SimpleFunc()
    bf = SimpleBenchmarkFunction(create_func=lambda: func)
    return bf, func


@pytest.fixture
def bf_and_constant_func():
    """Create a constant-valued benchmark function pair (forces stagnation)."""
    func = ConstantFunc()
    bf = SimpleBenchmarkFunction(name="Constant", create_func=lambda: func)
    return bf, func


_benchmark_worker = import_module("_benchmark_worker")


# ---- StagnationTrackingObjective Tests ----

class TestStagnationTrackingObjective:
    """Tests for the StagnationTrackingObjective helper class."""

    def test_detects_constant(self):
        """Detects stagnation on constant-valued function."""
        from _benchmark_worker import StagnationTrackingObjective, StagnationDetected

        tracker = StagnationTrackingObjective(
            lambda x: 100.0, f_global=0.0,
            window_nfe=50, first_check_nfe=100, threshold=0.01,
        )
        with pytest.raises(StagnationDetected):
            for _ in range(500):
                tracker(np.zeros(5))
        assert tracker.stagnation_detected
        assert tracker.stagnation_nfe is not None

    def test_no_false_positive(self):
        """No stagnation on steadily improving function."""
        from _benchmark_worker import StagnationTrackingObjective

        counter = [0]

        def improving(x):
            counter[0] += 1
            return 1000.0 / (1 + counter[0])

        tracker = StagnationTrackingObjective(
            improving, f_global=0.0,
            window_nfe=50, first_check_nfe=100, threshold=0.001,
        )
        # Should complete 500 evals without raising
        for _ in range(500):
            tracker(np.zeros(5))
        assert not tracker.stagnation_detected

    def test_first_check_respected(self):
        """No stagnation detected before first_check_nfe."""
        from _benchmark_worker import StagnationTrackingObjective

        tracker = StagnationTrackingObjective(
            lambda x: 100.0, f_global=0.0,
            window_nfe=50, first_check_nfe=300, threshold=0.01,
        )
        # First 299 calls should NOT raise
        for _ in range(299):
            tracker(np.zeros(5))
        assert not tracker.stagnation_detected
        assert tracker.nfe == 299

    def test_no_stagnation_at_optimum(self):
        """If optimum is reached, stagnation is not triggered even at 0 rate."""
        from _benchmark_worker import StagnationTrackingObjective

        # Function that reaches near-optimum then stays constant
        counter = [0]

        def reaches_optimum(x):
            counter[0] += 1
            if counter[0] < 50:
                return 100.0 / counter[0]
            return 1e-10  # at optimum (within _OPTIMUM_TOL)

        tracker = StagnationTrackingObjective(
            reaches_optimum, f_global=0.0,
            window_nfe=50, first_check_nfe=100, threshold=0.01,
        )
        for _ in range(500):
            tracker(np.zeros(5))
        # Should NOT have detected stagnation (optimum was reached)
        assert not tracker.stagnation_detected


# ---- Stagnation Portfolio-3 Tests ----

class TestStagnationPortfolio3:
    """Tests for run_stagnation_portfolio_3() function."""

    def test_completes(self, bf_and_func):
        """Returns valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_stagnation_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0,
        )
        assert result["status"] == "OK"
        assert result["algorithm"].startswith("StagnPort3")
        assert np.isfinite(result["best_fitness"])
        assert result["nfe_used"] <= 3200
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe; each pilot within budget."""
        bf, func = bf_and_func
        max_fe = 3000
        result = _benchmark_worker.run_stagnation_portfolio_3(
            bf, func, max_fe=max_fe, seed=42, pilot_budget=200, margin=0.0,
        )
        assert result["nfe_used"] <= max_fe + 200, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"
        assert result["pilot_a_nfe"] <= 250
        assert result["pilot_b_nfe"] <= 250
        assert result["pilot_c_nfe"] <= 250

    def test_three_pilots_reported(self, bf_and_func):
        """All three pilots produce finite fitness and nonzero NFE."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_stagnation_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0,
        )
        for key in ("pilot_a_fitness", "pilot_b_fitness", "pilot_c_fitness"):
            assert np.isfinite(result[key]), f"{key} not finite"
        for key in ("pilot_a_nfe", "pilot_b_nfe", "pilot_c_nfe"):
            assert result[key] > 0, f"{key} is zero"

    def test_selection_and_fallback(self, bf_and_func):
        """Result contains valid selected_algo and fallback_algo."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_stagnation_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0,
        )
        valid = {"BIPOP", "DDCMA", "mLSHADE-RL-lite"}
        assert result["selected_algo"] in valid
        assert result["fallback_algo"] in valid
        assert result["selected_algo"] != result["fallback_algo"]

    def test_no_switch_on_sphere(self, bf_and_func):
        """On easy Sphere with sufficient budget, no switch should occur."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_stagnation_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0,
            stag_threshold=0.001,
        )
        assert result["switched"] is False
        assert result["switch_nfe"] is None

    def test_switch_on_constant(self, bf_and_constant_func):
        """On constant function, stagnation triggers switch."""
        bf, func = bf_and_constant_func
        result = _benchmark_worker.run_stagnation_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0,
            stag_threshold=0.01, stag_window_frac=0.10, first_check_frac=0.25,
        )
        assert result["switched"] is True
        assert result["switch_nfe"] is not None
        assert result["switch_nfe"] > 0

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 123, "pilot_budget": 200, "margin": 0.0}
        r1 = _benchmark_worker.run_stagnation_portfolio_3(bf, func, **kwargs)
        r2 = _benchmark_worker.run_stagnation_portfolio_3(bf, func, **kwargs)
        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["selected_algo"] == r2["selected_algo"]
        assert r1["nfe_used"] == r2["nfe_used"]
        assert r1["switched"] == r2["switched"]

    def test_switch_metadata_present(self, bf_and_func):
        """Result contains all stagnation-related metadata fields."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_stagnation_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0,
        )
        required_keys = [
            "switched", "switch_nfe", "fallback_algo",
            "stag_threshold", "stag_window_frac", "first_check_frac",
            "main_phase1_nfe", "main_phase1_best",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_final_best_across_phases(self, bf_and_func):
        """best_fitness is at least as good as each individual phase."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_stagnation_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0,
        )
        assert result["best_fitness"] <= result["pilot_a_fitness"]
        assert result["best_fitness"] <= result["pilot_b_fitness"]
        assert result["best_fitness"] <= result["pilot_c_fitness"]
        assert result["best_fitness"] <= result["main_phase1_best"]

    def test_margin_zero_picks_best(self, bf_and_func):
        """With margin=0, selected is best pilot; fallback is second-best."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_stagnation_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0,
        )
        fits = {
            "BIPOP": result["pilot_a_fitness"],
            "DDCMA": result["pilot_b_fitness"],
            "mLSHADE-RL-lite": result["pilot_c_fitness"],
        }
        sorted_names = sorted(fits, key=fits.get)
        assert result["selected_algo"] == sorted_names[0]
        assert result["fallback_algo"] == sorted_names[1]

    def test_high_margin_picks_bipop(self, bf_and_func):
        """With margin=1.0, should always select BIPOP as default."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_stagnation_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=1.0,
        )
        assert result["selected_algo"] == "BIPOP"
