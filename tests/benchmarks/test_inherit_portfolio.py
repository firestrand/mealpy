"""Tests for P44 cross-arm pilot inheritance portfolio selector.

P44: After pilot selection, the winning algorithm's main run is seeded with
the best solution found across ALL pilot arms, rather than starting from a
random point. This transfers information gathered during pilot runs to the
main optimization phase.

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


# ---- Tests for best solution tracking ----

class TestBestSolutionTracking:
    """Test that TrackingObjective tracks best solution."""

    def test_tracks_best_solution(self):
        """TrackingObjective records best_solution when fitness improves."""
        from _benchmark_worker import TrackingObjective

        func = SimpleFunc()
        tracker = TrackingObjective(func.evaluate, func.f_global)

        # First call: f = 5.0
        x1 = np.ones(NDIM_TEST)
        tracker(x1)
        assert tracker.best_solution is not None
        np.testing.assert_array_equal(tracker.best_solution, x1)

        # Better call: f = 1.25
        x2 = np.full(NDIM_TEST, 0.5)
        tracker(x2)
        np.testing.assert_array_equal(tracker.best_solution, x2)

        # Worse call: f = 5.0 again — best_solution should NOT change
        x3 = np.ones(NDIM_TEST)
        tracker(x3)
        np.testing.assert_array_equal(tracker.best_solution, x2)

    def test_best_solution_is_copy(self):
        """Stored best_solution is a copy, not a reference to input."""
        from _benchmark_worker import TrackingObjective

        func = SimpleFunc()
        tracker = TrackingObjective(func.evaluate, func.f_global)

        x = np.ones(NDIM_TEST)
        tracker(x)

        # Mutate original — tracker's copy should be unchanged
        x[0] = 999.0
        assert tracker.best_solution[0] != 999.0

    def test_checkpoint_tracker_also_tracks_solution(self):
        """CheckpointTrackingObjective inherits best_solution tracking."""
        from _benchmark_worker import CheckpointTrackingObjective

        func = SimpleFunc()
        tracker = CheckpointTrackingObjective(
            func.evaluate, func.f_global, checkpoints=[3]
        )

        tracker(np.ones(NDIM_TEST))          # f = 5.0
        tracker(np.full(NDIM_TEST, 0.1))     # f = 0.05
        tracker(np.full(NDIM_TEST, 0.5))     # f = 1.25

        assert tracker.best_solution is not None
        np.testing.assert_array_almost_equal(
            tracker.best_solution, np.full(NDIM_TEST, 0.1))


# ---- Tests for inheritance portfolio ----

class TestInheritPortfolio:
    """Integration tests for run_inherit_portfolio_3."""

    def test_completes(self, bf_and_func):
        """Full function runs and returns a valid result."""
        from _benchmark_worker import run_inherit_portfolio_3

        bf, func = bf_and_func
        result = run_inherit_portfolio_3(
            bf, func, max_fe=5000, seed=42, pilot_budget=1000,
        )

        assert result["status"] == "OK"
        assert result["best_fitness"] < float("inf")
        assert result["nfe_used"] > 0
        assert result["selected_algo"] in ("BIPOP", "DDCMA", "mLSHADE-RL-lite")

    def test_budget_accounting(self, bf_and_func):
        """Total NFE stays within budget."""
        from _benchmark_worker import run_inherit_portfolio_3

        bf, func = bf_and_func
        max_fe = 5000
        result = run_inherit_portfolio_3(
            bf, func, max_fe=max_fe, seed=42, pilot_budget=1000,
        )

        # Allow small tolerance (optimizer may overshoot slightly)
        assert result["nfe_used"] <= max_fe + 200

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        from _benchmark_worker import run_inherit_portfolio_3

        bf, func = bf_and_func
        r1 = run_inherit_portfolio_3(
            bf, func, max_fe=5000, seed=123, pilot_budget=1000)
        r2 = run_inherit_portfolio_3(
            bf, func, max_fe=5000, seed=123, pilot_budget=1000)

        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["selected_algo"] == r2["selected_algo"]

    def test_metadata_fields(self, bf_and_func):
        """Result contains expected P44-specific metadata."""
        from _benchmark_worker import run_inherit_portfolio_3

        bf, func = bf_and_func
        result = run_inherit_portfolio_3(
            bf, func, max_fe=5000, seed=42, pilot_budget=1000,
        )

        # Standard fields
        assert "function" in result
        assert "bbob_id" in result
        assert "difficulty_class" in result
        assert "family" in result
        assert result["family"] == "Portfolio"

        # P44-specific fields
        assert "selected_algo" in result
        assert "inherit_from" in result  # which arm(s) provided best solution
        assert "inherit_fitness" in result  # fitness of inherited solution

    def test_fitness_improves(self, bf_and_func):
        """Final fitness is better than random on Sphere."""
        from _benchmark_worker import run_inherit_portfolio_3

        bf, func = bf_and_func
        result = run_inherit_portfolio_3(
            bf, func, max_fe=5000, seed=42, pilot_budget=1000,
        )

        # Sphere at 5D: random solution has f ~ 42
        assert result["best_fitness"] < 10.0

    def test_inherit_uses_best_pilot_solution(self, bf_and_func):
        """Winner starts from the best solution found across all pilots."""
        from _benchmark_worker import run_inherit_portfolio_3

        bf, func = bf_and_func
        result = run_inherit_portfolio_3(
            bf, func, max_fe=5000, seed=42, pilot_budget=1000,
        )

        # The inherited fitness should match the best pilot fitness
        best_pilot = min(
            result["pilot_a_fitness"],
            result["pilot_b_fitness"],
            result["pilot_c_fitness"],
        )
        assert result["inherit_fitness"] == best_pilot

    def test_vs_portfolio3_no_worse(self, bf_and_func):
        """Inheritance should not degrade performance vs standard portfolio.

        On Sphere (easy, no local minima), starting from a good point
        should help or at least not hurt.
        """
        from _benchmark_worker import run_inherit_portfolio_3, run_pilot_portfolio_3

        bf, func = bf_and_func

        # Run both with same seed and budget
        r_inherit = run_inherit_portfolio_3(
            bf, func, max_fe=5000, seed=42, pilot_budget=1000)
        r_standard = run_pilot_portfolio_3(
            bf, func, max_fe=5000, seed=42, pilot_budget=1000)

        # Inheritance should be equal or better (within noise)
        # Use generous tolerance since seed streams diverge
        assert r_inherit["best_fitness"] <= r_standard["best_fitness"] * 2.0
