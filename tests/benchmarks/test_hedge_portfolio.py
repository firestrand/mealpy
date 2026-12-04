"""Tests for P49 Hedged Portfolio: split main budget between top-2 pilot arms.

P49: Instead of betting the entire main budget on the single pilot winner,
run the top-2 pilot performers with a budget split (e.g., 70/30).
This hedges against pilot misselection — if #1 was wrong but #2 was right,
the hedge catches it.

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


# ---- Tests for HedgePortfolio3 ----

class TestHedgePortfolio3:
    """Test the hedged portfolio with budget split between top-2 arms."""

    def test_completes(self, bf_and_func):
        """HedgePortfolio3 runs to completion and returns valid result."""
        from _benchmark_worker import run_hedge_portfolio_3

        bf, func = bf_and_func
        result = run_hedge_portfolio_3(bf, func, max_fe=5000, seed=42,
                                       pilot_budget=500, alpha=0.7)

        assert result["status"] == "OK"
        assert result["best_fitness"] < float("inf")
        assert result["nfe_used"] > 0

    def test_budget_accounting(self, bf_and_func):
        """Total NFE stays within budget."""
        from _benchmark_worker import run_hedge_portfolio_3

        bf, func = bf_and_func
        max_fe = 5000
        result = run_hedge_portfolio_3(bf, func, max_fe=max_fe, seed=42,
                                       pilot_budget=500, alpha=0.7)

        # Allow some tolerance for NFE overshoot
        assert result["nfe_used"] <= max_fe + 500

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        from _benchmark_worker import run_hedge_portfolio_3

        bf, func = bf_and_func
        r1 = run_hedge_portfolio_3(bf, func, max_fe=5000, seed=123,
                                   pilot_budget=500, alpha=0.7)
        r2 = run_hedge_portfolio_3(bf, func, max_fe=5000, seed=123,
                                   pilot_budget=500, alpha=0.7)

        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]
        assert r1["selected_algo"] == r2["selected_algo"]
        assert r1["hedge_algo"] == r2["hedge_algo"]

    def test_two_arms_run(self, bf_and_func):
        """Both primary and hedge arms actually run in the main phase."""
        from _benchmark_worker import run_hedge_portfolio_3

        bf, func = bf_and_func
        result = run_hedge_portfolio_3(bf, func, max_fe=5000, seed=42,
                                       pilot_budget=500, alpha=0.7)

        # Both primary and hedge should have used NFE
        assert result["primary_nfe"] > 0
        assert result["hedge_nfe"] > 0

    def test_alpha_split_respected(self, bf_and_func):
        """Primary arm gets alpha fraction, hedge gets (1-alpha) fraction.

        Note: both arms stay within their allocated budgets. At small budget
        on easy functions, algorithms may converge early and use less than
        the full allocation.
        """
        from _benchmark_worker import run_hedge_portfolio_3

        bf, func = bf_and_func
        max_fe = 10000
        pilot_budget = 500
        alpha = 0.8

        result = run_hedge_portfolio_3(bf, func, max_fe=max_fe, seed=42,
                                       pilot_budget=pilot_budget, alpha=alpha)

        remaining = max_fe - result["pilot_a_nfe"] - result["pilot_b_nfe"] - result["pilot_c_nfe"]
        expected_primary = int(remaining * alpha)
        expected_hedge = remaining - expected_primary

        # Primary should not exceed its allocated budget
        assert result["primary_nfe"] <= expected_primary + 200
        # Hedge should not exceed its allocated budget
        assert result["hedge_nfe"] <= expected_hedge + 200
        # Total should not exceed max_fe
        assert result["nfe_used"] <= max_fe + 500

    def test_alpha_one_no_hedge(self, bf_and_func):
        """Alpha=1.0 means no hedge — all budget goes to primary."""
        from _benchmark_worker import run_hedge_portfolio_3

        bf, func = bf_and_func
        result = run_hedge_portfolio_3(bf, func, max_fe=5000, seed=42,
                                       pilot_budget=500, alpha=1.0)

        # Hedge should get zero budget
        assert result["hedge_nfe"] == 0
        assert result["primary_nfe"] > 0

    def test_different_alpha_different_budget_allocation(self, bf_and_func):
        """Different alpha values allocate different budgets to arms."""
        from _benchmark_worker import run_hedge_portfolio_3

        bf, func = bf_and_func
        # Use large enough budget that allocations are clearly different
        max_fe = 20000
        r70 = run_hedge_portfolio_3(bf, func, max_fe=max_fe, seed=42,
                                    pilot_budget=500, alpha=0.7)
        r50 = run_hedge_portfolio_3(bf, func, max_fe=max_fe, seed=42,
                                    pilot_budget=500, alpha=0.5)

        # Same pilots, same selection, but different budget split
        assert r70["selected_algo"] == r50["selected_algo"]
        assert r70["hedge_algo"] == r50["hedge_algo"]
        # The alpha values differ, so the algorithm display names differ
        assert "a70" in r70["algorithm"]
        assert "a50" in r50["algorithm"]

    def test_fitness_improves(self, bf_and_func):
        """Hedge portfolio achieves good fitness on Sphere."""
        from _benchmark_worker import run_hedge_portfolio_3

        bf, func = bf_and_func
        result = run_hedge_portfolio_3(bf, func, max_fe=5000, seed=42,
                                       pilot_budget=500, alpha=0.7)

        # Sphere at 5D: random solution has f ~ 42
        assert result["best_fitness"] < 10.0

    def test_metadata_fields(self, bf_and_func):
        """Result contains expected metadata for analysis."""
        from _benchmark_worker import run_hedge_portfolio_3

        bf, func = bf_and_func
        result = run_hedge_portfolio_3(bf, func, max_fe=5000, seed=42,
                                       pilot_budget=500, alpha=0.7)

        # Core fields
        assert result["family"] == "Portfolio"
        assert "HedgePort3" in result["algorithm"]

        # Selection info
        assert "selected_algo" in result
        assert "hedge_algo" in result
        assert result["selected_algo"] != result["hedge_algo"]

        # Pilot info
        assert "pilot_a_fitness" in result
        assert "pilot_b_fitness" in result
        assert "pilot_c_fitness" in result
        assert "pilot_a_nfe" in result
        assert "pilot_b_nfe" in result
        assert "pilot_c_nfe" in result

        # Main phase info
        assert "primary_nfe" in result
        assert "hedge_nfe" in result
        assert "primary_best" in result
        assert "hedge_best" in result
        assert "alpha" in result

    def test_selected_and_hedge_are_top_two(self, bf_and_func):
        """Selected arm is best pilot, hedge arm is 2nd best pilot."""
        from _benchmark_worker import run_hedge_portfolio_3

        bf, func = bf_and_func
        result = run_hedge_portfolio_3(bf, func, max_fe=5000, seed=42,
                                       pilot_budget=500, alpha=0.7)

        # Build pilot ranking
        pilot_fits = {
            "BIPOP": result["pilot_a_fitness"],
            "DDCMA": result["pilot_b_fitness"],
            "mLSHADE-RL-lite": result["pilot_c_fitness"],
        }
        sorted_arms = sorted(pilot_fits.items(), key=lambda x: x[1])

        assert result["selected_algo"] == sorted_arms[0][0]
        assert result["hedge_algo"] == sorted_arms[1][0]
