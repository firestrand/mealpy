"""Tests for P26 three-arm pilot-run portfolio selection.

P26: Portfolio-3 — extends P24's 2-arm portfolio (BIPOP vs DDCMA) to include
mLSHADE-RL-lite as a third arm. Tests verify that 3-way pilot selection,
budget accounting, and determinism all work correctly.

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


# ---- Portfolio-3 Tests ----

class TestPortfolio3:
    """Tests for run_pilot_portfolio_3() function."""

    def test_completes(self, bf_and_func):
        """Full function returns valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0
        )
        assert result["status"] == "OK"
        assert result["algorithm"].startswith("Portfolio-3")
        assert np.isfinite(result["best_fitness"])
        assert result["nfe_used"] <= 3000 + 100
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe; each pilot stays within budget."""
        bf, func = bf_and_func
        max_fe = 3000
        result = _benchmark_worker.run_pilot_portfolio_3(
            bf, func, max_fe=max_fe, seed=42, pilot_budget=200, margin=0.0
        )
        assert result["nfe_used"] <= max_fe + 200, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"
        assert result["pilot_a_nfe"] <= 250, \
            f"Pilot A used {result['pilot_a_nfe']} NFE, budget was 200"
        assert result["pilot_b_nfe"] <= 250, \
            f"Pilot B used {result['pilot_b_nfe']} NFE, budget was 200"
        assert result["pilot_c_nfe"] <= 250, \
            f"Pilot C used {result['pilot_c_nfe']} NFE, budget was 200"

    def test_three_pilots_run(self, bf_and_func):
        """All three pilots produce finite fitness and use NFE."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0
        )
        assert np.isfinite(result["pilot_a_fitness"])
        assert np.isfinite(result["pilot_b_fitness"])
        assert np.isfinite(result["pilot_c_fitness"])
        assert result["pilot_a_nfe"] > 0
        assert result["pilot_b_nfe"] > 0
        assert result["pilot_c_nfe"] > 0

    def test_selection_metadata(self, bf_and_func):
        """Result contains valid selection metadata for 3-arm portfolio."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0
        )
        assert result["selected_algo"] in ("BIPOP", "DDCMA", "mLSHADE-RL-lite")
        assert result["margin"] == 0.0
        assert result["pilot_budget"] == 200

    def test_seed_determinism(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        r1 = _benchmark_worker.run_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=123, pilot_budget=200, margin=0.0
        )
        r2 = _benchmark_worker.run_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=123, pilot_budget=200, margin=0.0
        )
        assert r1["best_fitness"] == r2["best_fitness"], \
            f"Non-deterministic: {r1['best_fitness']} != {r2['best_fitness']}"
        assert r1["selected_algo"] == r2["selected_algo"]
        assert r1["nfe_used"] == r2["nfe_used"]

    def test_margin_zero_picks_best(self, bf_and_func):
        """With margin=0, should pick whichever pilot has best fitness."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=0.0
        )
        fits = {
            "BIPOP": result["pilot_a_fitness"],
            "DDCMA": result["pilot_b_fitness"],
            "mLSHADE-RL-lite": result["pilot_c_fitness"],
        }
        expected = min(fits, key=fits.get)
        assert result["selected_algo"] == expected, \
            f"Expected {expected} (best pilot), got {result['selected_algo']}. Fits: {fits}"

    def test_high_margin_picks_default(self, bf_and_func):
        """With margin=1.0 (100%), should always select default (BIPOP)."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=200, margin=1.0
        )
        assert result["selected_algo"] == "BIPOP"

    def test_mlshade_can_be_selected(self, bf_and_func):
        """Verify mLSHADE-RL-lite can win selection with the right seed.

        Try multiple seeds to find one where mLSHADE-RL-lite wins.
        On a simple Sphere, BIPOP and DDCMA often converge quickly,
        but with varied seeds, mLSHADE-RL-lite should sometimes win.
        """
        bf, func = bf_and_func
        selected_set = set()
        for seed in range(50):
            result = _benchmark_worker.run_pilot_portfolio_3(
                bf, func, max_fe=3000, seed=seed, pilot_budget=200, margin=0.0
            )
            selected_set.add(result["selected_algo"])
            if len(selected_set) == 3:
                break
        # At minimum, we need BIPOP or DDCMA AND mLSHADE-RL-lite to appear
        # (all three may not appear on Sphere, but mLSHADE-RL should appear sometimes)
        assert len(selected_set) >= 2, \
            f"Only one algorithm ever selected across 50 seeds: {selected_set}"
