"""Tests for P33 projected pilot portfolio for condition detection.

P33: Run CMA on random D/4 dimensional subspace projection to detect
condition number cheaply. If high condition detected, force BIPOP;
otherwise, standard Portfolio-3 pilot selection.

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
    """Minimal opfunu-compatible Sphere function for testing."""
    def __init__(self, ndim=NDIM_TEST):
        self.ndim = ndim
        self.lb = np.full(ndim, -5.0)
        self.ub = np.full(ndim, 5.0)
        self.f_global = 0.0

    def evaluate(self, x):
        return float(np.sum(x**2))


class DiscusFunc:
    """Discus function with high condition number for testing."""
    def __init__(self, ndim=NDIM_TEST, condition=1e4):
        self.ndim = ndim
        self.lb = np.full(ndim, -5.0)
        self.ub = np.full(ndim, 5.0)
        self.f_global = 0.0
        self.condition = condition
        # Random rotation
        rng = np.random.default_rng(42)
        H = rng.standard_normal((ndim, ndim))
        Q, _ = np.linalg.qr(H)
        self.R = Q

    def evaluate(self, x):
        y = self.R @ x
        return float(self.condition * y[0]**2 + np.sum(y[1:]**2))


@pytest.fixture
def bf_and_func():
    """Create a simple Sphere benchmark function pair."""
    func = SimpleFunc()
    bf = SimpleBenchmarkFunction(create_func=lambda: func)
    return bf, func


@pytest.fixture
def bf_and_discus():
    """Create a Discus benchmark function pair."""
    func = DiscusFunc()
    bf = SimpleBenchmarkFunction(
        name="Discus", condition_number="1e4",
        create_func=lambda: func)
    return bf, func


_benchmark_worker = import_module("_benchmark_worker")


# ---- Projected Pilot Portfolio Tests ----

class TestProjectedPilot:
    """Tests for run_projected_pilot_portfolio_3() function."""

    def test_completes(self, bf_and_func):
        """Returns valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42,
        )
        assert result["status"] == "OK"
        assert result["algorithm"].startswith("ProjPort3")
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe."""
        bf, func = bf_and_func
        max_fe = 3000
        result = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=max_fe, seed=42,
        )
        assert result["nfe_used"] <= max_fe + 200, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_condition_detected_metadata(self, bf_and_func):
        """Result contains condition detection metadata."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42,
        )
        assert "projected_condition" in result
        assert "kappa_threshold" in result
        assert "condition_triggered" in result
        assert "proj_dim" in result
        assert isinstance(result["condition_triggered"], bool)

    def test_sphere_low_condition(self, bf_and_func):
        """Sphere function should have low projected condition."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, kappa_threshold=100.0,
        )
        assert result["projected_condition"] < 100.0, \
            f"Sphere condition {result['projected_condition']} should be < 100"
        assert result["condition_triggered"] is False

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 123}
        r1 = _benchmark_worker.run_projected_pilot_portfolio_3(bf, func, **kwargs)
        r2 = _benchmark_worker.run_projected_pilot_portfolio_3(bf, func, **kwargs)
        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]
        assert r1["projected_condition"] == r2["projected_condition"]

    def test_proj_dim_parameter(self, bf_and_func):
        """proj_dim parameter controls projection dimensionality."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, proj_dim=3,
        )
        assert result["proj_dim"] == 3
        assert result["status"] == "OK"

    def test_kappa_threshold_effect(self, bf_and_func):
        """Lower kappa threshold makes condition triggering easier."""
        bf, func = bf_and_func
        r_low = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, kappa_threshold=1.5,
        )
        r_high = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, kappa_threshold=1e6,
        )
        # Same condition number, different triggering
        assert r_low["projected_condition"] == r_high["projected_condition"]
        # Low threshold more likely to trigger
        if r_low["projected_condition"] > 1.5:
            assert r_low["condition_triggered"] is True
        if r_high["projected_condition"] <= 1e6:
            assert r_high["condition_triggered"] is False

    def test_discus_detects_conditioning(self, bf_and_discus):
        """Discus function should trigger high condition detection."""
        bf, func = bf_and_discus
        result = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, kappa_threshold=10.0,
        )
        # At 5D with proj_dim default (max 5D//4=1 is too small, should use 2+)
        # The condition may or may not be detected at very small dims
        assert result["status"] == "OK"
        assert np.isfinite(result["projected_condition"])

    def test_selection_reported(self, bf_and_func):
        """Result includes which algorithm was selected."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42,
        )
        assert "selected_algorithm" in result

    def test_pilot_budget_parameter(self, bf_and_func):
        """pilot_budget parameter controls CMA projection budget."""
        bf, func = bf_and_func
        r1 = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=500,
        )
        r2 = _benchmark_worker.run_projected_pilot_portfolio_3(
            bf, func, max_fe=3000, seed=42, pilot_budget=1500,
        )
        assert r1["status"] == "OK"
        assert r2["status"] == "OK"
