"""Tests for P25 Top-DE screening candidates.

P25: TopDE Screening — screens 3 competition-grade DE candidates on the
hard-mode suite to identify one worth adding to the Portfolio.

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


# ---- Candidate B: L_SHADE(σF=0.01) Tests ----

class TestLSHADE_SF001:
    """Tests for L_SHADE with reduced Cauchy scale (σF=0.01)."""

    def test_completes(self, bf_and_func):
        """run_mealpy returns OK with finite fitness for L_SHADE_SF001."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_mealpy(
            bf, func, family="SHADE", algo_name="L_SHADE_SF001",
            max_fe=2000, seed=42
        )
        assert result["status"] == "OK"
        assert result["algorithm"] == "L_SHADE_SF001"
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """NFE used respects max_fe budget."""
        bf, func = bf_and_func
        max_fe = 2000
        result = _benchmark_worker.run_mealpy(
            bf, func, family="SHADE", algo_name="L_SHADE_SF001",
            max_fe=max_fe, seed=42
        )
        assert result["nfe_used"] <= max_fe + 200, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_seed_determinism(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        r1 = _benchmark_worker.run_mealpy(
            bf, func, family="SHADE", algo_name="L_SHADE_SF001",
            max_fe=2000, seed=123
        )
        r2 = _benchmark_worker.run_mealpy(
            bf, func, family="SHADE", algo_name="L_SHADE_SF001",
            max_fe=2000, seed=123
        )
        assert r1["best_fitness"] == r2["best_fitness"], \
            f"Non-deterministic: {r1['best_fitness']} != {r2['best_fitness']}"

    def test_differs_from_original(self, bf_and_func):
        """L_SHADE_SF001 produces different results than standard L_SHADE.

        This verifies the Cauchy scale change actually takes effect.
        With scale=0.01 vs 0.1, F values cluster more tightly around the mean,
        leading to different search behavior.
        """
        bf, func = bf_and_func
        r_sf001 = _benchmark_worker.run_mealpy(
            bf, func, family="SHADE", algo_name="L_SHADE_SF001",
            max_fe=2000, seed=42
        )
        r_orig = _benchmark_worker.run_mealpy(
            bf, func, family="SHADE", algo_name="L_SHADE",
            max_fe=2000, seed=42
        )
        # At least one of fitness or nfe should differ
        differs = (r_sf001["best_fitness"] != r_orig["best_fitness"]
                   or r_sf001["nfe_used"] != r_orig["nfe_used"])
        assert differs, \
            "L_SHADE_SF001 produced identical results to L_SHADE — scale change may not be applied"


# ---- Candidate A: L-SRTDE Tests ----

class TestLSRTDE:
    """Tests for L-SRTDE (Success Rate-based adaptive DE)."""

    def test_completes(self, bf_and_func):
        """run_lsrtde returns OK with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_lsrtde(bf, func, max_fe=2000, seed=42)
        assert result["status"] == "OK"
        assert result["algorithm"] == "L-SRTDE"
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST
        assert "nfe_used" in result
        assert "function" in result
        assert "family" in result

    def test_budget_accounting(self, bf_and_func):
        """NFE used respects max_fe budget."""
        bf, func = bf_and_func
        max_fe = 2000
        result = _benchmark_worker.run_lsrtde(bf, func, max_fe=max_fe, seed=42)
        assert result["nfe_used"] <= max_fe + 50, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_seed_determinism(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        r1 = _benchmark_worker.run_lsrtde(bf, func, max_fe=2000, seed=123)
        r2 = _benchmark_worker.run_lsrtde(bf, func, max_fe=2000, seed=123)
        assert r1["best_fitness"] == r2["best_fitness"], \
            f"Non-deterministic: {r1['best_fitness']} != {r2['best_fitness']}"
        assert r1["nfe_used"] == r2["nfe_used"]


# ---- Candidate C: mLSHADE-RL-lite Tests ----

class TestMLSHADERLLite:
    """Tests for mLSHADE-RL-lite (multi-strategy + restart + local search)."""

    def test_completes(self, bf_and_func):
        """run_mlshade_rl_lite returns OK with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_mlshade_rl_lite(
            bf, func, max_fe=2000, seed=42
        )
        assert result["status"] == "OK"
        assert result["algorithm"] == "mLSHADE-RL-lite"
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST
        assert "nfe_used" in result
        assert "function" in result
        assert "family" in result
        assert "restart_count" in result

    def test_budget_accounting(self, bf_and_func):
        """NFE used respects max_fe budget."""
        bf, func = bf_and_func
        max_fe = 2000
        result = _benchmark_worker.run_mlshade_rl_lite(
            bf, func, max_fe=max_fe, seed=42
        )
        assert result["nfe_used"] <= max_fe + 50, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_seed_determinism(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        r1 = _benchmark_worker.run_mlshade_rl_lite(
            bf, func, max_fe=2000, seed=123
        )
        r2 = _benchmark_worker.run_mlshade_rl_lite(
            bf, func, max_fe=2000, seed=123
        )
        assert r1["best_fitness"] == r2["best_fitness"], \
            f"Non-deterministic: {r1['best_fitness']} != {r2['best_fitness']}"
        assert r1["nfe_used"] == r2["nfe_used"]
        assert r1["restart_count"] == r2["restart_count"]

    def test_restart_fires(self, bf_and_func):
        """With tiny stag_window, restart mechanism should trigger.

        By using stag_window=2 (check every 2 generations) and giving
        enough budget, the restart mechanism should fire at least once.
        """
        bf, func = bf_and_func
        result = _benchmark_worker.run_mlshade_rl_lite(
            bf, func, max_fe=2000, seed=42, stag_window=2
        )
        assert result["restart_count"] > 0, \
            "Expected restart to fire with stag_window=2"
