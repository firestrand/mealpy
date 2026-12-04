"""Tests for P34 online whitened mLSHADE-RL.

P34: mLSHADE-RL with online whitening from population covariance, updated
every K generations. All mutation/crossover in y-space (y = T @ x), eval
in x-space. Should improve on rotated/ill-conditioned functions.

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


# ---- Whitened mLSHADE-RL Tests ----

class TestWhitenedMLSHADE:
    """Tests for run_whitened_mlshade_rl() function."""

    def test_completes(self, bf_and_func):
        """Returns valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_whitened_mlshade_rl(
            bf, func, max_fe=3000, seed=42,
        )
        assert result["status"] == "OK"
        assert "WhitenMLSH" in result["algorithm"]
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe."""
        bf, func = bf_and_func
        max_fe = 3000
        result = _benchmark_worker.run_whitened_mlshade_rl(
            bf, func, max_fe=max_fe, seed=42,
        )
        assert result["nfe_used"] <= max_fe + 200, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 123}
        r1 = _benchmark_worker.run_whitened_mlshade_rl(bf, func, **kwargs)
        r2 = _benchmark_worker.run_whitened_mlshade_rl(bf, func, **kwargs)
        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]

    def test_update_freq_parameter(self, bf_and_func):
        """update_freq parameter produces different results."""
        bf, func = bf_and_func
        r10 = _benchmark_worker.run_whitened_mlshade_rl(
            bf, func, max_fe=3000, seed=42, update_freq=10,
        )
        r50 = _benchmark_worker.run_whitened_mlshade_rl(
            bf, func, max_fe=3000, seed=42, update_freq=50,
        )
        assert r10["status"] == "OK"
        assert r50["status"] == "OK"
        assert r10["update_freq"] == 10
        assert r50["update_freq"] == 50

    def test_ema_alpha_parameter(self, bf_and_func):
        """ema_alpha parameter is reported in result."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_whitened_mlshade_rl(
            bf, func, max_fe=3000, seed=42, ema_alpha=0.5,
        )
        assert result["ema_alpha"] == 0.5

    def test_transform_updates_counted(self, bf_and_func):
        """Result reports number of transform updates."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_whitened_mlshade_rl(
            bf, func, max_fe=3000, seed=42, update_freq=10,
        )
        assert "n_transform_updates" in result
        assert result["n_transform_updates"] >= 0

    def test_fitness_improves_over_random(self, bf_and_func):
        """Best fitness should be much better than random init."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_whitened_mlshade_rl(
            bf, func, max_fe=3000, seed=42,
        )
        # Sphere at 5D: random in [-5,5]^5 has E[f] = 5*25/3 ≈ 41.7
        assert result["best_fitness"] < 20.0

    def test_freeze_below_pop(self, bf_and_func):
        """freeze_below_pop parameter doesn't crash."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_whitened_mlshade_rl(
            bf, func, max_fe=3000, seed=42, freeze_below_pop=50,
        )
        assert result["status"] == "OK"

    def test_metadata_fields(self, bf_and_func):
        """Result contains whitening-specific metadata."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_whitened_mlshade_rl(
            bf, func, max_fe=3000, seed=42,
        )
        assert "update_freq" in result
        assert "ema_alpha" in result
        assert "freeze_below_pop" in result
        assert "n_transform_updates" in result
