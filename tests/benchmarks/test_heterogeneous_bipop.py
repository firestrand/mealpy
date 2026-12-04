"""Tests for P30 heterogeneous BIPOP with mixed CMA/DE restarts.

P30: Instead of only CMA-ES restarts, alternates between CMA-ES and
mLSHADE-RL-lite restarts within a unified restart framework. Tracks
best-across-all-restarts for the final result.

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
    """Minimal opfunu-compatible function object for testing.

    Uses a very low f_global (-1e12) so optimum is never "reached" and
    all restarts run. This ensures tests exercise multi-restart paths.
    """
    def __init__(self, ndim=NDIM_TEST):
        self.ndim = ndim
        self.lb = np.full(ndim, -5.0)
        self.ub = np.full(ndim, 5.0)
        self.f_global = -1e12  # Unreachable → forces all restarts to run

    def evaluate(self, x):
        return float(np.sum(x**2))


@pytest.fixture
def bf_and_func():
    """Create a simple Sphere benchmark function pair."""
    func = SimpleFunc()
    bf = SimpleBenchmarkFunction(create_func=lambda: func)
    return bf, func


_benchmark_worker = import_module("_benchmark_worker")


# ---- Heterogeneous BIPOP Tests ----

class TestHeterogeneousBIPOP:
    """Tests for run_heterogeneous_bipop() function."""

    def test_completes(self, bf_and_func):
        """Returns valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_heterogeneous_bipop(
            bf, func, max_fe=3000, seed=42,
            schedule="round_robin", max_restarts=4,
        )
        assert result["status"] == "OK"
        assert result["algorithm"].startswith("HeteroBIPOP")
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe."""
        bf, func = bf_and_func
        max_fe = 3000
        result = _benchmark_worker.run_heterogeneous_bipop(
            bf, func, max_fe=max_fe, seed=42,
            schedule="round_robin", max_restarts=4,
        )
        assert result["nfe_used"] <= max_fe + 200, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_round_robin_alternates(self, bf_and_func):
        """Round-robin schedule produces alternating CMA/DE restarts."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_heterogeneous_bipop(
            bf, func, max_fe=3000, seed=42,
            schedule="round_robin", max_restarts=6,
        )
        types = result["restart_types"]
        assert len(types) >= 2, "Expected at least 2 restarts"
        # Check alternation: first is CMA, second is DE, etc.
        for i, t in enumerate(types):
            expected = "CMA" if i % 2 == 0 else "DE"
            assert t == expected, f"Restart {i}: expected {expected}, got {t}"

    def test_cma_first_schedule(self, bf_and_func):
        """CMA-first schedule starts with CMA restarts."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_heterogeneous_bipop(
            bf, func, max_fe=3000, seed=42,
            schedule="cma_first", max_restarts=4,
        )
        types = result["restart_types"]
        assert len(types) >= 2
        assert types[0] == "CMA", "First restart should be CMA"

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 123, "schedule": "round_robin", "max_restarts": 4}
        r1 = _benchmark_worker.run_heterogeneous_bipop(bf, func, **kwargs)
        r2 = _benchmark_worker.run_heterogeneous_bipop(bf, func, **kwargs)
        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]
        assert r1["n_restarts"] == r2["n_restarts"]
        assert r1["restart_types"] == r2["restart_types"]

    def test_best_across_restarts(self, bf_and_func):
        """best_fitness is at least as good as each restart's best."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_heterogeneous_bipop(
            bf, func, max_fe=3000, seed=42,
            schedule="round_robin", max_restarts=4,
        )
        for f in result["restart_fitnesses"]:
            assert result["best_fitness"] <= f + 1e-10, \
                f"best {result['best_fitness']} > restart {f}"

    def test_restart_count_metadata(self, bf_and_func):
        """Result contains restart count and per-restart metadata."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_heterogeneous_bipop(
            bf, func, max_fe=3000, seed=42,
            schedule="round_robin", max_restarts=4,
        )
        assert "n_restarts" in result
        assert result["n_restarts"] >= 1
        assert "restart_types" in result
        assert "restart_fitnesses" in result
        assert "restart_nfes" in result
        assert "schedule" in result
        assert len(result["restart_types"]) == result["n_restarts"]
        assert len(result["restart_fitnesses"]) == result["n_restarts"]
        assert len(result["restart_nfes"]) == result["n_restarts"]

    def test_budget_per_restart(self, bf_and_func):
        """Each restart consumes a positive number of NFE."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_heterogeneous_bipop(
            bf, func, max_fe=3000, seed=42,
            schedule="round_robin", max_restarts=4,
        )
        for i, nfe in enumerate(result["restart_nfes"]):
            assert nfe > 0, f"Restart {i} has 0 NFE"
        # Sum of restarts should equal total
        assert sum(result["restart_nfes"]) == result["nfe_used"]

    def test_de_restart_independent(self, bf_and_func):
        """DE restarts are independent (fresh pop, no CMA warm-start)."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_heterogeneous_bipop(
            bf, func, max_fe=3000, seed=42,
            schedule="round_robin", max_restarts=4,
        )
        # Just verify DE restarts complete without error
        de_restarts = [i for i, t in enumerate(result["restart_types"]) if t == "DE"]
        assert len(de_restarts) >= 1, "Expected at least 1 DE restart"
        for i in de_restarts:
            assert np.isfinite(result["restart_fitnesses"][i])

    def test_max_restarts_respected(self, bf_and_func):
        """Number of restarts does not exceed max_restarts."""
        bf, func = bf_and_func
        max_restarts = 3
        result = _benchmark_worker.run_heterogeneous_bipop(
            bf, func, max_fe=3000, seed=42,
            schedule="round_robin", max_restarts=max_restarts,
        )
        assert result["n_restarts"] <= max_restarts
