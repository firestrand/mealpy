"""Tests for P38 Cooperative Coevolution DDCMA (CC-DDCMA).

P38: Decompose the problem into groups of variables, optimize each group
with an independent DDCMA instance while fixing other variables to their
best-known values (context vector). Two variants:
- Random Grouping (RG): random partitions, reshuffled each cycle
- Differential Grouping (DG): data-driven interaction testing discovers
  variable dependencies, then groups interacting variables together.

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


# ---- CC-DDCMA Tests ----

class TestCCDDCMA:
    """Tests for run_cc_ddcma() function."""

    def test_completes_random(self, bf_and_func):
        """Random grouping returns valid result with OK status."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_cc_ddcma(
            bf, func, max_fe=3000, seed=42,
            group_size=1, n_cycles=5, variant="random",
        )
        assert result["status"] == "OK"
        assert "CC-DDCMA" in result["algorithm"]
        assert np.isfinite(result["best_fitness"])
        assert result["ndim"] == NDIM_TEST

    def test_completes_dg(self, bf_and_func):
        """DG variant returns valid result with OK status."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_cc_ddcma(
            bf, func, max_fe=3000, seed=42, variant="dg",
        )
        assert result["status"] == "OK"
        assert "CC-DDCMA" in result["algorithm"]
        assert np.isfinite(result["best_fitness"])

    def test_budget_accounting(self, bf_and_func):
        """Total NFE respects max_fe."""
        bf, func = bf_and_func
        max_fe = 3000
        result = _benchmark_worker.run_cc_ddcma(
            bf, func, max_fe=max_fe, seed=42,
            group_size=1, n_cycles=5, variant="random",
        )
        assert result["nfe_used"] <= max_fe + 100, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_deterministic(self, bf_and_func):
        """Same seed produces identical results."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 123, "group_size": 1, "n_cycles": 5, "variant": "random"}
        r1 = _benchmark_worker.run_cc_ddcma(bf, func, **kwargs)
        r2 = _benchmark_worker.run_cc_ddcma(bf, func, **kwargs)
        assert r1["best_fitness"] == r2["best_fitness"]
        assert r1["nfe_used"] == r2["nfe_used"]

    def test_different_group_sizes(self, bf_and_func):
        """Different group sizes produce different optimization paths."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 42, "n_cycles": 5, "variant": "random"}
        r1 = _benchmark_worker.run_cc_ddcma(bf, func, group_size=1, **kwargs)
        r5 = _benchmark_worker.run_cc_ddcma(bf, func, group_size=5, **kwargs)
        # g=1 (5 groups of 1, coordinate descent) vs g=5 (1 group, monolithic)
        assert r1["best_fitness"] != r5["best_fitness"]

    def test_dg_separable(self, bf_and_func):
        """DG should discover separable structure on Sphere."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_cc_ddcma(
            bf, func, max_fe=3000, seed=42, variant="dg",
        )
        # Sphere is fully separable: DG should find NDIM_TEST singleton groups
        assert result["n_groups"] == NDIM_TEST

    def test_fitness_improves(self, bf_and_func):
        """Best fitness should be much better than random init."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_cc_ddcma(
            bf, func, max_fe=5000, seed=42,
            group_size=1, n_cycles=10, variant="random",
        )
        # Sphere at 5D: random in [-5,5]^5 has E[f] = 5*25/3 ≈ 41.7
        assert result["best_fitness"] < 10.0

    def test_different_variants(self, bf_and_func):
        """Random and DG variants both complete successfully."""
        bf, func = bf_and_func
        kwargs = {"max_fe": 3000, "seed": 42}
        r_rg = _benchmark_worker.run_cc_ddcma(
            bf, func, group_size=1, n_cycles=5, variant="random", **kwargs,
        )
        r_dg = _benchmark_worker.run_cc_ddcma(
            bf, func, variant="dg", **kwargs,
        )
        assert r_rg["status"] == "OK"
        assert r_dg["status"] == "OK"

    def test_metadata_fields(self, bf_and_func):
        """Result contains CC-DDCMA-specific metadata."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_cc_ddcma(
            bf, func, max_fe=3000, seed=42,
            group_size=1, n_cycles=5, variant="random",
        )
        assert result["variant"] == "random"
        assert result["n_cycles"] == 5
        assert result["group_size"] == 1
        assert "n_groups" in result
        assert result["n_groups"] == NDIM_TEST  # 5 dims / group_size 1 = 5 groups
