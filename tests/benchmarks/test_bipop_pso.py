"""Tests for run_bipop_pso() and run_ipop_pso() benchmark worker functions.

P21: BIPOP-Preconditioned PSO — BIPOP restart loop + HPSO-TVAC Phase 2.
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


class TestBipopPso:
    """Tests for the run_bipop_pso function."""

    def test_bipop_pso_runs_to_completion(self, bf_and_func):
        """run_bipop_pso returns a valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_bipop_pso(bf, func, max_fe=2000, seed=42, cma_ratio=0.50)

        assert result["status"] == "OK"
        assert result["algorithm"] == "BIPOP+PSO"
        assert np.isfinite(result["best_fitness"])
        assert result["nfe_used"] <= 2000
        assert result["ndim"] == NDIM_TEST
        # Phase telemetry
        assert "nfe_phase1" in result
        assert "nfe_phase2" in result
        assert "num_restarts" in result
        assert result["num_restarts"] >= 1

    def test_bipop_pso_budget_accounting(self, bf_and_func):
        """CMA Phase 1 NFE respects cma_budget, total NFE respects max_fe."""
        bf, func = bf_and_func
        max_fe = 2000
        cma_ratio = 0.50
        result = _benchmark_worker.run_bipop_pso(bf, func, max_fe=max_fe, seed=42, cma_ratio=cma_ratio)

        cma_budget = int(max_fe * cma_ratio)
        # Phase 1 NFE should not greatly exceed CMA budget (allow 1 population overshoot)
        assert result["nfe_phase1"] <= cma_budget + 100, \
            f"Phase 1 used {result['nfe_phase1']} NFE, budget was {cma_budget}"
        # Total NFE should not exceed max_fe (allow 1 population overshoot)
        assert result["nfe_used"] <= max_fe + 100, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_bipop_pso_multiple_restarts(self, bf_and_func):
        """With sufficient budget, BIPOP should execute multiple restarts."""
        bf, func = bf_and_func
        # Use unreachable f_global so CMA doesn't trigger OptimumReached early stop
        # (on easy 5D Sphere, CMA finds optimum immediately and returns with 1 restart)
        func_hard = SimpleFunc()
        func_hard.f_global = -1e10  # Unreachable — forces CMA to run until natural convergence
        bf_hard = SimpleBenchmarkFunction(create_func=lambda: func_hard)
        result = _benchmark_worker.run_bipop_pso(bf_hard, func_hard, max_fe=5000, seed=42, cma_ratio=0.70)

        assert result["num_restarts"] > 1, \
            f"Expected multiple restarts with 3500 CMA NFE, got {result['num_restarts']}"

    def test_bipop_pso_transform_finite(self, bf_and_func):
        """Whitening transform T and T_inv should be finite and correct shape."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_bipop_pso(bf, func, max_fe=2000, seed=42, cma_ratio=0.50)

        assert "transform_shape" in result
        assert result["transform_shape"] == [NDIM_TEST, NDIM_TEST]
        assert result["transform_finite"] is True

    def test_bipop_pso_best_restart_tracked(self, bf_and_func):
        """The best restart fitness should be the minimum across all restarts."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_bipop_pso(bf, func, max_fe=5000, seed=42, cma_ratio=0.70)

        assert "best_end_phase1" in result
        assert np.isfinite(result["best_end_phase1"])
        # Final fitness should be <= phase 1 best (PSO can only improve or maintain)
        assert result["best_fitness"] <= result["best_end_phase1"] + 1e-10

    def test_ipop_pso_no_small_restarts(self, bf_and_func):
        """IPOP variant should only use increasing population sizes (no small restarts)."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_bipop_pso(
            bf, func, max_fe=5000, seed=42, cma_ratio=0.70, ipop_only=True
        )

        assert result["status"] == "OK"
        assert result["algorithm"] == "IPOP+PSO"
        # All restart populations should be >= default lambda
        lam_default = 4 + int(3 * np.log(NDIM_TEST))
        assert "restart_popsizes" in result
        for lam in result["restart_popsizes"]:
            assert lam >= lam_default, \
                f"IPOP restart had popsize {lam} < default {lam_default}"

    def test_bipop_pso_phase2_improves(self, bf_and_func):
        """PSO Phase 2 should not worsen the best fitness from Phase 1."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_bipop_pso(bf, func, max_fe=2000, seed=42, cma_ratio=0.50)

        assert result["best_fitness"] <= result["best_end_phase1"] + 1e-10, \
            f"Phase 2 worsened: {result['best_fitness']} > {result['best_end_phase1']}"

    def test_bipop_pso_seed_determinism(self, bf_and_func):
        """Same seed should produce identical results."""
        bf, func = bf_and_func
        r1 = _benchmark_worker.run_bipop_pso(bf, func, max_fe=2000, seed=123, cma_ratio=0.50)
        r2 = _benchmark_worker.run_bipop_pso(bf, func, max_fe=2000, seed=123, cma_ratio=0.50)

        assert r1["best_fitness"] == r2["best_fitness"], \
            f"Non-deterministic: {r1['best_fitness']} != {r2['best_fitness']}"
        assert r1["nfe_used"] == r2["nfe_used"]
        assert r1["num_restarts"] == r2["num_restarts"]
