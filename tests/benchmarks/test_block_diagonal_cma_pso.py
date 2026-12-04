"""Tests for block-diagonal CMA+PSO helpers and run_block_diagonal_cma_pso().

P22: Block-Diagonal / Subspace-Aware Whitening for Hybrid Functions.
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


# ---- Block Detection Tests ----

class TestBlockDetection:
    """Tests for detect_blocks() helper function."""

    def test_identity_covariance_all_singletons(self):
        """Identity covariance -> no correlations -> all singleton blocks."""
        B = np.eye(NDIM_TEST)
        D = np.ones(NDIM_TEST)
        sigma = 1.0
        blocks, diag = _benchmark_worker.detect_blocks(
            B, D, sigma, NDIM_TEST, tau=0.1, block_cap=50
        )
        assert len(blocks) == NDIM_TEST
        assert all(len(b) == 1 for b in blocks)
        assert diag["max_corr_discarded"] == 0.0

    def test_two_block_structure(self):
        """Block-structured covariance -> correctly identifies 2 blocks."""
        # Create C with 2 correlated groups: dims {0,1} and dims {2,3,4}
        C = np.eye(NDIM_TEST) * 0.01
        # Block 1: dims 0,1 highly correlated
        C[0, 0] = C[1, 1] = 1.0
        C[0, 1] = C[1, 0] = 0.8
        # Block 2: dims 2,3,4 highly correlated
        for i in range(2, 5):
            for j in range(2, 5):
                C[i, j] = 0.7 if i != j else 1.0

        # Eigendecompose to get B, D format
        eigenvals, eigvecs = np.linalg.eigh(C)
        eigenvals = np.maximum(eigenvals, 1e-10)
        D = np.sqrt(eigenvals)
        B = eigvecs
        sigma = 1.0

        blocks, diag = _benchmark_worker.detect_blocks(
            B, D, sigma, NDIM_TEST, tau=0.3, block_cap=50
        )
        assert diag["num_blocks"] == 2
        block_sets = [set(b) for b in blocks]
        assert {0, 1} in block_sets
        assert {2, 3, 4} in block_sets

    def test_large_block_split_by_cap(self):
        """Large correlated block is split by block_cap."""
        # All 5 dims correlated -> 1 big block, then cap=2 splits it
        C = np.ones((NDIM_TEST, NDIM_TEST)) * 0.5
        np.fill_diagonal(C, 1.0)

        eigenvals, eigvecs = np.linalg.eigh(C)
        eigenvals = np.maximum(eigenvals, 1e-10)
        D = np.sqrt(eigenvals)
        B = eigvecs
        sigma = 1.0

        blocks, diag = _benchmark_worker.detect_blocks(
            B, D, sigma, NDIM_TEST, tau=0.1, block_cap=2
        )
        # 5 dims, cap=2 -> blocks of sizes [2, 2, 1]
        assert len(blocks) == 3
        sizes = sorted([len(b) for b in blocks])
        assert sizes == [1, 2, 2]


# ---- Block-Diagonal Transform Tests ----

class TestBlockDiagonalTransform:
    """Tests for build_block_diagonal_transform() helper function."""

    def test_transform_shape(self):
        """T and T_inv are (ndim, ndim)."""
        C = np.eye(NDIM_TEST)
        blocks = [[0, 1], [2, 3, 4]]
        T, T_inv = _benchmark_worker.build_block_diagonal_transform(
            C, blocks, NDIM_TEST
        )
        assert T.shape == (NDIM_TEST, NDIM_TEST)
        assert T_inv.shape == (NDIM_TEST, NDIM_TEST)

    def test_transform_inverse(self):
        """T @ T_inv == identity for each block."""
        C = np.diag([1.0, 4.0, 9.0, 16.0, 25.0])
        blocks = [[0, 1], [2, 3, 4]]
        T, T_inv = _benchmark_worker.build_block_diagonal_transform(
            C, blocks, NDIM_TEST
        )
        product = T @ T_inv
        np.testing.assert_allclose(product, np.eye(NDIM_TEST), atol=1e-10)

    def test_whiten_and_unwhiten_roundtrip(self):
        """x == T_inv @ T @ x (round-trip)."""
        C = np.diag([1.0, 4.0, 9.0, 16.0, 25.0])
        blocks = [[0, 1], [2, 3, 4]]
        T, T_inv = _benchmark_worker.build_block_diagonal_transform(
            C, blocks, NDIM_TEST
        )
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        x_roundtrip = T_inv @ (T @ x)
        np.testing.assert_allclose(x_roundtrip, x, atol=1e-10)


# ---- Integration Tests ----

class TestRunBlockDiagonal:
    """Tests for run_block_diagonal_cma_pso() function."""

    def test_completes(self, bf_and_func):
        """Full function returns valid result dict with all required keys."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_block_diagonal_cma_pso(
            bf, func, max_fe=2000, seed=42, cma_ratio=0.02,
            tau=0.2, block_cap=20
        )
        assert result["status"] == "OK"
        assert result["algorithm"] == "BlockDiagCMA+PSO"
        assert np.isfinite(result["best_fitness"])
        assert result["nfe_used"] <= 2000
        assert result["ndim"] == NDIM_TEST
        assert "num_blocks" in result
        assert "block_sizes" in result
        assert "max_corr_discarded" in result

    def test_budget_accounting(self, bf_and_func):
        """Phase 1 NFE respects cma_budget, total NFE respects max_fe."""
        bf, func = bf_and_func
        max_fe = 2000
        cma_ratio = 0.02
        result = _benchmark_worker.run_block_diagonal_cma_pso(
            bf, func, max_fe=max_fe, seed=42, cma_ratio=cma_ratio,
            tau=0.2, block_cap=20
        )
        cma_budget = int(max_fe * cma_ratio)
        assert result["nfe_phase1"] <= cma_budget + 50, \
            f"Phase 1 used {result['nfe_phase1']} NFE, budget was {cma_budget}"
        assert result["nfe_used"] <= max_fe + 100, \
            f"Total NFE {result['nfe_used']} exceeds max {max_fe}"

    def test_phase2_does_not_worsen(self, bf_and_func):
        """Phase 2 should not worsen the best fitness from Phase 1."""
        bf, func = bf_and_func
        result = _benchmark_worker.run_block_diagonal_cma_pso(
            bf, func, max_fe=2000, seed=42, cma_ratio=0.02,
            tau=0.2, block_cap=20
        )
        assert result["best_fitness"] <= result["best_end_phase1"] + 1e-10, \
            f"Phase 2 worsened: {result['best_fitness']} > {result['best_end_phase1']}"

    def test_seed_determinism(self, bf_and_func):
        """Same seed should produce identical results."""
        bf, func = bf_and_func
        r1 = _benchmark_worker.run_block_diagonal_cma_pso(
            bf, func, max_fe=2000, seed=123, cma_ratio=0.02,
            tau=0.2, block_cap=20
        )
        r2 = _benchmark_worker.run_block_diagonal_cma_pso(
            bf, func, max_fe=2000, seed=123, cma_ratio=0.02,
            tau=0.2, block_cap=20
        )
        assert r1["best_fitness"] == r2["best_fitness"], \
            f"Non-deterministic: {r1['best_fitness']} != {r2['best_fitness']}"
        assert r1["nfe_used"] == r2["nfe_used"]
        assert r1["num_blocks"] == r2["num_blocks"]
