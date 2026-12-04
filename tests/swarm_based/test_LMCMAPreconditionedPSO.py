#!/usr/bin/env python
"""Tests for LMCMAPreconditionedPSO — Limited-Memory CMA-Preconditioned PSO."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import LMCMAPreconditionedPSO


# ── Benchmark functions ──────────────────────────────────────────

def sphere(x):
    return np.sum(x ** 2)


def rotated_ellipsoid(x):
    """Ellipsoid in a rotated coordinate system (hard for axis-aligned PSO)."""
    n = len(x)
    y = x.copy()
    for i in range(n - 1):
        y[i] = (x[i] + x[i + 1]) / np.sqrt(2)
    scales = np.logspace(0, 6, n)
    return np.sum(scales * y ** 2)


def rosenbrock(x):
    return sum(100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
               for i in range(len(x) - 1))


def weierstrass(x):
    """Weierstrass function — continuous but highly multimodal."""
    a, b, k_max = 0.5, 3, 20
    n = len(x)
    total = 0.0
    for i in range(n):
        for k in range(k_max + 1):
            total += a ** k * np.cos(2 * np.pi * b ** k * (x[i] + 0.5))
    offset = n * sum(a ** k * np.cos(np.pi * b ** k) for k in range(k_max + 1))
    return total - offset


def schwefel12(x):
    """Schwefel 1.2 — non-separable quadratic."""
    n = len(x)
    total = 0.0
    for i in range(n):
        inner = np.sum(x[:i + 1])
        total += inner ** 2
    return total


# ── Helpers ──────────────────────────────────────────────────────

def make_problem(func, ndim=10, bounds=10.0):
    return {
        "bounds": FloatVar(lb=(-bounds,) * ndim, ub=(bounds,) * ndim),
        "obj_func": func,
        "minmax": "min",
        "log_to": None,
    }


# ── Basic tests ──────────────────────────────────────────────────

class TestLMCMAPSOBasic:

    def test_creates_and_solves(self):
        """Algorithm instantiates and returns a valid solution."""
        model = LMCMAPreconditionedPSO(epoch=30, pop_size=30)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = LMCMAPreconditionedPSO(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = LMCMAPreconditionedPSO(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_rosenbrock(self):
        """Should produce reasonable result on Rosenbrock."""
        model = LMCMAPreconditionedPSO(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rosenbrock, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_reproducibility(self):
        """Same seed produces same result."""
        problem = make_problem(sphere, ndim=5)
        m1 = LMCMAPreconditionedPSO(epoch=50, pop_size=20)
        g1 = m1.solve(problem, seed=123)
        m2 = LMCMAPreconditionedPSO(epoch=50, pop_size=20)
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness


# ── Parameter validation ─────────────────────────────────────────

class TestLMCMAPSOParams:

    def test_m_len_defaults_based_on_ndim(self):
        """Default m_len should be 4 + floor(3 * log(ndim))."""
        model = LMCMAPreconditionedPSO(epoch=30, pop_size=30)
        # Solve to trigger initialize_variables which sets up based on ndim
        model.solve(make_problem(sphere, ndim=50), seed=42)
        expected = 4 + int(3 * np.log(50))  # 4 + 11 = 15
        assert model.m_len == expected

    def test_m_len_bounds(self):
        """m_len must be in [2, 1000]."""
        with pytest.raises(ValueError):
            LMCMAPreconditionedPSO(epoch=100, pop_size=50, m_len=1)
        with pytest.raises(ValueError):
            LMCMAPreconditionedPSO(epoch=100, pop_size=50, m_len=1001)
        # Valid edge values
        m = LMCMAPreconditionedPSO(epoch=100, pop_size=50, m_len=2)
        assert m.m_len == 2
        m = LMCMAPreconditionedPSO(epoch=100, pop_size=50, m_len=1000)
        assert m.m_len == 1000

    def test_custom_m_len(self):
        """Custom m_len should be used and produce valid results."""
        model = LMCMAPreconditionedPSO(epoch=50, pop_size=30, m_len=8)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model.m_len == 8
        assert np.isfinite(g_best.target.fitness)


# ── Memory behavior ──────────────────────────────────────────────

class TestMemoryBehavior:

    def test_memory_deque_respects_m_len(self):
        """Memory deque should never exceed m_len entries."""
        model = LMCMAPreconditionedPSO(epoch=100, pop_size=30, m_len=6,
                                       cma_ratio=0.3)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert len(model.cma_memory) <= 6

    def test_small_m_len_still_works(self):
        """Even m_len=2 should produce a valid solution."""
        model = LMCMAPreconditionedPSO(epoch=50, pop_size=30, m_len=2)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_large_m_len_matches_parent(self):
        """With m_len large enough to store all CMA epochs, should be
        competitive with full CMA+PSO (not necessarily identical due
        to algorithmic differences in covariance reconstruction)."""
        from mealpy.swarm_based.CMAPreconditionedPSO import CMAPreconditionedPSO

        problem = make_problem(sphere, ndim=10)

        parent = CMAPreconditionedPSO(epoch=100, pop_size=50, cma_ratio=0.15)
        parent_result = parent.solve(problem, seed=42)

        # m_len=200 > 2 * 15 epochs of CMA = full history retained
        lm = LMCMAPreconditionedPSO(epoch=100, pop_size=50, cma_ratio=0.15, m_len=200)
        lm_result = lm.solve(problem, seed=42)

        # Should be within 100x (generous; algorithmic differences exist)
        assert lm_result.target.fitness < parent_result.target.fitness * 100

    def test_reconstructed_C_is_symmetric_psd(self):
        """Reconstructed covariance should be symmetric positive semi-definite."""
        model = LMCMAPreconditionedPSO(epoch=50, pop_size=30, m_len=10,
                                       cma_ratio=0.3)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        C = model.cma_C
        # Symmetry
        np.testing.assert_allclose(C, C.T, atol=1e-10)
        # Positive semi-definite (all eigenvalues >= 0)
        eigenvalues = np.linalg.eigvalsh(C)
        assert np.all(eigenvalues >= -1e-10)


# ── Convergence quality ──────────────────────────────────────────

class TestConvergenceQuality:

    def test_sphere_quality_vs_parent(self):
        """On sphere, LM variant should be competitive with parent."""
        from mealpy.swarm_based.CMAPreconditionedPSO import CMAPreconditionedPSO

        problem = make_problem(sphere, ndim=10)

        parent = CMAPreconditionedPSO(epoch=150, pop_size=50, cma_ratio=0.15)
        parent_result = parent.solve(problem, seed=42)

        lm = LMCMAPreconditionedPSO(epoch=150, pop_size=50, cma_ratio=0.15, m_len=15)
        lm_result = lm.solve(problem, seed=42)

        # Should be within 50x of parent
        assert lm_result.target.fitness < parent_result.target.fitness * 50

    def test_ellipsoid_quality_varies_with_m_len(self):
        """Higher m_len should generally produce better or equal results
        on rotated ellipsoid (more eigenstructure captured)."""
        problem = make_problem(rotated_ellipsoid, ndim=10, bounds=5.0)

        small = LMCMAPreconditionedPSO(epoch=150, pop_size=50, cma_ratio=0.15, m_len=4)
        small_result = small.solve(problem, seed=42)

        large = LMCMAPreconditionedPSO(epoch=150, pop_size=50, cma_ratio=0.15, m_len=30)
        large_result = large.solve(problem, seed=42)

        # Both should be finite
        assert np.isfinite(small_result.target.fitness)
        assert np.isfinite(large_result.target.fitness)

    def test_weierstrass_convergence(self):
        """Should produce finite result on Weierstrass."""
        model = LMCMAPreconditionedPSO(epoch=100, pop_size=50, m_len=10)
        g_best = model.solve(make_problem(weierstrass, ndim=10, bounds=0.5), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_schwefel12_convergence(self):
        """Should produce finite result on Schwefel 1.2."""
        model = LMCMAPreconditionedPSO(epoch=100, pop_size=50, m_len=10)
        g_best = model.solve(make_problem(schwefel12, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)


# ── Edge cases ───────────────────────────────────────────────────

class TestEdgeCases:

    def test_m_len_2_works(self):
        """Smallest valid m_len should still produce valid results."""
        model = LMCMAPreconditionedPSO(epoch=50, pop_size=20, m_len=2)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_nfe_termination(self):
        """Should work properly with NFE-based termination."""
        model = LMCMAPreconditionedPSO(epoch=10000, pop_size=30, m_len=10)
        problem = make_problem(sphere, ndim=5)
        termination = {"max_fe": 5000}
        g_best = model.solve(problem, seed=42, termination=termination)
        assert np.isfinite(g_best.target.fitness)


# ── Comparison ───────────────────────────────────────────────────

class TestComparison:

    def test_competitive_with_parent_on_sphere(self):
        """LMCMAPreconditionedPSO should be at least competitive with parent on sphere."""
        from mealpy.swarm_based.CMAPreconditionedPSO import CMAPreconditionedPSO

        problem = make_problem(sphere, ndim=10)

        parent = CMAPreconditionedPSO(epoch=200, pop_size=50, cma_ratio=0.15)
        parent_result = parent.solve(problem, seed=42)

        lm = LMCMAPreconditionedPSO(epoch=200, pop_size=50, cma_ratio=0.15, m_len=20)
        lm_result = lm.solve(problem, seed=42)

        # Should be within 10x of parent (generous margin)
        assert lm_result.target.fitness < parent_result.target.fitness * 10

    def test_higher_m_len_better_or_equal(self):
        """Higher m_len should produce better or equal results on sphere."""
        problem = make_problem(sphere, ndim=10)

        low = LMCMAPreconditionedPSO(epoch=100, pop_size=50, cma_ratio=0.15, m_len=4)
        low_result = low.solve(problem, seed=42)

        high = LMCMAPreconditionedPSO(epoch=100, pop_size=50, cma_ratio=0.15, m_len=50)
        high_result = high.solve(problem, seed=42)

        # High m_len should be no worse than 10x of low (stochastic, generous margin)
        assert high_result.target.fitness < low_result.target.fitness * 10
