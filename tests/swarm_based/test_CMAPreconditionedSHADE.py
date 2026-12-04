#!/usr/bin/env python
"""Tests for CMAPreconditionedSHADE — CMA-Preconditioned L_SHADE hybrid."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import CMAPreconditionedSHADE


# ── Benchmark functions ──────────────────────────────────────────

def sphere(x):
    return np.sum(x ** 2)


def rotated_ellipsoid(x):
    """Ellipsoid in a rotated coordinate system (hard for axis-aligned DE)."""
    n = len(x)
    y = x.copy()
    for i in range(n - 1):
        y[i] = (x[i] + x[i + 1]) / np.sqrt(2)
    scales = np.logspace(0, 6, n)
    return np.sum(scales * y ** 2)


def rosenbrock(x):
    return sum(100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
               for i in range(len(x) - 1))


# ── Helpers ──────────────────────────────────────────────────────

def make_problem(func, ndim=10, bounds=10.0):
    return {
        "bounds": FloatVar(lb=(-bounds,) * ndim, ub=(bounds,) * ndim),
        "obj_func": func,
        "minmax": "min",
        "log_to": None,
    }


# ── Basic functionality ─────────────────────────────────────────

class TestCMAPreconditionedSHADE:

    def test_creates_and_solves(self):
        """Algorithm instantiates and returns a valid solution."""
        model = CMAPreconditionedSHADE(epoch=30, pop_size=30)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = CMAPreconditionedSHADE(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = CMAPreconditionedSHADE(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_reproducibility(self):
        """Same seed produces same result."""
        problem = make_problem(sphere, ndim=5)
        m1 = CMAPreconditionedSHADE(epoch=30, pop_size=20)
        g1 = m1.solve(problem, seed=123)
        m2 = CMAPreconditionedSHADE(epoch=30, pop_size=20)
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness


# ── Parameter validation ─────────────────────────────────────────

class TestCMAPreconditionedSHADEParams:

    def test_parameter_defaults(self):
        """Default parameters should be valid."""
        model = CMAPreconditionedSHADE(epoch=100, pop_size=50)
        assert 0.05 <= model.cma_ratio <= 0.5
        assert 0.0 < model.miu_f < 1.0
        assert 0.0 < model.miu_cr < 1.0

    def test_miu_f_bounds(self):
        """miu_f must be in (0, 1)."""
        with pytest.raises(ValueError):
            CMAPreconditionedSHADE(epoch=100, pop_size=50, miu_f=0.0)
        with pytest.raises(ValueError):
            CMAPreconditionedSHADE(epoch=100, pop_size=50, miu_f=1.0)

    def test_miu_cr_bounds(self):
        """miu_cr must be in (0, 1)."""
        with pytest.raises(ValueError):
            CMAPreconditionedSHADE(epoch=100, pop_size=50, miu_cr=0.0)
        with pytest.raises(ValueError):
            CMAPreconditionedSHADE(epoch=100, pop_size=50, miu_cr=1.0)


# ── SHADE mechanics ──────────────────────────────────────────────

class TestSHADEMechanics:

    def test_archive_grows(self):
        """Archive should accumulate replaced individuals."""
        model = CMAPreconditionedSHADE(epoch=60, pop_size=30, cma_ratio=0.1)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # After many SHADE epochs on sphere, archive should have entries
        assert hasattr(model, 'dyn_pop_archive')
        assert len(model.dyn_pop_archive) > 0

    def test_population_reduces(self):
        """Dynamic population size should decrease over time."""
        model = CMAPreconditionedSHADE(epoch=100, pop_size=50, cma_ratio=0.1)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # After all epochs, dyn_pop_size should be smaller than pop_size
        assert model.dyn_pop_size < model.pop_size

    def test_dyn_pop_size_reaches_minimum(self):
        """With enough epochs, population should approach n_min."""
        model = CMAPreconditionedSHADE(epoch=200, pop_size=50, cma_ratio=0.05)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # n_min = pop_size // 5 = 10; dyn_pop_size should be close
        assert model.dyn_pop_size <= max(4, model.pop_size // 5) + 2

    def test_f_cr_memory_initialized(self):
        """F and CR memory buffers should be initialized."""
        model = CMAPreconditionedSHADE(epoch=30, pop_size=30, cma_ratio=0.1)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'dyn_miu_f')
        assert hasattr(model, 'dyn_miu_cr')
        assert len(model.dyn_miu_f) == model.pop_size
        assert len(model.dyn_miu_cr) == model.pop_size


# ── Transform integration ────────────────────────────────────────

class TestTransformIntegration:

    def test_transform_finite(self):
        """Transform should be finite after CMA phase."""
        model = CMAPreconditionedSHADE(epoch=40, pop_size=30, cma_ratio=0.15)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model.transform is not None
        assert np.all(np.isfinite(model.transform))

    def test_inverse_roundtrip(self):
        """T @ T_inv should be approximately identity."""
        model = CMAPreconditionedSHADE(epoch=40, pop_size=30, cma_ratio=0.15)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        product = model.transform @ model.inv_transform
        np.testing.assert_allclose(product, np.eye(5), atol=1e-6)

    def test_mutation_in_y_space_differs_from_x_space(self):
        """On a rotated problem, the transform should be non-trivial (not identity)."""
        model = CMAPreconditionedSHADE(epoch=60, pop_size=30, cma_ratio=0.2)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        # Transform should NOT be identity on a rotated function
        if model.transform is not None:
            identity_diff = np.linalg.norm(model.transform - np.eye(10))
            assert identity_diff > 0.1, "Transform should differ from identity on rotated function"


# ── Miscellaneous ────────────────────────────────────────────────

class TestMiscellaneous:

    def test_rosenbrock_sanity(self):
        """Should produce a finite result on Rosenbrock."""
        model = CMAPreconditionedSHADE(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(rosenbrock, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_different_cma_ratios(self):
        """Various cma_ratio values should work."""
        for ratio in [0.05, 0.15, 0.3]:
            model = CMAPreconditionedSHADE(epoch=40, pop_size=20, cma_ratio=ratio)
            g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
            assert np.isfinite(g_best.target.fitness)

    def test_different_miu_params(self):
        """Various miu_f and miu_cr values should work."""
        for miu_f, miu_cr in [(0.3, 0.3), (0.5, 0.5), (0.7, 0.8)]:
            model = CMAPreconditionedSHADE(epoch=40, pop_size=20, miu_f=miu_f, miu_cr=miu_cr)
            g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
            assert np.isfinite(g_best.target.fitness)

    def test_better_than_trivial_baseline(self):
        """CMA+L_SHADE should improve beyond initial random population fitness."""
        model = CMAPreconditionedSHADE(epoch=80, pop_size=50, cma_ratio=0.15)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        # On sphere with bounds=10, random fitness ~ 333; should do much better
        assert g_best.target.fitness < 100.0
