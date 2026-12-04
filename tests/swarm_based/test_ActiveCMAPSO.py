#!/usr/bin/env python
"""Tests for Active CMA-ES in CMAPreconditionedPSO — negative covariance updates."""

import numpy as np
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import (
    CMAPreconditionedPSO,
    AdaptiveCMAPSO,
    PulseCMAPSO,
)


# ── Benchmark functions ──────────────────────────────────────────

def sphere(x):
    return np.sum(x ** 2)


def rotated_ellipsoid(x):
    """Ellipsoid in a rotated coordinate system (benefits from active CMA)."""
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

class TestActiveCMABasic:

    def test_active_cma_creates_and_solves(self):
        """Algorithm instantiates with active_cma=True and returns a valid solution."""
        model = CMAPreconditionedPSO(epoch=30, pop_size=30, active_cma=True)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_standard_cma_still_works(self):
        """active_cma=False preserves original behavior."""
        model = CMAPreconditionedPSO(epoch=30, pop_size=30, active_cma=False)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_active_cma_sphere_convergence(self):
        """Active CMA should converge well on sphere."""
        model = CMAPreconditionedPSO(epoch=100, pop_size=50, active_cma=True)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_reproducibility(self):
        """Same seed produces same result with active_cma."""
        problem = make_problem(sphere, ndim=5)
        m1 = CMAPreconditionedPSO(epoch=30, pop_size=20, active_cma=True)
        g1 = m1.solve(problem, seed=123)
        m2 = CMAPreconditionedPSO(epoch=30, pop_size=20, active_cma=True)
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness


# ── Active CMA mechanics ────────────────────────────────────────

class TestActiveCMAMechanics:

    def test_negative_weights_computed(self):
        """When active_cma=True, negative weights should be stored."""
        model = CMAPreconditionedPSO(epoch=30, pop_size=30, active_cma=True)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'cma_weights_neg')
        assert model.cma_weights_neg is not None
        assert len(model.cma_weights_neg) == model.pop_size - model.cma_mu
        assert np.all(model.cma_weights_neg < 0)

    def test_no_negative_weights_when_disabled(self):
        """When active_cma=False, no negative weights should exist."""
        model = CMAPreconditionedPSO(epoch=30, pop_size=30, active_cma=False)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model.cma_weights_neg is None

    def test_active_vs_standard_different_results(self):
        """Active and standard CMA should produce different covariances and results."""
        problem = make_problem(rotated_ellipsoid, ndim=10, bounds=5.0)
        m_active = CMAPreconditionedPSO(epoch=50, pop_size=50, active_cma=True, cma_ratio=0.3)
        g_active = m_active.solve(problem, seed=42)
        m_standard = CMAPreconditionedPSO(epoch=50, pop_size=50, active_cma=False, cma_ratio=0.3)
        g_standard = m_standard.solve(problem, seed=42)
        # They should produce different fitness values
        assert g_active.target.fitness != g_standard.target.fitness

    def test_alpha_neg_positive(self):
        """The alpha scaling factor for negative weights should be positive."""
        model = CMAPreconditionedPSO(epoch=30, pop_size=30, active_cma=True)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'cma_alpha_neg')
        assert model.cma_alpha_neg > 0


# ── Parameter validation ─────────────────────────────────────────

class TestActiveCMAParams:

    def test_default_is_false(self):
        """Default active_cma should be False (backward compatible)."""
        model = CMAPreconditionedPSO(epoch=100, pop_size=50)
        assert model.active_cma is False

    def test_active_cma_in_parameters(self):
        """active_cma should be registered in set_parameters."""
        model = CMAPreconditionedPSO(epoch=100, pop_size=50, active_cma=True)
        assert model.active_cma is True


# ── Performance comparison ───────────────────────────────────────

class TestActiveCMAPerformance:

    def test_at_least_as_good_as_standard_on_sphere(self):
        """Active CMA should be at least as good as standard on sphere (easy function)."""
        problem = make_problem(sphere, ndim=10)
        m_active = CMAPreconditionedPSO(epoch=100, pop_size=50, active_cma=True)
        g_active = m_active.solve(problem, seed=42)
        m_standard = CMAPreconditionedPSO(epoch=100, pop_size=50, active_cma=False)
        g_standard = m_standard.solve(problem, seed=42)
        # Active should not be significantly worse (allow 2x tolerance)
        assert g_active.target.fitness < g_standard.target.fitness * 2 + 1e-10

    def test_finite_on_rotated_ellipsoid(self):
        """Active CMA should produce finite results on ill-conditioned function."""
        model = CMAPreconditionedPSO(epoch=100, pop_size=50, active_cma=True)
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_finite_on_rosenbrock(self):
        """Active CMA should produce finite results on Rosenbrock."""
        model = CMAPreconditionedPSO(epoch=100, pop_size=50, active_cma=True)
        g_best = model.solve(make_problem(rosenbrock, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)


# ── Integration with subclasses ──────────────────────────────────

class TestActiveCMAIntegration:

    def test_transform_still_valid(self):
        """Transform should be finite and valid with active CMA."""
        model = CMAPreconditionedPSO(epoch=40, pop_size=30, active_cma=True, cma_ratio=0.15)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model.transform is not None
        assert np.all(np.isfinite(model.transform))
        # T @ T_inv should be approximately identity
        product = model.transform @ model.inv_transform
        np.testing.assert_allclose(product, np.eye(5), atol=1e-5)

    def test_works_with_adaptive(self):
        """AdaptiveCMAPSO should accept active_cma parameter."""
        model = AdaptiveCMAPSO(epoch=30, pop_size=30, active_cma=True)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_works_with_pulse(self):
        """PulseCMAPSO should accept active_cma parameter."""
        model = PulseCMAPSO(epoch=30, pop_size=30, active_cma=True)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)
