#!/usr/bin/env python
"""Tests for DDCMAPreconditionedPSO."""

import numpy as np
import pytest

from mealpy import FloatVar
from mealpy.swarm_based.DDCMAPreconditionedPSO import DDCMAPreconditionedPSO


@pytest.fixture
def sphere_problem():
    """Simple sphere function problem for quick tests."""
    return {
        "bounds": FloatVar(lb=(-10.,) * 10, ub=(10.,) * 10),
        "obj_func": lambda x: np.sum(x ** 2),
        "minmax": "min",
        "log_to": None,
    }


@pytest.fixture
def rotated_ellipsoid_problem():
    """Rotated ellipsoid — requires preconditioning to solve efficiently."""
    ndim = 10
    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(rng.standard_normal((ndim, ndim)))
    D = np.logspace(0, 3, ndim)  # condition number 1000

    def rotated_ellipsoid(x):
        y = Q @ x
        return np.sum(D * y ** 2)

    return {
        "bounds": FloatVar(lb=(-5.,) * ndim, ub=(5.,) * ndim),
        "obj_func": rotated_ellipsoid,
        "minmax": "min",
        "log_to": None,
    }


class TestDDCMAPreconditionedPSO:

    def test_creates_and_solves(self, sphere_problem):
        """Algorithm instantiates and returns a valid solution."""
        model = DDCMAPreconditionedPSO(epoch=50, pop_size=30, cma_ratio=0.1)
        g_best = model.solve(sphere_problem, seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_improves_over_random(self, sphere_problem):
        """Final fitness should be much better than random initialization."""
        model = DDCMAPreconditionedPSO(epoch=100, pop_size=30, cma_ratio=0.1)
        g_best = model.solve(sphere_problem, seed=42)
        # Random point in [-10,10]^10 has expected fitness ~333
        assert g_best.target.fitness < 50.0

    def test_parameter_validation(self):
        """Hyperparameters are validated within allowed ranges."""
        # Valid
        DDCMAPreconditionedPSO(epoch=100, pop_size=30, cma_ratio=0.05)
        DDCMAPreconditionedPSO(epoch=100, pop_size=30, cma_ratio=0.5)
        # cma_ratio out of range
        with pytest.raises(ValueError):
            DDCMAPreconditionedPSO(epoch=100, pop_size=30, cma_ratio=0.0)
        with pytest.raises(ValueError):
            DDCMAPreconditionedPSO(epoch=100, pop_size=30, cma_ratio=0.9)

    def test_reproducibility(self, sphere_problem):
        """Same seed produces same result."""
        model1 = DDCMAPreconditionedPSO(epoch=50, pop_size=30, cma_ratio=0.1)
        g1 = model1.solve(sphere_problem, seed=123)
        model2 = DDCMAPreconditionedPSO(epoch=50, pop_size=30, cma_ratio=0.1)
        g2 = model2.solve(sphere_problem, seed=123)
        assert g1.target.fitness == pytest.approx(g2.target.fitness, rel=1e-10)

    def test_transition_happens(self, sphere_problem):
        """PSO phase is reached after cma_epochs."""
        model = DDCMAPreconditionedPSO(epoch=50, pop_size=30, cma_ratio=0.1)
        model.solve(sphere_problem, seed=42)
        assert model._pso_initialized
        assert model.transform is not None
        assert model.inv_transform is not None

    def test_transform_is_valid(self, sphere_problem):
        """Whitening transform and its inverse are finite and approximately inverse of each other."""
        model = DDCMAPreconditionedPSO(epoch=50, pop_size=30, cma_ratio=0.2)
        model.solve(sphere_problem, seed=42)
        T = model.transform
        T_inv = model.inv_transform
        product = T @ T_inv
        assert np.allclose(product, np.eye(product.shape[0]), atol=1e-6)

    def test_rotated_ellipsoid_convergence(self, rotated_ellipsoid_problem):
        """Should handle rotated ill-conditioned problem reasonably well."""
        model = DDCMAPreconditionedPSO(epoch=200, pop_size=50, cma_ratio=0.1)
        g_best = model.solve(rotated_ellipsoid_problem, seed=42)
        # With preconditioning, should find something reasonable
        assert g_best.target.fitness < 100.0

    def test_different_cma_ratios(self, sphere_problem):
        """Different cma_ratio values all produce valid results."""
        for ratio in [0.02, 0.1, 0.3]:
            model = DDCMAPreconditionedPSO(epoch=50, pop_size=30, cma_ratio=ratio)
            g_best = model.solve(sphere_problem, seed=42)
            assert np.isfinite(g_best.target.fitness)
