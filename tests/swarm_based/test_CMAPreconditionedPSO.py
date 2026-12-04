#!/usr/bin/env python
"""Tests for CMAPreconditionedPSO."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import CMAPreconditionedPSO


# ── Benchmark functions ──────────────────────────────────────────

def sphere(x):
    return np.sum(x ** 2)


def rotated_ellipsoid(x):
    """Ellipsoid in a rotated coordinate system (hard for axis-aligned PSO)."""
    n = len(x)
    # Fixed rotation: apply a Hadamard-like mixing
    y = x.copy()
    for i in range(n - 1):
        y[i] = (x[i] + x[i + 1]) / np.sqrt(2)
    # Ill-conditioned ellipsoid in rotated space
    scales = np.logspace(0, 6, n)
    return np.sum(scales * y ** 2)


def rosenbrock(x):
    return sum(100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
               for i in range(len(x) - 1))


# ── Basic tests ──────────────────────────────────────────────────

class TestCMAPreconditionedPSO:

    def _make_problem(self, func, ndim=10, bounds=10.0):
        return {
            "bounds": FloatVar(lb=(-bounds,) * ndim, ub=(bounds,) * ndim),
            "obj_func": func,
            "minmax": "min",
            "log_to": None,
        }

    def test_runs_without_error(self):
        """Algorithm completes without raising."""
        model = CMAPreconditionedPSO(epoch=20, pop_size=30, cma_ratio=0.2)
        problem = self._make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        assert model.g_best is not None
        assert np.isfinite(model.g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere (easy function)."""
        model = CMAPreconditionedPSO(epoch=100, pop_size=50, cma_ratio=0.15)
        problem = self._make_problem(sphere, ndim=10)
        g_best = model.solve(problem, seed=42)
        assert g_best.target.fitness < 10.0, \
            f"Sphere fitness {g_best.target.fitness} should be < 10"

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = CMAPreconditionedPSO(epoch=200, pop_size=50, cma_ratio=0.15)
        problem = self._make_problem(rotated_ellipsoid, ndim=10, bounds=5.0)
        g_best = model.solve(problem, seed=42)
        # Just verify it runs and produces a finite result
        assert np.isfinite(g_best.target.fitness)

    def test_cma_phase_updates_covariance(self):
        """After CMA phase, covariance should differ from identity."""
        model = CMAPreconditionedPSO(epoch=30, pop_size=30, cma_ratio=0.5)
        problem = self._make_problem(rotated_ellipsoid, ndim=5, bounds=5.0)
        model.solve(problem, seed=42)
        # After the CMA phase, the covariance should have been updated
        # (it won't be identity anymore)
        assert model.cma_C is not None
        off_diag = model.cma_C - np.diag(np.diag(model.cma_C))
        assert np.any(np.abs(off_diag) > 1e-10), \
            "CMA covariance should develop off-diagonal structure"

    def test_transform_is_valid(self):
        """After transition, the whitening transform should be finite and invertible."""
        model = CMAPreconditionedPSO(epoch=30, pop_size=30, cma_ratio=0.3)
        problem = self._make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        assert model.transform is not None
        assert model.inv_transform is not None
        assert np.all(np.isfinite(model.transform))
        assert np.all(np.isfinite(model.inv_transform))
        # T @ T_inv should be close to identity
        product = model.transform @ model.inv_transform
        np.testing.assert_allclose(product, np.eye(5), atol=1e-6)

    def test_transform_whitens_covariance(self):
        """T @ C @ T.T should be close to identity."""
        model = CMAPreconditionedPSO(epoch=30, pop_size=30, cma_ratio=0.3)
        problem = self._make_problem(rotated_ellipsoid, ndim=5, bounds=5.0)
        model.solve(problem, seed=42)
        if model.transform is not None:
            whitened = model.transform @ model.cma_C @ model.transform.T
            np.testing.assert_allclose(whitened, np.eye(5), atol=1e-4)

    def test_nfe_termination(self):
        """Algorithm respects max_fe termination."""
        max_fe = 5000
        model = CMAPreconditionedPSO(epoch=10000, pop_size=50, cma_ratio=0.15)
        problem = self._make_problem(sphere, ndim=10)
        model.solve(problem, seed=42, termination={"max_fe": max_fe})
        # NFE should not grossly exceed max_fe (allow some overshoot from batch eval)
        assert model.nfe_counter <= max_fe + model.pop_size

    def test_parameter_validation(self):
        """Invalid parameters should raise."""
        with pytest.raises(ValueError):
            CMAPreconditionedPSO(epoch=100, pop_size=50, cma_ratio=0.0005)  # below 0.001
        with pytest.raises(ValueError):
            CMAPreconditionedPSO(epoch=100, pop_size=50, cma_ratio=0.6)   # above 0.5

    def test_rosenbrock(self):
        """Should produce reasonable result on Rosenbrock."""
        model = CMAPreconditionedPSO(epoch=200, pop_size=50, cma_ratio=0.15)
        problem = self._make_problem(rosenbrock, ndim=10, bounds=5.0)
        g_best = model.solve(problem, seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_different_cma_ratios(self):
        """Different CMA ratios should all work."""
        for ratio in [0.05, 0.15, 0.3, 0.5]:
            model = CMAPreconditionedPSO(epoch=40, pop_size=20, cma_ratio=ratio)
            problem = self._make_problem(sphere, ndim=5)
            g_best = model.solve(problem, seed=42)
            assert np.isfinite(g_best.target.fitness), f"Failed with cma_ratio={ratio}"

    def test_small_epoch_count(self):
        """Should handle edge case where cma_epochs is very small."""
        model = CMAPreconditionedPSO(epoch=5, pop_size=20, cma_ratio=0.05)
        problem = self._make_problem(sphere, ndim=5)
        g_best = model.solve(problem, seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_reproducibility(self):
        """Same seed should give same result."""
        problem = self._make_problem(sphere, ndim=5)

        model1 = CMAPreconditionedPSO(epoch=30, pop_size=20, cma_ratio=0.15)
        g1 = model1.solve(problem, seed=123)

        model2 = CMAPreconditionedPSO(epoch=30, pop_size=20, cma_ratio=0.15)
        g2 = model2.solve(problem, seed=123)

        assert g1.target.fitness == g2.target.fitness
