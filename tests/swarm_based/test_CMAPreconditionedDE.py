#!/usr/bin/env python
"""Tests for CMAPreconditionedDE — CMA-Preconditioned DE with configurable mutation geometry."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import CMAPreconditionedDE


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

class TestCMAPreconditionedDE:

    @pytest.mark.parametrize("mode", ["standard", "full_y", "precond"])
    def test_creates_and_solves(self, mode):
        """Algorithm instantiates and returns a valid solution for each mode."""
        model = CMAPreconditionedDE(epoch=30, pop_size=30, precond_mode=mode)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = CMAPreconditionedDE(epoch=100, pop_size=50, precond_mode="full_y")
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = CMAPreconditionedDE(epoch=200, pop_size=50, precond_mode="precond")
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_reproducibility(self):
        """Same seed produces same result."""
        problem = make_problem(sphere, ndim=5)
        m1 = CMAPreconditionedDE(epoch=30, pop_size=20, precond_mode="full_y")
        g1 = m1.solve(problem, seed=123)
        m2 = CMAPreconditionedDE(epoch=30, pop_size=20, precond_mode="full_y")
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness


# ── Parameter validation ─────────────────────────────────────────

class TestCMAPreconditionedDEParams:

    def test_parameter_defaults(self):
        """Default parameters should be valid."""
        model = CMAPreconditionedDE(epoch=100, pop_size=50)
        assert 0.05 <= model.cma_ratio <= 0.5
        assert -3.0 <= model.wf <= 3.0
        assert 0.0 < model.cr < 1.0
        assert 0 <= model.strategy <= 5
        assert model.precond_mode == "full_y"

    def test_wf_bounds(self):
        """wf must be in [-3.0, 3.0]."""
        with pytest.raises(ValueError):
            CMAPreconditionedDE(epoch=100, pop_size=50, wf=-4.0)
        with pytest.raises(ValueError):
            CMAPreconditionedDE(epoch=100, pop_size=50, wf=4.0)

    def test_cr_bounds(self):
        """cr must be in (0, 1)."""
        with pytest.raises(ValueError):
            CMAPreconditionedDE(epoch=100, pop_size=50, cr=0.0)
        with pytest.raises(ValueError):
            CMAPreconditionedDE(epoch=100, pop_size=50, cr=1.0)

    def test_strategy_bounds(self):
        """strategy must be in [0, 5]."""
        with pytest.raises(ValueError):
            CMAPreconditionedDE(epoch=100, pop_size=50, strategy=-1)
        with pytest.raises(ValueError):
            CMAPreconditionedDE(epoch=100, pop_size=50, strategy=6)

    def test_invalid_precond_mode(self):
        """Invalid precond_mode should raise."""
        with pytest.raises(ValueError):
            CMAPreconditionedDE(epoch=100, pop_size=50, precond_mode="invalid")


# ── DE mechanics ────────────────────────────────────────────────

class TestDEMechanics:

    def test_greedy_selection(self):
        """DE should use greedy selection — best fitness should never worsen."""
        model = CMAPreconditionedDE(epoch=60, pop_size=30, precond_mode="standard")
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # Check that the history shows non-increasing best fitness
        history = model.history.list_global_best_fit
        for i in range(1, len(history)):
            assert history[i] <= history[i - 1] + 1e-15

    def test_all_strategies_work(self):
        """All 6 DE mutation strategies should produce finite results."""
        for s in range(6):
            model = CMAPreconditionedDE(epoch=30, pop_size=30, strategy=s,
                                        precond_mode="standard")
            g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
            assert np.isfinite(g_best.target.fitness), f"Strategy {s} failed"


# ── Transform integration ────────────────────────────────────────

class TestTransformIntegration:

    def test_transform_finite(self):
        """Transform should be finite after CMA phase."""
        model = CMAPreconditionedDE(epoch=40, pop_size=30, cma_ratio=0.15)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model.transform is not None
        assert np.all(np.isfinite(model.transform))

    def test_inverse_roundtrip(self):
        """T @ T_inv should be approximately identity."""
        model = CMAPreconditionedDE(epoch=40, pop_size=30, cma_ratio=0.15)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        product = model.transform @ model.inv_transform
        np.testing.assert_allclose(product, np.eye(5), atol=1e-6)

    def test_transform_nontrivial_on_rotated(self):
        """On a rotated problem, the transform should differ from identity."""
        model = CMAPreconditionedDE(epoch=60, pop_size=30, cma_ratio=0.2,
                                    precond_mode="precond")
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        if model.transform is not None:
            identity_diff = np.linalg.norm(model.transform - np.eye(10))
            assert identity_diff > 0.1, "Transform should differ from identity on rotated function"


# ── Miscellaneous ────────────────────────────────────────────────

class TestMiscellaneous:

    def test_rosenbrock_sanity(self):
        """Should produce a finite result on Rosenbrock."""
        model = CMAPreconditionedDE(epoch=100, pop_size=50, precond_mode="full_y")
        g_best = model.solve(make_problem(rosenbrock, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_different_cma_ratios(self):
        """Various cma_ratio values should work."""
        for ratio in [0.05, 0.15, 0.3]:
            model = CMAPreconditionedDE(epoch=40, pop_size=20, cma_ratio=ratio)
            g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
            assert np.isfinite(g_best.target.fitness)

    def test_better_than_trivial_baseline(self):
        """CMA+DE should improve beyond initial random population fitness."""
        model = CMAPreconditionedDE(epoch=80, pop_size=50, cma_ratio=0.15,
                                    precond_mode="full_y")
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        # On sphere with bounds=10, random fitness ~ 333; should do much better
        assert g_best.target.fitness < 100.0
