#!/usr/bin/env python
"""Tests for PycmaCMAPSO — pycma CMA-ES Phase 1 + HPSO-TVAC Phase 2."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import PycmaCMAPSO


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


# ── Helpers ──────────────────────────────────────────────────────

def make_problem(func, ndim=10, bounds=10.0):
    return {
        "bounds": FloatVar(lb=(-bounds,) * ndim, ub=(bounds,) * ndim),
        "obj_func": func,
        "minmax": "min",
        "log_to": None,
    }


# ── Basic functionality ─────────────────────────────────────────

class TestBasicFunctionality:

    def test_creates_and_solves(self):
        """Algorithm instantiates and returns a valid solution."""
        model = PycmaCMAPSO(epoch=30, pop_size=30)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = PycmaCMAPSO(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = PycmaCMAPSO(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_reproducibility(self):
        """Same seed produces same result."""
        problem = make_problem(sphere, ndim=5)
        m1 = PycmaCMAPSO(epoch=30, pop_size=20)
        g1 = m1.solve(problem, seed=123)
        m2 = PycmaCMAPSO(epoch=30, pop_size=20)
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness

    def test_rosenbrock_sanity(self):
        """Should produce a finite result on Rosenbrock."""
        model = PycmaCMAPSO(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(rosenbrock, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)


# ── Parameter validation ────────────────────────────────────────

class TestParameterValidation:

    def test_parameter_defaults(self):
        """Default parameters are within expected ranges."""
        model = PycmaCMAPSO(epoch=20, pop_size=20)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model.cma_ratio == 0.05
        assert model.cma_popsize == 0
        assert model.sigma0_ratio == 0.25

    def test_cma_ratio_bounds(self):
        """cma_ratio outside [0.01, 0.5] should raise."""
        with pytest.raises(ValueError):
            PycmaCMAPSO(epoch=20, pop_size=20, cma_ratio=0.0)
        with pytest.raises(ValueError):
            PycmaCMAPSO(epoch=20, pop_size=20, cma_ratio=0.6)

    def test_cma_popsize_bounds(self):
        """cma_popsize outside [0, 1000] should raise."""
        with pytest.raises(ValueError):
            PycmaCMAPSO(epoch=20, pop_size=20, cma_popsize=-1)
        with pytest.raises(ValueError):
            PycmaCMAPSO(epoch=20, pop_size=20, cma_popsize=1001)

    def test_sigma0_ratio_bounds(self):
        """sigma0_ratio outside [0.01, 1.0] should raise."""
        with pytest.raises(ValueError):
            PycmaCMAPSO(epoch=20, pop_size=20, sigma0_ratio=0.0)
        with pytest.raises(ValueError):
            PycmaCMAPSO(epoch=20, pop_size=20, sigma0_ratio=1.5)


# ── Pycma integration ──────────────────────────────────────────

class TestPycmaIntegration:

    def test_pycma_es_created(self):
        """After running, pycma ES instance should exist."""
        model = PycmaCMAPSO(epoch=20, pop_size=20)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._pycma_es is not None

    def test_pycma_popsize_default(self):
        """With cma_popsize=0, actual popsize should be pycma's default."""
        model = PycmaCMAPSO(epoch=20, pop_size=30, cma_popsize=0)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        expected = 4 + int(3 * np.log(10))  # ~10 for ndim=10
        assert model._actual_cma_popsize == expected

    def test_pycma_popsize_custom(self):
        """With cma_popsize=25, actual popsize should be 25."""
        model = PycmaCMAPSO(epoch=20, pop_size=30, cma_popsize=25)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model._actual_cma_popsize == 25
        assert model._pycma_es.popsize == 25

    def test_pycma_covariance_transferred(self):
        """After CMA phase, cma_C should be non-identity (from pycma)."""
        model = PycmaCMAPSO(epoch=40, pop_size=20, cma_ratio=0.3)
        model.solve(make_problem(rotated_ellipsoid, ndim=5, bounds=5.0), seed=42)
        # Covariance should differ from identity after CMA learning
        diff = np.linalg.norm(model.cma_C - np.eye(5), 'fro')
        assert diff > 0.01, f"Covariance too close to identity: diff={diff}"

    def test_pycma_mean_reasonable(self):
        """After CMA phase, mean should be finite and within bounds."""
        model = PycmaCMAPSO(epoch=30, pop_size=20)
        model.solve(make_problem(sphere, ndim=5, bounds=10.0), seed=42)
        assert np.all(np.isfinite(model.cma_mean))
        assert np.all(model.cma_mean >= -10.0)
        assert np.all(model.cma_mean <= 10.0)


# ── Transform quality ──────────────────────────────────────────

class TestTransformQuality:

    def test_transform_finite(self):
        """After solve, transform matrices should be finite."""
        model = PycmaCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model.transform is not None
        assert np.all(np.isfinite(model.transform))
        assert np.all(np.isfinite(model.inv_transform))

    def test_transform_shape(self):
        """Transform should be (ndim, ndim)."""
        ndim = 8
        model = PycmaCMAPSO(epoch=30, pop_size=20)
        model.solve(make_problem(sphere, ndim=ndim), seed=42)
        assert model.transform.shape == (ndim, ndim)
        assert model.inv_transform.shape == (ndim, ndim)

    def test_transform_not_identity_on_rotated(self):
        """On rotated ellipsoid, transform should differ from identity."""
        model = PycmaCMAPSO(epoch=60, pop_size=30, cma_ratio=0.3)
        model.solve(make_problem(rotated_ellipsoid, ndim=5, bounds=5.0), seed=42)
        diff = np.linalg.norm(model.transform - np.eye(5), 'fro')
        assert diff > 0.1, f"Transform too close to identity: diff={diff}"


# ── Phase transition ───────────────────────────────────────────

class TestPhaseTransition:

    def test_pso_initialized_after_cma(self):
        """PSO phase should be initialized after solve completes."""
        model = PycmaCMAPSO(epoch=30, pop_size=20)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._pso_initialized is True

    def test_velocity_initialized(self):
        """After solve, all agents should have velocity."""
        model = PycmaCMAPSO(epoch=30, pop_size=20)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        for agent in model.pop:
            assert hasattr(agent, 'velocity')
            assert agent.velocity is not None
            assert np.all(np.isfinite(agent.velocity))

    def test_local_best_set(self):
        """After solve, all agents should have local_target."""
        model = PycmaCMAPSO(epoch=30, pop_size=20)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        for agent in model.pop:
            assert hasattr(agent, 'local_target')
            assert agent.local_target is not None

    def test_population_valid(self):
        """All agents should have finite solutions within bounds."""
        model = PycmaCMAPSO(epoch=50, pop_size=30)
        problem = make_problem(sphere, ndim=10, bounds=10.0)
        model.solve(problem, seed=42)
        for agent in model.pop:
            assert np.all(np.isfinite(agent.solution))
            assert np.all(agent.solution >= -10.0)
            assert np.all(agent.solution <= 10.0)


# ── Multiple iterations per epoch ──────────────────────────────

class TestMultipleIterationsPerEpoch:

    def test_n_iters_correct(self):
        """With pop_size=100, cma_popsize=15, n_iters should be 6."""
        model = PycmaCMAPSO(epoch=30, pop_size=100, cma_popsize=15)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model._pycma_iters_per_epoch == 100 // 15  # = 6

    def test_n_iters_one_when_matching_popsize(self):
        """With cma_popsize matching pop_size, n_iters should be 1."""
        model = PycmaCMAPSO(epoch=20, pop_size=30, cma_popsize=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._pycma_iters_per_epoch == 1

    def test_all_agents_evaluated(self):
        """CMA phase should generate and evaluate candidates."""
        model = PycmaCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # After solve, population should be fully evaluated
        for agent in model.pop:
            assert agent.target is not None
            assert np.isfinite(agent.target.fitness)
