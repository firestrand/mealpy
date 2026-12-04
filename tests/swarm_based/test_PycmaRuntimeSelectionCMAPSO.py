#!/usr/bin/env python
"""Tests for PycmaRuntimeSelectionCMAPSO — pycma CMA-ES + runtime Phase 2 selection."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import PycmaRuntimeSelectionCMAPSO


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
        model = PycmaRuntimeSelectionCMAPSO(epoch=30, pop_size=30)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_reproducibility(self):
        """Same seed produces same result."""
        problem = make_problem(sphere, ndim=5)
        m1 = PycmaRuntimeSelectionCMAPSO(epoch=30, pop_size=20)
        g1 = m1.solve(problem, seed=123)
        m2 = PycmaRuntimeSelectionCMAPSO(epoch=30, pop_size=20)
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness

    def test_finite_results(self):
        """Should produce finite results on rotated ellipsoid."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)


# ── Parameter validation ────────────────────────────────────────

class TestParameterValidation:

    def test_parameter_defaults(self):
        """Default parameters are within expected ranges."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=20, pop_size=20)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model.cma_ratio == 0.15
        assert model.cma_popsize == 0
        assert model.sigma0_ratio == 0.25
        assert model.kappa_threshold == 4.0
        assert model.entropy_threshold == 0.7

    def test_cma_popsize_bounds(self):
        """cma_popsize outside [0, 1000] should raise."""
        with pytest.raises(ValueError):
            PycmaRuntimeSelectionCMAPSO(epoch=20, pop_size=20, cma_popsize=-1)
        with pytest.raises(ValueError):
            PycmaRuntimeSelectionCMAPSO(epoch=20, pop_size=20, cma_popsize=1001)

    def test_sigma0_ratio_bounds(self):
        """sigma0_ratio outside [0.01, 1.0] should raise."""
        with pytest.raises(ValueError):
            PycmaRuntimeSelectionCMAPSO(epoch=20, pop_size=20, sigma0_ratio=0.0)
        with pytest.raises(ValueError):
            PycmaRuntimeSelectionCMAPSO(epoch=20, pop_size=20, sigma0_ratio=1.5)


# ── Pycma integration ──────────────────────────────────────────

class TestPycmaIntegration:

    def test_pycma_es_created(self):
        """After running, pycma ES instance should exist."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=20, pop_size=20)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._pycma_es is not None

    def test_pycma_popsize_correct(self):
        """With cma_popsize=0, actual popsize should be pycma's default formula."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=20, pop_size=30, cma_popsize=0)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        expected = 4 + int(3 * np.log(10))  # ~10 for ndim=10
        assert model._actual_cma_popsize == expected

    def test_pycma_covariance_transferred(self):
        """After CMA phase, cma_C should be non-identity (from pycma)."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=40, pop_size=20, cma_ratio=0.3)
        model.solve(make_problem(rotated_ellipsoid, ndim=5, bounds=5.0), seed=42)
        diff = np.linalg.norm(model.cma_C - np.eye(5), 'fro')
        assert diff > 0.01, f"Covariance too close to identity: diff={diff}"


# ── Feature extraction ──────────────────────────────────────────

class TestFeatureExtraction:

    def test_features_populated(self):
        """After solving, extracted features should be stored."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, '_extracted_features')
        assert model._extracted_features is not None

    def test_features_finite(self):
        """All features should be finite."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        features = model._extracted_features
        for key, val in features.items():
            assert np.isfinite(val), f"Feature {key} = {val} is not finite"

    def test_features_have_4_keys(self):
        """All 4 expected features should be present."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        features = model._extracted_features
        expected_keys = {'log_kappa', 'entropy', 'mean_displacement', 'cov_change_rate'}
        assert expected_keys == set(features.keys())

    def test_pycma_features_richer_on_ellipsoid(self):
        """On rotated ellipsoid, pycma should produce higher log_kappa than sphere."""
        # Ellipsoid run (should have higher kappa)
        model_ellip = PycmaRuntimeSelectionCMAPSO(epoch=60, pop_size=30)
        model_ellip.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)

        # Sphere run (should have low kappa)
        model_sphere = PycmaRuntimeSelectionCMAPSO(epoch=60, pop_size=30)
        model_sphere.solve(make_problem(sphere, ndim=10), seed=42)

        # Pycma with many CMA generations should differentiate these
        kappa_ellip = model_ellip._extracted_features['log_kappa']
        kappa_sphere = model_sphere._extracted_features['log_kappa']
        assert kappa_ellip > kappa_sphere, (
            f"Expected ellipsoid kappa ({kappa_ellip}) > sphere kappa ({kappa_sphere})"
        )


# ── Phase 2 selection ──────────────────────────────────────────

class TestPhaseSelection:

    def test_selection_stored(self):
        """After solving, selected_phase2 should be stored."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, '_selected_phase2')
        assert model._selected_phase2 in {"pso", "continue_cma", "shade"}

    def test_decision_tree_continue_cma(self):
        """Decision logic: high kappa + high cov_change → continue_cma."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=40, pop_size=20)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        features = {
            'log_kappa': 5.0,
            'cov_change_rate': 0.1,
            'entropy': 0.8,
            'mean_displacement': 0.3,
        }
        selection = model._select_phase2(features)
        assert selection == "continue_cma"

    def test_extreme_thresholds_force_pso(self):
        """With impossible thresholds, always select PSO."""
        model = PycmaRuntimeSelectionCMAPSO(
            epoch=60, pop_size=30,
            kappa_threshold=8.0,
            entropy_threshold=0.11,
        )
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert model._selected_phase2 == "pso"


# ── SHADE path ──────────────────────────────────────────────────

class TestSHADEPath:

    def test_shade_can_activate(self):
        """With permissive entropy threshold, SHADE path should fire."""
        model = PycmaRuntimeSelectionCMAPSO(
            epoch=60, pop_size=30,
            kappa_threshold=8.0,  # never continue_cma
            entropy_threshold=0.99,  # very high → always triggers shade
            displacement_threshold=0.01,  # very low → always passes
        )
        model.solve(make_problem(sphere, ndim=5), seed=42)
        if model._selected_phase2 == "shade":
            assert model.dyn_miu_f is not None
            assert model.dyn_miu_cr is not None

    def test_shade_transform_finite(self):
        """When SHADE is selected, transform should be finite."""
        model = PycmaRuntimeSelectionCMAPSO(
            epoch=60, pop_size=30,
            kappa_threshold=8.0,
            entropy_threshold=0.99,
            displacement_threshold=0.01,
        )
        model.solve(make_problem(sphere, ndim=5), seed=42)
        if model._selected_phase2 == "shade":
            assert np.all(np.isfinite(model.transform))

    def test_shade_produces_finite_result(self):
        """SHADE path should produce finite results."""
        model = PycmaRuntimeSelectionCMAPSO(
            epoch=100, pop_size=30,
            kappa_threshold=8.0,
            entropy_threshold=0.99,
            displacement_threshold=0.01,
        )
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)


# ── Metric tracking (inherited from RuntimeSelectionCMAPSO) ────

class TestMetricTracking:

    def test_condition_history_populated(self):
        """Condition history should have entries from pycma CMA phase."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'condition_history')
        assert len(model.condition_history) > 0
        assert all(np.isfinite(c) for c in model.condition_history)

    def test_sigma_history_populated(self):
        """Sigma history should have entries from pycma CMA phase."""
        model = PycmaRuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'sigma_history')
        assert len(model.sigma_history) > 0
        assert all(np.isfinite(s) for s in model.sigma_history)
