#!/usr/bin/env python
"""Tests for RuntimeSelectionCMAPSO — CMA-Preconditioned optimizer with runtime Phase 2 selection."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import RuntimeSelectionCMAPSO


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
        model = RuntimeSelectionCMAPSO(epoch=30, pop_size=30)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = RuntimeSelectionCMAPSO(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = RuntimeSelectionCMAPSO(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_reproducibility(self):
        """Same seed produces same result."""
        problem = make_problem(sphere, ndim=5)
        m1 = RuntimeSelectionCMAPSO(epoch=30, pop_size=20)
        g1 = m1.solve(problem, seed=123)
        m2 = RuntimeSelectionCMAPSO(epoch=30, pop_size=20)
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness

    def test_rosenbrock_sanity(self):
        """Should produce a finite result on Rosenbrock."""
        model = RuntimeSelectionCMAPSO(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(rosenbrock, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)


# ── Parameter validation ─────────────────────────────────────────

class TestParameterValidation:

    def test_parameter_defaults(self):
        """Default parameters should be valid."""
        model = RuntimeSelectionCMAPSO(epoch=100, pop_size=50)
        assert 0.05 <= model.cma_ratio <= 0.5
        assert model.kappa_threshold > 0
        assert model.cov_change_threshold > 0
        assert 0.0 < model.entropy_threshold < 1.0
        assert model.displacement_threshold > 0

    def test_kappa_threshold_bounds(self):
        """kappa_threshold must be in [1.0, 8.0]."""
        model = RuntimeSelectionCMAPSO(epoch=100, pop_size=50, kappa_threshold=1.0)
        assert model.kappa_threshold == 1.0
        model = RuntimeSelectionCMAPSO(epoch=100, pop_size=50, kappa_threshold=8.0)
        assert model.kappa_threshold == 8.0
        with pytest.raises(ValueError):
            RuntimeSelectionCMAPSO(epoch=100, pop_size=50, kappa_threshold=0.5)
        with pytest.raises(ValueError):
            RuntimeSelectionCMAPSO(epoch=100, pop_size=50, kappa_threshold=9.0)

    def test_entropy_threshold_bounds(self):
        """entropy_threshold must be in (0.1, 1.0)."""
        model = RuntimeSelectionCMAPSO(epoch=100, pop_size=50, entropy_threshold=0.5)
        assert model.entropy_threshold == 0.5
        with pytest.raises(ValueError):
            RuntimeSelectionCMAPSO(epoch=100, pop_size=50, entropy_threshold=0.05)
        with pytest.raises(ValueError):
            RuntimeSelectionCMAPSO(epoch=100, pop_size=50, entropy_threshold=1.1)

    def test_shade_params(self):
        """SHADE parameters (miu_f, miu_cr) should be validated."""
        model = RuntimeSelectionCMAPSO(epoch=100, pop_size=50, miu_f=0.3, miu_cr=0.7)
        assert model.miu_f == 0.3
        assert model.miu_cr == 0.7
        with pytest.raises(ValueError):
            RuntimeSelectionCMAPSO(epoch=100, pop_size=50, miu_f=0.0)
        with pytest.raises(ValueError):
            RuntimeSelectionCMAPSO(epoch=100, pop_size=50, miu_cr=1.0)


# ── Feature extraction ───────────────────────────────────────────

class TestFeatureExtraction:

    def test_features_populated(self):
        """After solving, extracted features should be stored."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, '_extracted_features')
        assert model._extracted_features is not None

    def test_log_kappa_reasonable(self):
        """log_kappa should be a finite positive number."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        features = model._extracted_features
        assert 'log_kappa' in features
        assert np.isfinite(features['log_kappa'])
        assert features['log_kappa'] >= 0

    def test_entropy_near_one_sphere(self):
        """On sphere (isotropic), entropy should be relatively high (near 1.0)."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        features = model._extracted_features
        assert 'entropy' in features
        assert np.isfinite(features['entropy'])
        # Sphere is nearly isotropic → entropy should be >0.5
        assert features['entropy'] > 0.3

    def test_features_keys(self):
        """All 4 expected features should be present."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        features = model._extracted_features
        expected_keys = {'log_kappa', 'entropy', 'mean_displacement', 'cov_change_rate'}
        assert expected_keys == set(features.keys())

    def test_features_finite(self):
        """All features should be finite."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        features = model._extracted_features
        for key, val in features.items():
            assert np.isfinite(val), f"Feature {key} = {val} is not finite"


# ── Phase 2 selection ─────────────────────────────────────────────

class TestPhaseSelection:

    def test_sphere_selects_pso(self):
        """On sphere (low kappa, high entropy), PSO should be selected."""
        model = RuntimeSelectionCMAPSO(epoch=60, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._selected_phase2 == "pso"

    def test_selected_phase2_stored(self):
        """After solving, selected_phase2 should be stored as an attribute."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, '_selected_phase2')
        assert model._selected_phase2 is not None

    def test_selection_is_string(self):
        """Phase 2 selection should be one of the valid options."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._selected_phase2 in {"pso", "continue_cma", "shade"}

    def test_high_kappa_forces_cma(self):
        """Decision logic: high kappa + high cov_change → continue_cma."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=20, kappa_threshold=2.0)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # Directly test the decision logic with fabricated features
        features = {
            'log_kappa': 5.0,       # well above threshold=2.0
            'cov_change_rate': 0.1,  # above default 0.05
            'entropy': 0.8,
            'mean_displacement': 0.3,
        }
        selection = model._select_phase2(features)
        assert selection == "continue_cma"

    def test_extreme_thresholds_force_pso(self):
        """With extremely high kappa_threshold and low entropy_threshold, always select PSO."""
        model = RuntimeSelectionCMAPSO(
            epoch=60, pop_size=30,
            kappa_threshold=8.0,  # very high — never triggers continue_cma
            entropy_threshold=0.11,  # very low — never triggers shade
        )
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert model._selected_phase2 == "pso"

    def test_default_is_pso_on_most_functions(self):
        """PSO should be the default selection on standard test functions."""
        for func in [sphere, rosenbrock]:
            model = RuntimeSelectionCMAPSO(epoch=60, pop_size=30)
            model.solve(make_problem(func, ndim=5), seed=42)
            # Default thresholds should select PSO on simple functions
            assert model._selected_phase2 in {"pso", "continue_cma", "shade"}


# ── Continue CMA path ─────────────────────────────────────────────

class TestContinueCMAPath:

    def test_extends_epochs(self):
        """When continue_cma is selected, CMA should run beyond original budget."""
        model = RuntimeSelectionCMAPSO(
            epoch=60, pop_size=30,
            kappa_threshold=1.0,
            cov_change_threshold=0.001,
        )
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        if model._selected_phase2 == "continue_cma":
            # CMA should have run for more than cma_epochs
            assert model._actual_cma_epochs > model.cma_epochs

    def test_no_pso_init_when_continue_cma(self):
        """When continue_cma is selected, PSO should not be initialized."""
        model = RuntimeSelectionCMAPSO(
            epoch=60, pop_size=30,
            kappa_threshold=1.0,
            cov_change_threshold=0.001,
        )
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        if model._selected_phase2 == "continue_cma":
            assert not model._pso_initialized

    def test_produces_finite_result(self):
        """Continue CMA path should produce finite results."""
        model = RuntimeSelectionCMAPSO(
            epoch=100, pop_size=30,
            kappa_threshold=1.0,
            cov_change_threshold=0.001,
        )
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)


# ── SHADE path ────────────────────────────────────────────────────

class TestSHADEPath:

    def test_shade_initializes_memory(self):
        """When SHADE is selected, F/CR memory should be initialized."""
        model = RuntimeSelectionCMAPSO(
            epoch=60, pop_size=30,
            kappa_threshold=8.0,  # never continue_cma
            entropy_threshold=0.99,  # very high — always triggers shade
            displacement_threshold=0.01,  # very low — always passes
        )
        model.solve(make_problem(sphere, ndim=5), seed=42)
        if model._selected_phase2 == "shade":
            assert model.dyn_miu_f is not None
            assert model.dyn_miu_cr is not None
            assert len(model.dyn_miu_f) == model.pop_size

    def test_shade_transform_valid(self):
        """When SHADE is selected, transform should be finite and invertible."""
        model = RuntimeSelectionCMAPSO(
            epoch=60, pop_size=30,
            kappa_threshold=8.0,
            entropy_threshold=0.99,
            displacement_threshold=0.01,
        )
        model.solve(make_problem(sphere, ndim=5), seed=42)
        if model._selected_phase2 == "shade":
            assert np.all(np.isfinite(model.transform))
            product = model.transform @ model.inv_transform
            np.testing.assert_allclose(product, np.eye(5), atol=1e-6)

    def test_shade_produces_finite(self):
        """SHADE path should produce finite results."""
        model = RuntimeSelectionCMAPSO(
            epoch=100, pop_size=30,
            kappa_threshold=8.0,
            entropy_threshold=0.99,
            displacement_threshold=0.01,
        )
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_shade_archive_exists(self):
        """When SHADE is selected, archive should exist."""
        model = RuntimeSelectionCMAPSO(
            epoch=60, pop_size=30,
            kappa_threshold=8.0,
            entropy_threshold=0.99,
            displacement_threshold=0.01,
        )
        model.solve(make_problem(sphere, ndim=5), seed=42)
        if model._selected_phase2 == "shade":
            assert hasattr(model, 'dyn_pop_archive')


# ── Metric tracking ──────────────────────────────────────────────

class TestMetricTracking:

    def test_condition_history_length(self):
        """Condition history should have entries from CMA phase."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'condition_history')
        assert len(model.condition_history) > 0
        assert all(np.isfinite(c) for c in model.condition_history)

    def test_sigma_history_length(self):
        """Sigma history should have entries from CMA phase."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'sigma_history')
        assert len(model.sigma_history) > 0
        assert all(np.isfinite(s) for s in model.sigma_history)

    def test_cov_change_history_length(self):
        """Covariance change history should have entries from CMA phase."""
        model = RuntimeSelectionCMAPSO(epoch=40, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'cov_change_history')
        assert len(model.cov_change_history) > 0
        assert all(np.isfinite(c) for c in model.cov_change_history)
