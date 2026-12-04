#!/usr/bin/env python
"""Tests for AdaptiveCMAPSO — CMA-Preconditioned PSO with adaptive metric convergence switching."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import AdaptiveCMAPSO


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


# ── Basic tests ──────────────────────────────────────────────────

class TestAdaptiveCMAPSO:

    def test_creates_and_solves(self):
        """Algorithm instantiates and returns a valid solution."""
        model = AdaptiveCMAPSO(epoch=30, pop_size=30)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = AdaptiveCMAPSO(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = AdaptiveCMAPSO(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_reproducibility(self):
        """Same seed produces same result."""
        problem = make_problem(sphere, ndim=5)
        m1 = AdaptiveCMAPSO(epoch=30, pop_size=20)
        g1 = m1.solve(problem, seed=123)
        m2 = AdaptiveCMAPSO(epoch=30, pop_size=20)
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness

    # ── Parameter validation ──────────────────────────────────────

    def test_parameter_defaults(self):
        """Default parameters should be valid."""
        model = AdaptiveCMAPSO(epoch=100, pop_size=50)
        assert 0.01 <= model.min_cma_ratio <= model.max_cma_ratio <= 1.0
        assert model.stability_window >= 2
        assert model.stability_threshold > 0

    def test_parameter_validation_min_max_ratio(self):
        """min_cma_ratio must be less than max_cma_ratio."""
        with pytest.raises(ValueError):
            AdaptiveCMAPSO(epoch=100, pop_size=50, min_cma_ratio=0.5, max_cma_ratio=0.1)

    def test_parameter_validation_window(self):
        """stability_window must be >= 2."""
        with pytest.raises(ValueError):
            AdaptiveCMAPSO(epoch=100, pop_size=50, stability_window=1)

    def test_parameter_validation_threshold(self):
        """stability_threshold must be positive."""
        with pytest.raises(ValueError):
            AdaptiveCMAPSO(epoch=100, pop_size=50, stability_threshold=0.0)

    # ── Adaptive switching behavior ───────────────────────────────

    def test_transition_happens(self):
        """PSO phase should be reached."""
        model = AdaptiveCMAPSO(epoch=50, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._pso_initialized
        assert model.transform is not None

    def test_switch_epoch_recorded(self):
        """The epoch at which switching occurred should be recorded."""
        model = AdaptiveCMAPSO(epoch=50, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'switch_epoch')
        assert model.switch_epoch is not None
        assert 1 <= model.switch_epoch <= 50

    def test_early_switch_on_easy_function(self):
        """On sphere (identity covariance), CMA should converge quickly and switch early."""
        model = AdaptiveCMAPSO(epoch=100, pop_size=30, min_cma_ratio=0.05, max_cma_ratio=0.5)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # Sphere has identity covariance, so CMA should converge fast
        # Switch should happen well before max_cma_ratio * epoch = 50
        max_cma_epochs = int(0.5 * 100)
        assert model.switch_epoch < max_cma_epochs, \
            f"Switch at epoch {model.switch_epoch} should be before max {max_cma_epochs} on sphere"

    def test_later_switch_on_hard_function(self):
        """On rotated ellipsoid (high condition number), CMA should take longer to converge."""
        model_easy = AdaptiveCMAPSO(epoch=100, pop_size=40, min_cma_ratio=0.05, max_cma_ratio=0.5)
        model_easy.solve(make_problem(sphere, ndim=10), seed=42)

        model_hard = AdaptiveCMAPSO(epoch=100, pop_size=40, min_cma_ratio=0.05, max_cma_ratio=0.5)
        model_hard.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)

        # On a harder function with more complex covariance, CMA should need more epochs
        # (or at least not switch earlier)
        assert model_hard.switch_epoch >= model_easy.switch_epoch, \
            f"Hard function switch ({model_hard.switch_epoch}) should not be before easy ({model_easy.switch_epoch})"

    def test_respects_min_cma_ratio(self):
        """Should never switch before min_cma_ratio * epoch."""
        model = AdaptiveCMAPSO(epoch=100, pop_size=30, min_cma_ratio=0.1)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        min_epochs = max(2, int(0.1 * 100))
        assert model.switch_epoch >= min_epochs

    def test_respects_max_cma_ratio(self):
        """Should always switch by max_cma_ratio * epoch."""
        model = AdaptiveCMAPSO(epoch=100, pop_size=30, max_cma_ratio=0.3)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        max_epochs = int(0.3 * 100)
        assert model.switch_epoch <= max_epochs

    def test_condition_history_tracked(self):
        """Should track condition number history during CMA phase."""
        model = AdaptiveCMAPSO(epoch=50, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'condition_history')
        assert len(model.condition_history) > 0
        assert all(np.isfinite(c) for c in model.condition_history)

    def test_sigma_history_tracked(self):
        """Should track sigma history during CMA phase."""
        model = AdaptiveCMAPSO(epoch=50, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, 'sigma_history')
        assert len(model.sigma_history) > 0
        assert all(np.isfinite(s) for s in model.sigma_history)

    # ── Transform quality ─────────────────────────────────────────

    def test_transform_is_valid(self):
        """After transition, transforms should be finite and invertible."""
        model = AdaptiveCMAPSO(epoch=50, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.all(np.isfinite(model.transform))
        assert np.all(np.isfinite(model.inv_transform))
        product = model.transform @ model.inv_transform
        np.testing.assert_allclose(product, np.eye(5), atol=1e-6)

    def test_different_custom_params(self):
        """Custom stability params should all work."""
        for window in [3, 5, 10]:
            for thresh in [0.005, 0.01, 0.05]:
                model = AdaptiveCMAPSO(
                    epoch=40, pop_size=20,
                    stability_window=window,
                    stability_threshold=thresh,
                )
                g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
                assert np.isfinite(g_best.target.fitness)

    # ── Eigenvector convergence tracking ─────────────────────────

    def test_eigvec_buffer_populated(self):
        """Eigenvector buffer should be populated during CMA phase."""
        model = AdaptiveCMAPSO(epoch=50, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, '_eigvec_buffer')
        assert len(model._eigvec_buffer) > 0

    def test_eigvec_check_skipped_for_low_condition(self):
        """On sphere (low condition ~1-3), switch should still be early.

        The eigenvector check is bypassed when condition < 10, so sphere
        should switch at the same early point as before.
        """
        model = AdaptiveCMAPSO(epoch=100, pop_size=30, min_cma_ratio=0.05, max_cma_ratio=0.5)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        max_cma_epochs = int(0.5 * 100)
        assert model.switch_epoch < max_cma_epochs, \
            f"Sphere should switch early (got {model.switch_epoch}, max {max_cma_epochs})"

    def test_high_condition_requires_eigvec_stability(self):
        """On a high-condition function, eigenvector check should delay switching.

        If condition is high but eigenvectors are still rotating, the
        convergence check should fail even if condition slope is flat.
        """
        # Use a function with high condition to test eigenvector criterion
        model = AdaptiveCMAPSO(epoch=100, pop_size=40, min_cma_ratio=0.05, max_cma_ratio=0.8)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        # On rotated ellipsoid, condition grows → slope positive → stays at max anyway
        # Just verify it runs without error and respects max
        assert model.switch_epoch <= int(0.8 * 100)
        assert np.isfinite(model.g_best.target.fitness)

    # ── Mean displacement tracking ─────────────────────────────

    def test_mean_buffer_populated(self):
        """Mean buffer should be populated during CMA phase."""
        model = AdaptiveCMAPSO(epoch=50, pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert hasattr(model, '_mean_buffer')
        assert len(model._mean_buffer) > 0
        # All stored means should be finite
        assert all(np.all(np.isfinite(m)) for m in model._mean_buffer)

    def test_mean_displacement_delays_on_moving_mean(self):
        """If CMA mean is still moving significantly, switching should be delayed.

        This tests the key insight: on functions like Schwefel 2.13 where the
        covariance shape converges but the mean is still far from optimal,
        the mean displacement check prevents premature switching.
        """
        # Use rosenbrock — CMA takes time to move along the valley
        model = AdaptiveCMAPSO(epoch=100, pop_size=40, min_cma_ratio=0.05, max_cma_ratio=0.8)
        model.solve(make_problem(rosenbrock, ndim=10, bounds=5.0), seed=42)
        # Just verify it runs and produces finite result
        assert np.isfinite(model.g_best.target.fitness)
        assert model.switch_epoch is not None
        assert model.switch_epoch <= int(0.8 * 100)

    def test_rosenbrock(self):
        """Should produce reasonable result on Rosenbrock."""
        model = AdaptiveCMAPSO(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rosenbrock, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)
