#!/usr/bin/env python
"""Tests for WindowedCMAPSO — alternating-window CMA+PSO hybrid."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import WindowedCMAPSO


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

class TestWindowedCMAPSOBasic:

    def test_creates_and_solves(self):
        """Algorithm instantiates and returns a valid solution."""
        model = WindowedCMAPSO(epoch=30, pop_size=30)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = WindowedCMAPSO(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = WindowedCMAPSO(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_rosenbrock(self):
        """Should produce reasonable result on Rosenbrock."""
        model = WindowedCMAPSO(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rosenbrock, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_reproducibility(self):
        """Same seed produces same result."""
        problem = make_problem(sphere, ndim=5)
        m1 = WindowedCMAPSO(epoch=50, pop_size=20)
        g1 = m1.solve(problem, seed=123)
        m2 = WindowedCMAPSO(epoch=50, pop_size=20)
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness


# ── Parameter validation ─────────────────────────────────────────

class TestWindowedCMAPSOParams:

    def test_parameter_defaults(self):
        """Default parameters should be valid."""
        model = WindowedCMAPSO(epoch=100, pop_size=50)
        assert model.cma_window == 5
        assert model.pso_window == 20
        assert model.cma_ratio == 0.05

    def test_cma_window_bounds(self):
        """cma_window must be in [2, 50]."""
        with pytest.raises(ValueError):
            WindowedCMAPSO(epoch=100, pop_size=50, cma_window=1)
        with pytest.raises(ValueError):
            WindowedCMAPSO(epoch=100, pop_size=50, cma_window=51)
        m = WindowedCMAPSO(epoch=100, pop_size=50, cma_window=2)
        assert m.cma_window == 2
        m = WindowedCMAPSO(epoch=100, pop_size=50, cma_window=50)
        assert m.cma_window == 50

    def test_pso_window_bounds(self):
        """pso_window must be in [5, 200]."""
        with pytest.raises(ValueError):
            WindowedCMAPSO(epoch=100, pop_size=50, pso_window=4)
        with pytest.raises(ValueError):
            WindowedCMAPSO(epoch=100, pop_size=50, pso_window=201)
        m = WindowedCMAPSO(epoch=100, pop_size=50, pso_window=5)
        assert m.pso_window == 5

    def test_cma_ratio_bounds(self):
        """cma_ratio should be in valid range."""
        m = WindowedCMAPSO(epoch=100, pop_size=50, cma_ratio=0.05)
        assert m.cma_ratio == 0.05
        m = WindowedCMAPSO(epoch=100, pop_size=50, cma_ratio=0.5)
        assert m.cma_ratio == 0.5

    def test_custom_param_combos(self):
        """Various custom parameter combinations should work."""
        model = WindowedCMAPSO(epoch=100, pop_size=30,
                               cma_window=3, pso_window=10, cma_ratio=0.1)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)


# ── Window behavior ──────────────────────────────────────────────

class TestWindowBehavior:

    def test_multiple_cma_windows_occur(self):
        """With sufficient epoch budget, multiple CMA windows should fire."""
        # 200 epochs, 5% CMA = 10 CMA epochs, cma_window=3 → 3+ CMA windows
        model = WindowedCMAPSO(epoch=200, pop_size=30, cma_ratio=0.05,
                               cma_window=3, pso_window=10)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # Count CMA→PSO transitions
        cma_to_pso = [t for t in model.window_transitions if t[1] == "cma" and t[2] == "pso"]
        assert len(cma_to_pso) >= 2, \
            f"Expected multiple CMA windows, got {len(cma_to_pso)} transitions: {model.window_transitions}"

    def test_window_transitions_recorded(self):
        """window_transitions diagnostic list should be populated correctly."""
        model = WindowedCMAPSO(epoch=100, pop_size=30, cma_ratio=0.1,
                               cma_window=3, pso_window=10)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert len(model.window_transitions) > 0
        for epoch_num, from_phase, to_phase in model.window_transitions:
            assert isinstance(epoch_num, int)
            assert from_phase in ("cma", "pso")
            assert to_phase in ("cma", "pso", "pso_tail")

    def test_cma_budget_respected(self):
        """Total CMA epochs used should not exceed budget."""
        model = WindowedCMAPSO(epoch=200, pop_size=30, cma_ratio=0.05,
                               cma_window=3, pso_window=10)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._cma_epochs_used <= model.total_cma_budget

    def test_pso_tail_after_cma_exhausted(self):
        """After CMA budget is exhausted, should transition to pso_tail."""
        model = WindowedCMAPSO(epoch=200, pop_size=30, cma_ratio=0.05,
                               cma_window=3, pso_window=10)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # Should have a transition to pso_tail
        tail_transitions = [t for t in model.window_transitions if t[2] == "pso_tail"]
        assert len(tail_transitions) == 1, \
            f"Expected exactly 1 pso_tail transition, got {len(tail_transitions)}"

    def test_cma_window_capped_by_budget(self):
        """If remaining CMA budget < cma_window, last CMA window should be shorter."""
        # 100 epochs, 5% CMA = 5 budget, cma_window=3 → windows of 3, then 2
        model = WindowedCMAPSO(epoch=100, pop_size=30, cma_ratio=0.05,
                               cma_window=3, pso_window=10)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._cma_epochs_used == model.total_cma_budget

    def test_transform_updated_each_window(self):
        """Transform should potentially differ between windows."""
        model = WindowedCMAPSO(epoch=200, pop_size=30, cma_ratio=0.1,
                               cma_window=5, pso_window=10)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        # At least verify transform is valid after all windows
        if model.transform is not None:
            assert np.all(np.isfinite(model.transform))
            assert np.all(np.isfinite(model.inv_transform))


# ── Warm-start quality ───────────────────────────────────────────

class TestWarmStart:

    def test_covariance_preserved_across_windows(self):
        """cma_C should not be identity after multiple windows (it's kept warm)."""
        model = WindowedCMAPSO(epoch=200, pop_size=30, cma_ratio=0.1,
                               cma_window=5, pso_window=10)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        # cma_C should have departed from identity after CMA learning
        diff_from_identity = np.linalg.norm(model.cma_C - np.eye(10))
        assert diff_from_identity > 0.01, \
            "cma_C should have learned structure, not remain identity"

    def test_sigma_recalibrated_at_warm_start(self):
        """Sigma should be positive and finite after warm-starts."""
        model = WindowedCMAPSO(epoch=200, pop_size=30, cma_ratio=0.1,
                               cma_window=3, pso_window=10)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model.cma_sigma > 0
        assert np.isfinite(model.cma_sigma)

    def test_transform_valid_after_transitions(self):
        """Transform should be finite and approximately invertible."""
        model = WindowedCMAPSO(epoch=200, pop_size=30, cma_ratio=0.1,
                               cma_window=5, pso_window=10)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        if model._pso_initialized and model.transform is not None:
            assert np.all(np.isfinite(model.transform))
            assert np.all(np.isfinite(model.inv_transform))
            product = model.transform @ model.inv_transform
            np.testing.assert_allclose(product, np.eye(10), atol=1e-6)

    def test_personal_bests_finite_after_transitions(self):
        """All agents should have finite personal bests after solving."""
        model = WindowedCMAPSO(epoch=200, pop_size=30, cma_ratio=0.1,
                               cma_window=3, pso_window=10)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        for agent in model.pop:
            assert np.all(np.isfinite(agent.local_solution))
            assert np.isfinite(agent.local_target.fitness)


# ── Edge cases ───────────────────────────────────────────────────

class TestEdgeCases:

    def test_cma_window_larger_than_budget(self):
        """When cma_window > total CMA budget, single shortened CMA window should work."""
        # 100 epochs, 5% = 5 CMA budget, cma_window=10 → one window of 5
        model = WindowedCMAPSO(epoch=100, pop_size=30, cma_ratio=0.05,
                               cma_window=10, pso_window=20)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)
        assert model._cma_epochs_used == model.total_cma_budget

    def test_small_epoch_count(self):
        """Very small epoch count should work."""
        model = WindowedCMAPSO(epoch=10, pop_size=20, cma_ratio=0.3,
                               cma_window=2, pso_window=5)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_nfe_termination(self):
        """Should work properly with NFE-based termination."""
        model = WindowedCMAPSO(epoch=10000, pop_size=30,
                               cma_window=3, pso_window=10)
        problem = make_problem(sphere, ndim=5)
        termination = {"max_fe": 5000}
        g_best = model.solve(problem, seed=42, termination=termination)
        assert np.isfinite(g_best.target.fitness)

    def test_single_window_matches_baseline_approx(self):
        """When cma_window >= total_cma_budget, behavior approximates base CMA+PSO."""
        from mealpy.swarm_based.CMAPreconditionedPSO import CMAPreconditionedPSO

        problem = make_problem(sphere, ndim=5)
        # Base: all CMA at start
        base = CMAPreconditionedPSO(epoch=100, pop_size=30, cma_ratio=0.1)
        base_result = base.solve(problem, seed=42)
        # Windowed with window large enough for single CMA phase
        windowed = WindowedCMAPSO(epoch=100, pop_size=30, cma_ratio=0.1,
                                  cma_window=50, pso_window=200)
        windowed_result = windowed.solve(problem, seed=42)
        # Should be within 10x of each other (generous; same budget, similar schedule)
        assert windowed_result.target.fitness < max(base_result.target.fitness * 10, 100)


# ── Comparison ───────────────────────────────────────────────────

class TestComparison:

    def test_competitive_with_parent_on_sphere(self):
        """WindowedCMAPSO should be competitive with parent on sphere."""
        from mealpy.swarm_based.CMAPreconditionedPSO import CMAPreconditionedPSO

        problem = make_problem(sphere, ndim=10)

        parent = CMAPreconditionedPSO(epoch=200, pop_size=50, cma_ratio=0.05)
        parent_result = parent.solve(problem, seed=42)

        windowed = WindowedCMAPSO(epoch=200, pop_size=50, cma_ratio=0.05,
                                  cma_window=5, pso_window=20)
        windowed_result = windowed.solve(problem, seed=42)

        # Should be within 10x of parent (generous margin)
        assert windowed_result.target.fitness < parent_result.target.fitness * 10
