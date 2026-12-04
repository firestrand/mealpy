#!/usr/bin/env python
"""Tests for DecoupledCMAPSO — CMA+PSO with decoupled CMA/PSO population sizes."""

import numpy as np
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import DecoupledCMAPSO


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


# ── Construction and basic execution ─────────────────────────────

class TestDecoupledCMAPSOBasic:

    def test_creates_and_solves(self):
        """Algorithm instantiates and returns a valid solution."""
        model = DecoupledCMAPSO(epoch=30, pop_size=30, cma_pop_size=10)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_with_default_cma_pop(self):
        """cma_pop_size=0 uses 4+floor(3*ln(n))."""
        model = DecoupledCMAPSO(epoch=30, pop_size=30, cma_pop_size=0)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        expected_pop = 4 + int(3 * np.log(10))  # 4 + 6 = 10
        assert model._actual_cma_pop == expected_pop

    def test_with_explicit_cma_pop_15(self):
        """Works with explicit cma_pop_size=15."""
        model = DecoupledCMAPSO(epoch=50, pop_size=100, cma_pop_size=15)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model._actual_cma_pop == 15
        assert np.isfinite(g_best.target.fitness)

    def test_with_explicit_cma_pop_30(self):
        """Works with explicit cma_pop_size=30."""
        model = DecoupledCMAPSO(epoch=50, pop_size=100, cma_pop_size=30)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model._actual_cma_pop == 30
        assert np.isfinite(g_best.target.fitness)

    def test_reproducibility(self):
        """Same seed produces same result."""
        problem = make_problem(sphere, ndim=5)
        m1 = DecoupledCMAPSO(epoch=30, pop_size=30, cma_pop_size=10)
        g1 = m1.solve(problem, seed=123)
        m2 = DecoupledCMAPSO(epoch=30, pop_size=30, cma_pop_size=10)
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness


# ── Convergence tests ────────────────────────────────────────────

class TestDecoupledCMAPSOConvergence:

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = DecoupledCMAPSO(epoch=100, pop_size=50, cma_pop_size=10)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = DecoupledCMAPSO(epoch=200, pop_size=50, cma_pop_size=10)
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_rosenbrock(self):
        """Should converge on rosenbrock."""
        model = DecoupledCMAPSO(epoch=200, pop_size=50, cma_pop_size=10)
        g_best = model.solve(make_problem(rosenbrock, ndim=5, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)
        assert g_best.target.fitness < 1000.0


# ── CMA parameter recomputation ─────────────────────────────────

class TestDecoupledCMAPSOParams:

    def test_cma_mu_uses_small_pop(self):
        """cma_mu should be cma_pop_size // 2, not pop_size // 2."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=15)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model.cma_mu == 15 // 2  # 7, not 50

    def test_cma_weights_length(self):
        """Weights array length should match small-pop mu."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=15)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert len(model.cma_weights) == 7  # cma_pop_size // 2

    def test_cma_mu_eff_matches_small_pop(self):
        """mu_eff should be computed from small-pop weights."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=15)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        # Recompute expected mu_eff for pop=15
        mu = 7
        raw_w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        weights = raw_w / raw_w.sum()
        expected_mu_eff = 1.0 / np.sum(weights ** 2)
        assert abs(model.cma_mu_eff - expected_mu_eff) < 1e-10

    def test_steps_per_epoch_100_div_15(self):
        """pop_size=100, cma_pop=15 → 7 steps per epoch."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=15)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model._steps_per_epoch == round(100 / 15)  # 7

    def test_steps_per_epoch_100_div_30(self):
        """pop_size=100, cma_pop=30 → 3 steps per epoch."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=30)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model._steps_per_epoch == round(100 / 30)  # 3


# ── Multi-step CMA mechanics ────────────────────────────────────

class TestDecoupledCMAPSOMultiStep:

    def test_covariance_develops_structure(self):
        """After CMA phase, covariance should have off-diagonal structure on rotated problems."""
        model = DecoupledCMAPSO(epoch=50, pop_size=50, cma_ratio=0.30, cma_pop_size=10)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        # Covariance should NOT be identity after CMA learning
        off_diag = model.cma_C - np.diag(np.diag(model.cma_C))
        assert np.max(np.abs(off_diag)) > 0.01

    def test_transform_is_set_after_transition(self):
        """Transform matrix should be set after CMA→PSO transition."""
        model = DecoupledCMAPSO(epoch=50, pop_size=30, cma_pop_size=10)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model.transform is not None
        assert model.inv_transform is not None
        assert model.transform.shape == (5, 5)

    def test_phase_telemetry_set(self):
        """Phase transition telemetry should be recorded."""
        model = DecoupledCMAPSO(epoch=50, pop_size=30, cma_pop_size=10, cma_ratio=0.15)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._best_at_transition is not None
        assert np.isfinite(model._best_at_transition)
        assert model._transition_epoch is not None


# ── Active CMA ───────────────────────────────────────────────────

class TestDecoupledCMAPSOActiveCMA:

    def test_active_cma_creates_and_solves(self):
        """active_cma=True works with decoupled populations."""
        model = DecoupledCMAPSO(epoch=50, pop_size=50, cma_pop_size=10, active_cma=True)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_active_cma_negative_weights_computed(self):
        """Active CMA negative weights should be based on small cma_pop_size."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=15, active_cma=True)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model.cma_weights_neg is not None
        # Negative weights count = _actual_cma_pop - cma_mu = 15 - 7 = 8
        assert len(model.cma_weights_neg) == 15 - 7


# ── Edge cases ───────────────────────────────────────────────────

class TestDecoupledCMAPSOEdgeCases:

    def test_cma_pop_equals_pop_size(self):
        """When cma_pop_size == pop_size, should behave like 1 step/epoch."""
        model = DecoupledCMAPSO(epoch=30, pop_size=30, cma_pop_size=30)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._steps_per_epoch == 1

    def test_cma_pop_larger_than_pop_size(self):
        """When cma_pop_size > pop_size, should still work (1 step/epoch)."""
        model = DecoupledCMAPSO(epoch=30, pop_size=20, cma_pop_size=40)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert model._steps_per_epoch == 1
        assert np.isfinite(g_best.target.fitness)

    def test_small_dimension_2d(self):
        """Works correctly in 2D (very small default cma_pop_size)."""
        model = DecoupledCMAPSO(epoch=50, pop_size=30, cma_pop_size=0)
        g_best = model.solve(make_problem(sphere, ndim=2, bounds=5.0), seed=42)
        # 2D: default pop = 4 + int(3*ln(2)) = 4 + 2 = 6
        assert model._actual_cma_pop == 6
        assert np.isfinite(g_best.target.fitness)

    def test_pso_phase_uses_full_pop(self):
        """PSO phase should use pop_size particles, not cma_pop_size."""
        model = DecoupledCMAPSO(epoch=50, pop_size=50, cma_pop_size=10, cma_ratio=0.10)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # After PSO phase, population should be pop_size
        assert len(model.pop) == 50


# ── Larger CMA populations (P20.5) ────────────────────────────────

class TestDecoupledCMAPSOLargerPop:

    def test_p40_creates_and_solves(self):
        """cma_pop_size=40 instantiates and returns valid solution."""
        model = DecoupledCMAPSO(epoch=50, pop_size=100, cma_pop_size=40)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model._actual_cma_pop == 40
        assert np.isfinite(g_best.target.fitness)

    def test_p50_creates_and_solves(self):
        """cma_pop_size=50 instantiates and returns valid solution."""
        model = DecoupledCMAPSO(epoch=50, pop_size=100, cma_pop_size=50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model._actual_cma_pop == 50
        assert np.isfinite(g_best.target.fitness)

    def test_p40_steps_per_epoch(self):
        """pop_size=100, cma_pop=40 → round(2.5) = 2 steps per epoch."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=40)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model._steps_per_epoch == round(100 / 40)  # 2

    def test_p50_steps_per_epoch(self):
        """pop_size=100, cma_pop=50 → 2 steps per epoch."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=50)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model._steps_per_epoch == round(100 / 50)  # 2

    def test_p40_cma_mu(self):
        """cma_mu should be 40 // 2 = 20."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=40)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model.cma_mu == 20

    def test_p50_cma_mu(self):
        """cma_mu should be 50 // 2 = 25."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=50)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model.cma_mu == 25


# ── Active CMA sweep (P20.5, reopened P11A) ───────────────────────

class TestDecoupledActiveCMASweep:

    def test_active_p40_creates_and_solves(self):
        """active_cma=True works with cma_pop_size=40."""
        model = DecoupledCMAPSO(epoch=50, pop_size=100, cma_pop_size=40, active_cma=True)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_active_p50_creates_and_solves(self):
        """active_cma=True works with cma_pop_size=50."""
        model = DecoupledCMAPSO(epoch=50, pop_size=100, cma_pop_size=50, active_cma=True)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_active_p30_negative_weights_count(self):
        """Active CMA with p30: 30 - 15 = 15 negative weights."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=30, active_cma=True)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model.cma_weights_neg is not None
        assert len(model.cma_weights_neg) == 30 - 15

    def test_active_p40_negative_weights_count(self):
        """Active CMA with p40: 40 - 20 = 20 negative weights."""
        model = DecoupledCMAPSO(epoch=30, pop_size=100, cma_pop_size=40, active_cma=True)
        model.solve(make_problem(sphere, ndim=10), seed=42)
        assert model.cma_weights_neg is not None
        assert len(model.cma_weights_neg) == 40 - 20


# ── High budget tests (P20.5) ─────────────────────────────────────

class TestDecoupledCMAHighBudget:

    def test_p30_at_50_percent_budget(self):
        """50% CMA budget runs without numerical issues."""
        model = DecoupledCMAPSO(epoch=100, pop_size=50, cma_pop_size=30, cma_ratio=0.50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert np.isfinite(g_best.target.fitness)
        assert g_best.target.fitness < 100.0

    def test_p40_at_50_percent_budget(self):
        """50% CMA budget with p40 runs without numerical issues."""
        model = DecoupledCMAPSO(epoch=100, pop_size=50, cma_pop_size=40, cma_ratio=0.50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert np.isfinite(g_best.target.fitness)
        assert g_best.target.fitness < 100.0
