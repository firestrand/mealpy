#!/usr/bin/env python
"""Tests for PulseCMAPSO — CMA-Preconditioned PSO with periodic CMA pulses."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import PulseCMAPSO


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

class TestPulseCMAPSOBasic:

    def test_creates_and_solves(self):
        """Algorithm instantiates and returns a valid solution."""
        model = PulseCMAPSO(epoch=30, pop_size=30)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert g_best is not None
        assert np.isfinite(g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = PulseCMAPSO(epoch=100, pop_size=50)
        g_best = model.solve(make_problem(sphere, ndim=10), seed=42)
        assert g_best.target.fitness < 10.0

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = PulseCMAPSO(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_rosenbrock(self):
        """Should produce reasonable result on Rosenbrock."""
        model = PulseCMAPSO(epoch=200, pop_size=50)
        g_best = model.solve(make_problem(rosenbrock, ndim=10, bounds=5.0), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_reproducibility(self):
        """Same seed produces same result."""
        problem = make_problem(sphere, ndim=5)
        m1 = PulseCMAPSO(epoch=50, pop_size=20)
        g1 = m1.solve(problem, seed=123)
        m2 = PulseCMAPSO(epoch=50, pop_size=20)
        g2 = m2.solve(problem, seed=123)
        assert g1.target.fitness == g2.target.fitness


# ── Parameter validation ─────────────────────────────────────────

class TestPulseCMAPSOParams:

    def test_parameter_defaults(self):
        """Default parameters should be valid."""
        model = PulseCMAPSO(epoch=100, pop_size=50)
        assert model.pulse_length == 5
        assert model.stagnation_window == 20
        assert model.max_pulses == 10

    def test_pulse_length_bounds(self):
        """pulse_length must be in [2, 50]."""
        with pytest.raises(ValueError):
            PulseCMAPSO(epoch=100, pop_size=50, pulse_length=1)
        with pytest.raises(ValueError):
            PulseCMAPSO(epoch=100, pop_size=50, pulse_length=51)
        # Valid edge values
        m = PulseCMAPSO(epoch=100, pop_size=50, pulse_length=2)
        assert m.pulse_length == 2
        m = PulseCMAPSO(epoch=100, pop_size=50, pulse_length=50)
        assert m.pulse_length == 50

    def test_stagnation_window_bounds(self):
        """stagnation_window must be in [5, 100]."""
        with pytest.raises(ValueError):
            PulseCMAPSO(epoch=100, pop_size=50, stagnation_window=4)
        with pytest.raises(ValueError):
            PulseCMAPSO(epoch=100, pop_size=50, stagnation_window=101)
        m = PulseCMAPSO(epoch=100, pop_size=50, stagnation_window=5)
        assert m.stagnation_window == 5

    def test_max_pulses_bounds(self):
        """max_pulses must be in [1, 50]."""
        with pytest.raises(ValueError):
            PulseCMAPSO(epoch=100, pop_size=50, max_pulses=0)
        with pytest.raises(ValueError):
            PulseCMAPSO(epoch=100, pop_size=50, max_pulses=51)
        m = PulseCMAPSO(epoch=100, pop_size=50, max_pulses=1)
        assert m.max_pulses == 1

    def test_custom_param_combos(self):
        """Various custom parameter combinations should work."""
        model = PulseCMAPSO(epoch=100, pop_size=30,
                            pulse_length=10, stagnation_window=15, max_pulses=3)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)


# ── Pulse behavior ───────────────────────────────────────────────

class TestPulseBehavior:

    def test_pulse_triggers_on_slow_convergence(self):
        """Rate-of-improvement check should trigger pulses on smooth functions
        where PSO converges slowly (< 0.1% improvement per window)."""
        model = PulseCMAPSO(epoch=300, pop_size=30, stagnation_window=10,
                            pulse_length=5, cma_ratio=0.1)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert len(model.pulse_trigger_epochs) > 0, \
            "Expected at least one pulse on rotated ellipsoid with rate-of-improvement check"

    def test_max_pulses_respected(self):
        """Should not exceed max_pulses."""
        model = PulseCMAPSO(epoch=500, pop_size=30, stagnation_window=5,
                            pulse_length=3, max_pulses=2)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert len(model.pulse_trigger_epochs) <= 2

    def test_pulse_trigger_epochs_recorded(self):
        """Pulse trigger epochs should be recorded and valid."""
        model = PulseCMAPSO(epoch=300, pop_size=30, stagnation_window=10, pulse_length=5)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        for ep in model.pulse_trigger_epochs:
            assert isinstance(ep, int)
            assert ep > model.cma_epochs  # pulses happen after initial CMA phase

    def test_stagnation_window_resets_after_pulse(self):
        """After a pulse, fitness window clears so next pulse needs a full window to fill."""
        model = PulseCMAPSO(epoch=500, pop_size=30, stagnation_window=10, pulse_length=5)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        # If multiple pulses fired, the gap between pulse-end and next pulse-start
        # should be >= stagnation_window (window must fill before rate can be checked)
        if len(model.pulse_trigger_epochs) >= 2:
            for i in range(1, len(model.pulse_trigger_epochs)):
                gap = model.pulse_trigger_epochs[i] - (model.pulse_trigger_epochs[i - 1] + model.pulse_length)
                assert gap >= model.stagnation_window, \
                    f"Gap between pulses ({gap}) should be >= stagnation_window ({model.stagnation_window})"

    def test_no_pulse_on_short_run(self):
        """Short run where PSO phase < stagnation_window should have no pulses."""
        model = PulseCMAPSO(epoch=20, pop_size=30, stagnation_window=20,
                            pulse_length=5, cma_ratio=0.15)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        assert len(model.pulse_trigger_epochs) == 0


# ── Warm-start quality ───────────────────────────────────────────

class TestWarmStart:

    def test_sigma_resets_recorded(self):
        """Sigma values at pulse starts should be recorded."""
        model = PulseCMAPSO(epoch=300, pop_size=30, stagnation_window=10, pulse_length=5)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert len(model.pulse_sigma_resets) == len(model.pulse_trigger_epochs)
        for sigma in model.pulse_sigma_resets:
            assert np.isfinite(sigma) and sigma > 0

    def test_transform_valid_after_pulse(self):
        """Transform should be finite and approximately invertible after pulses."""
        model = PulseCMAPSO(epoch=300, pop_size=30, stagnation_window=10, pulse_length=5)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        if model._pso_initialized and model.transform is not None:
            assert np.all(np.isfinite(model.transform))
            assert np.all(np.isfinite(model.inv_transform))
            product = model.transform @ model.inv_transform
            np.testing.assert_allclose(product, np.eye(10), atol=1e-6)

    def test_personal_bests_preserved(self):
        """Personal bests should be preserved across pulses (stored in x-space)."""
        model = PulseCMAPSO(epoch=300, pop_size=30, stagnation_window=10, pulse_length=5)
        model.solve(make_problem(sphere, ndim=5), seed=42)
        # After solving, all agents should have valid personal bests
        for agent in model.pop:
            assert np.all(np.isfinite(agent.local_solution))
            assert np.isfinite(agent.local_target.fitness)


# ── Edge cases ───────────────────────────────────────────────────

class TestEdgeCases:

    def test_short_epoch_no_pulse(self):
        """Very short run should work without triggering pulses."""
        model = PulseCMAPSO(epoch=10, pop_size=20, stagnation_window=20)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)
        assert len(model.pulse_trigger_epochs) == 0

    def test_max_pulses_one(self):
        """max_pulses=1 should allow exactly one pulse."""
        model = PulseCMAPSO(epoch=300, pop_size=30, stagnation_window=10,
                            pulse_length=5, max_pulses=1)
        model.solve(make_problem(rotated_ellipsoid, ndim=10, bounds=5.0), seed=42)
        assert len(model.pulse_trigger_epochs) <= 1

    def test_large_pulse_length(self):
        """Large pulse_length should work without errors."""
        model = PulseCMAPSO(epoch=100, pop_size=30, stagnation_window=5,
                            pulse_length=20, max_pulses=2)
        g_best = model.solve(make_problem(sphere, ndim=5), seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_nfe_termination(self):
        """Should work properly with NFE-based termination."""
        model = PulseCMAPSO(epoch=10000, pop_size=30, stagnation_window=10, pulse_length=5)
        problem = make_problem(sphere, ndim=5)
        termination = {"max_fe": 5000}
        g_best = model.solve(problem, seed=42, termination=termination)
        assert np.isfinite(g_best.target.fitness)


# ── Comparison ───────────────────────────────────────────────────

class TestComparison:

    def test_at_least_as_good_as_parent_on_sphere(self):
        """PulseCMAPSO should be at least competitive with parent on sphere."""
        from mealpy.swarm_based.CMAPreconditionedPSO import CMAPreconditionedPSO

        problem = make_problem(sphere, ndim=10)

        parent = CMAPreconditionedPSO(epoch=200, pop_size=50, cma_ratio=0.15)
        parent_result = parent.solve(problem, seed=42)

        pulse = PulseCMAPSO(epoch=200, pop_size=50, cma_ratio=0.15)
        pulse_result = pulse.solve(problem, seed=42)

        # Should be within 10x of parent (generous margin; sphere is easy)
        assert pulse_result.target.fitness < parent_result.target.fitness * 10
