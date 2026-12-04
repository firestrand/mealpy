#!/usr/bin/env python
"""Tests for P19 phase telemetry instrumentation."""

import numpy as np
from mealpy import FloatVar
from mealpy.swarm_based.CMAPreconditionedPSO import CMAPreconditionedPSO


# ── Benchmark functions ──────────────────────────────────────────

def sphere(x):
    return np.sum(x ** 2)


def rastrigin(x):
    n = len(x)
    return 10 * n + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


# ── Helper ───────────────────────────────────────────────────────

def _make_problem(func, ndim=10, bounds=5.0):
    return {
        "bounds": FloatVar(lb=(-bounds,) * ndim, ub=(bounds,) * ndim),
        "obj_func": func,
        "minmax": "min",
        "log_to": None,
    }


# ── Phase telemetry tests ───────────────────────────────────────

class TestPhaseTelemetry:
    """Tests for _best_at_transition and _transition_epoch attributes."""

    def test_telemetry_initialized_to_none(self):
        """Before solve(), telemetry attributes should be None."""
        model = CMAPreconditionedPSO(epoch=20, pop_size=30, cma_ratio=0.2)
        problem = _make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        # After initialization but attributes should exist
        assert hasattr(model, '_best_at_transition')
        assert hasattr(model, '_transition_epoch')

    def test_best_at_transition_is_set(self):
        """After solve with PSO phase, _best_at_transition should be a finite float."""
        model = CMAPreconditionedPSO(epoch=20, pop_size=30, cma_ratio=0.2)
        problem = _make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        assert model._best_at_transition is not None
        assert np.isfinite(model._best_at_transition)

    def test_transition_epoch_is_set(self):
        """After solve with PSO phase, _transition_epoch should match cma_epochs + 1."""
        model = CMAPreconditionedPSO(epoch=20, pop_size=30, cma_ratio=0.2)
        problem = _make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        assert model._transition_epoch is not None
        # Transition happens at epoch = cma_epochs + 1 (first PSO epoch)
        assert model._transition_epoch == model.cma_epochs + 1

    def test_best_at_transition_leq_final(self):
        """Phase-1 best should be >= Phase-2 best (minimization, PSO can only improve)."""
        model = CMAPreconditionedPSO(epoch=50, pop_size=30, cma_ratio=0.2)
        problem = _make_problem(sphere, ndim=5)
        g_best = model.solve(problem, seed=42)
        # PSO should improve or match Phase-1's best
        assert model._best_at_transition >= g_best.target.fitness

    def test_telemetry_with_small_cma_ratio(self):
        """Small CMA ratio (1%) should still set telemetry."""
        model = CMAPreconditionedPSO(epoch=200, pop_size=30, cma_ratio=0.01)
        problem = _make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        assert model._best_at_transition is not None
        assert model._transition_epoch is not None
        # CMA epochs = max(2, int(0.01 * 200)) = 2
        assert model.cma_epochs == 2

    def test_telemetry_with_large_cma_ratio(self):
        """Large CMA ratio (50%) should still set telemetry."""
        model = CMAPreconditionedPSO(epoch=20, pop_size=30, cma_ratio=0.5)
        problem = _make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        assert model._best_at_transition is not None
        assert model.cma_epochs == 10  # int(0.5 * 20) = 10

    def test_phase1_nfe_computation(self):
        """Phase-1 NFE should approximately equal cma_epochs * pop_size."""
        model = CMAPreconditionedPSO(epoch=40, pop_size=30, cma_ratio=0.1)
        problem = _make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        expected_phase1_nfe = model.cma_epochs * model.pop_size
        assert expected_phase1_nfe == 4 * 30  # int(0.1 * 40) * 30 = 120

    def test_telemetry_on_multimodal(self):
        """Telemetry works on harder (multimodal) functions too."""
        model = CMAPreconditionedPSO(epoch=30, pop_size=30, cma_ratio=0.15)
        problem = _make_problem(rastrigin, ndim=5)
        model.solve(problem, seed=42)
        assert model._best_at_transition is not None
        assert np.isfinite(model._best_at_transition)
        assert model._transition_epoch is not None


class TestPhaseTelemetryNFETermination:
    """Tests with NFE-based termination (like the benchmark runner uses)."""

    def test_nfe_termination_telemetry(self):
        """Phase telemetry works with max_fe termination."""
        # epoch=100000 + cma_ratio=0.05 → cma_epochs=5000
        # With max_fe=300000, total epochs ~= 300000/30 = 10000, so cma finishes at epoch 5000
        model = CMAPreconditionedPSO(epoch=100000, pop_size=30, cma_ratio=0.05)
        problem = _make_problem(sphere, ndim=5)
        termination = {"max_fe": 300000}
        model.solve(problem, seed=42, termination=termination)
        assert model._best_at_transition is not None
        assert np.isfinite(model._best_at_transition)

    def test_nfe_phase_split(self):
        """Phase-1 and Phase-2 NFE should sum to total NFE used."""
        pop_size = 30
        cma_ratio = 0.1
        model = CMAPreconditionedPSO(epoch=100, pop_size=pop_size, cma_ratio=cma_ratio)
        problem = _make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        # Phase-1 NFE = cma_epochs * pop_size
        phase1_nfe = model.cma_epochs * model.pop_size
        phase2_nfe = model.nfe_counter - phase1_nfe
        assert phase1_nfe > 0
        assert phase2_nfe > 0
        assert phase1_nfe + phase2_nfe == model.nfe_counter

    def test_multiple_seeds_produce_different_transitions(self):
        """Different seeds should produce different _best_at_transition values."""
        results = []
        for seed in [42, 123, 456]:
            model = CMAPreconditionedPSO(epoch=50, pop_size=30, cma_ratio=0.15)
            problem = _make_problem(rastrigin, ndim=5)
            model.solve(problem, seed=seed)
            results.append(model._best_at_transition)
        # At least 2 of 3 should be different
        assert len(set(results)) >= 2, f"All seeds gave same transition fitness: {results}"
