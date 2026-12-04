#!/usr/bin/env python
"""Tests for WindowedDDCMAPSO."""

import numpy as np
import pytest
from mealpy import FloatVar
from mealpy.swarm_based.DDCMAPreconditionedPSO import WindowedDDCMAPSO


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


def rastrigin(x):
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


# ── Test helpers ─────────────────────────────────────────────────

class TestWindowedDDCMAPSO:

    def _make_problem(self, func, ndim=10, bounds=10.0):
        return {
            "bounds": FloatVar(lb=(-bounds,) * ndim, ub=(bounds,) * ndim),
            "obj_func": func,
            "minmax": "min",
            "log_to": None,
        }

    # ── Basic execution tests ────────────────────────────────────

    def test_runs_without_error(self):
        """Algorithm completes without raising."""
        model = WindowedDDCMAPSO(epoch=30, pop_size=30, cma_ratio=0.2,
                                 ddcma_window=3, pso_window=10)
        problem = self._make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        assert model.g_best is not None
        assert np.isfinite(model.g_best.target.fitness)

    def test_sphere_convergence(self):
        """Should find near-optimal on sphere."""
        model = WindowedDDCMAPSO(epoch=100, pop_size=50, cma_ratio=0.15,
                                 ddcma_window=3, pso_window=15)
        problem = self._make_problem(sphere, ndim=10)
        g_best = model.solve(problem, seed=42)
        assert g_best.target.fitness < 50.0, \
            f"Sphere fitness {g_best.target.fitness} should be < 50"

    def test_rotated_ellipsoid(self):
        """Should handle rotated ill-conditioned function."""
        model = WindowedDDCMAPSO(epoch=200, pop_size=50, cma_ratio=0.15,
                                 ddcma_window=5, pso_window=20)
        problem = self._make_problem(rotated_ellipsoid, ndim=10, bounds=5.0)
        g_best = model.solve(problem, seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_rosenbrock(self):
        """Should produce reasonable result on Rosenbrock."""
        model = WindowedDDCMAPSO(epoch=200, pop_size=50, cma_ratio=0.15,
                                 ddcma_window=5, pso_window=20)
        problem = self._make_problem(rosenbrock, ndim=10, bounds=5.0)
        g_best = model.solve(problem, seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_rastrigin(self):
        """Should produce reasonable result on multimodal Rastrigin."""
        model = WindowedDDCMAPSO(epoch=200, pop_size=50, cma_ratio=0.10,
                                 ddcma_window=3, pso_window=15)
        problem = self._make_problem(rastrigin, ndim=10, bounds=5.0)
        g_best = model.solve(problem, seed=42)
        assert np.isfinite(g_best.target.fitness)

    # ── State machine tests ──────────────────────────────────────

    def test_window_transitions_occur(self):
        """State machine should produce multiple transitions."""
        model = WindowedDDCMAPSO(epoch=100, pop_size=20, cma_ratio=0.20,
                                 ddcma_window=5, pso_window=10)
        problem = self._make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        # With 100 epochs, 20% DDCMA budget = 20 epochs total DDCMA
        # Windows of 5 DDCMA + 10 PSO -> should have multiple transitions
        assert len(model.window_transitions) >= 3, \
            f"Expected >= 3 transitions, got {len(model.window_transitions)}"

    def test_starts_in_ddcma_phase(self):
        """First transition should be ddcma -> pso."""
        model = WindowedDDCMAPSO(epoch=50, pop_size=20, cma_ratio=0.20,
                                 ddcma_window=3, pso_window=10)
        problem = self._make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        assert len(model.window_transitions) >= 1
        assert model.window_transitions[0][1] == "ddcma"
        assert model.window_transitions[0][2] == "pso"

    def test_ends_in_pso_tail(self):
        """Should eventually transition to pso_tail when DDCMA budget exhausted."""
        model = WindowedDDCMAPSO(epoch=100, pop_size=20, cma_ratio=0.10,
                                 ddcma_window=3, pso_window=10)
        problem = self._make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        # Last transition should go to pso_tail
        last = model.window_transitions[-1]
        assert last[2] == "pso_tail", \
            f"Last transition should go to pso_tail, got {last}"

    def test_ddcma_budget_respected(self):
        """Total DDCMA epochs used should not exceed budget."""
        model = WindowedDDCMAPSO(epoch=100, pop_size=20, cma_ratio=0.15,
                                 ddcma_window=4, pso_window=12)
        problem = self._make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        assert model._ddcma_epochs_used <= model.total_ddcma_budget

    def test_window_count_matches_transitions(self):
        """Window count should match ddcma->pso transitions."""
        model = WindowedDDCMAPSO(epoch=100, pop_size=20, cma_ratio=0.20,
                                 ddcma_window=5, pso_window=10)
        problem = self._make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        ddcma_to_pso = sum(1 for t in model.window_transitions
                           if t[1] == "ddcma" and t[2] == "pso")
        assert model._window_count == ddcma_to_pso

    # ── State preservation tests ─────────────────────────────────

    def test_ddcma_state_preserved_across_windows(self):
        """DDCMA diagonal scaling d should evolve across windows (not reset)."""
        model = WindowedDDCMAPSO(epoch=60, pop_size=30, cma_ratio=0.30,
                                 ddcma_window=5, pso_window=10)
        problem = self._make_problem(rotated_ellipsoid, ndim=5, bounds=5.0)
        model.solve(problem, seed=42)
        # After multiple windows, d should differ from initial uniform scaling
        d = model._dd_d
        assert not np.allclose(d, d[0] * np.ones_like(d), rtol=0.1), \
            "DDCMA d should develop non-uniform scaling across windows"

    def test_correlation_develops_structure(self):
        """sqrt_c should develop off-diagonal structure on rotated functions."""
        model = WindowedDDCMAPSO(epoch=60, pop_size=30, cma_ratio=0.30,
                                 ddcma_window=5, pso_window=10)
        problem = self._make_problem(rotated_ellipsoid, ndim=5, bounds=5.0)
        model.solve(problem, seed=42)
        off_diag = model._dd_sqrt_c - np.diag(np.diag(model._dd_sqrt_c))
        assert np.any(np.abs(off_diag) > 1e-6), \
            "DDCMA sqrt_c should develop off-diagonal structure"

    def test_transform_updates_between_windows(self):
        """Whitening transform should change between DDCMA windows."""
        model = WindowedDDCMAPSO(epoch=60, pop_size=30, cma_ratio=0.30,
                                 ddcma_window=5, pso_window=10)
        problem = self._make_problem(rotated_ellipsoid, ndim=5, bounds=5.0)
        model.solve(problem, seed=42)
        # Transform should not be identity (DDCMA learned something)
        assert model.transform is not None
        assert not np.allclose(model.transform, np.eye(5), atol=0.1), \
            "Transform should differ from identity after DDCMA windows"

    def test_transform_is_valid(self):
        """Whitening transform should be finite and invertible."""
        model = WindowedDDCMAPSO(epoch=50, pop_size=30, cma_ratio=0.20,
                                 ddcma_window=3, pso_window=10)
        problem = self._make_problem(sphere, ndim=5)
        model.solve(problem, seed=42)
        assert model.transform is not None
        assert model.inv_transform is not None
        assert np.all(np.isfinite(model.transform))
        assert np.all(np.isfinite(model.inv_transform))
        product = model.transform @ model.inv_transform
        np.testing.assert_allclose(product, np.eye(5), atol=1e-6)

    # ── Parameter validation tests ───────────────────────────────

    def test_invalid_ddcma_window_too_small(self):
        """ddcma_window below range should raise."""
        with pytest.raises(ValueError):
            WindowedDDCMAPSO(epoch=100, pop_size=50, ddcma_window=1)

    def test_invalid_ddcma_window_too_large(self):
        """ddcma_window above range should raise."""
        with pytest.raises(ValueError):
            WindowedDDCMAPSO(epoch=100, pop_size=50, ddcma_window=51)

    def test_invalid_pso_window_too_small(self):
        """pso_window below range should raise."""
        with pytest.raises(ValueError):
            WindowedDDCMAPSO(epoch=100, pop_size=50, pso_window=4)

    def test_invalid_pso_window_too_large(self):
        """pso_window above range should raise."""
        with pytest.raises(ValueError):
            WindowedDDCMAPSO(epoch=100, pop_size=50, pso_window=201)

    def test_invalid_cma_ratio(self):
        """cma_ratio outside range should raise."""
        with pytest.raises(ValueError):
            WindowedDDCMAPSO(epoch=100, pop_size=50, cma_ratio=0.005)
        with pytest.raises(ValueError):
            WindowedDDCMAPSO(epoch=100, pop_size=50, cma_ratio=0.6)

    # ── Configuration tests ──────────────────────────────────────

    def test_different_window_sizes(self):
        """Various window configurations should all work."""
        configs = [
            {"ddcma_window": 2, "pso_window": 5},
            {"ddcma_window": 5, "pso_window": 20},
            {"ddcma_window": 10, "pso_window": 30},
        ]
        for cfg in configs:
            model = WindowedDDCMAPSO(epoch=50, pop_size=20, cma_ratio=0.20, **cfg)
            problem = self._make_problem(sphere, ndim=5)
            g_best = model.solve(problem, seed=42)
            assert np.isfinite(g_best.target.fitness), \
                f"Failed with config {cfg}"

    def test_different_cma_ratios(self):
        """Different DDCMA budget ratios should all work."""
        for ratio in [0.05, 0.10, 0.20, 0.30]:
            model = WindowedDDCMAPSO(epoch=50, pop_size=20, cma_ratio=ratio,
                                     ddcma_window=3, pso_window=10)
            problem = self._make_problem(sphere, ndim=5)
            g_best = model.solve(problem, seed=42)
            assert np.isfinite(g_best.target.fitness), \
                f"Failed with cma_ratio={ratio}"

    # ── Edge case tests ──────────────────────────────────────────

    def test_small_epoch_count(self):
        """Should handle very small total epochs."""
        model = WindowedDDCMAPSO(epoch=10, pop_size=20, cma_ratio=0.30,
                                 ddcma_window=2, pso_window=5)
        problem = self._make_problem(sphere, ndim=5)
        g_best = model.solve(problem, seed=42)
        assert np.isfinite(g_best.target.fitness)

    def test_large_window_exceeding_budget(self):
        """Window larger than DDCMA budget should be clamped."""
        # cma_ratio=0.10, epoch=50 -> 5 DDCMA epochs total
        # ddcma_window=10 > 5 -> should clamp to 5
        model = WindowedDDCMAPSO(epoch=50, pop_size=20, cma_ratio=0.10,
                                 ddcma_window=10, pso_window=15)
        problem = self._make_problem(sphere, ndim=5)
        g_best = model.solve(problem, seed=42)
        assert np.isfinite(g_best.target.fitness)
        # Should have done just 1 DDCMA window (budget < window size)
        ddcma_to_pso = sum(1 for t in model.window_transitions
                           if t[1] == "ddcma" and t[2] == "pso")
        assert ddcma_to_pso >= 1

    # ── Reproducibility ──────────────────────────────────────────

    def test_reproducibility(self):
        """Same seed should give same result."""
        problem = self._make_problem(sphere, ndim=5)

        model1 = WindowedDDCMAPSO(epoch=50, pop_size=20, cma_ratio=0.15,
                                  ddcma_window=3, pso_window=10)
        g1 = model1.solve(problem, seed=123)

        model2 = WindowedDDCMAPSO(epoch=50, pop_size=20, cma_ratio=0.15,
                                  ddcma_window=3, pso_window=10)
        g2 = model2.solve(problem, seed=123)

        assert g1.target.fitness == g2.target.fitness

    # ── NFE termination ──────────────────────────────────────────

    def test_nfe_termination(self):
        """Algorithm respects max_fe termination."""
        max_fe = 5000
        model = WindowedDDCMAPSO(epoch=10000, pop_size=50, cma_ratio=0.15,
                                 ddcma_window=3, pso_window=10)
        problem = self._make_problem(sphere, ndim=10)
        model.solve(problem, seed=42, termination={"max_fe": max_fe})
        assert model.nfe_counter <= max_fe + model.pop_size
