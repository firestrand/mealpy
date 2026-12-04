#!/usr/bin/env python
"""Tests for all 12 Rotation-Invariant PSO variants."""

import numpy as np
import pytest

from mealpy import FloatVar, Optimizer
from mealpy.swarm_based import RotationInvariantPSO as RIPSO


ALL_VARIANT_CLASSES = [
    RIPSO.SymmetricBoundaryPSO,
    RIPSO.AntitheticDirectionPSO,
    RIPSO.SparseRotationPSO,
    RIPSO.InvariantCoefficientPSO,
    RIPSO.AngleBasedNeighborhoodPSO,
    RIPSO.RotationSensitivityPSO,
    RIPSO.SuccessAdaptiveFramePSO,
    RIPSO.RadialTangentialPSO,
    RIPSO.LowRankOperatorPSO,
    RIPSO.AdaptiveSubspacePSO,
    RIPSO.WhitenedPSO,
    RIPSO.MultiFrameIslandPSO,
]


@pytest.fixture(scope="module")
def problem():
    def objective_function(solution):
        return np.sum(solution ** 2)

    return {
        "obj_func": objective_function,
        "bounds": FloatVar(lb=(-10.,) * 10, ub=(10.,) * 10),
        "minmax": "min",
        "log_to": None,
    }


@pytest.fixture(scope="module")
def problem_5d():
    def objective_function(solution):
        return np.sum(solution ** 2)

    return {
        "obj_func": objective_function,
        "bounds": FloatVar(lb=(-10.,) * 5, ub=(10.,) * 5),
        "minmax": "min",
        "log_to": None,
    }


@pytest.mark.parametrize("cls", ALL_VARIANT_CLASSES, ids=lambda c: c.__name__)
def test_all_variants_solve(cls, problem_5d):
    """Each variant can instantiate, solve a 5D sphere, and return a valid result."""
    model = cls(epoch=10, pop_size=20)
    g_best = model.solve(problem_5d, seed=42)
    assert isinstance(model, Optimizer)
    assert isinstance(g_best.solution, np.ndarray)
    assert len(g_best.solution) == 5
    assert np.isfinite(g_best.target.fitness)


@pytest.mark.parametrize("cls", ALL_VARIANT_CLASSES, ids=lambda c: c.__name__)
def test_convergence(cls, problem):
    """Fitness should improve over 50 epochs on 10D sphere."""
    model = cls(epoch=50, pop_size=30)
    model.solve(problem, seed=123)
    history = model.history.list_global_best_fit
    assert len(history) > 1
    # Best fitness at end should be <= best at start (minimization)
    assert history[-1] <= history[0]


@pytest.mark.parametrize("cls", ALL_VARIANT_CLASSES, ids=lambda c: c.__name__)
def test_seed_reproducibility(cls, problem_5d):
    """Same seed should produce identical results."""
    model1 = cls(epoch=10, pop_size=20)
    g1 = model1.solve(problem_5d, seed=99)

    model2 = cls(epoch=10, pop_size=20)
    g2 = model2.solve(problem_5d, seed=99)

    np.testing.assert_array_equal(g1.solution, g2.solution)
    assert g1.target.fitness == g2.target.fitness


@pytest.mark.parametrize("cls", ALL_VARIANT_CLASSES, ids=lambda c: c.__name__)
def test_nfe_termination(cls, problem_5d):
    """NFE-based termination should stop the algorithm early."""
    model = cls(epoch=100000, pop_size=20)
    termination = {"max_fe": 200}
    model.solve(problem_5d, seed=42, termination=termination)
    # Should have used roughly 200 NFE (pop_size per epoch, plus initial pop)
    assert model.nfe_counter <= 200 + model.pop_size + 10
