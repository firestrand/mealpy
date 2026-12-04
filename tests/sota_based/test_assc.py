#!/usr/bin/env python
# Created by "Gemini"

import numpy as np
import pytest
from mealpy.sota_based.ASSC import ASSC
from mealpy.utils.space import FloatVar


def sphere(solution: np.ndarray) -> float:
    return float(np.sum(solution ** 2))


@pytest.fixture
def problem():
    return {"bounds": FloatVar(lb=(-5.0, -5.0), ub=(5.0, 5.0)), "minmax": "min", "obj_func": sphere, "log_to": None}


@pytest.mark.parametrize("landscape", ["unimodal", "rotated"])
def test_engines_respect_the_evaluation_budget(problem, landscape: str) -> None:
    model = ASSC(epoch=10, pop_size=5, cma_generations=5, force_ela_type=landscape)
    g_best = model.solve(problem, termination={"max_fe": 20}, seed=42)

    assert model.nfe_counter == 20
    assert g_best.target.fitness == pytest.approx(sphere(g_best.solution))


def test_epoch_termination_without_evaluation_limit(problem) -> None:
    model = ASSC(epoch=10, pop_size=5, force_ela_type="unimodal")
    model.solve(problem, termination={"max_epoch": 1}, seed=42)

    assert len(model.history.list_global_best_fit) == 1


@pytest.mark.parametrize("direction", [1, -1])
def test_final_polish_keeps_improvement_in_result_and_history(problem, direction: int) -> None:
    problem.update(minmax="min" if direction == 1 else "max", obj_func=lambda x: direction * sphere(x))
    starting_solutions = np.repeat(np.arange(2.0, 7.0).clip(max=5.0)[:, None], 2, axis=1)
    model = ASSC(epoch=1, pop_size=5, force_ela_type="unimodal")

    g_best = model.solve(problem, starting_solutions=starting_solutions, seed=42)

    np.testing.assert_allclose(g_best.solution, [0.0, 0.0], atol=1e-6)
    assert g_best.target.fitness == pytest.approx(problem["obj_func"](g_best.solution))
    assert model.history.list_global_best_fit[-1] == g_best.target.fitness
