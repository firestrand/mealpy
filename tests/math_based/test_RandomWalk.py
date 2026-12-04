import numpy as np
import pytest

from mealpy import FloatVar, Optimizer
from mealpy.math_based.RandomWalk import UnbiasedRandomWalk

LB, UB = [-10, -15, -4, -2, -8], [10, 15, 12, 8, 20]


@pytest.fixture(scope="module")
def problem():
    return {
        "obj_func": lambda solution: np.sum(solution**2),
        "bounds": FloatVar(lb=LB, ub=UB),
        "minmax": "min",
        "log_to": None,
    }


@pytest.mark.parametrize("mode", ["single", "swarm", "thread"])
def test_solves_within_bounds_and_improves(problem, mode):
    model = UnbiasedRandomWalk(epoch=50, pop_size=20, step_size=0.5)
    g_best = model.solve(problem, mode=mode, n_workers=2, seed=1)
    history = model.history.list_global_best_fit

    assert isinstance(model, Optimizer)
    assert g_best.solution.shape == (len(LB),)
    assert np.all((g_best.solution >= LB) & (g_best.solution <= UB))
    assert np.all(np.diff(history) <= 0)
    assert g_best.target.fitness < history[0]


def test_same_seed_gives_same_result(problem):
    fits = [
        UnbiasedRandomWalk(epoch=10, pop_size=20).solve(problem, seed=7).target.fitness
        for _ in range(2)
    ]
    assert fits[0] == fits[1]


def test_step_is_bounded_by_step_size(problem):
    model = UnbiasedRandomWalk(epoch=1, pop_size=10, step_size=0.25)
    model.solve(problem, seed=4)
    before = np.array([agent.solution for agent in model.pop])
    model.evolve(2)
    after = np.array([agent.solution for agent in model.pop])
    assert np.all(np.abs(after - before) <= 0.25)
