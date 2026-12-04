import numpy as np
import pytest

from mealpy import FloatVar, Optimizer
from mealpy.swarm_based.SPSO import SPSO2011

LB, UB = [-10, -15, -4, -2, -8], [10, 15, 12, 8, 20]


def make_problem(minmax="min"):
    sign = 1 if minmax == "min" else -1
    return {
        "obj_func": lambda solution: sign * np.sum(solution**2),
        "bounds": FloatVar(lb=LB, ub=UB),
        "minmax": minmax,
        "log_to": None,
    }


@pytest.mark.parametrize("minmax", ["min", "max"])
def test_solves_within_bounds_and_improves(minmax):
    model = SPSO2011(epoch=50, pop_size=20)
    g_best = model.solve(make_problem(minmax), seed=1)
    history = model.history.list_global_best_fit

    assert isinstance(model, Optimizer)
    assert g_best.solution.shape == (len(LB),)
    assert np.all((g_best.solution >= LB) & (g_best.solution <= UB))
    assert abs(g_best.target.fitness) < abs(history[0])
    assert abs(g_best.target.fitness) < 1.0


def test_same_seed_gives_same_result():
    fits = [
        SPSO2011(epoch=10, pop_size=20).solve(make_problem(), seed=7).target.fitness
        for _ in range(2)
    ]
    assert fits[0] == fits[1]


def test_links_include_self_and_are_redrawn_only_on_stagnation():
    model = SPSO2011(epoch=1, pop_size=10)
    model.solve(make_problem(), seed=1)
    links = model.links.copy()
    assert links.shape == (10, 10) and links.dtype == bool
    assert np.all(np.diag(links))

    model.prev_best = np.inf  # the global best improved since the last iteration
    model.evolve(2)
    assert np.array_equal(model.links, links)

    model.prev_best = model.g_best.target.fitness  # no improvement
    model.evolve(3)
    assert not np.array_equal(model.links, links)


def test_particle_is_pulled_towards_its_best_informants_best_position():
    model = SPSO2011(epoch=1, pop_size=10)
    model.solve(make_problem(), seed=2)
    model.links = np.ones((10, 10), dtype=bool)  # everybody informs everybody
    model.prev_best = np.inf  # keep those links
    model.c = 0.5  # a step of at most half the distance cannot leave the bounds

    best = int(np.argmin([agent.local_target.fitness for agent in model.pop]))
    other = (best + 1) % 10
    model.pop[best].solution = np.array(
        UB, dtype=float
    )  # current position differs from its best one
    start = model.pop[other].solution.copy()
    model.pop[other].velocity = np.zeros(len(LB))
    model.pop[other].local_solution = start.copy()  # no cognitive pull
    target = model.pop[best].local_solution.copy()

    model.evolve(2)

    step = model.pop[other].solution - start
    direction = target - start
    assert np.linalg.norm(step) > 0
    assert np.allclose(
        step / np.linalg.norm(step), direction / np.linalg.norm(direction)
    )
