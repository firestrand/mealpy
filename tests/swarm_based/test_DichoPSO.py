import numpy as np
import pytest

from mealpy import FloatVar, Optimizer
from mealpy.swarm_based.DichoPSO import DichoPSO

LB, UB = [-10, -15, -4, -2, -8], [10, 15, 12, 8, 20]


@pytest.fixture(scope="module")
def problem():
    return {
        "obj_func": lambda solution: np.sum(solution**2),
        "bounds": FloatVar(lb=LB, ub=UB),
        "minmax": "min",
        "log_to": None,
    }


@pytest.mark.parametrize("dicho", [True, False])
def test_solves_within_bounds_and_improves(problem, dicho):
    model = DichoPSO(epoch=50, pop_size=20, dicho=dicho)
    g_best = model.solve(problem, seed=1)
    history = model.history.list_global_best_fit

    assert isinstance(model, Optimizer)
    assert g_best.solution.shape == (len(LB),)
    assert np.all((g_best.solution >= LB) & (g_best.solution <= UB))
    assert np.all(np.diff(history) <= 0)
    assert g_best.target.fitness < history[0]


def test_same_seed_gives_same_result(problem):
    fits = [
        DichoPSO(epoch=10, pop_size=20).solve(problem, seed=7).target.fitness
        for _ in range(2)
    ]
    assert fits[0] == fits[1]


def test_dichotomy_spends_one_extra_evaluation_per_epoch(problem):
    epoch = 5
    with_dicho, without = (
        DichoPSO(epoch=epoch, pop_size=20, dicho=True),
        DichoPSO(epoch=epoch, pop_size=20, dicho=False),
    )
    with_dicho.solve(problem, seed=3)
    without.solve(problem, seed=3)
    assert with_dicho.nfe_counter - without.nfe_counter == epoch


def test_topology_links(problem):
    model = DichoPSO(epoch=1, pop_size=10)
    model.solve(problem, seed=5)

    ring = model.topology(10, topo=1)
    assert np.all(ring.sum(axis=1) == 2)
    assert ring[0, 9] == 1 and ring[0, 1] == 1

    random_links = model.topology(10, topo=0, k=3)
    assert np.all(random_links.sum(axis=1) == 3)
    model.solve(problem, seed=5)
    assert np.array_equal(model.topology(10, topo=0, k=3), random_links)
