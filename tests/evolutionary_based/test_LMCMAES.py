#!/usr/bin/env python
# Created by "Thieu" at 09:48, 16/03/2020 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
from mealpy import FloatVar
from mealpy.evolutionary_based import OriginalLMCMAES
import pytest


@pytest.fixture(scope="module")
def problem_dict():
    def objective_function(solution):
        return np.sum(solution ** 2)

    return {
        "obj_func": objective_function,
        "bounds": FloatVar(lb=[-10, -10, -10], ub=[10, 10, 10]),  # 3-dimensional problem
        "minmax": "min",
        "log_to": None,
    }


def test_LMCMAES_run(problem_dict):
    # Test with default parameters
    model = OriginalLMCMAES(epoch=50, m_len=5, initial_sigma=0.5)
    g_best = model.solve(problem_dict)

    # Assert that the best fitness is reasonably close to 0 (for Sphere function)
    assert g_best.target.fitness < 1.0
    # Assert that the best solution is reasonably close to [0, 0, 0]
    assert np.allclose(g_best.solution, [0, 0, 0], atol=0.5)


@pytest.mark.parametrize("kwargs", [{"pop_size": 8}, {"lambda_": 8}])
def test_LMCMAES_explicit_offspring_count(problem_dict, kwargs):
    if "pop_size" in kwargs:
        with pytest.warns(DeprecationWarning, match="lambda_"):
            model = OriginalLMCMAES(epoch=20, **kwargs)
    else:
        model = OriginalLMCMAES(epoch=20, **kwargs)
    g_best = model.solve(problem_dict, seed=1)

    assert model.lambda_ == 8
    assert np.isfinite(g_best.target.fitness)
