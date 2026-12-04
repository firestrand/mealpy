from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np


@dataclass
class BenchmarkProblem:
    suite: str
    function_id: str
    name: str
    dimension: int
    lb: np.ndarray
    ub: np.ndarray
    optimum: float
    evaluate: Callable[[np.ndarray], float]
    context: Any = None


def _expand_bounds(raw: np.ndarray | float | list[float], dimension: int) -> np.ndarray:
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 0:
        return np.full(dimension, float(arr), dtype=float)
    if arr.shape[0] != dimension:
        return np.full(dimension, float(arr.ravel()[0]), dtype=float)
    return arr.astype(float)


def load_cec2017_problems(dimension: int, function_ids: Iterable[int] | None = None) -> list[BenchmarkProblem]:
    from opfunu.cec_based import cec2017  # type: ignore

    ids = list(function_ids) if function_ids is not None else list(range(1, 31))
    problems: list[BenchmarkProblem] = []
    for fid in ids:
        class_name = f"F{fid}2017"
        if not hasattr(cec2017, class_name):
            raise ValueError(f"CEC2017 function class not found: {class_name}")
        cls = getattr(cec2017, class_name)
        func = cls(ndim=dimension)
        lb = _expand_bounds(func.lb, dimension)
        ub = _expand_bounds(func.ub, dimension)
        optimum = float(np.asarray(getattr(func, "f_global", 0.0)).ravel()[0])

        def _evaluate(x: np.ndarray, _func=func) -> float:
            return float(_func.evaluate(x))

        problems.append(
            BenchmarkProblem(
                suite="cec2017",
                function_id=f"F{fid:02d}",
                name=f"CEC2017-{class_name}",
                dimension=dimension,
                lb=lb,
                ub=ub,
                optimum=optimum,
                evaluate=_evaluate,
            )
        )
    return problems


def load_bbob_problems(
    dimension: int,
    function_ids: Iterable[int] | None = None,
    instance_id: int = 1,
    observer_result_folder: str | None = None,
) -> list[BenchmarkProblem]:
    try:
        import cocoex  # type: ignore
    except Exception as exc:
        raise ImportError(
            "BBOB support requires `cocoex`. Install `cocoex` to run suite='bbob'."
        ) from exc

    valid_dims = {2, 3, 5, 10, 20, 40}
    if dimension not in valid_dims:
        raise ValueError(
            f"BBOB supports dimensions {sorted(valid_dims)}. Received D={dimension}. "
            "Use suite='cec2017' for 50/100D or choose D=40 for standard BBOB."
        )

    ids = sorted(set(function_ids)) if function_ids is not None else list(range(1, 25))
    suite = cocoex.Suite("bbob", "", "")
    observer = None
    if observer_result_folder:
        observer = cocoex.Observer("bbob", f"result_folder: {observer_result_folder}")

    problems: list[BenchmarkProblem] = []
    for fid in ids:
        problem = suite.get_problem_by_function_dimension_instance(fid, dimension, instance_id)
        if observer is not None:
            problem.observe_with(observer)
        lb = np.asarray(problem.lower_bounds, dtype=float)
        ub = np.asarray(problem.upper_bounds, dtype=float)

        def _evaluate(x: np.ndarray, _problem=problem) -> float:
            return float(_problem(x))

        actual_dim = int(lb.shape[0])
        problems.append(
            BenchmarkProblem(
                suite="bbob",
                function_id=f"f{fid:02d}",
                name=str(problem.name),
                dimension=actual_dim,
                lb=lb,
                ub=ub,
                optimum=0.0,
                evaluate=_evaluate,
                context=(suite, problem, observer),
            )
        )
    return problems


def _parse_bbob_function_id(problem_id: str) -> int:
    # Typical COCO id: "bbob_f001_i01_d20"
    marker = "_f"
    if marker not in problem_id:
        raise ValueError(f"Unexpected BBOB problem id format: {problem_id}")
    start = problem_id.index(marker) + len(marker)
    end = problem_id.index("_", start)
    return int(problem_id[start:end])


def load_suite(
    suite: str,
    dimension: int,
    function_ids: Iterable[int] | None = None,
    bbob_instance_id: int = 1,
    bbob_observer_result_folder: str | None = None,
) -> list[BenchmarkProblem]:
    suite_norm = suite.lower()
    if suite_norm == "cec2017":
        return load_cec2017_problems(dimension=dimension, function_ids=function_ids)
    if suite_norm == "bbob":
        return load_bbob_problems(
            dimension=dimension,
            function_ids=function_ids,
            instance_id=bbob_instance_id,
            observer_result_folder=bbob_observer_result_folder,
        )
    raise ValueError(f"Unsupported suite: {suite}")
