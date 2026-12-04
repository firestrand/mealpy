from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


class CMAESOptimizer:
    def __init__(
        self,
        dimension: int,
        lb: np.ndarray,
        ub: np.ndarray,
        seed: int,
        init_mean: Optional[np.ndarray] = None,
        sigma0: float = 0.6,
        popsize: Optional[int] = None,
    ):
        try:
            import cma  # type: ignore
        except Exception as exc:
            raise ImportError(
                "CMA-ES optimizer requires `cma` (pycma). Install `cma` to use CMA variants."
            ) from exc

        mean = np.asarray(init_mean, dtype=float) if init_mean is not None else 0.5 * (lb + ub)
        mean = np.clip(mean, lb, ub)
        options = {
            "bounds": [lb.tolist(), ub.tolist()],
            "seed": int(seed),
            "verbose": -9,
        }
        if popsize is not None:
            options["popsize"] = int(popsize)
        self._es = cma.CMAEvolutionStrategy(mean.tolist(), float(sigma0), options)

    @property
    def popsize(self) -> int:
        return int(self._es.popsize)

    def ask(self) -> np.ndarray:
        return np.asarray(self._es.ask(), dtype=float)

    def tell(self, xs: np.ndarray, fitness: np.ndarray) -> None:
        self._es.tell(xs.tolist(), fitness.tolist())


@dataclass
class DifferentialEvolution:
    lb: np.ndarray
    ub: np.ndarray
    pop_size: int
    rng: np.random.Generator
    F: float = 0.7
    CR: float = 0.9

    def __post_init__(self):
        self.dimension = self.lb.shape[0]
        self.pop: np.ndarray = np.empty((0, self.dimension), dtype=float)
        self.fitness: np.ndarray = np.empty(0, dtype=float)

    def initialize(
        self,
        seed_points: np.ndarray,
        seed_fitness: np.ndarray,
    ) -> None:
        idx = np.argsort(seed_fitness)
        chosen = idx[: min(len(idx), self.pop_size)]
        pop = np.asarray(seed_points[chosen], dtype=float)
        fit = np.asarray(seed_fitness[chosen], dtype=float)
        if pop.shape[0] < self.pop_size:
            missing = self.pop_size - pop.shape[0]
            rand = self.rng.uniform(self.lb, self.ub, size=(missing, self.dimension))
            pop = np.vstack([pop, rand])
            fit = np.concatenate([fit, np.full(missing, np.inf, dtype=float)])
        self.pop = np.clip(pop, self.lb, self.ub)
        self.fitness = fit

    def ask(self, n_candidates: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        if self.pop.shape[0] == 0:
            raise RuntimeError("DE population is not initialized.")
        n = self.pop_size if n_candidates is None else int(n_candidates)
        parents = self.rng.integers(0, self.pop_size, size=n, endpoint=False)
        trials = np.empty((n, self.dimension), dtype=float)
        for i in range(n):
            r1, r2, r3 = self._sample_distinct_indices(exclude=parents[i])
            mutant = self.pop[r1] + self.F * (self.pop[r2] - self.pop[r3])
            cross_mask = self.rng.random(self.dimension) < self.CR
            if not np.any(cross_mask):
                cross_mask[self.rng.integers(0, self.dimension)] = True
            trial = np.where(cross_mask, mutant, self.pop[parents[i]])
            trials[i] = np.clip(trial, self.lb, self.ub)
        return trials, parents

    def tell(self, xs: np.ndarray, fitness: np.ndarray, parent_idx: np.ndarray) -> None:
        for i in range(xs.shape[0]):
            p = int(parent_idx[i])
            f = float(fitness[i])
            if not np.isfinite(self.fitness[p]) or f < self.fitness[p]:
                self.pop[p] = xs[i]
                self.fitness[p] = f

    def _sample_distinct_indices(self, exclude: int) -> tuple[int, int, int]:
        choices = np.arange(self.pop_size)
        choices = choices[choices != exclude]
        picks = self.rng.choice(choices, size=3, replace=False)
        return int(picks[0]), int(picks[1]), int(picks[2])
