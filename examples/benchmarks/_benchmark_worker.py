#!/usr/bin/env python
"""
Subprocess worker for benchmark runs.

Runs a single (algorithm, function, seed) benchmark job in its own process
and prints a JSON result to stdout. This ensures full OS memory reclamation
when the process exits, preventing the pymalloc heap accumulation that occurs
with long-lived joblib/loky workers.

Usage:
    python _benchmark_worker.py <algo_name> <family> <bf_index> <max_fe> <seed> [cma_ratio] [n_ensembles] [ndim] [suite]

Output:
    Prints "__RESULT__" + JSON dict to stdout.
"""
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass, field

os.environ["TQDM_DISABLE"] = "1"

from pathlib import Path

_project_root = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, _project_root)

import numpy as np

from pso_de_hard_functions import BENCHMARK_FUNCTIONS, NDIM

_MAX_EPOCH = 100000
_OPTIMUM_TOL = 1e-8  # tolerance for declaring optimum found


class OptimumReached(Exception):
    """Raised to signal early stopping when the known optimum is found."""
    pass


class TrackingObjective:
    """Wraps an objective function to track NFE and detect when the optimum is reached.

    When stop_on_optimum=True, raises OptimumReached on the evaluation AFTER the
    optimum is first found. This ensures the optimal value is returned and processed
    by the optimizer before stopping.
    """

    def __init__(self, func, f_global, stop_on_optimum=False):
        self.func = func
        self.f_global = f_global
        self.nfe = 0
        self.nfe_at_optimum = None
        self.best_fitness = float("inf")
        self.best_solution = None
        self.stop_on_optimum = stop_on_optimum
        self._pending_stop = False

    def __call__(self, x):
        if self._pending_stop:
            raise OptimumReached()
        val = self.func(x)
        self.nfe += 1
        if val < self.best_fitness:
            self.best_fitness = val
            self.best_solution = np.array(x, copy=True)
        if self.nfe_at_optimum is None and val <= self.f_global + _OPTIMUM_TOL:
            self.nfe_at_optimum = self.nfe
            if self.stop_on_optimum:
                self._pending_stop = True
        return val

    @property
    def reached_optimum(self):
        return self.nfe_at_optimum is not None


class StagnationDetected(BaseException):
    """Raised when stagnation is detected during optimization.

    Inherits BaseException (not Exception) so it escapes library-level
    ``except Exception`` handlers in pycma and pypop7.
    """
    pass


class StagnationTrackingObjective:
    """Wraps an objective function with stagnation detection (P28).

    Monitors fitness improvement rate over sliding windows. After
    ``first_check_nfe`` evaluations, starts checking whether the
    improvement rate over ``window_nfe`` evaluations exceeds ``threshold``.
    Raises StagnationDetected if it does not.
    """

    def __init__(self, func, f_global, window_nfe, first_check_nfe, threshold):
        self.func = func
        self.f_global = f_global
        self.nfe = 0
        self.nfe_at_optimum = None
        self.best_fitness = float("inf")
        self.stagnation_detected = False
        self.stagnation_nfe = None
        self.window_nfe = window_nfe
        self.first_check_nfe = first_check_nfe
        self.threshold = threshold
        self._window_start_fit = None
        self._window_start_nfe = None

    def __call__(self, x):
        val = self.func(x)
        self.nfe += 1
        if val < self.best_fitness:
            self.best_fitness = val
        if self.nfe_at_optimum is None and val <= self.f_global + _OPTIMUM_TOL:
            self.nfe_at_optimum = self.nfe

        # Stagnation monitoring — skip if optimum already reached
        if self.nfe >= self.first_check_nfe and self.nfe_at_optimum is None:
            if self._window_start_fit is None:
                self._window_start_fit = self.best_fitness
                self._window_start_nfe = self.nfe
            elif self.nfe - self._window_start_nfe >= self.window_nfe:
                old_fit = self._window_start_fit
                new_fit = self.best_fitness
                if abs(old_fit) > 1e-10:
                    rate = (old_fit - new_fit) / abs(old_fit)
                else:
                    rate = 0.0 if abs(new_fit) <= 1e-10 else 1.0
                if rate < self.threshold:
                    self.stagnation_detected = True
                    self.stagnation_nfe = self.nfe
                    raise StagnationDetected()
                # Slide window
                self._window_start_fit = new_fit
                self._window_start_nfe = self.nfe

        return val


# ---- L_SHADE with reduced Cauchy scale (P25 Candidate B) ----

class L_SHADE_SF001:
    """Lazy-loaded L_SHADE subclass with Cauchy scale 0.01 instead of 0.1.

    The 2025 paper by Stanovov & Akhmedova shows that reducing the Cauchy
    scale for F generation from 0.1 to 0.01 improves 30 L-SHADE variants.
    This class is constructed lazily to avoid importing mealpy at module load.
    """
    _cls = None

    @classmethod
    def create(cls, epoch):
        if cls._cls is None:
            from mealpy.evolutionary_based.SHADE import L_SHADE

            class _L_SHADE_SF001(L_SHADE):
                """L_SHADE with Cauchy scale σF=0.01."""

                def evolve(self, epoch):
                    list_f = list()
                    list_cr = list()
                    list_f_index = list()
                    list_cr_index = list()
                    list_f_new = np.ones(self.pop_size)
                    list_cr_new = np.ones(self.pop_size)
                    pop_old = [agent.copy() for agent in self.pop]
                    pop_sorted = self.get_sorted_population(self.pop, self.problem.minmax)[0]
                    pop = []
                    for idx in range(0, self.pop_size):
                        ## Calculate adaptive parameter cr and f
                        idx_rand = self.generator.integers(0, self.pop_size)
                        cr = self.generator.normal(self.dyn_miu_cr[idx_rand], 0.1)
                        cr = np.clip(cr, 0, 1)
                        while True:
                            # Cauchy via inverse CDF using seeded generator (σF=0.01)
                            f = self.dyn_miu_f[idx_rand] + 0.01 * np.tan(np.pi * (self.generator.random() - 0.5))
                            if f < 0:
                                continue
                            elif f > 1:
                                f = 1
                            break
                        list_cr_new[idx] = cr
                        list_f_new[idx] = f
                        p = self.generator.uniform(0.15, 0.2)
                        top = int(np.ceil(self.dyn_pop_size * p))
                        x_best = pop_sorted[self.generator.integers(0, top)]
                        r1_idx = self.generator.choice(list(set(range(0, self.pop_size)) - {idx}))
                        new_pop = self.pop + self.dyn_pop_archive
                        r2_idx = self.generator.choice(list(set(range(0, len(new_pop))) - {idx, r1_idx}))
                        x_r1 = self.pop[r1_idx].solution
                        x_r2 = new_pop[r2_idx].solution
                        x_new = self.pop[idx].solution + f * (x_best.solution - self.pop[idx].solution) + f * (x_r1 - x_r2)
                        pos_new = np.where(self.generator.random(self.problem.n_dims) < cr, x_new, self.pop[idx].solution)
                        j_rand = self.generator.integers(0, self.problem.n_dims)
                        pos_new[j_rand] = x_new[j_rand]
                        pos_new = self.correct_solution(pos_new)
                        agent = self.generate_empty_agent(pos_new)
                        pop.append(agent)
                        if self.mode not in self.AVAILABLE_MODES:
                            pop[-1].target = self.get_target(pos_new)
                    pop = self.update_target_for_population(pop)
                    for idx in range(0, self.pop_size):
                        if self.compare_target(pop[idx].target, self.pop[idx].target, self.problem.minmax):
                            list_cr.append(list_cr_new[idx])
                            list_f.append(list_f_new[idx])
                            list_f_index.append(idx)
                            list_cr_index.append(idx)
                            self.pop[idx] = pop[idx].copy()
                            self.dyn_pop_archive.append(self.pop[idx].copy())
                    # Randomly remove solution
                    temp = len(self.dyn_pop_archive) - self.pop_size
                    if temp > 0:
                        idx_list = self.generator.choice(range(0, len(self.dyn_pop_archive)), temp, replace=False)
                        archive_pop_new = []
                        for idx, agent in enumerate(self.dyn_pop_archive):
                            if idx not in idx_list:
                                archive_pop_new.append(agent.copy())
                        self.dyn_pop_archive = archive_pop_new
                    # Update miu_cr and miu_f
                    if len(list_f) != 0 and len(list_cr) != 0:
                        list_fit_old = np.ones(len(list_cr_index))
                        list_fit_new = np.ones(len(list_cr_index))
                        idx_increase = 0
                        for idx in range(0, self.dyn_pop_size):
                            if idx in list_cr_index:
                                list_fit_old[idx_increase] = pop_old[idx].target.fitness
                                list_fit_new[idx_increase] = self.pop[idx].target.fitness
                                idx_increase += 1
                        total_fit = np.sum(np.abs(list_fit_new - list_fit_old))
                        list_weights = 0 if total_fit == 0 else np.abs(list_fit_new - list_fit_old) / total_fit
                        self.dyn_miu_cr[self.k_counter] = np.sum(list_weights * np.array(list_cr))
                        self.dyn_miu_f[self.k_counter] = self.weighted_lehmer_mean(np.array(list_f), list_weights)
                        self.k_counter += 1
                        if self.k_counter >= self.dyn_pop_size:
                            self.k_counter = 0
                    # Linear Population Size Reduction
                    self.dyn_pop_size = round(self.pop_size + epoch * ((self.n_min - self.pop_size) / self.epoch))

            cls._cls = _L_SHADE_SF001
        return cls._cls(epoch=epoch)


def run_cmaes(bf, func, max_fe, seed):
    """Run CMA-ES and return result dict."""
    import cma

    tracker = TrackingObjective(func.evaluate, func.f_global)
    x0 = np.random.default_rng(seed).uniform(func.lb, func.ub)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0

    opts = cma.CMAOptions()
    opts["seed"] = seed
    opts["maxfevals"] = max_fe
    opts["bounds"] = [func.lb.tolist(), func.ub.tolist()]
    opts["verbose"] = -9
    opts["verb_disp"] = 0
    opts["verb_log"] = 0
    opts["verb_filenameprefix"] = os.devnull
    opts["ftarget"] = func.f_global + _OPTIMUM_TOL

    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
        while tracker.nfe < max_fe and not es.stop():
            solutions = es.ask()
            remaining = max_fe - tracker.nfe
            fitnesses = [tracker(x) for x in solutions[:remaining]]
            if remaining < len(solutions):
                break
            es.tell(solutions, fitnesses)
    elapsed = time.time() - start

    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "CMA-ES",
        "algorithm": "CMA-ES",
        "pop_size": es.popsize,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": tracker.nfe,
        "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
    }


def run_bipop_cmaes(bf, func, max_fe, seed):
    """Run BIPOP-CMA-ES (restart CMA-ES) via pycma and return result dict."""
    import cma

    tracker = TrackingObjective(func.evaluate, func.f_global)
    rng = np.random.default_rng(seed)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0

    opts = cma.CMAOptions()
    opts["seed"] = seed
    opts["maxfevals"] = max_fe
    opts["bounds"] = [func.lb.tolist(), func.ub.tolist()]
    opts["verbose"] = -9
    opts["verb_disp"] = 0
    opts["verb_log"] = 0
    opts["verb_filenameprefix"] = os.devnull
    opts["ftarget"] = func.f_global + _OPTIMUM_TOL

    # Use bipop restarts: x0 as callable provides fresh random start each restart
    x0_fn = lambda: rng.uniform(func.lb, func.ub)

    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xopt, es = cma.fmin2(
            tracker, x0_fn, sigma0, opts,
            restarts=9, bipop=True,
        )
    elapsed = time.time() - start

    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "ES",
        "algorithm": "BIPOP-CMA-ES",
        "pop_size": es.popsize if hasattr(es, "popsize") else -1,
        "best_fitness": float(es.result.fbest),
        "nfe_used": int(es.result.evaluations),
        "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
    }


def run_bipop_pso(bf, func, max_fe, seed, cma_ratio, pop_size=100, ci=0.5, cf=0.1,
                  ipop_only=False):
    """Phase 1: Manual BIPOP/IPOP restart CMA-ES. Phase 2: HPSO-TVAC in whitened space.

    P21: Combines BIPOP's restart strategy (alternating large-pop IPOP and local
    small-pop/small-sigma restarts) with PSO exploitation in the whitened space
    learned by the best restart's CMA covariance.

    Uses ask/tell (not fmin2) to capture per-restart CMA state for transform extraction.
    Uses BoundTransform for CMA (essential for performance in bounded domains).
    PSO Phase 2 operates in CMA's internal (BoundTransform) space — transform
    extraction and PSO dynamics are all in this unbounded internal coordinate frame.
    Fitness evaluation maps back to external (bounded) space via gp.pheno().

    Args:
        bf: BenchmarkFunction metadata.
        func: opfunu function with .lb, .ub, .evaluate, .f_global.
        max_fe: Total NFE budget.
        seed: Random seed.
        cma_ratio: Fraction of max_fe allocated to CMA Phase 1.
        pop_size: PSO population size for Phase 2.
        ci, cf: HPSO-TVAC initial/final acceleration coefficients.
        ipop_only: If True, only increasing-population restarts (no local restarts).
    """
    import cma

    ndim = NDIM
    cma_budget = int(cma_ratio * max_fe)

    tracker = TrackingObjective(func.evaluate, func.f_global, stop_on_optimum=True)
    rng = np.random.default_rng(seed)

    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    lam_default = 4 + int(3 * np.log(ndim))

    # --- Phase 1: BIPOP/IPOP restart loop ---
    best_restart_state = None  # {B, D, sigma, mean, fbest, gp}
    nfe_phase1 = 0
    run_idx = 0
    ipop_count = 0
    large_budget_used = 0
    small_budget_used = 0
    restart_popsizes = []

    start = time.time()

    while nfe_phase1 < cma_budget:
        remaining = cma_budget - nfe_phase1
        if remaining < lam_default:
            break

        # Determine restart type and parameters
        if run_idx == 0:
            lam = lam_default
            sigma = sigma0
            x0 = rng.uniform(func.lb, func.ub)
            is_large = True
        elif ipop_only:
            ipop_count += 1
            lam = lam_default * (2 ** ipop_count)
            sigma = sigma0
            x0 = rng.uniform(func.lb, func.ub)
            is_large = True
        elif large_budget_used <= small_budget_used:
            ipop_count += 1
            lam = lam_default * (2 ** ipop_count)
            sigma = sigma0
            x0 = rng.uniform(func.lb, func.ub)
            is_large = True
        else:
            lam = max(2, int(lam_default * (0.5 * rng.uniform() ** 2)))
            sigma = sigma0 * 10 ** (-2 * rng.uniform())
            x0 = rng.uniform(func.lb, func.ub)
            is_large = False

        lam = min(lam, remaining)
        restart_popsizes.append(lam)

        opts = cma.CMAOptions()
        opts["seed"] = seed + run_idx
        opts["maxfevals"] = remaining
        opts["verbose"] = -9
        opts["verb_disp"] = 0
        opts["verb_log"] = 0
        opts["verb_filenameprefix"] = os.devnull
        opts["ftarget"] = func.f_global + _OPTIMUM_TOL
        opts["popsize"] = lam
        opts["bounds"] = [func.lb.tolist(), func.ub.tolist()]

        nfe_before = tracker.nfe
        early_stop = False

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                es = cma.CMAEvolutionStrategy(x0, sigma, opts)
                while not es.stop():
                    # ask() returns solutions in external (pheno) space
                    solutions = es.ask()
                    fitnesses = []
                    for s in solutions:
                        try:
                            fitnesses.append(tracker(s))
                        except OptimumReached:
                            early_stop = True
                            break
                    if early_stop:
                        break
                    if len(fitnesses) == len(solutions):
                        es.tell(solutions, fitnesses)
        except OptimumReached:
            early_stop = True

        restart_nfe = tracker.nfe - nfe_before
        nfe_phase1 = tracker.nfe

        if is_large:
            large_budget_used += restart_nfe
        else:
            small_budget_used += restart_nfe

        # Capture CMA state from this restart if it's the best so far
        if hasattr(es, 'sm') and hasattr(es, 'result'):
            restart_fbest = es.result.fbest if es.result.fbest is not None else float('inf')
            if best_restart_state is None or restart_fbest < best_restart_state['fbest']:
                try:
                    best_restart_state = {
                        'B': np.array(es.sm.B).copy(),
                        'D': np.array(es.sm.D).copy(),
                        'sigma': float(es.sigma),
                        'mean': np.array(es.mean).copy(),  # internal space
                        'fbest': float(restart_fbest),
                        'xbest': np.array(es.result.xbest),  # external space
                        'gp': es.gp,  # GenoPhenoTransform for internal<->external
                    }
                except Exception:
                    pass

        run_idx += 1

        if early_stop:
            elapsed = time.time() - start
            algo_name = "IPOP+PSO" if ipop_only else "BIPOP+PSO"
            return {
                "function": bf.name, "bbob_id": bf.bbob_id,
                "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                "algorithm": algo_name, "pop_size": pop_size,
                "best_fitness": float(tracker.best_fitness),
                "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
                "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                "ndim": NDIM, "status": "OK",
                "nfe_phase1": int(nfe_phase1), "nfe_phase2": 0,
                "best_end_phase1": float(tracker.best_fitness),
                "num_restarts": run_idx,
                "restart_popsizes": restart_popsizes,
                "transform_shape": [ndim, ndim],
                "transform_finite": True,
                "phase2_improved": False, "phase2_improvement": 0.0,
            }

    best_end_phase1 = float(tracker.best_fitness)

    # --- Build whitening transform from best restart's CMA state ---
    # CMA with BoundTransform: sm.B, sm.D, sigma, mean are all in internal
    # (BoundTransform) space. PSO operates in whitened-internal space.
    # For fitness eval: y → T_inv → internal → gp.pheno() → external → func()
    if best_restart_state is not None:
        B = best_restart_state['B']
        D = best_restart_state['D']
        sigma = best_restart_state['sigma']
        mean_internal = best_restart_state['mean']
        xbest_external = best_restart_state['xbest']
        gp = best_restart_state['gp']

        D_clamped = np.clip(D, 1e-100, 1e100)
        sigma_safe = max(sigma, 1e-20)
        inv_D = 1.0 / D_clamped
        T = (B.T * inv_D[:, np.newaxis]) / sigma_safe
        T_inv = sigma_safe * (B * D_clamped[np.newaxis, :])

        if not (np.all(np.isfinite(T)) and np.all(np.isfinite(T_inv))):
            T = np.eye(ndim)
            T_inv = np.eye(ndim)
    else:
        T = np.eye(ndim)
        T_inv = np.eye(ndim)
        sigma_safe = sigma0
        D_clamped = np.ones(ndim)
        B = np.eye(ndim)
        mean_internal = np.zeros(ndim)
        xbest_external = rng.uniform(func.lb, func.ub)
        gp = None  # No BoundTransform available

    transform_finite = bool(np.all(np.isfinite(T)) and np.all(np.isfinite(T_inv)))

    def _internal_to_external(x_int):
        """Map from CMA internal space to external (bounded) space."""
        if gp is not None:
            return np.array(gp.pheno(x_int))
        return np.clip(x_int, func.lb, func.ub)

    # Velocity bounds in y-space (whitened-internal)
    # Use eigenvalue-based scaling: v_max proportional to sqrt of eigenvalues
    v_max_y = np.ones(ndim) * 0.5  # In whitened space, scale is ~1 per dimension
    v_max_y = np.maximum(v_max_y, 1e-10)

    # --- Phase 2: HPSO-TVAC in whitened-internal space ---
    rng2 = np.random.default_rng(seed + 7777)

    # Initialize population from best restart's learned distribution (internal space)
    x_int_pop = np.empty((pop_size, ndim))
    x_ext_pop = np.empty((pop_size, ndim))
    for i in range(pop_size):
        z = rng2.standard_normal(ndim)
        x_int_pop[i] = mean_internal + sigma_safe * (B * D_clamped[np.newaxis, :]) @ z
        x_ext_pop[i] = _internal_to_external(x_int_pop[i])
    fit_pop = np.full(pop_size, np.inf)

    finished = False
    for i in range(pop_size):
        try:
            fit_pop[i] = tracker(x_ext_pop[i])
        except OptimumReached:
            finished = True
            break

    if finished:
        elapsed = time.time() - start
        algo_name = "IPOP+PSO" if ipop_only else "BIPOP+PSO"
        return {
            "function": bf.name, "bbob_id": bf.bbob_id,
            "difficulty_class": bf.difficulty_class, "family": "Hybrid",
            "algorithm": algo_name, "pop_size": pop_size,
            "best_fitness": float(tracker.best_fitness),
            "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
            "time_seconds": round(elapsed, 2), "max_fe": max_fe,
            "ndim": NDIM, "status": "OK",
            "nfe_phase1": int(nfe_phase1), "nfe_phase2": int(tracker.nfe - nfe_phase1),
            "best_end_phase1": float(best_end_phase1),
            "num_restarts": run_idx,
            "restart_popsizes": restart_popsizes,
            "transform_shape": [ndim, ndim],
            "transform_finite": transform_finite,
            "phase2_improved": bool(tracker.best_fitness < best_end_phase1),
            "phase2_improvement": float(best_end_phase1 - tracker.best_fitness),
        }

    # Transform to whitened-internal y-space
    y_pop = np.array([T @ x_int for x_int in x_int_pop])
    vel_pop = np.array([rng2.uniform(-0.1, 0.1, ndim) * v_max_y for _ in range(pop_size)])
    pbest_y = y_pop.copy()
    pbest_fit = fit_pop.copy()

    # Global best (including best restart's best)
    g_best_fit = float("inf")
    g_best_y = None

    best_pop_idx = np.argmin(fit_pop)
    if fit_pop[best_pop_idx] < g_best_fit:
        g_best_fit = fit_pop[best_pop_idx]
        g_best_y = y_pop[best_pop_idx].copy()

    if tracker.best_fitness < g_best_fit:
        g_best_fit = tracker.best_fitness
        # Map best external solution to internal then to y-space
        if gp is not None:
            xbest_int = np.array(gp.geno(xbest_external))
        else:
            xbest_int = xbest_external.copy()
        g_best_y = T @ xbest_int

    # HPSO-TVAC loop
    remaining_fe = max_fe - tracker.nfe
    pso_epochs = max(1, remaining_fe // pop_size)

    for epoch in range(pso_epochs):
        if tracker.nfe >= max_fe or finished:
            break

        t_ratio = epoch / max(1, pso_epochs)
        c_it = ((cf - ci) * t_ratio) + ci

        for idx in range(pop_size):
            if tracker.nfe >= max_fe:
                break

            y_i = y_pop[idx]
            y_pbest = pbest_y[idx]

            idx_k = rng2.integers(0, pop_size)
            w = rng2.normal()
            while np.abs(w - 1.0) < 0.01:
                w = rng2.normal()
            c1_it = np.abs(w) ** (c_it * w)
            c2_it = np.abs(1 - w) ** (c_it / (1 - w))

            y_k_pbest = pbest_y[idx_k]
            r1 = rng2.uniform(0, 1, ndim)
            r2 = rng2.uniform(0, 1, ndim)

            v_new = (
                c1_it * r1 * (y_pbest - y_i)
                + c2_it * r2 * (g_best_y + y_k_pbest - 2 * y_i)
            )
            v_new = np.where(
                v_new == 0,
                np.sign(0.5 - rng2.uniform()) * rng2.uniform() * v_max_y,
                v_new,
            )
            v_new = np.clip(v_new, -v_max_y, v_max_y)

            # y-space → internal → external → fitness
            y_new = y_i + v_new
            x_int_new = T_inv @ y_new
            x_ext_new = _internal_to_external(x_int_new)

            try:
                fit_new = tracker(x_ext_new)
            except OptimumReached:
                finished = True
                break

            vel_pop[idx] = v_new
            if fit_new < fit_pop[idx]:
                y_pop[idx] = y_new
                fit_pop[idx] = fit_new
            if fit_new < pbest_fit[idx]:
                pbest_y[idx] = y_new.copy()
                pbest_fit[idx] = fit_new
            if fit_new < g_best_fit:
                g_best_y = y_new.copy()
                g_best_fit = fit_new

    elapsed = time.time() - start
    final_best = float(tracker.best_fitness)
    algo_name = "IPOP+PSO" if ipop_only else "BIPOP+PSO"
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "Hybrid",
        "algorithm": algo_name, "pop_size": pop_size,
        "best_fitness": final_best,
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
        "nfe_phase1": int(nfe_phase1), "nfe_phase2": int(tracker.nfe - nfe_phase1),
        "best_end_phase1": float(best_end_phase1),
        "num_restarts": run_idx,
        "restart_popsizes": restart_popsizes,
        "transform_shape": [ndim, ndim],
        "transform_finite": transform_finite,
        "phase2_improved": bool(final_best < best_end_phase1),
        "phase2_improvement": float(best_end_phase1 - final_best),
    }


def detect_blocks(B, D, sigma, ndim, tau=0.2, block_cap=20):
    """Detect variable blocks from CMA covariance via correlation thresholding.

    Reconstructs the full covariance C = sigma^2 * B @ diag(D^2) @ B.T,
    computes the correlation matrix, builds an interaction graph where
    |corr_ij| > tau, and finds connected components.

    Args:
        B: Eigenvectors (ndim x ndim) from es.sm.B.
        D: Sqrt eigenvalues (ndim,) from es.sm.D.
        sigma: CMA step size from es.sigma.
        ndim: Problem dimensionality.
        tau: Correlation threshold for interaction graph edges.
        block_cap: Maximum block size before splitting.

    Returns:
        blocks: List of lists of variable indices.
        diagnostics: Dict with num_blocks, block_sizes, max_corr_discarded.
    """
    # Compute correlation directly via cosine similarity of rows of W = B * D.
    # This avoids constructing the full covariance (sigma² * W @ W.T can overflow).
    # corr_ij = (W_i · W_j) / (||W_i|| * ||W_j||)  where W = B * D
    W = B * D[np.newaxis, :]  # (ndim, ndim)
    row_norms = np.linalg.norm(W, axis=1, keepdims=True)
    row_norms = np.maximum(row_norms, 1e-300)
    W_normed = W / row_norms
    corr = W_normed @ W_normed.T
    np.fill_diagonal(corr, 1.0)

    # Union-find for connected components
    parent = list(range(ndim))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[a] = b

    for i in range(ndim):
        for j in range(i + 1, ndim):
            if abs(corr[i, j]) > tau:
                union(i, j)

    # Group by root
    from collections import defaultdict
    groups = defaultdict(list)
    for i in range(ndim):
        groups[find(i)].append(i)
    raw_blocks = [sorted(v) for v in groups.values()]

    # Split oversized blocks
    blocks = []
    for block in raw_blocks:
        if len(block) <= block_cap:
            blocks.append(block)
        else:
            for k in range(0, len(block), block_cap):
                blocks.append(block[k:k + block_cap])

    # Sort blocks by first index for determinism
    blocks.sort(key=lambda b: b[0])

    # Compute max inter-block correlation discarded
    block_membership = {}
    for bi, block in enumerate(blocks):
        for idx in block:
            block_membership[idx] = bi
    max_corr_discarded = 0.0
    for i in range(ndim):
        for j in range(i + 1, ndim):
            if block_membership[i] != block_membership[j]:
                max_corr_discarded = max(max_corr_discarded, abs(corr[i, j]))

    diagnostics = {
        "num_blocks": len(blocks),
        "block_sizes": [len(b) for b in blocks],
        "max_corr_discarded": float(max_corr_discarded),
    }
    return blocks, diagnostics


def build_block_diagonal_transform(C, blocks, ndim):
    """Build block-diagonal whitening transform T and T_inv.

    For each block of variable indices, extracts the sub-covariance,
    eigendecomposes it, and builds per-block whitening transforms.
    The full T is block-diagonal (stored as dense ndim x ndim matrix).

    Args:
        C: Full covariance matrix (ndim x ndim).
        blocks: List of lists of variable indices.
        ndim: Problem dimensionality.

    Returns:
        T: Whitening transform (ndim x ndim), block-diagonal structure.
        T_inv: Inverse whitening transform (ndim x ndim).
    """
    T = np.zeros((ndim, ndim))
    T_inv = np.zeros((ndim, ndim))

    for block in blocks:
        idx = np.array(block)
        C_b = C[np.ix_(idx, idx)]

        # Eigendecompose the block sub-covariance
        eigenvals, eigvecs = np.linalg.eigh(C_b)
        eigenvals = np.maximum(eigenvals, 1e-20)

        # Block whitening: T_b = diag(lambda^{-1/2}) @ V.T
        inv_sqrt_eig = eigenvals**(-0.5)
        sqrt_eig = eigenvals**0.5
        T_b = (eigvecs * inv_sqrt_eig[np.newaxis, :]).T   # diag(1/sqrt(lam)) @ V.T
        T_inv_b = eigvecs * sqrt_eig[np.newaxis, :]        # V @ diag(sqrt(lam))

        T[np.ix_(idx, idx)] = T_b
        T_inv[np.ix_(idx, idx)] = T_inv_b

    # Finiteness check
    if not (np.all(np.isfinite(T)) and np.all(np.isfinite(T_inv))):
        T = np.eye(ndim)
        T_inv = np.eye(ndim)

    return T, T_inv


def build_block_diagonal_transform_from_W(W, blocks, ndim):
    """Build block-diagonal whitening transform from W = sigma * B * D.

    Computes per-block sub-covariance as C_b = W_b @ W_b.T (only for block
    indices), avoiding full C reconstruction which can overflow at 50D.

    Args:
        W: sigma * (B * D) matrix (ndim x ndim).
        blocks: List of lists of variable indices.
        ndim: Problem dimensionality.

    Returns:
        T: Whitening transform (ndim x ndim), block-diagonal structure.
        T_inv: Inverse whitening transform (ndim x ndim).
    """
    T = np.zeros((ndim, ndim))
    T_inv = np.zeros((ndim, ndim))

    for block in blocks:
        idx = np.array(block)
        W_b = W[idx, :]  # (block_size x ndim) — all columns, block rows
        C_b = W_b @ W_b.T  # (block_size x block_size)

        # Eigendecompose the block sub-covariance
        eigenvals, eigvecs = np.linalg.eigh(C_b)
        eigenvals = np.maximum(eigenvals, 1e-20)

        # Block whitening: T_b = diag(lambda^{-1/2}) @ V.T
        inv_sqrt_eig = eigenvals**(-0.5)
        sqrt_eig = eigenvals**0.5
        T_b = (eigvecs * inv_sqrt_eig[np.newaxis, :]).T   # diag(1/sqrt(lam)) @ V.T
        T_inv_b = eigvecs * sqrt_eig[np.newaxis, :]        # V @ diag(sqrt(lam))

        T[np.ix_(idx, idx)] = T_b
        T_inv[np.ix_(idx, idx)] = T_inv_b

    # Finiteness check
    if not (np.all(np.isfinite(T)) and np.all(np.isfinite(T_inv))):
        T = np.eye(ndim)
        T_inv = np.eye(ndim)

    return T, T_inv


def run_block_diagonal_cma_pso(bf, func, max_fe, seed, cma_ratio=0.02,
                                tau=0.2, block_cap=20, pop_size=100,
                                ci=0.5, cf=0.1):
    """Phase 1: pycma CMA-ES (no BoundTransform) + block detection.
    Phase 2: HPSO-TVAC in block-whitened space.

    P22: Detects variable subspace structure from CMA's learned covariance
    via correlation thresholding, then applies per-block whitening transforms.
    Targets hybrid functions with variable-subspace partitioning.
    """
    import cma

    ndim = NDIM
    cma_fe = int(cma_ratio * max_fe)

    tracker = TrackingObjective(func.evaluate, func.f_global, stop_on_optimum=True)

    # --- Phase 1: pycma CMA-ES without BoundTransform ---
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(func.lb, func.ub)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0

    opts = cma.CMAOptions()
    opts["seed"] = seed
    opts["maxfevals"] = cma_fe
    opts["verbose"] = -9
    opts["verb_disp"] = 0
    opts["verb_log"] = 0
    opts["verb_filenameprefix"] = os.devnull
    opts["ftarget"] = func.f_global + _OPTIMUM_TOL

    start = time.time()

    def _early_return(algo_name="BlockDiagCMA+PSO"):
        elapsed = time.time() - start
        return {
            "function": bf.name, "bbob_id": bf.bbob_id,
            "difficulty_class": bf.difficulty_class, "family": "Hybrid",
            "algorithm": algo_name, "pop_size": pop_size,
            "best_fitness": float(tracker.best_fitness),
            "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
            "time_seconds": round(elapsed, 2), "max_fe": max_fe,
            "ndim": NDIM, "status": "OK",
            "nfe_phase1": int(tracker.nfe), "nfe_phase2": 0,
            "best_end_phase1": float(tracker.best_fitness),
            "phase2_improved": False, "phase2_improvement": 0.0,
            "num_blocks": 0, "block_sizes": [],
            "max_corr_discarded": 0.0, "tau": tau, "block_cap": block_cap,
        }

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
            while not es.stop():
                solutions = es.ask()
                fitnesses = []
                for s in solutions:
                    s_clipped = np.clip(s, func.lb, func.ub)
                    try:
                        fitnesses.append(tracker(s_clipped))
                    except OptimumReached:
                        return _early_return()
                es.tell(solutions, fitnesses)
    except OptimumReached:
        return _early_return()

    # Record Phase 1 telemetry
    nfe_phase1 = tracker.nfe
    best_end_phase1 = tracker.best_fitness

    # --- Phase 1.5: Block detection + transform construction ---
    B = es.sm.B
    D = es.sm.D
    sigma = es.sigma
    sigma_safe = max(abs(sigma), 1e-20)
    D_clamped = np.clip(D, 1e-50, 1e50)

    # Detect blocks from CMA covariance correlation structure
    blocks, block_diag = detect_blocks(B, D_clamped, sigma_safe, ndim, tau=tau, block_cap=block_cap)

    # Build block-diagonal whitening transform (reconstruct C per-block to avoid overflow)
    W = sigma_safe * (B * D_clamped[np.newaxis, :])  # (ndim, ndim)
    T, T_inv = build_block_diagonal_transform_from_W(W, blocks, ndim)

    # Velocity bounds in y-space
    x_range = func.ub - func.lb
    v_max_y = 0.5 * np.abs(T) @ x_range
    v_max_y = np.maximum(v_max_y, 1e-10)

    # --- Phase 2: HPSO-TVAC in block-whitened space ---
    rng = np.random.default_rng(seed + 7777)

    # Initialize population from CMA's learned distribution (W = sigma * B * D)
    mean = np.array(es.mean)
    x_pop = np.empty((pop_size, ndim))
    for i in range(pop_size):
        z = rng.standard_normal(ndim)
        x_pop[i] = mean + W @ z
        x_pop[i] = np.clip(x_pop[i], func.lb, func.ub)
    fit_pop = np.full(pop_size, np.inf)
    for i in range(pop_size):
        try:
            fit_pop[i] = tracker(x_pop[i])
        except OptimumReached:
            elapsed = time.time() - start
            final_best = float(tracker.best_fitness)
            return {
                "function": bf.name, "bbob_id": bf.bbob_id,
                "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                "algorithm": "BlockDiagCMA+PSO", "pop_size": pop_size,
                "best_fitness": final_best,
                "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
                "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                "ndim": NDIM, "status": "OK",
                "nfe_phase1": int(nfe_phase1), "nfe_phase2": int(tracker.nfe - nfe_phase1),
                "best_end_phase1": float(best_end_phase1),
                "phase2_improved": bool(final_best < best_end_phase1),
                "phase2_improvement": float(best_end_phase1 - final_best),
                "num_blocks": block_diag["num_blocks"],
                "block_sizes": block_diag["block_sizes"],
                "max_corr_discarded": block_diag["max_corr_discarded"],
                "tau": tau, "block_cap": block_cap,
            }

    y_pop = np.array([T @ x for x in x_pop])
    vel_pop = np.array([rng.uniform(-0.1, 0.1, ndim) * v_max_y for _ in range(pop_size)])
    pbest_x = x_pop.copy()
    pbest_y = y_pop.copy()
    pbest_fit = fit_pop.copy()

    # Global best (including CMA's best)
    g_best_fit = float("inf")
    g_best_x = None
    g_best_y = None

    best_pop_idx = np.argmin(fit_pop)
    if fit_pop[best_pop_idx] < g_best_fit:
        g_best_fit = fit_pop[best_pop_idx]
        g_best_x = x_pop[best_pop_idx].copy()
        g_best_y = y_pop[best_pop_idx].copy()

    if tracker.best_fitness < g_best_fit:
        g_best_fit = tracker.best_fitness
        g_best_x = np.clip(np.array(es.result.xbest), func.lb, func.ub)
        g_best_y = T @ g_best_x

    # HPSO-TVAC loop
    remaining_fe = max_fe - tracker.nfe
    pso_epochs = max(1, remaining_fe // pop_size)
    finished = False

    for epoch in range(pso_epochs):
        if tracker.nfe >= max_fe or finished:
            break

        t_ratio = epoch / max(1, pso_epochs)
        c_it = ((cf - ci) * t_ratio) + ci

        for idx in range(pop_size):
            if tracker.nfe >= max_fe:
                break

            y_i = y_pop[idx]
            y_pbest = pbest_y[idx]

            idx_k = rng.integers(0, pop_size)
            w = rng.normal()
            while np.abs(w - 1.0) < 0.01:
                w = rng.normal()
            c1_it = np.abs(w) ** (c_it * w)
            c2_it = np.abs(1 - w) ** (c_it / (1 - w))

            y_k_pbest = pbest_y[idx_k]
            r1 = rng.uniform(0, 1, ndim)
            r2 = rng.uniform(0, 1, ndim)

            v_new = (
                c1_it * r1 * (y_pbest - y_i)
                + c2_it * r2 * (g_best_y + y_k_pbest - 2 * y_i)
            )
            v_new = np.where(
                v_new == 0,
                np.sign(0.5 - rng.uniform()) * rng.uniform() * v_max_y,
                v_new,
            )
            v_new = np.clip(v_new, -v_max_y, v_max_y)

            y_new = y_i + v_new
            x_new = T_inv @ y_new
            x_new = np.clip(x_new, func.lb, func.ub)

            try:
                fit_new = tracker(x_new)
            except OptimumReached:
                finished = True
                break

            vel_pop[idx] = v_new
            if fit_new < fit_pop[idx]:
                x_pop[idx] = x_new
                y_pop[idx] = y_new
                fit_pop[idx] = fit_new
            if fit_new < pbest_fit[idx]:
                pbest_x[idx] = x_new.copy()
                pbest_y[idx] = y_new.copy()
                pbest_fit[idx] = fit_new
            if fit_new < g_best_fit:
                g_best_x = x_new.copy()
                g_best_y = y_new.copy()
                g_best_fit = fit_new

    elapsed = time.time() - start
    final_best = float(tracker.best_fitness)
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "Hybrid",
        "algorithm": "BlockDiagCMA+PSO", "pop_size": pop_size,
        "best_fitness": final_best,
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
        "nfe_phase1": int(nfe_phase1), "nfe_phase2": int(tracker.nfe - nfe_phase1),
        "best_end_phase1": float(best_end_phase1),
        "phase2_improved": bool(final_best < best_end_phase1),
        "phase2_improvement": float(best_end_phase1 - final_best),
        "num_blocks": block_diag["num_blocks"],
        "block_sizes": block_diag["block_sizes"],
        "max_corr_discarded": block_diag["max_corr_discarded"],
        "tau": tau, "block_cap": block_cap,
    }


def run_pilot_portfolio(bf, func, max_fe, seed, pilot_budget=5000, margin=0.05):
    """Pilot-run portfolio: BIPOP vs DDCMA pilot, select winner, continue.

    P24: Run both BIPOP-CMA-ES and DDCMA for a short pilot budget, compare
    their best fitness, and spend the remaining budget on the winner.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        pilot_budget: NFE budget for EACH pilot (total pilot cost = 2 * pilot_budget).
        margin: Relative fitness difference required to switch from default (BIPOP).
            0.0 = always pick the better pilot.
            0.05 = only switch if leader is 5% better.
    """
    import cma

    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    display_name = f"Portfolio p{pilot_budget // 1000}k d{int(margin * 100)}%"

    # === Phase 1: Pilot A (BIPOP-CMA-ES) ===
    tracker_a = TrackingObjective(func.evaluate, func.f_global)
    rng_a = np.random.default_rng(seed)
    x0_fn_a = lambda: rng_a.uniform(func.lb, func.ub)

    opts_a = cma.CMAOptions()
    opts_a["seed"] = int(seed)
    opts_a["maxfevals"] = pilot_budget
    opts_a["bounds"] = [func.lb.tolist(), func.ub.tolist()]
    opts_a["verbose"] = -9
    opts_a["verb_disp"] = 0
    opts_a["verb_log"] = 0
    opts_a["verb_filenameprefix"] = os.devnull
    opts_a["ftarget"] = func.f_global + _OPTIMUM_TOL

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _, es_a = cma.fmin2(
                tracker_a, x0_fn_a, sigma0, opts_a,
                restarts=9, bipop=True,
            )
        except Exception:
            pass  # BIPOP pilot may fail on tiny budgets; that's OK

    fitness_a = tracker_a.best_fitness
    nfe_a = tracker_a.nfe

    # === Phase 2: Pilot B (DDCMA) ===
    tracker_b = TrackingObjective(func.evaluate, func.f_global)

    from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
    problem_b = {
        "fitness_function": tracker_b,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options_b = {
        "max_function_evaluations": pilot_budget,
        "seed_rng": int(seed) + 1000,
        "sigma": sigma0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ddcma_pilot = DDCMA_Class(problem_b, options_b)
            ddcma_pilot.optimize()
        except Exception:
            pass  # DDCMA pilot may fail on tiny budgets; that's OK

    fitness_b = tracker_b.best_fitness
    nfe_b = tracker_b.nfe

    # === Selection ===
    if margin == 0:
        selected = "BIPOP" if fitness_a <= fitness_b else "DDCMA"
    else:
        # Symmetric: pick the better pilot, but only if margin exceeded
        if fitness_a <= fitness_b:
            better, worse = "BIPOP", "DDCMA"
            better_fit, worse_fit = fitness_a, fitness_b
        else:
            better, worse = "DDCMA", "BIPOP"
            better_fit, worse_fit = fitness_b, fitness_a

        rel_diff = (worse_fit - better_fit) / max(abs(worse_fit), 1e-10)
        selected = better if rel_diff >= margin else "BIPOP"  # Default to BIPOP

    # === Phase 3: Main run with remaining budget ===
    remaining_budget = max(0, max_fe - nfe_a - nfe_b)
    tracker_main = TrackingObjective(func.evaluate, func.f_global)

    if remaining_budget > 0:
        if selected == "BIPOP":
            # Run BIPOP-CMA-ES with remaining budget
            rng_main = np.random.default_rng(seed + 2000)
            x0_fn_main = lambda: rng_main.uniform(func.lb, func.ub)

            opts_main = cma.CMAOptions()
            opts_main["seed"] = int(seed) + 2000
            opts_main["maxfevals"] = remaining_budget
            opts_main["bounds"] = [func.lb.tolist(), func.ub.tolist()]
            opts_main["verbose"] = -9
            opts_main["verb_disp"] = 0
            opts_main["verb_log"] = 0
            opts_main["verb_filenameprefix"] = os.devnull
            opts_main["ftarget"] = func.f_global + _OPTIMUM_TOL

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    cma.fmin2(
                        tracker_main, x0_fn_main, sigma0, opts_main,
                        restarts=9, bipop=True,
                    )
                except Exception:
                    pass

        else:
            # Run DDCMA with remaining budget
            problem_main = {
                "fitness_function": tracker_main,
                "ndim_problem": ndim,
                "lower_boundary": func.lb,
                "upper_boundary": func.ub,
            }
            options_main = {
                "max_function_evaluations": remaining_budget,
                "seed_rng": int(seed) + 2000,
                "sigma": sigma0,
                "verbose": False,
                "fitness_threshold": func.f_global + _OPTIMUM_TOL,
            }

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ddcma_main = DDCMA_Class(problem_main, options_main)
                    ddcma_main.optimize()
                except Exception:
                    pass

    # === Combine results ===
    main_best = tracker_main.best_fitness if tracker_main.nfe > 0 else float("inf")
    final_best = min(fitness_a, fitness_b, main_best)
    total_nfe = nfe_a + nfe_b + tracker_main.nfe

    # Determine nfe_at_optimum across all phases
    nfe_at_optimum = None
    if tracker_a.nfe_at_optimum is not None:
        nfe_at_optimum = tracker_a.nfe_at_optimum
    elif tracker_b.nfe_at_optimum is not None:
        nfe_at_optimum = nfe_a + tracker_b.nfe_at_optimum
    elif tracker_main.nfe_at_optimum is not None:
        nfe_at_optimum = nfe_a + nfe_b + tracker_main.nfe_at_optimum

    elapsed = time.time() - start
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "Portfolio",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(final_best),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "selected_algo": selected,
        "pilot_a_fitness": float(fitness_a),
        "pilot_b_fitness": float(fitness_b),
        "pilot_a_nfe": int(nfe_a),
        "pilot_b_nfe": int(nfe_b),
        "main_nfe": int(tracker_main.nfe),
        "main_best": float(main_best),
        "margin": margin,
        "pilot_budget": pilot_budget,
    }


def run_pilot_portfolio_3(bf, func, max_fe, seed, pilot_budget=5000, margin=0.0):
    """Three-arm pilot-run portfolio: BIPOP vs DDCMA vs mLSHADE-RL-lite.

    P26: Run all three algorithms for a short pilot budget, compare their
    best fitness, and spend the remaining budget on the winner.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        pilot_budget: NFE budget for EACH pilot (total pilot cost = 3 * pilot_budget).
        margin: Relative fitness difference required to switch from default (BIPOP).
            0.0 = always pick the better pilot.
            0.05 = only switch if leader is 5% better.
    """
    import cma

    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    display_name = f"Portfolio-3 p{pilot_budget // 1000}k d{int(margin * 100)}%"

    # === Phase 1: Pilot A (BIPOP-CMA-ES) ===
    tracker_a = TrackingObjective(func.evaluate, func.f_global)
    rng_a = np.random.default_rng(seed)
    x0_fn_a = lambda: rng_a.uniform(func.lb, func.ub)

    opts_a = cma.CMAOptions()
    opts_a["seed"] = int(seed)
    opts_a["maxfevals"] = pilot_budget
    opts_a["bounds"] = [func.lb.tolist(), func.ub.tolist()]
    opts_a["verbose"] = -9
    opts_a["verb_disp"] = 0
    opts_a["verb_log"] = 0
    opts_a["verb_filenameprefix"] = os.devnull
    opts_a["ftarget"] = func.f_global + _OPTIMUM_TOL

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _, es_a = cma.fmin2(
                tracker_a, x0_fn_a, sigma0, opts_a,
                restarts=9, bipop=True,
            )
        except Exception:
            pass

    fitness_a = tracker_a.best_fitness
    nfe_a = tracker_a.nfe

    # === Phase 2: Pilot B (DDCMA) ===
    tracker_b = TrackingObjective(func.evaluate, func.f_global)

    from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
    problem_b = {
        "fitness_function": tracker_b,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options_b = {
        "max_function_evaluations": pilot_budget,
        "seed_rng": int(seed) + 1000,
        "sigma": sigma0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ddcma_pilot = DDCMA_Class(problem_b, options_b)
            ddcma_pilot.optimize()
        except Exception:
            pass

    fitness_b = tracker_b.best_fitness
    nfe_b = tracker_b.nfe

    # === Phase 3: Pilot C (mLSHADE-RL-lite) ===
    result_c = run_mlshade_rl_lite(bf, func, max_fe=pilot_budget,
                                    seed=int(seed) + 2000)
    fitness_c = result_c["best_fitness"]
    nfe_c = result_c["nfe_used"]

    # === Selection ===
    pilot_fits = {"BIPOP": fitness_a, "DDCMA": fitness_b,
                  "mLSHADE-RL-lite": fitness_c}

    if margin == 0:
        selected = min(pilot_fits, key=pilot_fits.get)
    else:
        # Sort by fitness (best first)
        sorted_pilots = sorted(pilot_fits.items(), key=lambda x: x[1])
        best_name, best_fit = sorted_pilots[0]
        bipop_fit = pilot_fits["BIPOP"]

        if best_name == "BIPOP":
            selected = "BIPOP"
        else:
            rel_diff = (bipop_fit - best_fit) / max(abs(bipop_fit), 1e-10)
            selected = best_name if rel_diff >= margin else "BIPOP"

    # === Phase 4: Main run with remaining budget ===
    remaining_budget = max(0, max_fe - nfe_a - nfe_b - nfe_c)
    tracker_main = TrackingObjective(func.evaluate, func.f_global)
    main_nfe = 0
    main_best = float("inf")

    if remaining_budget > 0:
        if selected == "BIPOP":
            rng_main = np.random.default_rng(seed + 3000)
            x0_fn_main = lambda: rng_main.uniform(func.lb, func.ub)

            opts_main = cma.CMAOptions()
            opts_main["seed"] = int(seed) + 3000
            opts_main["maxfevals"] = remaining_budget
            opts_main["bounds"] = [func.lb.tolist(), func.ub.tolist()]
            opts_main["verbose"] = -9
            opts_main["verb_disp"] = 0
            opts_main["verb_log"] = 0
            opts_main["verb_filenameprefix"] = os.devnull
            opts_main["ftarget"] = func.f_global + _OPTIMUM_TOL

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    cma.fmin2(
                        tracker_main, x0_fn_main, sigma0, opts_main,
                        restarts=9, bipop=True,
                    )
                except Exception:
                    pass
            main_nfe = tracker_main.nfe
            main_best = tracker_main.best_fitness if main_nfe > 0 else float("inf")

        elif selected == "DDCMA":
            problem_main = {
                "fitness_function": tracker_main,
                "ndim_problem": ndim,
                "lower_boundary": func.lb,
                "upper_boundary": func.ub,
            }
            options_main = {
                "max_function_evaluations": remaining_budget,
                "seed_rng": int(seed) + 3000,
                "sigma": sigma0,
                "verbose": False,
                "fitness_threshold": func.f_global + _OPTIMUM_TOL,
            }

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ddcma_main = DDCMA_Class(problem_main, options_main)
                    ddcma_main.optimize()
                except Exception:
                    pass
            main_nfe = tracker_main.nfe
            main_best = tracker_main.best_fitness if main_nfe > 0 else float("inf")

        else:  # mLSHADE-RL-lite
            result_main = run_mlshade_rl_lite(bf, func, max_fe=remaining_budget,
                                               seed=int(seed) + 3000)
            main_nfe = result_main["nfe_used"]
            main_best = result_main["best_fitness"]

    # === Combine results ===
    final_best = min(fitness_a, fitness_b, fitness_c, main_best)
    total_nfe = nfe_a + nfe_b + nfe_c + main_nfe

    # Determine nfe_at_optimum across all phases
    nfe_at_optimum = None
    if tracker_a.nfe_at_optimum is not None:
        nfe_at_optimum = tracker_a.nfe_at_optimum
    elif tracker_b.nfe_at_optimum is not None:
        nfe_at_optimum = nfe_a + tracker_b.nfe_at_optimum
    # Phase C doesn't use TrackingObjective directly — check via result_c
    elif nfe_at_optimum is None and result_c.get("nfe_at_optimum") is not None:
        nfe_at_optimum = nfe_a + nfe_b + result_c["nfe_at_optimum"]
    elif tracker_main.nfe_at_optimum is not None:
        nfe_at_optimum = nfe_a + nfe_b + nfe_c + tracker_main.nfe_at_optimum

    elapsed = time.time() - start
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "Portfolio",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(final_best),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "selected_algo": selected,
        "pilot_a_fitness": float(fitness_a),
        "pilot_b_fitness": float(fitness_b),
        "pilot_c_fitness": float(fitness_c),
        "pilot_a_nfe": int(nfe_a),
        "pilot_b_nfe": int(nfe_b),
        "pilot_c_nfe": int(nfe_c),
        "main_nfe": int(main_nfe),
        "main_best": float(main_best),
        "margin": margin,
        "pilot_budget": pilot_budget,
    }


def run_inherit_portfolio_3(bf, func, max_fe, seed, pilot_budget=3000, margin=0.0):
    """P44: Three-arm portfolio with cross-arm pilot inheritance.

    Like Portfolio-3 (P26), but the winning algorithm's main run is seeded
    with the best solution found across ALL pilot arms, rather than starting
    from a random point. This transfers information from losing pilots to
    the winner.

    For BIPOP: uses best pilot solution as x0 (initial mean)
    For DDCMA: uses best pilot solution as initial mean via 'mean' option
    For mLSHADE-RL-lite: uses best pilot solution as one member of initial pop

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        seed: Random seed.
        pilot_budget: NFE budget for EACH pilot arm.
        margin: Relative fitness margin for selection (0.0 = always pick best).
    """
    import cma

    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    display_name = f"InheritPort3 p{pilot_budget // 1000}k d{int(margin * 100)}%"

    # === Phase 1: Pilot A (BIPOP-CMA-ES) ===
    tracker_a = TrackingObjective(func.evaluate, func.f_global)
    rng_a = np.random.default_rng(seed)
    x0_fn_a = lambda: rng_a.uniform(func.lb, func.ub)

    opts_a = cma.CMAOptions()
    opts_a["seed"] = int(seed)
    opts_a["maxfevals"] = pilot_budget
    opts_a["bounds"] = [func.lb.tolist(), func.ub.tolist()]
    opts_a["verbose"] = -9
    opts_a["verb_disp"] = 0
    opts_a["verb_log"] = 0
    opts_a["verb_filenameprefix"] = os.devnull
    opts_a["ftarget"] = func.f_global + _OPTIMUM_TOL

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _, es_a = cma.fmin2(
                tracker_a, x0_fn_a, sigma0, opts_a,
                restarts=9, bipop=True,
            )
        except Exception:
            pass

    fitness_a = tracker_a.best_fitness
    nfe_a = tracker_a.nfe
    solution_a = tracker_a.best_solution

    # === Phase 2: Pilot B (DDCMA) ===
    tracker_b = TrackingObjective(func.evaluate, func.f_global)

    from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
    problem_b = {
        "fitness_function": tracker_b,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options_b = {
        "max_function_evaluations": pilot_budget,
        "seed_rng": int(seed) + 1000,
        "sigma": sigma0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ddcma_pilot = DDCMA_Class(problem_b, options_b)
            ddcma_pilot.optimize()
        except Exception:
            pass

    fitness_b = tracker_b.best_fitness
    nfe_b = tracker_b.nfe
    solution_b = tracker_b.best_solution

    # === Phase 3: Pilot C (mLSHADE-RL-lite) ===
    tracker_c = TrackingObjective(func.evaluate, func.f_global)

    class _InheritTrackedFunc:
        def __init__(self, tracker_obj, orig_func):
            self.ndim = orig_func.ndim
            self.lb = orig_func.lb
            self.ub = orig_func.ub
            self.f_global = orig_func.f_global
            self._tracker = tracker_obj
        def evaluate(self, x):
            return self._tracker(x)

    tracked_func_c = _InheritTrackedFunc(tracker_c, func)
    result_c = run_mlshade_rl_lite(bf, tracked_func_c, max_fe=pilot_budget,
                                    seed=int(seed) + 2000)
    fitness_c = tracker_c.best_fitness
    nfe_c = tracker_c.nfe
    solution_c = tracker_c.best_solution

    # === Selection (same as Portfolio-3) ===
    pilot_fits = {"BIPOP": fitness_a, "DDCMA": fitness_b,
                  "mLSHADE-RL-lite": fitness_c}

    if margin == 0:
        selected = min(pilot_fits, key=pilot_fits.get)
    else:
        sorted_pilots = sorted(pilot_fits.items(), key=lambda x: x[1])
        best_name, best_fit = sorted_pilots[0]
        bipop_fit = pilot_fits["BIPOP"]

        if best_name == "BIPOP":
            selected = "BIPOP"
        else:
            rel_diff = (bipop_fit - best_fit) / max(abs(bipop_fit), 1e-10)
            selected = best_name if rel_diff >= margin else "BIPOP"

    # === Cross-arm inheritance: find best solution across ALL pilots ===
    pilot_solutions = {
        "BIPOP": (fitness_a, solution_a),
        "DDCMA": (fitness_b, solution_b),
        "mLSHADE-RL-lite": (fitness_c, solution_c),
    }
    inherit_from = min(pilot_solutions, key=lambda k: pilot_solutions[k][0])
    inherit_fitness, inherit_solution = pilot_solutions[inherit_from]

    # === Phase 4: Main run with remaining budget, seeded from best pilot ===
    remaining_budget = max(0, max_fe - nfe_a - nfe_b - nfe_c)
    tracker_main = TrackingObjective(func.evaluate, func.f_global)
    main_nfe = 0
    main_best = float("inf")

    if remaining_budget > 0 and inherit_solution is not None:
        if selected == "BIPOP":
            # Use best pilot solution as x0 instead of random
            x0_inherit = np.clip(inherit_solution, func.lb, func.ub)

            opts_main = cma.CMAOptions()
            opts_main["seed"] = int(seed) + 3000
            opts_main["maxfevals"] = remaining_budget
            opts_main["bounds"] = [func.lb.tolist(), func.ub.tolist()]
            opts_main["verbose"] = -9
            opts_main["verb_disp"] = 0
            opts_main["verb_log"] = 0
            opts_main["verb_filenameprefix"] = os.devnull
            opts_main["ftarget"] = func.f_global + _OPTIMUM_TOL

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    cma.fmin2(
                        tracker_main, x0_inherit, sigma0, opts_main,
                        restarts=9, bipop=True,
                    )
                except Exception:
                    pass
            main_nfe = tracker_main.nfe
            main_best = tracker_main.best_fitness if main_nfe > 0 else float("inf")

        elif selected == "DDCMA":
            # Use best pilot solution as initial mean
            x0_inherit = np.clip(inherit_solution, func.lb, func.ub)

            problem_main = {
                "fitness_function": tracker_main,
                "ndim_problem": ndim,
                "lower_boundary": func.lb,
                "upper_boundary": func.ub,
            }
            options_main = {
                "max_function_evaluations": remaining_budget,
                "seed_rng": int(seed) + 3000,
                "sigma": sigma0,
                "verbose": False,
                "fitness_threshold": func.f_global + _OPTIMUM_TOL,
                "mean": x0_inherit,
            }

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ddcma_main = DDCMA_Class(problem_main, options_main)
                    ddcma_main.optimize()
                except Exception:
                    pass
            main_nfe = tracker_main.nfe
            main_best = tracker_main.best_fitness if main_nfe > 0 else float("inf")

        else:  # mLSHADE-RL-lite
            result_main = run_mlshade_rl_lite(bf, func, max_fe=remaining_budget,
                                               seed=int(seed) + 3000)
            main_nfe = result_main["nfe_used"]
            main_best = result_main["best_fitness"]

    # === Combine results ===
    final_best = min(fitness_a, fitness_b, fitness_c, main_best)
    total_nfe = nfe_a + nfe_b + nfe_c + main_nfe

    # Determine nfe_at_optimum across all phases
    nfe_at_optimum = None
    if tracker_a.nfe_at_optimum is not None:
        nfe_at_optimum = tracker_a.nfe_at_optimum
    elif tracker_b.nfe_at_optimum is not None:
        nfe_at_optimum = nfe_a + tracker_b.nfe_at_optimum
    elif tracker_c.nfe_at_optimum is not None:
        nfe_at_optimum = nfe_a + nfe_b + tracker_c.nfe_at_optimum
    elif tracker_main.nfe_at_optimum is not None:
        nfe_at_optimum = nfe_a + nfe_b + nfe_c + tracker_main.nfe_at_optimum

    elapsed = time.time() - start
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "Portfolio",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(final_best),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "selected_algo": selected,
        "inherit_from": inherit_from,
        "inherit_fitness": float(inherit_fitness),
        "pilot_a_fitness": float(fitness_a),
        "pilot_b_fitness": float(fitness_b),
        "pilot_c_fitness": float(fitness_c),
        "pilot_a_nfe": int(nfe_a),
        "pilot_b_nfe": int(nfe_b),
        "pilot_c_nfe": int(nfe_c),
        "main_nfe": int(main_nfe),
        "main_best": float(main_best),
        "margin": margin,
        "pilot_budget": pilot_budget,
    }


def run_pilot_portfolio_4(bf, func, max_fe, seed, pilot_budget=2000,
                           margin=0.0, fourth_arm="DDCMA+mLSH",
                           fourth_cma_ratio=0.20):
    """Four-arm pilot-run portfolio (P32).

    Extends Portfolio-3 with a 4th arm. Runs all four pilots for a short
    budget each, picks the best, and spends remaining budget on winner.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        seed: Random seed.
        pilot_budget: NFE budget for EACH pilot (total pilot cost = 4 * pilot_budget).
        margin: Relative fitness difference required to switch from default (BIPOP).
        fourth_arm: Identity of the 4th arm ("DDCMA+mLSH").
        fourth_cma_ratio: CMA ratio for DDCMA+mLSH 4th arm.
    """
    import cma

    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    # Scale pilot budget to fit within total budget (4 pilots + main run)
    max_pilot = max(100, max_fe // 8)  # Each pilot gets at most 1/8 of budget
    pilot_budget = min(pilot_budget, max_pilot)

    display_name = f"Portfolio-4 p{pilot_budget // 1000}k d{int(margin * 100)}%"

    # === Pilot A (BIPOP-CMA-ES) ===
    tracker_a = TrackingObjective(func.evaluate, func.f_global)
    rng_a = np.random.default_rng(seed)
    x0_fn_a = lambda: rng_a.uniform(func.lb, func.ub)

    opts_a = cma.CMAOptions()
    opts_a["seed"] = int(seed)
    opts_a["maxfevals"] = pilot_budget
    opts_a["bounds"] = [func.lb.tolist(), func.ub.tolist()]
    opts_a["verbose"] = -9
    opts_a["verb_disp"] = 0
    opts_a["verb_log"] = 0
    opts_a["verb_filenameprefix"] = os.devnull
    opts_a["ftarget"] = func.f_global + _OPTIMUM_TOL

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            cma.fmin2(tracker_a, x0_fn_a, sigma0, opts_a, restarts=9, bipop=True)
        except Exception:
            pass

    fitness_a = tracker_a.best_fitness
    nfe_a = tracker_a.nfe

    # === Pilot B (DDCMA) ===
    tracker_b = TrackingObjective(func.evaluate, func.f_global)
    from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
    problem_b = {
        "fitness_function": tracker_b,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options_b = {
        "max_function_evaluations": pilot_budget,
        "seed_rng": int(seed) + 1000,
        "sigma": sigma0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ddcma_pilot = DDCMA_Class(problem_b, options_b)
            ddcma_pilot.optimize()
        except Exception:
            pass

    fitness_b = tracker_b.best_fitness
    nfe_b = tracker_b.nfe

    # === Pilot C (mLSHADE-RL-lite) ===
    result_c = run_mlshade_rl_lite(bf, func, max_fe=pilot_budget,
                                    seed=int(seed) + 2000)
    fitness_c = result_c["best_fitness"]
    nfe_c = result_c["nfe_used"]

    # === Pilot D (4th arm: DDCMA+mLSH) ===
    result_d = run_ddcma_mlshade(bf, func, max_fe=pilot_budget,
                                  seed=int(seed) + 4000,
                                  cma_ratio=fourth_cma_ratio)
    fitness_d = result_d["best_fitness"]
    nfe_d = result_d["nfe_used"]

    # === Selection ===
    pilot_fits = {"BIPOP": fitness_a, "DDCMA": fitness_b,
                  "mLSHADE-RL-lite": fitness_c, "DDCMA+mLSH": fitness_d}

    if margin == 0:
        selected = min(pilot_fits, key=pilot_fits.get)
    else:
        sorted_pilots = sorted(pilot_fits.items(), key=lambda x: x[1])
        best_name, best_fit = sorted_pilots[0]
        bipop_fit = pilot_fits["BIPOP"]
        if best_name == "BIPOP":
            selected = "BIPOP"
        else:
            rel_diff = (bipop_fit - best_fit) / max(abs(bipop_fit), 1e-10)
            selected = best_name if rel_diff >= margin else "BIPOP"

    # === Main run with remaining budget ===
    remaining_budget = max(0, max_fe - nfe_a - nfe_b - nfe_c - nfe_d)
    tracker_main = TrackingObjective(func.evaluate, func.f_global)
    main_nfe = 0
    main_best = float("inf")

    if remaining_budget > 0:
        if selected == "BIPOP":
            rng_main = np.random.default_rng(seed + 5000)
            x0_fn_main = lambda: rng_main.uniform(func.lb, func.ub)
            opts_main = cma.CMAOptions()
            opts_main["seed"] = int(seed) + 5000
            opts_main["maxfevals"] = remaining_budget
            opts_main["bounds"] = [func.lb.tolist(), func.ub.tolist()]
            opts_main["verbose"] = -9
            opts_main["verb_disp"] = 0
            opts_main["verb_log"] = 0
            opts_main["verb_filenameprefix"] = os.devnull
            opts_main["ftarget"] = func.f_global + _OPTIMUM_TOL
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    cma.fmin2(tracker_main, x0_fn_main, sigma0, opts_main,
                              restarts=9, bipop=True)
                except Exception:
                    pass
            main_nfe = tracker_main.nfe
            main_best = tracker_main.best_fitness if main_nfe > 0 else float("inf")

        elif selected == "DDCMA":
            problem_main = {
                "fitness_function": tracker_main,
                "ndim_problem": ndim,
                "lower_boundary": func.lb,
                "upper_boundary": func.ub,
            }
            options_main = {
                "max_function_evaluations": remaining_budget,
                "seed_rng": int(seed) + 5000,
                "sigma": sigma0,
                "verbose": False,
                "fitness_threshold": func.f_global + _OPTIMUM_TOL,
            }
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ddcma_main = DDCMA_Class(problem_main, options_main)
                    ddcma_main.optimize()
                except Exception:
                    pass
            main_nfe = tracker_main.nfe
            main_best = tracker_main.best_fitness if main_nfe > 0 else float("inf")

        elif selected == "mLSHADE-RL-lite":
            result_main = run_mlshade_rl_lite(bf, func, max_fe=remaining_budget,
                                               seed=int(seed) + 5000)
            main_nfe = result_main["nfe_used"]
            main_best = result_main["best_fitness"]

        elif selected == "DDCMA+mLSH":
            result_main = run_ddcma_mlshade(bf, func, max_fe=remaining_budget,
                                             seed=int(seed) + 5000,
                                             cma_ratio=fourth_cma_ratio)
            main_nfe = result_main["nfe_used"]
            main_best = result_main["best_fitness"]

    # === Combine ===
    final_best = min(fitness_a, fitness_b, fitness_c, fitness_d, main_best)
    total_nfe = nfe_a + nfe_b + nfe_c + nfe_d + main_nfe

    elapsed = time.time() - start
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "Portfolio",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(final_best),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": None,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "selected_algo": selected,
        "pilot_a_fitness": float(fitness_a),
        "pilot_b_fitness": float(fitness_b),
        "pilot_c_fitness": float(fitness_c),
        "pilot_d_fitness": float(fitness_d),
        "pilot_a_nfe": int(nfe_a),
        "pilot_b_nfe": int(nfe_b),
        "pilot_c_nfe": int(nfe_c),
        "pilot_d_nfe": int(nfe_d),
        "main_nfe": int(main_nfe),
        "main_best": float(main_best),
        "margin": margin,
        "pilot_budget": pilot_budget,
        "fourth_arm": fourth_arm,
        "fourth_cma_ratio": fourth_cma_ratio,
    }


def run_stagnation_portfolio_3(bf, func, max_fe, seed, pilot_budget=3000,
                                margin=0.0, stag_threshold=0.01,
                                stag_window_frac=0.10, first_check_frac=0.25):
    """Three-arm pilot portfolio with post-hoc stagnation switching (P28).

    Extends Portfolio-3 with stagnation detection during the main run.
    If the selected algorithm's fitness improvement rate drops below
    stag_threshold over a sliding window, switches to the second-best
    pilot candidate for the remaining budget.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        pilot_budget: NFE budget for EACH pilot (total pilot cost = 3 * pilot_budget).
        margin: Relative fitness difference required to switch from default (BIPOP).
        stag_threshold: Minimum relative improvement rate; below this = stagnation.
        stag_window_frac: Window size as fraction of remaining budget.
        first_check_frac: Start checking after this fraction of remaining budget.
    """
    import cma

    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    display_name = (f"StagnPort3 p{pilot_budget // 1000}k d{int(margin * 100)}% "
                    f"t{stag_threshold} w{int(stag_window_frac * 100)}% "
                    f"c{int(first_check_frac * 100)}%")

    # === Phase 1: Pilot A (BIPOP-CMA-ES) ===
    tracker_a = TrackingObjective(func.evaluate, func.f_global)
    rng_a = np.random.default_rng(seed)
    x0_fn_a = lambda: rng_a.uniform(func.lb, func.ub)

    opts_a = cma.CMAOptions()
    opts_a["seed"] = int(seed)
    opts_a["maxfevals"] = pilot_budget
    opts_a["bounds"] = [func.lb.tolist(), func.ub.tolist()]
    opts_a["verbose"] = -9
    opts_a["verb_disp"] = 0
    opts_a["verb_log"] = 0
    opts_a["verb_filenameprefix"] = os.devnull
    opts_a["ftarget"] = func.f_global + _OPTIMUM_TOL

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _, es_a = cma.fmin2(
                tracker_a, x0_fn_a, sigma0, opts_a,
                restarts=9, bipop=True,
            )
        except Exception:
            pass

    fitness_a = tracker_a.best_fitness
    nfe_a = tracker_a.nfe

    # === Phase 2: Pilot B (DDCMA) ===
    tracker_b = TrackingObjective(func.evaluate, func.f_global)

    from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
    problem_b = {
        "fitness_function": tracker_b,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options_b = {
        "max_function_evaluations": pilot_budget,
        "seed_rng": int(seed) + 1000,
        "sigma": sigma0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ddcma_pilot = DDCMA_Class(problem_b, options_b)
            ddcma_pilot.optimize()
        except Exception:
            pass

    fitness_b = tracker_b.best_fitness
    nfe_b = tracker_b.nfe

    # === Phase 3: Pilot C (mLSHADE-RL-lite) ===
    result_c = run_mlshade_rl_lite(bf, func, max_fe=pilot_budget,
                                    seed=int(seed) + 2000)
    fitness_c = result_c["best_fitness"]
    nfe_c = result_c["nfe_used"]

    # === Selection: pick winner AND runner-up ===
    pilot_fits = {"BIPOP": fitness_a, "DDCMA": fitness_b,
                  "mLSHADE-RL-lite": fitness_c}
    sorted_pilots = sorted(pilot_fits.items(), key=lambda x: x[1])

    if margin == 0:
        selected = sorted_pilots[0][0]
        fallback = sorted_pilots[1][0]
    else:
        best_name, best_fit = sorted_pilots[0]
        bipop_fit = pilot_fits["BIPOP"]

        if best_name == "BIPOP":
            selected = "BIPOP"
            fallback = sorted_pilots[1][0]
        else:
            rel_diff = (bipop_fit - best_fit) / max(abs(bipop_fit), 1e-10)
            if rel_diff >= margin:
                selected = best_name
                fallback = sorted_pilots[1][0]
            else:
                selected = "BIPOP"
                fallback = sorted_pilots[0][0]

    # === Phase 4: Main run with stagnation monitoring ===
    remaining_budget = max(0, max_fe - nfe_a - nfe_b - nfe_c)
    window_nfe = max(10, int(stag_window_frac * remaining_budget))
    first_check_nfe = max(10, int(first_check_frac * remaining_budget))

    main_phase1_nfe = 0
    main_phase1_best = float("inf")
    switched = False
    switch_nfe = None
    stag_tracker = None

    if remaining_budget > 0:
        stag_tracker = StagnationTrackingObjective(
            func.evaluate, func.f_global,
            window_nfe=window_nfe,
            first_check_nfe=first_check_nfe,
            threshold=stag_threshold,
        )

        if selected == "BIPOP":
            rng_main = np.random.default_rng(seed + 3000)
            x0_fn_main = lambda: rng_main.uniform(func.lb, func.ub)

            opts_main = cma.CMAOptions()
            opts_main["seed"] = int(seed) + 3000
            opts_main["maxfevals"] = remaining_budget
            opts_main["bounds"] = [func.lb.tolist(), func.ub.tolist()]
            opts_main["verbose"] = -9
            opts_main["verb_disp"] = 0
            opts_main["verb_log"] = 0
            opts_main["verb_filenameprefix"] = os.devnull
            opts_main["ftarget"] = func.f_global + _OPTIMUM_TOL

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    cma.fmin2(stag_tracker, x0_fn_main, sigma0, opts_main,
                              restarts=9, bipop=True)
                except StagnationDetected:
                    switched = True
                    switch_nfe = stag_tracker.nfe
                except Exception:
                    pass

            main_phase1_nfe = stag_tracker.nfe
            main_phase1_best = stag_tracker.best_fitness

        elif selected == "DDCMA":
            problem_main = {
                "fitness_function": stag_tracker,
                "ndim_problem": ndim,
                "lower_boundary": func.lb,
                "upper_boundary": func.ub,
            }
            options_main = {
                "max_function_evaluations": remaining_budget,
                "seed_rng": int(seed) + 3000,
                "sigma": sigma0,
                "verbose": False,
                "fitness_threshold": func.f_global + _OPTIMUM_TOL,
            }

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ddcma_main = DDCMA_Class(problem_main, options_main)
                    ddcma_main.optimize()
                except StagnationDetected:
                    switched = True
                    switch_nfe = stag_tracker.nfe
                except Exception:
                    pass

            main_phase1_nfe = stag_tracker.nfe
            main_phase1_best = stag_tracker.best_fitness

        else:  # mLSHADE-RL-lite
            original_evaluate = func.evaluate
            func.evaluate = stag_tracker
            try:
                run_mlshade_rl_lite(
                    bf, func, max_fe=remaining_budget, seed=int(seed) + 3000)
            except StagnationDetected:
                switched = True
                switch_nfe = stag_tracker.nfe
            finally:
                func.evaluate = original_evaluate

            main_phase1_nfe = stag_tracker.nfe
            main_phase1_best = stag_tracker.best_fitness

    # === Phase 5: Fallback if stagnation detected ===
    fallback_nfe = 0
    fallback_best = float("inf")
    fallback_tracker = None
    result_fb = None

    if switched and switch_nfe is not None:
        fallback_budget = max(0, remaining_budget - switch_nfe)

        if fallback_budget > 0:
            if fallback == "BIPOP":
                fallback_tracker = TrackingObjective(func.evaluate, func.f_global)
                rng_fb = np.random.default_rng(seed + 5000)
                x0_fn_fb = lambda: rng_fb.uniform(func.lb, func.ub)

                opts_fb = cma.CMAOptions()
                opts_fb["seed"] = int(seed) + 5000
                opts_fb["maxfevals"] = fallback_budget
                opts_fb["bounds"] = [func.lb.tolist(), func.ub.tolist()]
                opts_fb["verbose"] = -9
                opts_fb["verb_disp"] = 0
                opts_fb["verb_log"] = 0
                opts_fb["verb_filenameprefix"] = os.devnull
                opts_fb["ftarget"] = func.f_global + _OPTIMUM_TOL

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        cma.fmin2(fallback_tracker, x0_fn_fb, sigma0, opts_fb,
                                  restarts=9, bipop=True)
                    except Exception:
                        pass

                fallback_nfe = fallback_tracker.nfe
                fallback_best = fallback_tracker.best_fitness

            elif fallback == "DDCMA":
                fallback_tracker = TrackingObjective(func.evaluate, func.f_global)
                problem_fb = {
                    "fitness_function": fallback_tracker,
                    "ndim_problem": ndim,
                    "lower_boundary": func.lb,
                    "upper_boundary": func.ub,
                }
                options_fb = {
                    "max_function_evaluations": fallback_budget,
                    "seed_rng": int(seed) + 5000,
                    "sigma": sigma0,
                    "verbose": False,
                    "fitness_threshold": func.f_global + _OPTIMUM_TOL,
                }

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        ddcma_fb = DDCMA_Class(problem_fb, options_fb)
                        ddcma_fb.optimize()
                    except Exception:
                        pass

                fallback_nfe = fallback_tracker.nfe
                fallback_best = fallback_tracker.best_fitness

            else:  # mLSHADE-RL-lite
                result_fb = run_mlshade_rl_lite(
                    bf, func, max_fe=fallback_budget, seed=int(seed) + 5000)
                fallback_nfe = result_fb["nfe_used"]
                fallback_best = result_fb["best_fitness"]

    # === Combine results ===
    final_best = min(fitness_a, fitness_b, fitness_c,
                     main_phase1_best, fallback_best)
    total_nfe = nfe_a + nfe_b + nfe_c + main_phase1_nfe + fallback_nfe

    # Determine nfe_at_optimum across all phases
    nfe_at_optimum = None
    if tracker_a.nfe_at_optimum is not None:
        nfe_at_optimum = tracker_a.nfe_at_optimum
    elif tracker_b.nfe_at_optimum is not None:
        nfe_at_optimum = nfe_a + tracker_b.nfe_at_optimum
    elif result_c.get("nfe_at_optimum") is not None:
        nfe_at_optimum = nfe_a + nfe_b + result_c["nfe_at_optimum"]
    elif stag_tracker is not None and stag_tracker.nfe_at_optimum is not None:
        nfe_at_optimum = nfe_a + nfe_b + nfe_c + stag_tracker.nfe_at_optimum
    elif switched and fallback_nfe > 0:
        if fallback_tracker is not None and fallback_tracker.nfe_at_optimum is not None:
            nfe_at_optimum = (nfe_a + nfe_b + nfe_c + main_phase1_nfe
                              + fallback_tracker.nfe_at_optimum)
        elif result_fb is not None and result_fb.get("nfe_at_optimum") is not None:
            nfe_at_optimum = (nfe_a + nfe_b + nfe_c + main_phase1_nfe
                              + result_fb["nfe_at_optimum"])

    elapsed = time.time() - start
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "Portfolio",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(final_best),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "selected_algo": selected,
        "fallback_algo": fallback,
        "pilot_a_fitness": float(fitness_a),
        "pilot_b_fitness": float(fitness_b),
        "pilot_c_fitness": float(fitness_c),
        "pilot_a_nfe": int(nfe_a),
        "pilot_b_nfe": int(nfe_b),
        "pilot_c_nfe": int(nfe_c),
        "margin": margin,
        "pilot_budget": pilot_budget,
        "switched": switched,
        "switch_nfe": int(switch_nfe) if switch_nfe is not None else None,
        "stag_threshold": stag_threshold,
        "stag_window_frac": stag_window_frac,
        "first_check_frac": first_check_frac,
        "main_phase1_nfe": int(main_phase1_nfe),
        "main_phase1_best": float(main_phase1_best),
        "fallback_nfe": int(fallback_nfe),
        "fallback_best": float(fallback_best),
    }


def run_adaptive_pilot_portfolio_3(bf, func, max_fe, seed,
                                    min_pilot=500, max_pilot=3000,
                                    step_size=500, stop_ratio=0.8):
    """Three-arm portfolio with adaptive pilot budgets (P29).

    Instead of fixed pilot budgets, runs pilots in increasing batches
    (re-running from scratch with larger budgets). After each round, checks
    if one algorithm is clearly dominated (worst fitness > best / stop_ratio)
    and eliminates it. Saved pilot budget goes to the main run.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        seed: Random seed.
        min_pilot: Minimum NFE per pilot arm (first round budget).
        max_pilot: Maximum NFE per pilot arm.
        step_size: Budget increment per round.
        stop_ratio: Eliminate worst pilot if best_fitness < worst_fitness * ratio.
            0.8 means eliminate if best is 20% better. Lower = more aggressive.
    """
    import cma

    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    display_name = (f"AdaptPilot3 min{min_pilot} max{max_pilot} "
                    f"s{step_size} r{stop_ratio}")

    # Track per-arm results
    arm_names = ["BIPOP", "DDCMA", "mLSHADE-RL-lite"]
    arm_seeds = [int(seed), int(seed) + 1000, int(seed) + 2000]
    arm_fitness = [float("inf")] * 3
    arm_nfe = [0] * 3
    eliminated = [False] * 3  # Track eliminated arms

    pilot_rounds = 0
    early_stopped = False

    # Progressive pilot rounds
    current_budget = min_pilot
    while current_budget <= max_pilot:
        pilot_rounds += 1

        # Run each non-eliminated arm at current_budget
        for i in range(3):
            if eliminated[i]:
                continue

            if arm_names[i] == "BIPOP":
                tracker = TrackingObjective(func.evaluate, func.f_global)
                rng = np.random.default_rng(arm_seeds[i])
                x0_fn = lambda _rng=rng: _rng.uniform(func.lb, func.ub)

                opts = cma.CMAOptions()
                opts["seed"] = arm_seeds[i]
                opts["maxfevals"] = current_budget
                opts["bounds"] = [func.lb.tolist(), func.ub.tolist()]
                opts["verbose"] = -9
                opts["verb_disp"] = 0
                opts["verb_log"] = 0
                opts["verb_filenameprefix"] = os.devnull
                opts["ftarget"] = func.f_global + _OPTIMUM_TOL

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        cma.fmin2(tracker, x0_fn, sigma0, opts,
                                  restarts=9, bipop=True)
                    except Exception:
                        pass
                arm_fitness[i] = tracker.best_fitness
                arm_nfe[i] = tracker.nfe

            elif arm_names[i] == "DDCMA":
                tracker = TrackingObjective(func.evaluate, func.f_global)
                from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
                problem = {
                    "fitness_function": tracker,
                    "ndim_problem": ndim,
                    "lower_boundary": func.lb,
                    "upper_boundary": func.ub,
                }
                options = {
                    "max_function_evaluations": current_budget,
                    "seed_rng": arm_seeds[i],
                    "sigma": sigma0,
                    "verbose": False,
                    "fitness_threshold": func.f_global + _OPTIMUM_TOL,
                }
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        ddcma = DDCMA_Class(problem, options)
                        ddcma.optimize()
                    except Exception:
                        pass
                arm_fitness[i] = tracker.best_fitness
                arm_nfe[i] = tracker.nfe

            else:  # mLSHADE-RL-lite
                result_c = run_mlshade_rl_lite(
                    bf, func, max_fe=current_budget, seed=arm_seeds[i])
                arm_fitness[i] = result_c["best_fitness"]
                arm_nfe[i] = result_c["nfe_used"]

        # Check separation among active arms
        active = [(arm_fitness[i], i) for i in range(3) if not eliminated[i]]
        if len(active) >= 2:
            active.sort()
            best_f = active[0][0]
            worst_f = active[-1][0]

            # Eliminate worst if clearly dominated
            # Use ratio: if best_f < worst_f * stop_ratio, worst is dominated
            # Handle negative fitness: compare absolute improvement
            if worst_f > 0 and best_f > 0:
                if best_f < worst_f * stop_ratio:
                    eliminated[active[-1][1]] = True
            elif worst_f > 0 and best_f <= 0:
                # Best is negative (below baseline), worst is positive — clear gap
                eliminated[active[-1][1]] = True
            elif best_f < 0 and worst_f < 0:
                # Both negative: smaller absolute = better
                # Eliminate worst if |worst| * stop_ratio < |best|
                if abs(best_f) > abs(worst_f) / stop_ratio:
                    eliminated[active[-1][1]] = True
            elif best_f < worst_f:
                # General case: best < worst, relative gap
                gap = (worst_f - best_f) / max(abs(worst_f), 1e-10)
                if gap > (1 - stop_ratio):
                    eliminated[active[-1][1]] = True

            # Check if only one arm remains → early stop
            n_active = sum(1 for e in eliminated if not e)
            if n_active <= 1:
                early_stopped = True
                break

        current_budget += step_size

    # If multiple arms still active, no early stop occurred
    # Final pilot results use last-round fitness/nfe

    # === Selection ===
    # Pick best among active arms
    active_fits = {arm_names[i]: arm_fitness[i]
                   for i in range(3) if not eliminated[i]}
    if not active_fits:
        # Shouldn't happen, but fallback to all
        active_fits = {arm_names[i]: arm_fitness[i] for i in range(3)}

    selected = min(active_fits, key=active_fits.get)

    # === Main run with remaining budget ===
    total_pilot_nfe = sum(arm_nfe)
    remaining_budget = max(0, max_fe - total_pilot_nfe)
    tracker_main = TrackingObjective(func.evaluate, func.f_global)
    main_nfe = 0
    main_best = float("inf")

    if remaining_budget > 0:
        if selected == "BIPOP":
            rng_main = np.random.default_rng(seed + 3000)
            x0_fn_main = lambda: rng_main.uniform(func.lb, func.ub)

            opts_main = cma.CMAOptions()
            opts_main["seed"] = int(seed) + 3000
            opts_main["maxfevals"] = remaining_budget
            opts_main["bounds"] = [func.lb.tolist(), func.ub.tolist()]
            opts_main["verbose"] = -9
            opts_main["verb_disp"] = 0
            opts_main["verb_log"] = 0
            opts_main["verb_filenameprefix"] = os.devnull
            opts_main["ftarget"] = func.f_global + _OPTIMUM_TOL

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    cma.fmin2(tracker_main, x0_fn_main, sigma0, opts_main,
                              restarts=9, bipop=True)
                except Exception:
                    pass
            main_nfe = tracker_main.nfe
            main_best = tracker_main.best_fitness if main_nfe > 0 else float("inf")

        elif selected == "DDCMA":
            from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
            problem_main = {
                "fitness_function": tracker_main,
                "ndim_problem": ndim,
                "lower_boundary": func.lb,
                "upper_boundary": func.ub,
            }
            options_main = {
                "max_function_evaluations": remaining_budget,
                "seed_rng": int(seed) + 3000,
                "sigma": sigma0,
                "verbose": False,
                "fitness_threshold": func.f_global + _OPTIMUM_TOL,
            }
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ddcma_main = DDCMA_Class(problem_main, options_main)
                    ddcma_main.optimize()
                except Exception:
                    pass
            main_nfe = tracker_main.nfe
            main_best = tracker_main.best_fitness if main_nfe > 0 else float("inf")

        else:  # mLSHADE-RL-lite
            result_main = run_mlshade_rl_lite(
                bf, func, max_fe=remaining_budget, seed=int(seed) + 3000)
            main_nfe = result_main["nfe_used"]
            main_best = result_main["best_fitness"]

    # === Combine results ===
    final_best = min(*arm_fitness, main_best)
    total_nfe = sum(arm_nfe) + main_nfe

    elapsed = time.time() - start
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "Portfolio",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(final_best),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": None,  # Complex to track across re-runs
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "selected_algo": selected,
        "pilot_a_fitness": float(arm_fitness[0]),
        "pilot_b_fitness": float(arm_fitness[1]),
        "pilot_c_fitness": float(arm_fitness[2]),
        "pilot_a_nfe": int(arm_nfe[0]),
        "pilot_b_nfe": int(arm_nfe[1]),
        "pilot_c_nfe": int(arm_nfe[2]),
        "main_nfe": int(main_nfe),
        "main_best": float(main_best),
        "pilot_rounds": pilot_rounds,
        "early_stopped": early_stopped,
        "stop_ratio": stop_ratio,
        "min_pilot": min_pilot,
        "max_pilot": max_pilot,
        "step_size": step_size,
    }


class CheckpointTrackingObjective(TrackingObjective):
    """Extends TrackingObjective to record best-so-far at specific NFE checkpoints.

    Used by P41 learning-curve portfolio selector to extract convergence curves
    for power-law/exponential extrapolation.
    """

    def __init__(self, func, f_global, checkpoints=None, stop_on_optimum=False):
        super().__init__(func, f_global, stop_on_optimum=stop_on_optimum)
        self.checkpoints = sorted(checkpoints or [250, 500, 1000, 2000, 3000])
        self.checkpoint_fitness = {}  # nfe_threshold -> best_fitness at that point
        self._next_checkpoint_idx = 0

    def __call__(self, x):
        val = super().__call__(x)
        # Record checkpoint(s) if we just passed one
        while (self._next_checkpoint_idx < len(self.checkpoints)
               and self.nfe >= self.checkpoints[self._next_checkpoint_idx]):
            cp = self.checkpoints[self._next_checkpoint_idx]
            self.checkpoint_fitness[cp] = self.best_fitness
            self._next_checkpoint_idx += 1
        return val


def _linear_regression(x_vals, y_vals):
    """Simple OLS linear regression: y = slope*x + intercept.

    Returns (slope, intercept).
    """
    n = len(x_vals)
    if n < 2:
        return 0.0, y_vals[0] if y_vals else 0.0
    x = np.array(x_vals, dtype=float)
    y = np.array(y_vals, dtype=float)
    x_mean = x.mean()
    y_mean = y.mean()
    ss_xx = np.sum((x - x_mean) ** 2)
    if ss_xx < 1e-30:
        return 0.0, y_mean
    ss_xy = np.sum((x - x_mean) * (y - y_mean))
    slope = ss_xy / ss_xx
    intercept = y_mean - slope * x_mean
    return float(slope), float(intercept)


def _fit_learning_curve(checkpoints, f_global, target_nfe=100000):
    """Fit power-law and exponential models to checkpoint convergence data.

    Models:
        A (power-law): log(error) = a + b*log(n) -> error(N) = exp(a) * N^b
        B (exponential): log(error) = a + b*n -> error(N) = exp(a + b*N)

    Args:
        checkpoints: dict {nfe: best_fitness, ...}
        f_global: known global optimum
        target_nfe: NFE at which to predict

    Returns:
        (pred_power_law, pred_exponential) — predicted errors at target_nfe.
        Returns (None, None) if insufficient data.
    """
    eps = 1e-10

    nfes = sorted(checkpoints.keys())
    if len(nfes) < 2:
        return None, None

    errors = [max(checkpoints[n] - f_global, eps) for n in nfes]
    log_errors = [math.log(e) for e in errors]
    log_nfes = [math.log(n) for n in nfes]

    # Model A: log(error) = a + b*log(n)
    slope_a, intercept_a = _linear_regression(log_nfes, log_errors)
    log_pred_a = intercept_a + slope_a * math.log(target_nfe)
    # Clamp to reasonable range to avoid overflow
    log_pred_a = max(min(log_pred_a, 100.0), -100.0)
    pred_a = math.exp(log_pred_a)

    # Model B: log(error) = a + b*n
    slope_b, intercept_b = _linear_regression(list(map(float, nfes)), log_errors)
    log_pred_b = intercept_b + slope_b * float(target_nfe)
    # Clamp — exponential extrapolation can blow up
    log_pred_b = max(min(log_pred_b, 100.0), -100.0)
    pred_b = math.exp(log_pred_b)

    return pred_a, pred_b


def _select_by_curves(arm_checkpoints, f_global, target_nfe=100000):
    """Select best arm using learning-curve extrapolation.

    Args:
        arm_checkpoints: dict {arm_name: {nfe: best_fitness, ...}, ...}
        f_global: known global optimum
        target_nfe: NFE at which to predict

    Returns:
        (selected_arm_name, ambiguous: bool)
        If ambiguous=True, power-law and exponential models disagree on winner.
        Falls back to current-best when data is insufficient.
    """
    arm_names = list(arm_checkpoints.keys())

    # Compute predictions for each arm
    preds_a = {}  # power-law predictions
    preds_b = {}  # exponential predictions
    current_best = {}  # fallback: best fitness at latest checkpoint
    has_predictions = False

    for name in arm_names:
        cps = arm_checkpoints[name]
        if not cps:
            current_best[name] = float("inf")
            continue
        current_best[name] = cps[max(cps.keys())]
        pa, pb = _fit_learning_curve(cps, f_global, target_nfe)
        if pa is not None:
            preds_a[name] = pa
            preds_b[name] = pb
            has_predictions = True

    # Fallback if insufficient data for any arm
    if not has_predictions or len(preds_a) < 2:
        winner = min(current_best, key=current_best.get)
        return winner, False

    # Find winner by each model
    winner_a = min(preds_a, key=preds_a.get)
    winner_b = min(preds_b, key=preds_b.get)

    ambiguous = (winner_a != winner_b)

    if ambiguous:
        # When ambiguous, fall back to current best but signal for extension
        selected = min(current_best, key=current_best.get)
    else:
        selected = winner_a

    return selected, ambiguous


def run_curve_portfolio_3(bf, func, max_fe, seed,
                          initial_pilot=3000, extend_cap=15000,
                          extend_step=2000, agreement_rounds=2,
                          target_nfe=None):
    """P41+P42: Three-arm portfolio with learning-curve extrapolation.

    Phase 1 (P41): Run each arm for initial_pilot NFE, recording convergence
    checkpoints. Fit power-law and exponential models. If both models agree on
    the winner, select it.

    Phase 2 (P42): If models disagree (ambiguous), extend pilot in steps of
    extend_step (re-running from scratch) up to extend_cap. Stop when models
    agree for agreement_rounds consecutive rounds.

    Phase 3: Run selected algorithm with remaining budget.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        seed: Random seed.
        initial_pilot: NFE per arm for initial pilot round.
        extend_cap: Maximum NFE per arm for extended pilot.
        extend_step: Budget increment per extension round.
        agreement_rounds: Require models to agree this many consecutive rounds.
        target_nfe: NFE at which to predict (defaults to max_fe).
    """
    import cma

    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    if target_nfe is None:
        target_nfe = max_fe

    arm_names = ["BIPOP", "DDCMA", "mLSHADE-RL-lite"]
    arm_seeds = [int(seed), int(seed) + 1000, int(seed) + 2000]

    # Generate checkpoint schedule
    def _make_checkpoints(budget):
        """Create checkpoint NFE values up to budget."""
        cps = []
        for cp in [250, 500, 1000, 2000, 3000, 5000, 7000, 10000, 15000]:
            if cp <= budget:
                cps.append(cp)
        if not cps or cps[-1] != budget:
            cps.append(budget)
        return cps

    def _run_arm(arm_idx, budget):
        """Run one arm with checkpoint tracking. Returns (fitness, nfe, checkpoints)."""
        checkpoints = _make_checkpoints(budget)

        if arm_names[arm_idx] == "BIPOP":
            tracker = CheckpointTrackingObjective(
                func.evaluate, func.f_global, checkpoints=checkpoints)
            rng = np.random.default_rng(arm_seeds[arm_idx])
            x0_fn = lambda _rng=rng: _rng.uniform(func.lb, func.ub)

            opts = cma.CMAOptions()
            opts["seed"] = arm_seeds[arm_idx]
            opts["maxfevals"] = budget
            opts["bounds"] = [func.lb.tolist(), func.ub.tolist()]
            opts["verbose"] = -9
            opts["verb_disp"] = 0
            opts["verb_log"] = 0
            opts["verb_filenameprefix"] = os.devnull
            opts["ftarget"] = func.f_global + _OPTIMUM_TOL

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    cma.fmin2(tracker, x0_fn, sigma0, opts,
                              restarts=9, bipop=True)
                except Exception:
                    pass
            return tracker.best_fitness, tracker.nfe, dict(tracker.checkpoint_fitness)

        elif arm_names[arm_idx] == "DDCMA":
            tracker = CheckpointTrackingObjective(
                func.evaluate, func.f_global, checkpoints=checkpoints)
            from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
            problem = {
                "fitness_function": tracker,
                "ndim_problem": ndim,
                "lower_boundary": func.lb,
                "upper_boundary": func.ub,
            }
            options = {
                "max_function_evaluations": budget,
                "seed_rng": arm_seeds[arm_idx],
                "sigma": sigma0,
                "verbose": False,
                "fitness_threshold": func.f_global + _OPTIMUM_TOL,
            }
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ddcma = DDCMA_Class(problem, options)
                    ddcma.optimize()
                except Exception:
                    pass
            return tracker.best_fitness, tracker.nfe, dict(tracker.checkpoint_fitness)

        else:  # mLSHADE-RL-lite
            # mLSHADE-RL-lite doesn't use TrackingObjective, so we wrap it
            tracker = CheckpointTrackingObjective(
                func.evaluate, func.f_global, checkpoints=checkpoints)
            # Create a mini func wrapper that uses the tracker
            class _TrackedFunc:
                def __init__(self, tracker_obj, orig_func):
                    self.ndim = orig_func.ndim
                    self.lb = orig_func.lb
                    self.ub = orig_func.ub
                    self.f_global = orig_func.f_global
                    self._tracker = tracker_obj
                def evaluate(self, x):
                    return self._tracker(x)

            tracked_func = _TrackedFunc(tracker, func)
            result_c = run_mlshade_rl_lite(
                bf, tracked_func, max_fe=budget, seed=arm_seeds[arm_idx])
            return tracker.best_fitness, tracker.nfe, dict(tracker.checkpoint_fitness)

    # === Phase 1: Initial pilot (P41) ===
    current_budget = initial_pilot
    arm_fitness = [float("inf")] * 3
    arm_nfe = [0] * 3
    arm_checkpoints = {}
    total_pilot_nfe = 0

    for i in range(3):
        fit, nfe, cps = _run_arm(i, current_budget)
        arm_fitness[i] = fit
        arm_nfe[i] = nfe
        arm_checkpoints[arm_names[i]] = cps

    total_pilot_nfe = sum(arm_nfe)

    # Try curve-based selection
    selected, ambiguous = _select_by_curves(
        arm_checkpoints, func.f_global, target_nfe=target_nfe)

    selection_method = "curve"
    pilot_extended = False
    agreement_count = 0 if ambiguous else agreement_rounds

    # === Phase 2: Extend pilot if ambiguous (P42) ===
    if ambiguous and current_budget < extend_cap:
        pilot_extended = True
        prev_selected = None

        while current_budget < extend_cap and agreement_count < agreement_rounds:
            current_budget = min(current_budget + extend_step, extend_cap)

            # Re-run all arms at new budget (from scratch)
            arm_fitness = [float("inf")] * 3
            arm_nfe = [0] * 3
            arm_checkpoints = {}

            for i in range(3):
                fit, nfe, cps = _run_arm(i, current_budget)
                arm_fitness[i] = fit
                arm_nfe[i] = nfe
                arm_checkpoints[arm_names[i]] = cps

            total_pilot_nfe = sum(arm_nfe)

            selected, ambiguous = _select_by_curves(
                arm_checkpoints, func.f_global, target_nfe=target_nfe)

            if not ambiguous and selected == prev_selected:
                agreement_count += 1
            elif not ambiguous:
                agreement_count = 1
                prev_selected = selected
            else:
                agreement_count = 0
                prev_selected = None

        # If still ambiguous after extension, fall back to current best
        if ambiguous or agreement_count < agreement_rounds:
            pilot_fits = {arm_names[i]: arm_fitness[i] for i in range(3)}
            selected = min(pilot_fits, key=pilot_fits.get)
            selection_method = "fallback"

    # === Phase 3: Main run with remaining budget ===
    remaining_budget = max(0, max_fe - total_pilot_nfe)
    tracker_main = TrackingObjective(func.evaluate, func.f_global)
    main_nfe = 0
    main_best = float("inf")

    if remaining_budget > 0:
        if selected == "BIPOP":
            rng_main = np.random.default_rng(seed + 3000)
            x0_fn_main = lambda: rng_main.uniform(func.lb, func.ub)

            opts_main = cma.CMAOptions()
            opts_main["seed"] = int(seed) + 3000
            opts_main["maxfevals"] = remaining_budget
            opts_main["bounds"] = [func.lb.tolist(), func.ub.tolist()]
            opts_main["verbose"] = -9
            opts_main["verb_disp"] = 0
            opts_main["verb_log"] = 0
            opts_main["verb_filenameprefix"] = os.devnull
            opts_main["ftarget"] = func.f_global + _OPTIMUM_TOL

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    cma.fmin2(tracker_main, x0_fn_main, sigma0, opts_main,
                              restarts=9, bipop=True)
                except Exception:
                    pass
            main_nfe = tracker_main.nfe
            main_best = tracker_main.best_fitness if main_nfe > 0 else float("inf")

        elif selected == "DDCMA":
            from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
            problem_main = {
                "fitness_function": tracker_main,
                "ndim_problem": ndim,
                "lower_boundary": func.lb,
                "upper_boundary": func.ub,
            }
            options_main = {
                "max_function_evaluations": remaining_budget,
                "seed_rng": int(seed) + 3000,
                "sigma": sigma0,
                "verbose": False,
                "fitness_threshold": func.f_global + _OPTIMUM_TOL,
            }
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ddcma_main = DDCMA_Class(problem_main, options_main)
                    ddcma_main.optimize()
                except Exception:
                    pass
            main_nfe = tracker_main.nfe
            main_best = tracker_main.best_fitness if main_nfe > 0 else float("inf")

        else:  # mLSHADE-RL-lite
            result_main = run_mlshade_rl_lite(
                bf, func, max_fe=remaining_budget, seed=int(seed) + 3000)
            main_nfe = result_main["nfe_used"]
            main_best = result_main["best_fitness"]

    # === Combine results ===
    final_best = min(*arm_fitness, main_best)
    total_nfe = total_pilot_nfe + main_nfe

    display_name = (f"CurvePort3 p{current_budget // 1000}k"
                    + (f" ext{extend_cap // 1000}k" if pilot_extended else ""))

    elapsed = time.time() - start
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "Portfolio",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(final_best),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": None,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "selected_algo": selected,
        "selection_method": selection_method,
        "pilot_extended": pilot_extended,
        "final_pilot_budget": current_budget,
        "pilot_a_fitness": float(arm_fitness[0]),
        "pilot_b_fitness": float(arm_fitness[1]),
        "pilot_c_fitness": float(arm_fitness[2]),
        "pilot_a_nfe": int(arm_nfe[0]),
        "pilot_b_nfe": int(arm_nfe[1]),
        "pilot_c_nfe": int(arm_nfe[2]),
        "main_nfe": int(main_nfe),
        "main_best": float(main_best),
    }


def run_hedge_portfolio_3(bf, func, max_fe, seed, pilot_budget=3000,
                           alpha=0.7):
    """Three-arm hedged portfolio: run top-2 pilot performers in main phase (P49).

    Instead of betting the entire main budget on the single pilot winner,
    splits the main budget between the top-2 pilot performers. The primary
    arm (best pilot) gets alpha fraction, the hedge arm (2nd best) gets
    (1-alpha) fraction. Returns best fitness across all runs.

    This hedges against pilot misselection: if the pilot winner was wrong
    but the 2nd-best was right, the hedge catches it.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        seed: Random seed.
        pilot_budget: NFE budget for EACH pilot arm (total pilot = 3 * pilot_budget).
        alpha: Fraction of remaining budget for primary arm (best pilot).
            Hedge arm gets (1-alpha). 1.0 = no hedge (like Portfolio-3).
    """
    import cma

    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    display_name = f"HedgePort3 p{pilot_budget // 1000}k a{int(alpha * 100)}"

    # === Phase 1: Run 3 pilot arms ===
    arm_names = ["BIPOP", "DDCMA", "mLSHADE-RL-lite"]
    arm_seeds = [int(seed), int(seed) + 1000, int(seed) + 2000]
    arm_fitness = [float("inf")] * 3
    arm_nfe = [0] * 3

    # Pilot A: BIPOP-CMA-ES
    tracker_a = TrackingObjective(func.evaluate, func.f_global)
    rng_a = np.random.default_rng(arm_seeds[0])
    x0_fn_a = lambda: rng_a.uniform(func.lb, func.ub)

    opts_a = cma.CMAOptions()
    opts_a["seed"] = arm_seeds[0]
    opts_a["maxfevals"] = pilot_budget
    opts_a["bounds"] = [func.lb.tolist(), func.ub.tolist()]
    opts_a["verbose"] = -9
    opts_a["verb_disp"] = 0
    opts_a["verb_log"] = 0
    opts_a["verb_filenameprefix"] = os.devnull
    opts_a["ftarget"] = func.f_global + _OPTIMUM_TOL

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            cma.fmin2(tracker_a, x0_fn_a, sigma0, opts_a,
                      restarts=9, bipop=True)
        except Exception:
            pass
    arm_fitness[0] = tracker_a.best_fitness
    arm_nfe[0] = tracker_a.nfe

    # Pilot B: DDCMA
    tracker_b = TrackingObjective(func.evaluate, func.f_global)
    from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
    problem_b = {
        "fitness_function": tracker_b,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options_b = {
        "max_function_evaluations": pilot_budget,
        "seed_rng": arm_seeds[1],
        "sigma": sigma0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ddcma_pilot = DDCMA_Class(problem_b, options_b)
            ddcma_pilot.optimize()
        except Exception:
            pass
    arm_fitness[1] = tracker_b.best_fitness
    arm_nfe[1] = tracker_b.nfe

    # Pilot C: mLSHADE-RL-lite
    result_c = run_mlshade_rl_lite(bf, func, max_fe=pilot_budget,
                                    seed=arm_seeds[2])
    arm_fitness[2] = result_c["best_fitness"]
    arm_nfe[2] = result_c["nfe_used"]

    # === Phase 2: Rank arms by pilot fitness, select top-2 ===
    ranked = sorted(range(3), key=lambda i: arm_fitness[i])
    selected_idx = ranked[0]  # best pilot
    hedge_idx = ranked[1]     # 2nd best pilot
    selected = arm_names[selected_idx]
    hedge_name = arm_names[hedge_idx]

    # === Phase 3: Split remaining budget between top-2 ===
    total_pilot_nfe = sum(arm_nfe)
    remaining_budget = max(0, max_fe - total_pilot_nfe)

    primary_budget = int(remaining_budget * alpha)
    hedge_budget = remaining_budget - primary_budget

    # --- Run primary arm ---
    primary_nfe = 0
    primary_best = float("inf")

    if primary_budget > 0:
        primary_nfe, primary_best = _run_portfolio_arm(
            selected, func, ndim, sigma0, primary_budget,
            int(seed) + 3000, bf)

    # --- Run hedge arm ---
    hedge_nfe = 0
    hedge_best = float("inf")

    if hedge_budget > 0:
        hedge_nfe, hedge_best = _run_portfolio_arm(
            hedge_name, func, ndim, sigma0, hedge_budget,
            int(seed) + 4000, bf)

    # === Combine results ===
    final_best = min(*arm_fitness, primary_best, hedge_best)
    total_nfe = total_pilot_nfe + primary_nfe + hedge_nfe

    elapsed = time.time() - start
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "Portfolio",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(final_best),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": None,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": ndim,
        "status": "OK",
        "selected_algo": selected,
        "hedge_algo": hedge_name,
        "pilot_a_fitness": float(arm_fitness[0]),
        "pilot_b_fitness": float(arm_fitness[1]),
        "pilot_c_fitness": float(arm_fitness[2]),
        "pilot_a_nfe": int(arm_nfe[0]),
        "pilot_b_nfe": int(arm_nfe[1]),
        "pilot_c_nfe": int(arm_nfe[2]),
        "primary_nfe": int(primary_nfe),
        "hedge_nfe": int(hedge_nfe),
        "primary_best": float(primary_best),
        "hedge_best": float(hedge_best),
        "alpha": alpha,
    }


def _run_portfolio_arm(arm_name, func, ndim, sigma0, budget, seed, bf):
    """Run a single portfolio arm and return (nfe, best_fitness).

    Helper for run_hedge_portfolio_3 to avoid code duplication.
    """
    import cma

    tracker = TrackingObjective(func.evaluate, func.f_global)

    if arm_name == "BIPOP":
        rng = np.random.default_rng(seed)
        x0_fn = lambda _rng=rng: _rng.uniform(func.lb, func.ub)

        opts = cma.CMAOptions()
        opts["seed"] = int(seed)
        opts["maxfevals"] = budget
        opts["bounds"] = [func.lb.tolist(), func.ub.tolist()]
        opts["verbose"] = -9
        opts["verb_disp"] = 0
        opts["verb_log"] = 0
        opts["verb_filenameprefix"] = os.devnull
        opts["ftarget"] = func.f_global + _OPTIMUM_TOL

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                cma.fmin2(tracker, x0_fn, sigma0, opts,
                          restarts=9, bipop=True)
            except Exception:
                pass

    elif arm_name == "DDCMA":
        from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
        problem = {
            "fitness_function": tracker,
            "ndim_problem": ndim,
            "lower_boundary": func.lb,
            "upper_boundary": func.ub,
        }
        options = {
            "max_function_evaluations": budget,
            "seed_rng": int(seed),
            "sigma": sigma0,
            "verbose": False,
            "fitness_threshold": func.f_global + _OPTIMUM_TOL,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                ddcma = DDCMA_Class(problem, options)
                ddcma.optimize()
            except Exception:
                pass

    else:  # mLSHADE-RL-lite
        result = run_mlshade_rl_lite(bf, func, max_fe=budget, seed=int(seed))
        return result["nfe_used"], result["best_fitness"]

    nfe = tracker.nfe
    best = tracker.best_fitness if nfe > 0 else float("inf")
    return nfe, best


def run_projected_pilot_portfolio_3(bf, func, max_fe, seed, pilot_budget=1500,
                                     proj_dim=None, kappa_threshold=100.0):
    """Projected pilot portfolio with condition number detection (P33).

    Runs CMA on a random low-dimensional projection to detect condition number.
    If high condition detected, forces BIPOP. Otherwise, runs standard
    Portfolio-3 pilot selection.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        seed: Random seed.
        pilot_budget: NFE budget for the projected CMA pilot.
        proj_dim: Projection dimensionality (default: ndim // 4, min 2).
        kappa_threshold: Condition number threshold for forcing BIPOP.
    """
    import cma

    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    start = time.time()

    if proj_dim is None:
        proj_dim = max(2, ndim // 4)
    proj_dim = min(proj_dim, ndim)  # Can't project to more dims than we have

    display_name = f"ProjPort3 k{int(kappa_threshold)} p{pilot_budget}"

    # === Phase 0: Projected CMA pilot for condition detection ===
    rng_proj = np.random.default_rng(int(seed) + 5000)

    # Random orthogonal projection P (proj_dim x ndim) via QR
    H = rng_proj.standard_normal((ndim, proj_dim))
    P, _ = np.linalg.qr(H)  # P is ndim x proj_dim, orthogonal columns
    P = P.T  # Now proj_dim x ndim

    x_center = (func.ub + func.lb) / 2.0
    proj_sigma = (func.ub[0] - func.lb[0]) / 4.0

    # Projected objective: f_proj(y) = f(P^T y + x_center)
    proj_nfe = [0]

    def projected_objective(y):
        x = P.T @ y + x_center
        x = np.clip(x, func.lb, func.ub)
        proj_nfe[0] += 1
        return func.evaluate(x)

    # y-space bounds (conservative)
    x_range = (func.ub - func.lb) / 2.0
    y_extent = np.abs(P) @ x_range
    y0 = P @ x_center

    opts_proj = cma.CMAOptions()
    opts_proj["seed"] = int(seed) + 5000
    opts_proj["maxfevals"] = pilot_budget
    opts_proj["bounds"] = [(-y_extent * 1.2).tolist(), (y_extent * 1.2).tolist()]
    opts_proj["verbose"] = -9
    opts_proj["verb_disp"] = 0
    opts_proj["verb_log"] = 0
    opts_proj["verb_filenameprefix"] = os.devnull
    opts_proj["CMA_active"] = True

    projected_condition = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            es_proj = cma.CMAEvolutionStrategy(y0, proj_sigma, opts_proj)
            while not es_proj.stop():
                solutions = es_proj.ask()
                es_proj.tell(solutions, [projected_objective(s) for s in solutions])
            # Extract condition from CMA eigenvalues
            D = es_proj.sm.eigenspectrum
            if D is not None and len(D) > 0 and np.all(np.isfinite(D)):
                projected_condition = float(np.max(D) / max(np.min(D), 1e-30))
            else:
                projected_condition = 1.0
        except Exception:
            projected_condition = 1.0

    condition_triggered = projected_condition >= kappa_threshold

    # === Remaining budget after projection pilot ===
    proj_nfe_used = proj_nfe[0]
    remaining_after_proj = max(0, max_fe - proj_nfe_used)

    if condition_triggered:
        # Force BIPOP for the remaining budget
        selected = "BIPOP"
        tracker_main = TrackingObjective(func.evaluate, func.f_global)
        sigma0 = (func.ub[0] - func.lb[0]) / 4.0

        rng_main = np.random.default_rng(seed + 6000)
        x0_fn_main = lambda: rng_main.uniform(func.lb, func.ub)

        opts_main = cma.CMAOptions()
        opts_main["seed"] = int(seed) + 6000
        opts_main["maxfevals"] = remaining_after_proj
        opts_main["bounds"] = [func.lb.tolist(), func.ub.tolist()]
        opts_main["verbose"] = -9
        opts_main["verb_disp"] = 0
        opts_main["verb_log"] = 0
        opts_main["verb_filenameprefix"] = os.devnull
        opts_main["ftarget"] = func.f_global + _OPTIMUM_TOL

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                cma.fmin2(
                    tracker_main, x0_fn_main, sigma0, opts_main,
                    restarts=9, bipop=True,
                )
            except Exception:
                pass

        main_best = tracker_main.best_fitness
        main_nfe = tracker_main.nfe
        pilot_a = pilot_b = pilot_c = float("inf")
        nfe_a = nfe_b = nfe_c = 0
    else:
        # Run standard Portfolio-3 pilot with remaining budget
        # Scale pilot budget to fit: 3 arms need 3*pilot, leave at least 50% for main
        port3_pilot = min(3000, remaining_after_proj // 6)
        port3_pilot = max(port3_pilot, 100)
        result_port3 = run_pilot_portfolio_3(
            bf, func, max_fe=remaining_after_proj, seed=seed,
            pilot_budget=port3_pilot, margin=0.0,
        )
        main_best = result_port3["best_fitness"]
        main_nfe = result_port3["nfe_used"]
        selected = result_port3.get("selected_algorithm", "Portfolio-3")
        pilot_a = result_port3.get("pilot_bipop_fitness", float("inf"))
        pilot_b = result_port3.get("pilot_ddcma_fitness", float("inf"))
        pilot_c = result_port3.get("pilot_mlshade_fitness", float("inf"))
        nfe_a = result_port3.get("pilot_bipop_nfe", 0)
        nfe_b = result_port3.get("pilot_ddcma_nfe", 0)
        nfe_c = result_port3.get("pilot_mlshade_nfe", 0)

    total_nfe = proj_nfe_used + main_nfe
    elapsed = time.time() - start

    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "Portfolio",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(main_best),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": None,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "projected_condition": float(projected_condition),
        "kappa_threshold": kappa_threshold,
        "condition_triggered": bool(condition_triggered),
        "proj_dim": proj_dim,
        "proj_nfe": proj_nfe_used,
        "selected_algorithm": selected,
        "pilot_budget": pilot_budget,
    }


def run_ddcma_mlshade(bf, func, max_fe, seed, cma_ratio=0.20):
    """DDCMA Phase 1 → mLSHADE-RL Phase 2 in whitened space (P31).

    Uses DDCMA to learn the covariance structure, then runs mLSHADE-RL in
    the whitened y-space where the landscape is more isotropic.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        seed: Random seed.
        cma_ratio: Fraction of budget for DDCMA Phase 1 (0.0-1.0).
    """
    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    display_name = f"DDCMA+mLSH {int(cma_ratio * 100)}%"
    cma_budget = int(max_fe * cma_ratio)
    de_budget = max_fe - cma_budget

    # === Phase 1: DDCMA ===
    tracker_cma = TrackingObjective(func.evaluate, func.f_global)

    from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class
    from pypop7.optimizers.es.es import ES as _ES

    problem = {
        "fitness_function": tracker_cma,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options = {
        "max_function_evaluations": cma_budget,
        "seed_rng": int(seed),
        "sigma": sigma0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    # Subclass to expose internal state
    class ExposedDDCMA(DDCMA_Class):
        def optimize(self, fitness_function=None, args=None):
            fitness = _ES.optimize(self, fitness_function)
            mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y, p_s, p_c, p_c_d, cm, sqrt_eig_va = self.initialize()
            while not self.termination_signal:
                z, cz, x, y = self.iterate(mean, d, sqrt_c, z, cz, x, y, args)
                if self._check_terminations():
                    break
                mean, d, sqrt_c, inv_sqrt_c, cz, p_s, p_c, p_c_d, cm, sqrt_eig_va = self._update_distribution(
                    mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y, p_s, p_c, p_c_d, cm, sqrt_eig_va)
                self._print_verbose_info(fitness, y)
                mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y, p_s, p_c, p_c_d, cm, sqrt_eig_va = self.restart_reinitialize(
                    mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y, p_s, p_c, p_c_d, cm, sqrt_eig_va)
            self.final_d = d
            self.final_sqrt_c = sqrt_c
            self.final_inv_sqrt_c = inv_sqrt_c
            self.final_sigma = self.sigma
            self.final_mean = mean
            results = self._collect(fitness, y, mean)
            return results

    transform_valid = True
    T = np.eye(ndim)
    T_inv = np.eye(ndim)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            optimizer = ExposedDDCMA(problem, options)
            optimizer.optimize()

            # Extract transform
            d = optimizer.final_d
            sigma = optimizer.final_sigma
            inv_sqrt_c = optimizer.final_inv_sqrt_c
            sqrt_c = optimizer.final_sqrt_c

            inv_d = 1.0 / np.maximum(np.abs(d), 1e-20)
            T = (inv_sqrt_c.T * inv_d[np.newaxis, :]) / max(sigma, 1e-20)
            T_inv = max(sigma, 1e-20) * (d[:, np.newaxis] * sqrt_c.T)

            if not (np.all(np.isfinite(T)) and np.all(np.isfinite(T_inv))):
                T = np.eye(ndim)
                T_inv = np.eye(ndim)
                transform_valid = False
        except Exception:
            transform_valid = False

    cma_fitness = tracker_cma.best_fitness
    cma_nfe = tracker_cma.nfe

    # === Phase 2: mLSHADE-RL in whitened space ===
    # Create a wrapped function that maps y-space to x-space
    class WhitenedFunc:
        """Wraps objective to operate in whitened y-space."""
        def __init__(self, original_func, T_inv_mat, T_mat, lb, ub):
            self.original_func = original_func
            self.T_inv = T_inv_mat
            self.lb = lb
            self.ub = ub
            self.ndim = len(lb)
            self.f_global = original_func.f_global
            # Compute y-space bounds from x-space bounds
            x_center = (ub + lb) / 2.0
            x_range = (ub - lb) / 2.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y_extent = np.abs(T_mat) @ x_range
                y_center = T_mat @ x_center
            if np.all(np.isfinite(y_extent)) and np.all(np.isfinite(y_center)):
                self.y_lb = y_center - y_extent * 1.5
                self.y_ub = y_center + y_extent * 1.5
            else:
                # Fallback: wide symmetric bounds
                half = np.max(np.abs(ub - lb)) * 10.0
                self.y_lb = np.full(self.ndim, -half)
                self.y_ub = np.full(self.ndim, half)

        def evaluate(self, y):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                x = self.T_inv @ y
            x = np.clip(x, self.lb, self.ub)
            return self.original_func.evaluate(x)

    wrapped_func = WhitenedFunc(func, T_inv, T, func.lb, func.ub)

    # Create a wrapped BenchmarkFunction for mLSHADE-RL
    class WrappedBF:
        def __init__(self, create_func):
            self.name = bf.name
            self.bbob_id = bf.bbob_id
            self.difficulty_class = bf.difficulty_class
            self.condition_number = getattr(bf, "condition_number", "")
            self.key_difficulty = getattr(bf, "key_difficulty", "")
            self.approx_slowdown_vs_cmaes = getattr(bf, "approx_slowdown_vs_cmaes", "")
            self.create_func = create_func
            self.notes = ""

    wrapped_bf = WrappedBF(create_func=lambda: wrapped_func)

    # Run mLSHADE-RL in whitened space
    de_remaining = max(0, max_fe - cma_nfe)
    if de_remaining > 0:
        result_de = run_mlshade_rl_lite(
            wrapped_bf, wrapped_func, max_fe=de_remaining,
            seed=int(seed) + 3000)
        de_fitness = result_de["best_fitness"]
        de_nfe = result_de["nfe_used"]
    else:
        de_fitness = float("inf")
        de_nfe = 0

    # === Combine results ===
    final_best = min(cma_fitness, de_fitness)
    total_nfe = cma_nfe + de_nfe

    elapsed = time.time() - start
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "Hybrid",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(final_best),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": None,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "cma_fitness": float(cma_fitness),
        "cma_nfe": int(cma_nfe),
        "de_fitness": float(de_fitness),
        "de_nfe": int(de_nfe),
        "cma_ratio": cma_ratio,
        "transform_valid": transform_valid,
    }


def run_heterogeneous_bipop(bf, func, max_fe, seed, schedule="round_robin",
                            max_restarts=9, first_cma=True):
    """Heterogeneous BIPOP with mixed CMA-ES and mLSHADE-RL restarts (P30).

    Instead of only CMA-ES restarts (standard BIPOP), alternates between
    CMA-ES and mLSHADE-RL-lite restarts. Each restart is independent.
    Best-across-all-restarts is the final result.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        seed: Random seed.
        schedule: "round_robin" (CMA,DE,CMA,DE,...), "cma_first" (CMA,CMA,DE,CMA,DE,...),
                  or "de_heavy" (CMA,DE,DE,CMA,DE,DE,...).
        max_restarts: Maximum number of restarts.
        first_cma: If True, first restart is always CMA.
    """
    import cma

    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    display_name = f"HeteroBIPOP {schedule} r{max_restarts}"

    best_fitness = float("inf")
    total_nfe = 0
    restart_types = []
    restart_fitnesses = []
    restart_nfes = []

    for restart_idx in range(max_restarts):
        remaining = max_fe - total_nfe
        if remaining <= 0:
            break

        # Determine restart type based on schedule
        if schedule == "round_robin":
            is_cma = (restart_idx % 2 == 0)
        elif schedule == "cma_first":
            # First 2 are CMA, then alternate
            is_cma = (restart_idx < 2) or (restart_idx % 2 == 0)
        elif schedule == "de_heavy":
            # CMA, DE, DE, CMA, DE, DE, ...
            is_cma = (restart_idx % 3 == 0)
        else:
            is_cma = (restart_idx % 2 == 0)

        # Budget: divide remaining equally among remaining restarts
        restarts_left = max_restarts - restart_idx
        budget = max(100, remaining // restarts_left)

        restart_seed = int(seed) + restart_idx * 1000

        if is_cma:
            # CMA-ES restart (independent, like BIPOP)
            tracker = TrackingObjective(func.evaluate, func.f_global)
            rng = np.random.default_rng(restart_seed)
            x0 = rng.uniform(func.lb, func.ub)

            opts = cma.CMAOptions()
            opts["seed"] = restart_seed
            opts["maxfevals"] = budget
            opts["bounds"] = [func.lb.tolist(), func.ub.tolist()]
            opts["verbose"] = -9
            opts["verb_disp"] = 0
            opts["verb_log"] = 0
            opts["verb_filenameprefix"] = os.devnull
            opts["ftarget"] = func.f_global + _OPTIMUM_TOL

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    cma.fmin2(tracker, x0, sigma0, opts)
                except Exception:
                    pass

            r_fitness = tracker.best_fitness
            r_nfe = tracker.nfe
            restart_types.append("CMA")

        else:
            # mLSHADE-RL-lite restart (independent, fresh pop)
            result_de = run_mlshade_rl_lite(
                bf, func, max_fe=budget, seed=restart_seed)
            r_fitness = result_de["best_fitness"]
            r_nfe = result_de["nfe_used"]
            restart_types.append("DE")

        restart_fitnesses.append(r_fitness)
        restart_nfes.append(r_nfe)
        total_nfe += r_nfe

        if r_fitness < best_fitness:
            best_fitness = r_fitness

        # Early termination if optimum reached
        if best_fitness <= func.f_global + _OPTIMUM_TOL:
            break

    elapsed = time.time() - start
    n_restarts = len(restart_types)

    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "ES",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(best_fitness),
        "nfe_used": int(total_nfe),
        "nfe_at_optimum": None,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "n_restarts": n_restarts,
        "restart_types": restart_types,
        "restart_fitnesses": [float(f) for f in restart_fitnesses],
        "restart_nfes": [int(n) for n in restart_nfes],
        "schedule": schedule,
        "max_restarts": max_restarts,
        "n_cma_restarts": sum(1 for t in restart_types if t == "CMA"),
        "n_de_restarts": sum(1 for t in restart_types if t == "DE"),
    }


def run_ht_ddcma(bf, func, max_fe, seed, ht_prob=0.1, ht_df=3):
    """Run Heavy-Tailed DDCMA (P35): DDCMA with mixture Gaussian + Student-t sampling.

    Subclasses pypop7 DDCMA, overriding iterate() to replace N(0,I) noise with
    a mixture: with probability ht_prob, sample from Student-t(df=ht_df), else
    standard Gaussian. Covariance update equations are unchanged.

    For df>2, t-distribution samples are variance-normalized (divided by
    sqrt(df/(df-2))) so CSA path accumulation remains stable. For df=1 (Cauchy),
    samples are clipped to prevent extreme values from destabilizing CSA.
    """
    from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Base
    from pypop7.optimizers.es import es as _ES

    class HT_DDCMA(DDCMA_Base):
        """DDCMA with heavy-tailed mixture sampling."""

        def __init__(self, problem, options):
            super().__init__(problem, options)
            self._ht_prob = options.get("ht_prob", 0.1)
            self._ht_df = options.get("ht_df", 3)
            # Clip threshold for Cauchy (df=1) to prevent CSA instability
            self._ht_clip = 5.0 * np.sqrt(self.ndim_problem)

        def iterate(self, mean=None, d=None, sqrt_c=None,
                    z=None, cz=None, x=None, y=None, args=None):
            for k in range(self.n_individuals):
                if self._check_terminations():
                    return z, cz, x, y
                if self._ht_prob > 0 and self.rng_optimization.random() < self._ht_prob:
                    # Heavy-tailed sample from Student-t distribution
                    if self._ht_df == 1:
                        # Cauchy: use standard_cauchy + clip
                        z[k] = self.rng_optimization.standard_cauchy(
                            size=(self.ndim_problem,))
                        np.clip(z[k], -self._ht_clip, self._ht_clip, out=z[k])
                    else:
                        z[k] = self.rng_optimization.standard_t(
                            df=self._ht_df, size=(self.ndim_problem,))
                        # Normalize variance to 1 for CSA stability
                        if self._ht_df > 2:
                            z[k] /= np.sqrt(
                                self._ht_df / (self._ht_df - 2))
                else:
                    z[k] = self.rng_optimization.standard_normal(
                        (self.ndim_problem,))
                cz[k] = np.dot(z[k], sqrt_c)
                x[k] = mean + self.sigma * d * cz[k]
                y[k] = self._evaluate_fitness(x[k], args)
            self._n_generations += 1
            return z, cz, x, y

    tracker = TrackingObjective(func.evaluate, func.f_global)

    problem = {
        "fitness_function": tracker,
        "ndim_problem": NDIM,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options = {
        "max_function_evaluations": max_fe,
        "seed_rng": seed,
        "sigma": (func.ub[0] - func.lb[0]) / 4.0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
        "ht_prob": ht_prob,
        "ht_df": ht_df,
    }

    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimizer = HT_DDCMA(problem, options)
        results = optimizer.optimize()
    elapsed = time.time() - start

    display = f"HT-DDCMA p{ht_prob} df{ht_df}"
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "pypop7",
        "algorithm": display,
        "pop_size": int(getattr(optimizer, "n_individuals", -1)),
        "best_fitness": float(results["best_so_far_y"]),
        "nfe_used": int(results["n_function_evaluations"]),
        "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "ht_prob": ht_prob,
        "ht_df": ht_df,
        "status": "OK",
    }


def run_sr_ddcma(bf, func, max_fe, seed, buffer_k=5, weight_clip=10.0,
                 reuse_factor=0.5):
    """Run Sample-Reuse DDCMA (P36): supplementary covariance update from past gens.

    After each generation, stores (x, y, distribution params) in a buffer.
    After the standard DDCMA covariance update, applies a supplementary
    rank-mu-like update to the correlation accumulation matrix (cm) using
    importance-weighted past samples.  This increases effective data for metric
    learning per NFE without additional function evaluations.

    Args:
        buffer_k: Number of past generations to keep for reuse (0 = standard DDCMA).
        weight_clip: Maximum importance weight (clipped in log-space).
        reuse_factor: Fraction of c_w learning rate to use for reuse update.
    """
    from collections import deque
    from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Base
    from pypop7.optimizers.es.es import ES as ES_Base

    class SR_DDCMA(DDCMA_Base):
        def __init__(self, problem, options):
            super().__init__(problem, options)
            self._sr_buffer_k = options.get("buffer_k", 5)
            self._sr_weight_clip = options.get("weight_clip", 10.0)
            self._sr_reuse_factor = options.get("reuse_factor", 0.5)
            self._sr_buffer = deque(maxlen=self._sr_buffer_k + 1)
            self._sr_n_reuse_updates = 0

        def optimize(self, fitness_function=None, args=None):
            fitness = ES_Base.optimize(self, fitness_function)
            mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y, \
                p_s, p_c, p_c_d, cm, sqrt_eig_va = self.initialize()
            while not self.termination_signal:
                z, cz, x, y = self.iterate(
                    mean, d, sqrt_c, z, cz, x, y, args)
                if self._check_terminations():
                    break
                # Store pre-update state for sample reuse
                if self._sr_buffer_k > 0:
                    self._sr_buffer.append({
                        'x': x.copy(), 'y': y.copy(),
                        'd': d.copy(), 'sigma': float(self.sigma),
                        'mean': mean.copy(),
                        'inv_sqrt_c': inv_sqrt_c.copy(),
                    })
                # Standard DDCMA update
                mean, d, sqrt_c, inv_sqrt_c, cz, p_s, p_c, p_c_d, \
                    cm, sqrt_eig_va = self._update_distribution(
                        mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y,
                        p_s, p_c, p_c_d, cm, sqrt_eig_va)
                # Supplementary sample-reuse update to cm
                if self._sr_buffer_k > 0 and len(self._sr_buffer) >= 2:
                    cm = self._apply_reuse_update(
                        cm, d, self.sigma, mean, inv_sqrt_c)
                self._print_verbose_info(fitness, y)
                mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y, \
                    p_s, p_c, p_c_d, cm, sqrt_eig_va = \
                    self.restart_reinitialize(
                        mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y,
                        p_s, p_c, p_c_d, cm, sqrt_eig_va)
            results = self._collect(fitness, y, mean)
            results['sr_n_reuse_updates'] = self._sr_n_reuse_updates
            return results

        def _apply_reuse_update(self, cm, d_curr, sigma_curr,
                                mean_curr, inv_sqrt_c_curr):
            """Apply supplementary covariance update from buffered past samples."""
            reuse_lr = self.c_w * self._sr_reuse_factor
            n = self.ndim_problem
            mu = int(np.sum(self._w > 0))
            log_clip = np.log(max(self._sr_weight_clip, 1.01))

            # Process all past generations (skip last entry = current gen)
            past_entries = list(self._sr_buffer)[:-1]
            for buf in past_entries:
                past_x, past_y = buf['x'], buf['y']
                past_d, past_sigma = buf['d'], buf['sigma']
                past_mean = buf['mean']
                past_inv_sqrt_c = buf['inv_sqrt_c']

                # Select top-mu past samples by original fitness
                order = np.argsort(past_y)[:mu]

                total_w_is = 0.0
                z_contrib = np.zeros((n, n))

                for idx in order:
                    # Transform past x to current z-frame
                    dx_curr = (past_x[idx] - mean_curr) / (
                        sigma_curr * d_curr + 1e-300)
                    z_curr = np.dot(dx_curr, inv_sqrt_c_curr)
                    z_norm_curr = np.sum(z_curr ** 2)

                    # Compute z under old distribution for IS weight
                    dx_old = (past_x[idx] - past_mean) / (
                        past_sigma * past_d + 1e-300)
                    z_old = np.dot(dx_old, past_inv_sqrt_c)
                    z_norm_old = np.sum(z_old ** 2)

                    # IS weight in log-space (diagonal approximation)
                    log_det = np.sum(
                        np.log(np.abs(past_d) + 1e-300)
                        - np.log(np.abs(d_curr) + 1e-300))
                    log_det += n * np.log(
                        max(past_sigma, 1e-300)
                        / max(sigma_curr, 1e-300))
                    log_w = log_det - 0.5 * (z_norm_curr - z_norm_old)
                    w_is = np.exp(np.clip(log_w, -log_clip, log_clip))

                    # Skip if z_curr is extreme (would destabilize cm)
                    if z_norm_curr > 4.0 * n:
                        continue

                    total_w_is += w_is
                    z_contrib += w_is * np.outer(z_curr, z_curr)

                # Normalize and add to cm accumulator
                if total_w_is > 1e-10:
                    cm += reuse_lr * (
                        z_contrib / total_w_is - np.eye(n))
                    self._sr_n_reuse_updates += 1

            return cm

        def restart_reinitialize(self, mean=None, d=None, sqrt_c=None,
                                 inv_sqrt_c=None, z=None, cz=None,
                                 x=None, y=None, p_s=None, p_c=None,
                                 p_c_d=None, cm=None, sqrt_eig_va=None):
            old_mean = mean
            result = super().restart_reinitialize(
                mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y,
                p_s, p_c, p_c_d, cm, sqrt_eig_va)
            # Clear buffer on restart (old samples are from different basin)
            if result[0] is not old_mean:
                self._sr_buffer.clear()
            return result

    tracker = TrackingObjective(func.evaluate, func.f_global)
    problem = {
        "fitness_function": tracker,
        "ndim_problem": NDIM,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options = {
        "max_function_evaluations": max_fe,
        "seed_rng": seed,
        "sigma": (func.ub[0] - func.lb[0]) / 4.0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
        "buffer_k": buffer_k,
        "weight_clip": weight_clip,
        "reuse_factor": reuse_factor,
    }
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimizer = SR_DDCMA(problem, options)
        results = optimizer.optimize()
    elapsed = time.time() - start

    display = f"SR-DDCMA K{buffer_k} clip{int(weight_clip)}"
    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "pypop7",
        "algorithm": display,
        "pop_size": int(getattr(optimizer, "n_individuals", -1)),
        "best_fitness": float(results["best_so_far_y"]),
        "nfe_used": int(results["n_function_evaluations"]),
        "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "buffer_k": buffer_k,
        "weight_clip": weight_clip,
        "sr_reuse_updates": int(results.get("sr_n_reuse_updates", 0)),
        "status": "OK",
    }


def _differential_grouping(func_eval, lb, ub, ndim, rng, epsilon_rel=1e-6):
    """Discover variable interaction structure via differential grouping.

    For each pair (i, j), test whether perturbing both variables together
    changes the fitness differently than the sum of individual perturbations.
    If so, variables i and j interact and are placed in the same group.

    Returns (groups, nfe) where groups is a list of numpy arrays of variable
    indices, and nfe is the number of function evaluations used.
    """
    delta = (ub - lb) * 0.01  # 1% of range

    # Base point: center of domain
    p1 = (lb + ub) / 2.0
    f_p1 = func_eval(p1)
    nfe = 1

    # Compute f(p1 + delta*e_i) for all i
    f_perturbed = np.zeros(ndim)
    for i in range(ndim):
        p2 = p1.copy()
        p2[i] += delta[i]
        p2[i] = min(p2[i], ub[i])
        f_perturbed[i] = func_eval(p2)
        nfe += 1

    # Adaptive epsilon based on function scale
    epsilon = max(abs(f_p1) * epsilon_rel, 1e-12)

    # Union-find for grouping interacting variables
    parent = list(range(ndim))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    # Test all pairs
    for i in range(ndim):
        p2 = p1.copy()
        p2[i] += delta[i]
        p2[i] = min(p2[i], ub[i])
        for j in range(i + 1, ndim):
            p3 = p2.copy()
            p3[j] += delta[j]
            p3[j] = min(p3[j], ub[j])
            f_both = func_eval(p3)
            nfe += 1

            # Interaction test: non-zero cross-derivative
            delta_ij = abs(f_both - f_perturbed[i] - f_perturbed[j] + f_p1)
            if delta_ij > epsilon:
                union(i, j)

    # Extract groups from union-find
    groups_dict = {}
    for i in range(ndim):
        root = find(i)
        if root not in groups_dict:
            groups_dict[root] = []
        groups_dict[root].append(i)

    groups = [np.array(g) for g in groups_dict.values()]
    return groups, nfe


def run_cc_ddcma(bf, func, max_fe, seed, group_size=10, n_cycles=15,
                 variant="random"):
    """Cooperative Coevolution with DDCMA sub-solvers.

    Decomposes the problem into variable groups and optimizes each group
    independently with DDCMA while fixing other variables to their
    best-known values (context vector).

    Variants:
        "random": Random partition reshuffled each cycle.
        "dg": Differential Grouping discovers interaction structure once,
              then uses fixed data-driven groups for all cycles.
    """
    from pypop7.optimizers.es.ddcma import DDCMA

    rng = np.random.default_rng(seed)
    ndim = func.ndim
    lb, ub = func.lb.copy(), func.ub.copy()

    t0 = time.time()
    total_nfe = 0

    # Initialize context vector (random point in domain)
    context = rng.uniform(lb, ub)
    best_fitness = func.evaluate(context)
    best_solution = context.copy()
    total_nfe += 1

    # Determine groups for DG variant (done once upfront)
    dg_groups = None
    n_groups_found = 0
    if variant == "dg":
        dg_groups, dg_nfe = _differential_grouping(
            func.evaluate, lb, ub, ndim, rng,
        )
        total_nfe += dg_nfe
        n_groups_found = len(dg_groups)

    # Budget allocation
    remaining_budget = max_fe - total_nfe
    budget_per_cycle = remaining_budget // max(n_cycles, 1)

    for cycle in range(n_cycles):
        if total_nfe >= max_fe:
            break

        # Create groups for this cycle
        if variant == "random":
            perm = rng.permutation(ndim)
            n_grp = (ndim + group_size - 1) // group_size
            groups = []
            for i in range(n_grp):
                start = i * group_size
                end = min(start + group_size, ndim)
                groups.append(perm[start:end])
        else:
            groups = dg_groups

        n_grp = len(groups)
        budget_per_group = max(budget_per_cycle // n_grp, 50)

        for group in groups:
            if total_nfe >= max_fe:
                break

            g = len(group)
            sub_budget = min(budget_per_group, max_fe - total_nfe)
            if sub_budget < 20:
                break

            # Create sub-problem bounds
            sub_lb = lb[group]
            sub_ub = ub[group]

            # Freeze context for this sub-optimization
            frozen_ctx = context.copy()
            nfe_counter = [0]

            def sub_func(x_sub, _g=group, _ctx=frozen_ctx, _c=nfe_counter):
                x_full = _ctx.copy()
                x_full[_g] = x_sub
                _c[0] += 1
                return func.evaluate(x_full)

            problem = {
                "fitness_function": sub_func,
                "ndim_problem": g,
                "lower_boundary": sub_lb,
                "upper_boundary": sub_ub,
            }
            options = {
                "max_function_evaluations": sub_budget,
                "seed_rng": int(rng.integers(0, 2**31)),
                "x": context[group].copy(),
                "sigma": 0.5 * (sub_ub[0] - sub_lb[0]),
                "saving_fitness": False,
                "verbose": False,
            }

            try:
                ddcma = DDCMA(problem, options)
                results = ddcma.optimize()

                sub_nfe = results.get("n_function_evaluations", nfe_counter[0])
                total_nfe += sub_nfe

                # Update context with best solution from sub-DDCMA
                sub_best_x = results.get("best_so_far_x", None)
                sub_best_y = results.get("best_so_far_y", float("inf"))

                if sub_best_x is not None and np.all(np.isfinite(sub_best_x)):
                    context[group] = sub_best_x
                    # Evaluate full solution to track best
                    full_fitness = func.evaluate(context)
                    total_nfe += 1
                    if full_fitness < best_fitness:
                        best_fitness = full_fitness
                        best_solution = context.copy()
            except Exception:
                total_nfe += nfe_counter[0]
                continue

    elapsed = time.time() - t0

    effective_n_groups = n_groups_found if variant == "dg" else (
        (ndim + group_size - 1) // group_size
    )

    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "CC-DDCMA",
        "algorithm": (
            f"CC-DDCMA RG g{group_size}"
            if variant == "random"
            else "CC-DDCMA DG"
        ),
        "best_fitness": float(best_fitness),
        "nfe_used": total_nfe,
        "nfe_at_optimum": 0,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": ndim,
        "group_size": group_size if variant == "random" else 0,
        "n_cycles": n_cycles,
        "variant": variant,
        "n_groups": effective_n_groups,
        "pop_size": 0,
        "status": "OK",
    }


class TabuDDCMA:
    """P46: DDCMA with taboo-restart — avoids revisiting converged basins.

    This is a wrapper (not subclass) that runs DDCMA in a manual restart loop,
    maintaining a taboo archive of converged solutions. When restarting, the new
    mean is rejected if too close to any archived solution, ensuring restarts
    explore new regions.

    Attributes:
        _taboo_archive: List of (solution, fitness) pairs from previous runs.
        _coverage: Minimum distance (as fraction of search range) from taboo points.
        _inherit: Whether to warm-start metric from best previous run.
    """

    def __init__(self, problem, options, coverage=0.1, inherit=False, inherit_alpha=0.3):
        self.problem = problem
        self.options = options
        self._coverage = coverage
        self._inherit = inherit
        self._inherit_alpha = inherit_alpha
        self._taboo_archive = []
        self._n_restart = 0
        self.best_so_far_y = float("inf")
        self.best_so_far_x = None
        self._best_d = None
        self._best_sqrt_c = None

        # Extract bounds and ndim
        self._ndim = problem["ndim_problem"]
        self._lb = np.array(problem["lower_boundary"])
        self._ub = np.array(problem["upper_boundary"])
        self._range = self._ub - self._lb
        self._rng = np.random.default_rng(options.get("seed_rng", 42))

    def _repulsion_sample(self, max_attempts=200):
        """Sample a new mean that avoids taboo archive points.

        Returns the point farthest from all taboo points if all attempts fail.
        """
        if not self._taboo_archive:
            return self._rng.uniform(self._lb, self._ub)

        taboo_points = np.array([t[0] for t in self._taboo_archive])
        # Normalize to [0, 1] for distance computation
        taboo_norm = (taboo_points - self._lb) / self._range

        best_candidate = None
        best_min_dist = -1.0

        for _ in range(max_attempts):
            candidate = self._rng.uniform(self._lb, self._ub)
            cand_norm = (candidate - self._lb) / self._range

            # Minimum distance to any taboo point (L2 in normalized space)
            dists = np.sqrt(np.sum((taboo_norm - cand_norm) ** 2, axis=1))
            min_dist = np.min(dists)

            if min_dist >= self._coverage * np.sqrt(self._ndim):
                return candidate

            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_candidate = candidate

        return best_candidate

    def optimize(self):
        """Run DDCMA with taboo-restart loop."""
        from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class

        max_fe = self.options["max_function_evaluations"]
        total_nfe = 0
        sigma_init = self.options.get("sigma", 1.0)

        while total_nfe < max_fe:
            remaining = max_fe - total_nfe

            # Choose restart mean
            if self._n_restart == 0:
                # First run: use provided mean or random
                mean = self.options.get("mean", None)
                if mean is None:
                    mean = self._rng.uniform(self._lb, self._ub)
            else:
                mean = self._repulsion_sample()

            run_options = dict(self.options)
            run_options["max_function_evaluations"] = remaining
            run_options["mean"] = mean
            run_options["sigma"] = sigma_init
            # Disable internal restarts — we handle restarts externally
            run_options["is_restart"] = False

            # Population size doubling on restart (like DDCMA's built-in)
            if self._n_restart > 0:
                base_pop = run_options.get("n_individuals", 4 + int(3 * np.log(self._ndim)))
                run_options["n_individuals"] = base_pop * (2 ** min(self._n_restart, 4))

            # Metric inheritance from best previous run
            # (not directly supported by pypop7 — would need to modify state after init)
            # For now, inheritance is a no-op (future: save/restore d and sqrt_c)

            run_problem = dict(self.problem)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ddcma = DDCMA_Class(run_problem, run_options)
                    results = ddcma.optimize()
                except Exception:
                    break

            run_nfe = results.get("n_function_evaluations", 0)
            run_best_y = results.get("best_so_far_y", float("inf"))
            run_best_x = results.get("best_so_far_x", None)

            total_nfe += run_nfe

            # Update global best
            if run_best_y < self.best_so_far_y:
                self.best_so_far_y = run_best_y
                self.best_so_far_x = run_best_x

            # Archive the converged solution
            if run_best_x is not None:
                self._taboo_archive.append((np.copy(run_best_x), run_best_y))

            self._n_restart += 1

            # Stop if optimum found
            ft = self.options.get("fitness_threshold", None)
            if ft is not None and self.best_so_far_y <= ft:
                break

            # Only restart if the run actually converged (used significant budget)
            if run_nfe < 100:
                break  # Prevent infinite restart loop with zero progress


class BipopDDCMA:
    """P47: DDCMA with BIPOP-style restart scheduling.

    Alternates between large-population restarts (doubling pop for global
    exploration) and small-population restarts (default pop, random sigma
    for local exploitation). Budget is balanced between the two regimes.

    This mimics pycma's BIPOP strategy but applied to DDCMA.
    """

    def __init__(self, problem, options):
        self.problem = problem
        self.options = options
        self._ndim = problem["ndim_problem"]
        self._lb = np.array(problem["lower_boundary"])
        self._ub = np.array(problem["upper_boundary"])
        self._rng = np.random.default_rng(options.get("seed_rng", 42))

        self.best_so_far_y = float("inf")
        self.best_so_far_x = None
        self._n_restart = 0
        self._n_large_restarts = 0
        self._n_small_restarts = 0
        self._large_nfe = 0
        self._small_nfe = 0

        self._default_pop = 4 + int(3 * np.log(self._ndim))
        self._sigma_init = options.get("sigma", 1.0)

    def optimize(self):
        """Run BIPOP-DDCMA restart loop."""
        from pypop7.optimizers.es.ddcma import DDCMA as DDCMA_Class

        max_fe = self.options["max_function_evaluations"]
        total_nfe = 0
        large_pop = self._default_pop

        while total_nfe < max_fe:
            remaining = max_fe - total_nfe

            # Choose restart type: large vs small
            # First run is always default (counted as "large" run 0)
            if self._n_restart == 0:
                run_type = "large"
            elif self._large_nfe <= self._small_nfe:
                run_type = "large"
            else:
                run_type = "small"

            # Configure population and sigma
            if run_type == "large":
                if self._n_large_restarts > 0:
                    large_pop = min(large_pop * 2, self._default_pop * 32)
                pop_size = large_pop
                sigma = self._sigma_init
            else:
                pop_size = self._default_pop
                # Random sigma between sigma_init/10 and sigma_init*2
                sigma = self._sigma_init * (10 ** (2 * self._rng.random() - 1))

            # Random starting mean
            mean = self._rng.uniform(self._lb, self._ub)

            run_options = dict(self.options)
            run_options["max_function_evaluations"] = remaining
            run_options["mean"] = mean
            run_options["sigma"] = sigma
            run_options["n_individuals"] = pop_size
            run_options["is_restart"] = False  # We handle restarts

            run_problem = dict(self.problem)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ddcma = DDCMA_Class(run_problem, run_options)
                    results = ddcma.optimize()
                except Exception:
                    break

            run_nfe = results.get("n_function_evaluations", 0)
            run_best_y = results.get("best_so_far_y", float("inf"))
            run_best_x = results.get("best_so_far_x", None)

            total_nfe += run_nfe

            # Track NFE by type
            if run_type == "large":
                self._large_nfe += run_nfe
                self._n_large_restarts += 1
            else:
                self._small_nfe += run_nfe
                self._n_small_restarts += 1

            # Update global best
            if run_best_y < self.best_so_far_y:
                self.best_so_far_y = run_best_y
                self.best_so_far_x = run_best_x

            self._n_restart += 1

            # Stop if optimum found
            ft = self.options.get("fitness_threshold", None)
            if ft is not None and self.best_so_far_y <= ft:
                break

            # Prevent infinite loop
            if run_nfe < 100:
                break


def run_bipop_ddcma(bf, func, max_fe, seed):
    """Run BIPOP-DDCMA (P47).

    DDCMA with BIPOP-style population scheduling: alternates between
    large-population restarts for global exploration and small-population
    restarts for local exploitation.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Maximum function evaluations.
        seed: Random seed.
    """
    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    tracker = TrackingObjective(func.evaluate, func.f_global)

    problem = {
        "fitness_function": tracker,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options = {
        "max_function_evaluations": max_fe,
        "seed_rng": int(seed),
        "sigma": sigma0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            bipop = BipopDDCMA(problem, options)
            bipop.optimize()
        except Exception:
            pass

    elapsed = time.time() - start

    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "pypop7",
        "algorithm": "BIPOP-DDCMA",
        "pop_size": -1,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": int(tracker.nfe),
        "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "n_restarts": bipop._n_restart,
        "n_large_restarts": bipop._n_large_restarts,
        "n_small_restarts": bipop._n_small_restarts,
        "large_nfe": bipop._large_nfe,
        "small_nfe": bipop._small_nfe,
    }


def run_tabu_ddcma(bf, func, max_fe, seed, coverage=0.1, inherit=False):
    """Run Tabu-Restart DDCMA (P46).

    DDCMA with taboo archive — when restarting, new starting means are
    sampled to avoid previously converged basins, reducing redundant restarts.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Maximum function evaluations.
        seed: Random seed.
        coverage: Minimum normalized distance from taboo points (0-1).
        inherit: Whether to warm-start metric from best previous run.
    """
    ndim = func.ndim if hasattr(func, "ndim") else len(func.lb)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    tracker = TrackingObjective(func.evaluate, func.f_global)

    problem = {
        "fitness_function": tracker,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options = {
        "max_function_evaluations": max_fe,
        "seed_rng": int(seed),
        "sigma": sigma0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tabu = TabuDDCMA(problem, options, coverage=coverage, inherit=inherit)
            tabu.optimize()
        except Exception:
            pass

    elapsed = time.time() - start
    display_name = f"TabuDDCMA c{coverage}"

    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "pypop7",
        "algorithm": display_name,
        "pop_size": -1,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": int(tracker.nfe),
        "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
        "coverage": coverage,
        "inherit": inherit,
        "n_restarts": tabu._n_restart,
        "taboo_archive_size": len(tabu._taboo_archive),
    }


def run_pypop7(bf, func, algo_name, max_fe, seed):
    """Run a pypop7 algorithm (DDCMA, XNES, SNES, MMES, LMCMA) and return result dict."""
    _pypop7_classes = {
        "DDCMA": ("pypop7.optimizers.es.ddcma", "DDCMA"),
        "XNES": ("pypop7.optimizers.nes.xnes", "XNES"),
        "SNES": ("pypop7.optimizers.nes.snes", "SNES"),
        "MMES": ("pypop7.optimizers.es.mmes", "MMES"),
        "LMCMA": ("pypop7.optimizers.es.lmcma", "LMCMA"),
    }
    module_path, class_name = _pypop7_classes[algo_name]
    mod = __import__(module_path, fromlist=[class_name])
    AlgoClass = getattr(mod, class_name)

    ndim = len(func.lb)
    tracker = TrackingObjective(func.evaluate, func.f_global)

    problem = {
        "fitness_function": tracker,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options = {
        "max_function_evaluations": max_fe,
        "seed_rng": seed,
        "sigma": (func.ub[0] - func.lb[0]) / 4.0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimizer = AlgoClass(problem, options)
        results = optimizer.optimize()
    elapsed = time.time() - start

    return {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": "pypop7",
        "algorithm": algo_name,
        "pop_size": int(getattr(optimizer, "n_individuals", -1)),
        "best_fitness": float(results["best_so_far_y"]),
        "nfe_used": int(results["n_function_evaluations"]),
        "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": ndim,
        "status": "OK",
    }


def run_ddcma_pso(bf, func, max_fe, seed, cma_ratio, pop_size=100, ci=0.5, cf=0.1):
    """Phase 1: pypop7 DDCMA for metric learning. Phase 2: HPSO-TVAC in whitened space.

    Uses the same HPSO-TVAC PSO as CMAPreconditionedPSO but with pypop7's DDCMA
    (diagonal-decoding CMA-ES) for Phase 1 covariance learning.

    DDCMA sampling: x = mean + sigma * d * (z @ sqrt_c)
    Whitening transform: T = inv_sqrt_c.T @ diag(1/d) / sigma
    """
    from pypop7.optimizers.es.ddcma import DDCMA
    from pypop7.optimizers.es import ES as _ES

    ndim = NDIM
    cma_fe = int(cma_ratio * max_fe)

    tracker = TrackingObjective(func.evaluate, func.f_global, stop_on_optimum=True)

    # --- Phase 1: DDCMA metric learning ---
    problem = {
        "fitness_function": tracker,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options = {
        "max_function_evaluations": cma_fe,
        "seed_rng": seed,
        "sigma": (func.ub[0] - func.lb[0]) / 4.0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    # Subclass DDCMA to expose the decomposition after optimization
    class ExposedDDCMA(DDCMA):
        def optimize(self, fitness_function=None, args=None):
            fitness = _ES.optimize(self, fitness_function)
            mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y, p_s, p_c, p_c_d, cm, sqrt_eig_va = self.initialize()
            while not self.termination_signal:
                z, cz, x, y = self.iterate(mean, d, sqrt_c, z, cz, x, y, args)
                if self._check_terminations():
                    break
                mean, d, sqrt_c, inv_sqrt_c, cz, p_s, p_c, p_c_d, cm, sqrt_eig_va = self._update_distribution(
                    mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y, p_s, p_c, p_c_d, cm, sqrt_eig_va)
                self._print_verbose_info(fitness, y)
                mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y, p_s, p_c, p_c_d, cm, sqrt_eig_va = self.restart_reinitialize(
                    mean, d, sqrt_c, inv_sqrt_c, z, cz, x, y, p_s, p_c, p_c_d, cm, sqrt_eig_va)
            # Store decomposition for whitening transform extraction
            self.final_d = d
            self.final_sqrt_c = sqrt_c
            self.final_inv_sqrt_c = inv_sqrt_c
            self.final_sigma = self.sigma
            self.final_mean = mean
            results = self._collect(fitness, y, mean)
            return results

    start = time.time()

    try:
        optimizer = ExposedDDCMA(problem, options)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = optimizer.optimize()
    except OptimumReached:
        elapsed = time.time() - start
        return {
            "function": bf.name, "bbob_id": bf.bbob_id,
            "difficulty_class": bf.difficulty_class, "family": "Hybrid",
            "algorithm": "ddCMA+PSO", "pop_size": pop_size,
            "best_fitness": float(tracker.best_fitness),
            "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
            "time_seconds": round(elapsed, 2), "max_fe": max_fe,
            "ndim": NDIM, "status": "OK",
        }

    # --- Build whitening transform from DDCMA decomposition ---
    # DDCMA samples: x = mean + sigma * d * (z @ sqrt_c)
    # Matrix form: x = mean + sigma * diag(d) @ sqrt_c.T @ z
    # So A = sigma * diag(d) @ sqrt_c.T  (sqrt of covariance)
    # T = A^{-1} = inv_sqrt_c.T @ diag(1/d) / sigma
    # T_inv = sigma * diag(d) @ sqrt_c.T
    d = optimizer.final_d
    sigma = optimizer.final_sigma
    inv_sqrt_c = optimizer.final_inv_sqrt_c
    sqrt_c = optimizer.final_sqrt_c

    inv_d = 1.0 / np.maximum(np.abs(d), 1e-20)
    T = (inv_sqrt_c.T * inv_d[np.newaxis, :]) / max(sigma, 1e-20)
    T_inv = max(sigma, 1e-20) * (d[:, np.newaxis] * sqrt_c.T)

    if not (np.all(np.isfinite(T)) and np.all(np.isfinite(T_inv))):
        T = np.eye(ndim)
        T_inv = np.eye(ndim)

    # Velocity bounds in y-space
    x_range = func.ub - func.lb
    v_max_y = 0.5 * np.abs(T) @ x_range
    v_max_y = np.maximum(v_max_y, 1e-10)

    # --- Phase 2: HPSO-TVAC in whitened space ---
    rng = np.random.default_rng(seed + 7777)

    # Initialize population by sampling from DDCMA's learned distribution
    # x = mean + sigma * d * (z @ sqrt_c), where z ~ N(0, I)
    mean = optimizer.final_mean
    x_pop = np.empty((pop_size, ndim))
    for i in range(pop_size):
        z = rng.standard_normal(ndim)
        x_pop[i] = mean + sigma * d * (z @ sqrt_c)
        x_pop[i] = np.clip(x_pop[i], func.lb, func.ub)
    fit_pop = np.full(pop_size, np.inf)
    for i in range(pop_size):
        try:
            fit_pop[i] = tracker(x_pop[i])
        except OptimumReached:
            elapsed = time.time() - start
            return {
                "function": bf.name, "bbob_id": bf.bbob_id,
                "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                "algorithm": "ddCMA+PSO", "pop_size": pop_size,
                "best_fitness": float(tracker.best_fitness),
                "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
                "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                "ndim": NDIM, "status": "OK",
            }

    y_pop = np.array([T @ x for x in x_pop])
    vel_pop = np.array([rng.uniform(-0.1, 0.1, ndim) * v_max_y for _ in range(pop_size)])
    pbest_x = x_pop.copy()
    pbest_y = y_pop.copy()
    pbest_fit = fit_pop.copy()

    # Global best (including DDCMA's best)
    g_best_fit = float("inf")
    g_best_x = None
    g_best_y = None

    best_pop_idx = np.argmin(fit_pop)
    if fit_pop[best_pop_idx] < g_best_fit:
        g_best_fit = fit_pop[best_pop_idx]
        g_best_x = x_pop[best_pop_idx].copy()
        g_best_y = y_pop[best_pop_idx].copy()

    if tracker.best_fitness < g_best_fit:
        g_best_fit = tracker.best_fitness
        g_best_x = optimizer.best_so_far_x.copy()
        g_best_y = T @ g_best_x

    # HPSO-TVAC loop
    remaining_fe = max_fe - tracker.nfe
    pso_epochs = max(1, remaining_fe // pop_size)
    finished = False

    for epoch in range(pso_epochs):
        if tracker.nfe >= max_fe or finished:
            break

        t_ratio = epoch / max(1, pso_epochs)
        c_it = ((cf - ci) * t_ratio) + ci

        for idx in range(pop_size):
            if tracker.nfe >= max_fe:
                break

            y_i = y_pop[idx]
            y_pbest = pbest_y[idx]

            # HPSO-TVAC stochastic acceleration coefficients
            idx_k = rng.integers(0, pop_size)
            w = rng.normal()
            while np.abs(w - 1.0) < 0.01:
                w = rng.normal()
            c1_it = np.abs(w) ** (c_it * w)
            c2_it = np.abs(1 - w) ** (c_it / (1 - w))

            y_k_pbest = pbest_y[idx_k]
            r1 = rng.uniform(0, 1, ndim)
            r2 = rng.uniform(0, 1, ndim)

            # Velocity update (no inertia, same as CMAPreconditionedPSO)
            v_new = (
                c1_it * r1 * (y_pbest - y_i)
                + c2_it * r2 * (g_best_y + y_k_pbest - 2 * y_i)
            )
            v_new = np.where(
                v_new == 0,
                np.sign(0.5 - rng.uniform()) * rng.uniform() * v_max_y,
                v_new,
            )
            v_new = np.clip(v_new, -v_max_y, v_max_y)

            # Position update in y-space, transform back to x-space
            y_new = y_i + v_new
            x_new = T_inv @ y_new
            x_new = np.clip(x_new, func.lb, func.ub)

            try:
                fit_new = tracker(x_new)
            except OptimumReached:
                finished = True
                break

            vel_pop[idx] = v_new
            if fit_new < fit_pop[idx]:
                x_pop[idx] = x_new
                y_pop[idx] = y_new
                fit_pop[idx] = fit_new
            if fit_new < pbest_fit[idx]:
                pbest_x[idx] = x_new.copy()
                pbest_y[idx] = y_new.copy()
                pbest_fit[idx] = fit_new
            if fit_new < g_best_fit:
                g_best_x = x_new.copy()
                g_best_y = y_new.copy()
                g_best_fit = fit_new

    elapsed = time.time() - start
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "Hybrid",
        "algorithm": "ddCMA+PSO", "pop_size": pop_size,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
    }


def run_capfirst_pycma_pso(bf, func, max_fe, seed, cma_ratio, pop_size=100, ci=0.5, cf=0.1):
    """Phase 1: pycma CMA-ES WITHOUT BoundTransform. Phase 2: HPSO-TVAC in whitened space.

    P19 variant: No bounds transform (preserves covariance coordinate frame),
    strict NFE-based budget cap, full phase telemetry.

    Solutions are clipped to bounds before evaluation rather than using pycma's
    internal BoundTransform, which distorts the covariance matrix.
    """
    import cma

    ndim = NDIM
    cma_fe = int(cma_ratio * max_fe)

    tracker = TrackingObjective(func.evaluate, func.f_global, stop_on_optimum=True)

    # --- Phase 1: pycma CMA-ES without BoundTransform ---
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(func.lb, func.ub)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0

    opts = cma.CMAOptions()
    opts["seed"] = seed
    opts["maxfevals"] = cma_fe
    # NO opts["bounds"] — this is the key difference from standard pycma runs.
    # Solutions are clipped before evaluation to preserve the covariance coordinate frame.
    opts["verbose"] = -9
    opts["verb_disp"] = 0
    opts["verb_log"] = 0
    opts["verb_filenameprefix"] = os.devnull
    opts["ftarget"] = func.f_global + _OPTIMUM_TOL

    start = time.time()

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
            while not es.stop():
                solutions = es.ask()
                fitnesses = []
                for s in solutions:
                    # Clip to bounds (no BoundTransform distortion)
                    s_clipped = np.clip(s, func.lb, func.ub)
                    try:
                        fitnesses.append(tracker(s_clipped))
                    except OptimumReached:
                        elapsed = time.time() - start
                        return {
                            "function": bf.name, "bbob_id": bf.bbob_id,
                            "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                            "algorithm": "CapFirstPycma", "pop_size": pop_size,
                            "best_fitness": float(tracker.best_fitness),
                            "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
                            "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                            "ndim": NDIM, "status": "OK",
                            "nfe_phase1": int(tracker.nfe), "nfe_phase2": 0,
                            "best_end_phase1": float(tracker.best_fitness),
                            "phase2_improved": False, "phase2_improvement": 0.0,
                        }
                es.tell(solutions, fitnesses)
    except OptimumReached:
        elapsed = time.time() - start
        return {
            "function": bf.name, "bbob_id": bf.bbob_id,
            "difficulty_class": bf.difficulty_class, "family": "Hybrid",
            "algorithm": "CapFirstPycma", "pop_size": pop_size,
            "best_fitness": float(tracker.best_fitness),
            "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
            "time_seconds": round(elapsed, 2), "max_fe": max_fe,
            "ndim": NDIM, "status": "OK",
            "nfe_phase1": int(tracker.nfe), "nfe_phase2": 0,
            "best_end_phase1": float(tracker.best_fitness),
            "phase2_improved": False, "phase2_improvement": 0.0,
        }

    # Record Phase 1 telemetry
    nfe_phase1 = tracker.nfe
    best_end_phase1 = tracker.best_fitness

    # --- Build whitening transform from pycma eigendecomposition ---
    B = es.sm.B   # eigenvectors (columns)
    D = es.sm.D   # sqrt of eigenvalues
    sigma = es.sigma

    D_clamped = np.clip(D, 1e-100, 1e100)
    sigma_safe = max(sigma, 1e-20)
    inv_D = 1.0 / D_clamped
    T = (B.T * inv_D[:, np.newaxis]) / sigma_safe       # diag(1/D) @ B.T / sigma
    T_inv = sigma_safe * (B * D_clamped[np.newaxis, :])  # sigma * B @ diag(D)

    if not (np.all(np.isfinite(T)) and np.all(np.isfinite(T_inv))):
        T = np.eye(ndim)
        T_inv = np.eye(ndim)

    # Velocity bounds in y-space
    x_range = func.ub - func.lb
    v_max_y = 0.5 * np.abs(T) @ x_range
    v_max_y = np.maximum(v_max_y, 1e-10)

    # --- Phase 2: HPSO-TVAC in whitened space ---
    rng = np.random.default_rng(seed + 7777)

    # Initialize population from CMA's learned distribution
    mean = np.array(es.mean)
    x_pop = np.empty((pop_size, ndim))
    for i in range(pop_size):
        z = rng.standard_normal(ndim)
        x_pop[i] = mean + sigma_safe * (B * D_clamped[np.newaxis, :]) @ z
        x_pop[i] = np.clip(x_pop[i], func.lb, func.ub)
    fit_pop = np.full(pop_size, np.inf)
    for i in range(pop_size):
        try:
            fit_pop[i] = tracker(x_pop[i])
        except OptimumReached:
            elapsed = time.time() - start
            return {
                "function": bf.name, "bbob_id": bf.bbob_id,
                "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                "algorithm": "CapFirstPycma", "pop_size": pop_size,
                "best_fitness": float(tracker.best_fitness),
                "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
                "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                "ndim": NDIM, "status": "OK",
                "nfe_phase1": int(nfe_phase1), "nfe_phase2": int(tracker.nfe - nfe_phase1),
                "best_end_phase1": float(best_end_phase1),
                "phase2_improved": bool(tracker.best_fitness < best_end_phase1),
                "phase2_improvement": float(best_end_phase1 - tracker.best_fitness),
            }

    y_pop = np.array([T @ x for x in x_pop])
    vel_pop = np.array([rng.uniform(-0.1, 0.1, ndim) * v_max_y for _ in range(pop_size)])
    pbest_x = x_pop.copy()
    pbest_y = y_pop.copy()
    pbest_fit = fit_pop.copy()

    # Global best (including CMA's best)
    g_best_fit = float("inf")
    g_best_x = None
    g_best_y = None

    best_pop_idx = np.argmin(fit_pop)
    if fit_pop[best_pop_idx] < g_best_fit:
        g_best_fit = fit_pop[best_pop_idx]
        g_best_x = x_pop[best_pop_idx].copy()
        g_best_y = y_pop[best_pop_idx].copy()

    if tracker.best_fitness < g_best_fit:
        g_best_fit = tracker.best_fitness
        # Use CMA's best solution
        g_best_x = np.clip(np.array(es.result.xbest), func.lb, func.ub)
        g_best_y = T @ g_best_x

    # HPSO-TVAC loop
    remaining_fe = max_fe - tracker.nfe
    pso_epochs = max(1, remaining_fe // pop_size)
    finished = False

    for epoch in range(pso_epochs):
        if tracker.nfe >= max_fe or finished:
            break

        t_ratio = epoch / max(1, pso_epochs)
        c_it = ((cf - ci) * t_ratio) + ci

        for idx in range(pop_size):
            if tracker.nfe >= max_fe:
                break

            y_i = y_pop[idx]
            y_pbest = pbest_y[idx]

            # HPSO-TVAC stochastic acceleration coefficients
            idx_k = rng.integers(0, pop_size)
            w = rng.normal()
            while np.abs(w - 1.0) < 0.01:
                w = rng.normal()
            c1_it = np.abs(w) ** (c_it * w)
            c2_it = np.abs(1 - w) ** (c_it / (1 - w))

            y_k_pbest = pbest_y[idx_k]
            r1 = rng.uniform(0, 1, ndim)
            r2 = rng.uniform(0, 1, ndim)

            # Velocity update (no inertia, same as CMAPreconditionedPSO)
            v_new = (
                c1_it * r1 * (y_pbest - y_i)
                + c2_it * r2 * (g_best_y + y_k_pbest - 2 * y_i)
            )
            v_new = np.where(
                v_new == 0,
                np.sign(0.5 - rng.uniform()) * rng.uniform() * v_max_y,
                v_new,
            )
            v_new = np.clip(v_new, -v_max_y, v_max_y)

            # Position update in y-space, transform back to x-space
            y_new = y_i + v_new
            x_new = T_inv @ y_new
            x_new = np.clip(x_new, func.lb, func.ub)

            try:
                fit_new = tracker(x_new)
            except OptimumReached:
                finished = True
                break

            vel_pop[idx] = v_new
            if fit_new < fit_pop[idx]:
                x_pop[idx] = x_new
                y_pop[idx] = y_new
                fit_pop[idx] = fit_new
            if fit_new < pbest_fit[idx]:
                pbest_x[idx] = x_new.copy()
                pbest_y[idx] = y_new.copy()
                pbest_fit[idx] = fit_new
            if fit_new < g_best_fit:
                g_best_x = x_new.copy()
                g_best_y = y_new.copy()
                g_best_fit = fit_new

    elapsed = time.time() - start
    final_best = float(tracker.best_fitness)
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "Hybrid",
        "algorithm": "CapFirstPycma", "pop_size": pop_size,
        "best_fitness": final_best,
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
        "nfe_phase1": int(nfe_phase1), "nfe_phase2": int(tracker.nfe - nfe_phase1),
        "best_end_phase1": float(best_end_phase1),
        "phase2_improved": bool(final_best < best_end_phase1),
        "phase2_improvement": float(best_end_phase1 - final_best),
    }


def run_xnes_pso(bf, func, max_fe, seed, cma_ratio, pop_size=100, ci=0.5, cf=0.1):
    """Phase 1: pypop7 XNES for metric learning. Phase 2: HPSO-TVAC in whitened space.

    Uses the same HPSO-TVAC PSO as ddCMA+PSO but with pypop7's XNES
    (Exponential Natural Evolution Strategy) for Phase 1 covariance learning.

    XNES sampling: x = mean + a @ z, where a is the sqrt-covariance transform.
    Whitening transform: T = inv_a (direct inverse of a).
    """
    from pypop7.optimizers.nes.xnes import XNES
    from pypop7.optimizers.nes import NES as _NES

    ndim = NDIM
    cma_fe = int(cma_ratio * max_fe)

    tracker = TrackingObjective(func.evaluate, func.f_global, stop_on_optimum=True)

    # --- Phase 1: XNES metric learning ---
    problem = {
        "fitness_function": tracker,
        "ndim_problem": ndim,
        "lower_boundary": func.lb,
        "upper_boundary": func.ub,
    }
    options = {
        "max_function_evaluations": cma_fe,
        "seed_rng": seed,
        "sigma": (func.ub[0] - func.lb[0]) / 4.0,
        "verbose": False,
        "fitness_threshold": func.f_global + _OPTIMUM_TOL,
    }

    # Subclass XNES to expose a, inv_a, mean after optimization
    class ExposedXNES(XNES):
        def optimize(self, fitness_function=None, args=None):
            fitness = _NES.optimize(self, fitness_function)
            x, y, mean, a, inv_a, log_det = self.initialize()
            while True:
                x, y = self.iterate(x, y, mean, a, args)
                if self._check_terminations():
                    break
                self._print_verbose_info(fitness, y)
                mean, a, inv_a, log_det = self._update_distribution(
                    x, y, mean, a, inv_a, log_det)
                self._n_generations += 1
                x, y, mean, a, inv_a, log_det = self.restart_reinitialize(
                    x, y, mean, a, inv_a, log_det)
            # Capture state for PSO phase
            self.final_a = a.copy()
            self.final_inv_a = inv_a.copy()
            self.final_mean = mean.copy()
            return self._collect(fitness, y, mean)

    start = time.time()

    try:
        optimizer = ExposedXNES(problem, options)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = optimizer.optimize()
    except OptimumReached:
        elapsed = time.time() - start
        return {
            "function": bf.name, "bbob_id": bf.bbob_id,
            "difficulty_class": bf.difficulty_class, "family": "Hybrid",
            "algorithm": "xNES+PSO", "pop_size": pop_size,
            "best_fitness": float(tracker.best_fitness),
            "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
            "time_seconds": round(elapsed, 2), "max_fe": max_fe,
            "ndim": NDIM, "status": "OK",
        }

    # --- Build whitening transform from XNES transform matrix ---
    # XNES samples: x = mean + a @ z, so a is the sqrt-covariance transform.
    # Whitening: T = inv_a, Inverse: T_inv = a
    a = optimizer.final_a
    inv_a = optimizer.final_inv_a

    T = inv_a.copy()
    T_inv = a.copy()

    if not (np.all(np.isfinite(T)) and np.all(np.isfinite(T_inv))):
        T = np.eye(ndim)
        T_inv = np.eye(ndim)

    # Velocity bounds in y-space
    x_range = func.ub - func.lb
    v_max_y = 0.5 * np.abs(T) @ x_range
    v_max_y = np.maximum(v_max_y, 1e-10)

    # --- Phase 2: HPSO-TVAC in whitened space ---
    rng = np.random.default_rng(seed + 7777)

    # Initialize population by sampling from XNES's learned distribution
    # x = mean + a @ z, where z ~ N(0, I)
    mean = optimizer.final_mean
    x_pop = np.empty((pop_size, ndim))
    for i in range(pop_size):
        z = rng.standard_normal(ndim)
        x_pop[i] = mean + a @ z
        x_pop[i] = np.clip(x_pop[i], func.lb, func.ub)
    fit_pop = np.full(pop_size, np.inf)
    for i in range(pop_size):
        try:
            fit_pop[i] = tracker(x_pop[i])
        except OptimumReached:
            elapsed = time.time() - start
            return {
                "function": bf.name, "bbob_id": bf.bbob_id,
                "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                "algorithm": "xNES+PSO", "pop_size": pop_size,
                "best_fitness": float(tracker.best_fitness),
                "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
                "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                "ndim": NDIM, "status": "OK",
            }

    y_pop = np.array([T @ x for x in x_pop])
    vel_pop = np.array([rng.uniform(-0.1, 0.1, ndim) * v_max_y for _ in range(pop_size)])
    pbest_x = x_pop.copy()
    pbest_y = y_pop.copy()
    pbest_fit = fit_pop.copy()

    # Global best (including XNES's best)
    g_best_fit = float("inf")
    g_best_x = None
    g_best_y = None

    best_pop_idx = np.argmin(fit_pop)
    if fit_pop[best_pop_idx] < g_best_fit:
        g_best_fit = fit_pop[best_pop_idx]
        g_best_x = x_pop[best_pop_idx].copy()
        g_best_y = y_pop[best_pop_idx].copy()

    if tracker.best_fitness < g_best_fit:
        g_best_fit = tracker.best_fitness
        g_best_x = optimizer.best_so_far_x.copy()
        g_best_y = T @ g_best_x

    # HPSO-TVAC loop
    remaining_fe = max_fe - tracker.nfe
    pso_epochs = max(1, remaining_fe // pop_size)
    finished = False

    for epoch in range(pso_epochs):
        if tracker.nfe >= max_fe or finished:
            break

        t_ratio = epoch / max(1, pso_epochs)
        c_it = ((cf - ci) * t_ratio) + ci

        for idx in range(pop_size):
            if tracker.nfe >= max_fe:
                break

            y_i = y_pop[idx]
            y_pbest = pbest_y[idx]

            # HPSO-TVAC stochastic acceleration coefficients
            idx_k = rng.integers(0, pop_size)
            w = rng.normal()
            while np.abs(w - 1.0) < 0.01:
                w = rng.normal()
            c1_it = np.abs(w) ** (c_it * w)
            c2_it = np.abs(1 - w) ** (c_it / (1 - w))

            y_k_pbest = pbest_y[idx_k]
            r1 = rng.uniform(0, 1, ndim)
            r2 = rng.uniform(0, 1, ndim)

            # Velocity update (no inertia, same as CMAPreconditionedPSO)
            v_new = (
                c1_it * r1 * (y_pbest - y_i)
                + c2_it * r2 * (g_best_y + y_k_pbest - 2 * y_i)
            )
            v_new = np.where(
                v_new == 0,
                np.sign(0.5 - rng.uniform()) * rng.uniform() * v_max_y,
                v_new,
            )
            v_new = np.clip(v_new, -v_max_y, v_max_y)

            # Position update in y-space, transform back to x-space
            y_new = y_i + v_new
            x_new = T_inv @ y_new
            x_new = np.clip(x_new, func.lb, func.ub)

            try:
                fit_new = tracker(x_new)
            except OptimumReached:
                finished = True
                break

            vel_pop[idx] = v_new
            if fit_new < fit_pop[idx]:
                x_pop[idx] = x_new
                y_pop[idx] = y_new
                fit_pop[idx] = fit_new
            if fit_new < pbest_fit[idx]:
                pbest_x[idx] = x_new.copy()
                pbest_y[idx] = y_new.copy()
                pbest_fit[idx] = fit_new
            if fit_new < g_best_fit:
                g_best_x = x_new.copy()
                g_best_y = y_new.copy()
                g_best_fit = fit_new

    elapsed = time.time() - start
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "Hybrid",
        "algorithm": "xNES+PSO", "pop_size": pop_size,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
    }


def run_ensemble_cma_pso(bf, func, max_fe, seed, cma_ratio, n_ensembles=2,
                         pop_size=100, ci=0.5, cf=0.1, migration_interval=5):
    """Phase 1: K independent pycma CMA-ES runs. Phase 2: K HPSO-TVAC multi-swarms.

    Runs K independent CMA-ES instances from different random starting points,
    each getting (cma_ratio * max_fe) / K evaluations. Then K HPSO-TVAC swarms
    operate in their own whitened spaces with periodic migration of g_best.

    Transform extraction from pycma:
        Sampling: x = mean + sigma * B @ diag(D) @ z
        Whitening: T = diag(1/D) @ B.T / sigma
        Inverse:   T_inv = sigma * B @ diag(D)
    """
    import cma

    ndim = NDIM
    K = n_ensembles
    cma_fe_total = int(cma_ratio * max_fe)
    cma_fe_per_run = cma_fe_total // K

    tracker = TrackingObjective(func.evaluate, func.f_global, stop_on_optimum=True)
    algo_label = f"EnsembleCMA+PSO"

    sigma0 = (func.ub[0] - func.lb[0]) / 4.0
    start = time.time()

    # --- Phase 1: K independent CMA-ES runs ---
    transforms = []  # List of (T_i, T_inv_i, mean_i, v_max_y_i)

    for k in range(K):
        k_seed = seed + k * 10000
        rng_k = np.random.default_rng(k_seed)
        x0 = rng_k.uniform(func.lb, func.ub)

        opts = cma.CMAOptions()
        opts["seed"] = k_seed
        opts["maxfevals"] = cma_fe_per_run
        opts["bounds"] = [func.lb.tolist(), func.ub.tolist()]
        opts["verbose"] = -9
        opts["verb_disp"] = 0
        opts["verb_log"] = 0
        opts["verb_filenameprefix"] = os.devnull
        opts["ftarget"] = func.f_global + _OPTIMUM_TOL

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
                while not es.stop():
                    solutions = es.ask()
                    fitnesses = []
                    for s in solutions:
                        try:
                            fitnesses.append(tracker(s))
                        except OptimumReached:
                            elapsed = time.time() - start
                            return {
                                "function": bf.name, "bbob_id": bf.bbob_id,
                                "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                                "algorithm": algo_label, "pop_size": pop_size,
                                "best_fitness": float(tracker.best_fitness),
                                "nfe_used": int(tracker.nfe),
                                "nfe_at_optimum": tracker.nfe_at_optimum,
                                "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                                "ndim": NDIM, "status": "OK",
                            }
                    es.tell(solutions, fitnesses)
        except OptimumReached:
            elapsed = time.time() - start
            return {
                "function": bf.name, "bbob_id": bf.bbob_id,
                "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                "algorithm": algo_label, "pop_size": pop_size,
                "best_fitness": float(tracker.best_fitness),
                "nfe_used": int(tracker.nfe),
                "nfe_at_optimum": tracker.nfe_at_optimum,
                "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                "ndim": NDIM, "status": "OK",
            }

        # Extract transform from pycma's eigendecomposition
        B = es.sm.B  # eigenvectors (columns)
        D = es.sm.D  # sqrt of eigenvalues
        sigma = es.sigma
        mean_k = np.array(es.mean)

        # Clamp D to prevent overflow in transform computation
        D_clamped = np.clip(D, 1e-100, 1e100)
        sigma_safe = max(sigma, 1e-20)
        inv_D = 1.0 / D_clamped
        T_k = (B.T * inv_D[:, np.newaxis]) / sigma_safe   # diag(1/D) @ B.T / sigma
        T_inv_k = sigma_safe * (B * D_clamped[np.newaxis, :])  # sigma * B @ diag(D)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x_range = func.ub - func.lb
            v_max_y_k = 0.5 * np.abs(T_k) @ x_range
            v_max_y_k = np.maximum(v_max_y_k, 1e-10)

        if not (np.all(np.isfinite(T_k)) and np.all(np.isfinite(T_inv_k))
                and np.all(np.isfinite(v_max_y_k))):
            T_k = np.eye(ndim)
            T_inv_k = np.eye(ndim)
            v_max_y_k = 0.5 * x_range
            D_clamped = np.ones(ndim)

        transforms.append((T_k, T_inv_k, mean_k, v_max_y_k))

    # --- Phase 2: K HPSO-TVAC swarms in different whitened spaces ---
    rng = np.random.default_rng(seed + 7777)
    swarm_size = pop_size // K  # particles per swarm

    # Initialize K swarms
    swarms = []
    for k in range(K):
        T_k, T_inv_k, mean_k, v_max_y_k = transforms[k]
        n_k = swarm_size if k < K - 1 else pop_size - swarm_size * (K - 1)

        x_pop = np.empty((n_k, ndim))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(n_k):
                z = rng.standard_normal(ndim)
                x_pop[i] = mean_k + T_inv_k @ z  # T_inv = sigma * B @ diag(D)
                x_pop[i] = np.clip(x_pop[i], func.lb, func.ub)

        fit_pop = np.full(n_k, np.inf)
        for i in range(n_k):
            try:
                fit_pop[i] = tracker(x_pop[i])
            except OptimumReached:
                elapsed = time.time() - start
                return {
                    "function": bf.name, "bbob_id": bf.bbob_id,
                    "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                    "algorithm": algo_label, "pop_size": pop_size,
                    "best_fitness": float(tracker.best_fitness),
                    "nfe_used": int(tracker.nfe),
                    "nfe_at_optimum": tracker.nfe_at_optimum,
                    "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                    "ndim": NDIM, "status": "OK",
                }

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_pop = np.array([T_k @ x for x in x_pop])
        vel_pop = np.array([rng.uniform(-0.1, 0.1, ndim) * v_max_y_k for _ in range(n_k)])
        pbest_x = x_pop.copy()
        pbest_y = y_pop.copy()
        pbest_fit = fit_pop.copy()

        # Swarm-local g_best
        best_idx = np.argmin(fit_pop)
        swarm_g_best_fit = fit_pop[best_idx]
        swarm_g_best_x = x_pop[best_idx].copy()
        swarm_g_best_y = y_pop[best_idx].copy()

        swarms.append({
            "T": T_k, "T_inv": T_inv_k, "v_max_y": v_max_y_k,
            "x_pop": x_pop, "y_pop": y_pop, "fit_pop": fit_pop,
            "vel_pop": vel_pop,
            "pbest_x": pbest_x, "pbest_y": pbest_y, "pbest_fit": pbest_fit,
            "g_best_x": swarm_g_best_x, "g_best_y": swarm_g_best_y,
            "g_best_fit": swarm_g_best_fit,
            "n": n_k,
        })

    # Overall g_best across all swarms (including CMA phase)
    g_best_fit = tracker.best_fitness
    g_best_x = None
    for sw in swarms:
        if sw["g_best_fit"] < g_best_fit:
            g_best_fit = sw["g_best_fit"]
            g_best_x = sw["g_best_x"].copy()
    if g_best_x is None:
        # CMA found the best; pick the best CMA mean as fallback
        g_best_x = swarms[0]["g_best_x"].copy()
        g_best_fit = swarms[0]["g_best_fit"]

    # HPSO-TVAC multi-swarm loop
    remaining_fe = max_fe - tracker.nfe
    pso_epochs = max(1, remaining_fe // pop_size)
    finished = False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for epoch in range(pso_epochs):
            if tracker.nfe >= max_fe or finished:
                break

            t_ratio = epoch / max(1, pso_epochs)
            c_it = ((cf - ci) * t_ratio) + ci

            # Migration: broadcast global g_best to each swarm every migration_interval epochs
            if epoch > 0 and epoch % migration_interval == 0:
                for sw in swarms:
                    g_best_y_k = sw["T"] @ g_best_x
                    if g_best_fit < sw["g_best_fit"]:
                        sw["g_best_x"] = g_best_x.copy()
                        sw["g_best_y"] = g_best_y_k
                        sw["g_best_fit"] = g_best_fit

            for sw in swarms:
                T_k = sw["T"]
                T_inv_k = sw["T_inv"]
                v_max_y_k = sw["v_max_y"]
                n_k = sw["n"]

                for idx in range(n_k):
                    if tracker.nfe >= max_fe:
                        finished = True
                        break

                    y_i = sw["y_pop"][idx]
                    y_pbest = sw["pbest_y"][idx]

                    # HPSO-TVAC stochastic acceleration coefficients
                    idx_k = rng.integers(0, n_k)
                    w = rng.normal()
                    while np.abs(w - 1.0) < 0.01:
                        w = rng.normal()
                    c1_it = np.abs(w) ** (c_it * w)
                    c2_it = np.abs(1 - w) ** (c_it / (1 - w))

                    y_k_pbest = sw["pbest_y"][idx_k]
                    r1 = rng.uniform(0, 1, ndim)
                    r2 = rng.uniform(0, 1, ndim)

                    # Velocity update (no inertia, same as CMAPreconditionedPSO)
                    v_new = (
                        c1_it * r1 * (y_pbest - y_i)
                        + c2_it * r2 * (sw["g_best_y"] + y_k_pbest - 2 * y_i)
                    )
                    v_new = np.where(
                        v_new == 0,
                        np.sign(0.5 - rng.uniform()) * rng.uniform() * v_max_y_k,
                        v_new,
                    )
                    v_new = np.clip(v_new, -v_max_y_k, v_max_y_k)

                    # Position update in y-space, transform back to x-space
                    y_new = y_i + v_new
                    x_new = T_inv_k @ y_new
                    x_new = np.clip(x_new, func.lb, func.ub)

                    try:
                        fit_new = tracker(x_new)
                    except OptimumReached:
                        finished = True
                        break

                    sw["vel_pop"][idx] = v_new
                    if fit_new < sw["fit_pop"][idx]:
                        sw["x_pop"][idx] = x_new
                        sw["y_pop"][idx] = y_new
                        sw["fit_pop"][idx] = fit_new
                    if fit_new < sw["pbest_fit"][idx]:
                        sw["pbest_x"][idx] = x_new.copy()
                        sw["pbest_y"][idx] = y_new.copy()
                        sw["pbest_fit"][idx] = fit_new
                    if fit_new < sw["g_best_fit"]:
                        sw["g_best_x"] = x_new.copy()
                        sw["g_best_y"] = y_new.copy()
                        sw["g_best_fit"] = fit_new
                    if fit_new < g_best_fit:
                        g_best_fit = fit_new
                        g_best_x = x_new.copy()

                if finished:
                    break

    elapsed = time.time() - start
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "Hybrid",
        "algorithm": algo_label, "pop_size": pop_size,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
    }


def _run_pycma_phase1(func, cma_fe, seed, tracker):
    """Shared pycma CMA-ES Phase 1 for FullSpace/DualSpace PSO hybrids.

    Returns either:
        - None (if OptimumReached during CMA — caller checks tracker state), or
        - A tuple (T, T_inv, v_max_y, mean, sigma, B, D_clamped) for Phase 2.
    """
    import cma

    ndim = NDIM
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(func.lb, func.ub)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0

    opts = cma.CMAOptions()
    opts["seed"] = seed
    opts["maxfevals"] = cma_fe
    opts["bounds"] = [func.lb.tolist(), func.ub.tolist()]
    opts["verbose"] = -9
    opts["verb_disp"] = 0
    opts["verb_log"] = 0
    opts["verb_filenameprefix"] = os.devnull
    opts["ftarget"] = func.f_global + _OPTIMUM_TOL

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
            while not es.stop():
                solutions = es.ask()
                fitnesses = []
                for s in solutions:
                    try:
                        fitnesses.append(tracker(s))
                    except OptimumReached:
                        raise
                es.tell(solutions, fitnesses)
    except OptimumReached:
        return None  # Caller checks tracker state

    # Extract transform from pycma's eigendecomposition
    B = es.sm.B        # eigenvectors (columns)
    D = es.sm.D        # sqrt of eigenvalues
    sigma = es.sigma
    mean = np.array(es.mean)

    D_clamped = np.clip(D, 1e-100, 1e100)
    sigma_safe = max(sigma, 1e-20)
    inv_D = 1.0 / D_clamped

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T = (B.T * inv_D[:, np.newaxis]) / sigma_safe     # diag(1/D) @ B.T / sigma
        T_inv = sigma_safe * (B * D_clamped[np.newaxis, :])  # sigma * B @ diag(D)

    if not (np.all(np.isfinite(T)) and np.all(np.isfinite(T_inv))):
        T = np.eye(ndim)
        T_inv = np.eye(ndim)

    # Velocity bounds in y-space
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x_range = func.ub - func.lb
        v_max_y = 0.5 * np.abs(T) @ x_range
        v_max_y = np.maximum(v_max_y, 1e-10)

    return (T, T_inv, v_max_y, mean, sigma, B, D_clamped)


def run_fullspace_cma_pso(bf, func, max_fe, seed, cma_ratio, pop_size=100, ci=0.5, cf=0.1):
    """Phase 1: pycma CMA-ES. Phase 2: HPSO-TVAC entirely in whitened y-space.

    Control condition for the dual-space experiment. Positions and velocities
    are stored in y-space; after clipping in x-space the stored y_new becomes
    inconsistent with the actual x_new.
    """
    ndim = NDIM
    cma_fe = int(cma_ratio * max_fe)

    tracker = TrackingObjective(func.evaluate, func.f_global, stop_on_optimum=True)
    algo_label = "FullSpace+PSO"
    start = time.time()

    phase1 = _run_pycma_phase1(func, cma_fe, seed, tracker)
    if phase1 is None:
        # OptimumReached during CMA
        elapsed = time.time() - start
        return {
            "function": bf.name, "bbob_id": bf.bbob_id,
            "difficulty_class": bf.difficulty_class, "family": "Hybrid",
            "algorithm": algo_label, "pop_size": pop_size,
            "best_fitness": float(tracker.best_fitness),
            "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
            "time_seconds": round(elapsed, 2), "max_fe": max_fe,
            "ndim": NDIM, "status": "OK",
        }

    T, T_inv, v_max_y, mean, sigma, B, D_clamped = phase1

    # --- Phase 2: HPSO-TVAC in full y-space ---
    rng = np.random.default_rng(seed + 7777)

    # Initialize population from CMA distribution
    sigma_safe = max(sigma, 1e-20)
    x_pop = np.empty((pop_size, ndim))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(pop_size):
            z = rng.standard_normal(ndim)
            x_pop[i] = mean + sigma_safe * (B * D_clamped[np.newaxis, :]) @ z
            x_pop[i] = np.clip(x_pop[i], func.lb, func.ub)
    fit_pop = np.full(pop_size, np.inf)
    for i in range(pop_size):
        try:
            fit_pop[i] = tracker(x_pop[i])
        except OptimumReached:
            elapsed = time.time() - start
            return {
                "function": bf.name, "bbob_id": bf.bbob_id,
                "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                "algorithm": algo_label, "pop_size": pop_size,
                "best_fitness": float(tracker.best_fitness),
                "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
                "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                "ndim": NDIM, "status": "OK",
            }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y_pop = np.array([T @ x for x in x_pop])
    vel_pop = np.array([rng.uniform(-0.1, 0.1, ndim) * v_max_y for _ in range(pop_size)])
    pbest_x = x_pop.copy()
    pbest_y = y_pop.copy()
    pbest_fit = fit_pop.copy()

    # Global best (including CMA's best)
    g_best_fit = float("inf")
    g_best_x = None
    g_best_y = None

    best_pop_idx = np.argmin(fit_pop)
    if fit_pop[best_pop_idx] < g_best_fit:
        g_best_fit = fit_pop[best_pop_idx]
        g_best_x = x_pop[best_pop_idx].copy()
        g_best_y = y_pop[best_pop_idx].copy()

    if tracker.best_fitness < g_best_fit:
        g_best_fit = tracker.best_fitness
        g_best_x = mean.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g_best_y = T @ g_best_x

    # HPSO-TVAC loop in y-space
    remaining_fe = max_fe - tracker.nfe
    pso_epochs = max(1, remaining_fe // pop_size)
    finished = False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for epoch in range(pso_epochs):
            if tracker.nfe >= max_fe or finished:
                break

            t_ratio = epoch / max(1, pso_epochs)
            c_it = ((cf - ci) * t_ratio) + ci

            for idx in range(pop_size):
                if tracker.nfe >= max_fe:
                    break

                y_i = y_pop[idx]
                y_pbest = pbest_y[idx]

                # HPSO-TVAC stochastic acceleration coefficients
                idx_k = rng.integers(0, pop_size)
                w = rng.normal()
                while np.abs(w - 1.0) < 0.01:
                    w = rng.normal()
                c1_it = np.abs(w) ** (c_it * w)
                c2_it = np.abs(1 - w) ** (c_it / (1 - w))

                y_k_pbest = pbest_y[idx_k]
                r1 = rng.uniform(0, 1, ndim)
                r2 = rng.uniform(0, 1, ndim)

                # Velocity update in y-space
                v_new = (
                    c1_it * r1 * (y_pbest - y_i)
                    + c2_it * r2 * (g_best_y + y_k_pbest - 2 * y_i)
                )
                v_new = np.where(
                    v_new == 0,
                    np.sign(0.5 - rng.uniform()) * rng.uniform() * v_max_y,
                    v_new,
                )
                v_new = np.clip(v_new, -v_max_y, v_max_y)

                # Position update in y-space, transform+clip in x-space
                y_new = y_i + v_new
                x_new = T_inv @ y_new
                x_new = np.clip(x_new, func.lb, func.ub)

                try:
                    fit_new = tracker(x_new)
                except OptimumReached:
                    finished = True
                    break

                vel_pop[idx] = v_new
                if fit_new < fit_pop[idx]:
                    x_pop[idx] = x_new
                    y_pop[idx] = y_new  # INCONSISTENCY: y_new != T @ x_new after clip
                    fit_pop[idx] = fit_new
                if fit_new < pbest_fit[idx]:
                    pbest_x[idx] = x_new.copy()
                    pbest_y[idx] = y_new.copy()
                    pbest_fit[idx] = fit_new
                if fit_new < g_best_fit:
                    g_best_x = x_new.copy()
                    g_best_y = y_new.copy()
                    g_best_fit = fit_new

    elapsed = time.time() - start
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "Hybrid",
        "algorithm": algo_label, "pop_size": pop_size,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
    }


def run_dualspace_cma_pso(bf, func, max_fe, seed, cma_ratio, pop_size=100, ci=0.5, cf=0.1):
    """Phase 1: pycma CMA-ES. Phase 2: HPSO-TVAC with dual-space representation.

    Treatment condition: positions stored in x-space, transformed to y on-the-fly
    for velocity computation, then velocity transformed back to x for position update.
    Eliminates y/x inconsistency after boundary clipping.
    """
    ndim = NDIM
    cma_fe = int(cma_ratio * max_fe)

    tracker = TrackingObjective(func.evaluate, func.f_global, stop_on_optimum=True)
    algo_label = "DualSpace+PSO"
    start = time.time()

    phase1 = _run_pycma_phase1(func, cma_fe, seed, tracker)
    if phase1 is None:
        elapsed = time.time() - start
        return {
            "function": bf.name, "bbob_id": bf.bbob_id,
            "difficulty_class": bf.difficulty_class, "family": "Hybrid",
            "algorithm": algo_label, "pop_size": pop_size,
            "best_fitness": float(tracker.best_fitness),
            "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
            "time_seconds": round(elapsed, 2), "max_fe": max_fe,
            "ndim": NDIM, "status": "OK",
        }

    T, T_inv, v_max_y, mean, sigma, B, D_clamped = phase1

    # --- Phase 2: HPSO-TVAC in dual-space ---
    rng = np.random.default_rng(seed + 7777)

    # Initialize population from CMA distribution (x-space only)
    sigma_safe = max(sigma, 1e-20)
    x_pop = np.empty((pop_size, ndim))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(pop_size):
            z = rng.standard_normal(ndim)
            x_pop[i] = mean + sigma_safe * (B * D_clamped[np.newaxis, :]) @ z
            x_pop[i] = np.clip(x_pop[i], func.lb, func.ub)
    fit_pop = np.full(pop_size, np.inf)
    for i in range(pop_size):
        try:
            fit_pop[i] = tracker(x_pop[i])
        except OptimumReached:
            elapsed = time.time() - start
            return {
                "function": bf.name, "bbob_id": bf.bbob_id,
                "difficulty_class": bf.difficulty_class, "family": "Hybrid",
                "algorithm": algo_label, "pop_size": pop_size,
                "best_fitness": float(tracker.best_fitness),
                "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
                "time_seconds": round(elapsed, 2), "max_fe": max_fe,
                "ndim": NDIM, "status": "OK",
            }

    # NO y_pop stored — positions only in x-space
    pbest_x = x_pop.copy()
    pbest_fit = fit_pop.copy()

    # Global best in x-space (including CMA's best)
    g_best_fit = float("inf")
    g_best_x = None

    best_pop_idx = np.argmin(fit_pop)
    if fit_pop[best_pop_idx] < g_best_fit:
        g_best_fit = fit_pop[best_pop_idx]
        g_best_x = x_pop[best_pop_idx].copy()

    if tracker.best_fitness < g_best_fit:
        g_best_fit = tracker.best_fitness
        g_best_x = mean.copy()

    # HPSO-TVAC loop in dual-space
    remaining_fe = max_fe - tracker.nfe
    pso_epochs = max(1, remaining_fe // pop_size)
    finished = False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for epoch in range(pso_epochs):
            if tracker.nfe >= max_fe or finished:
                break

            t_ratio = epoch / max(1, pso_epochs)
            c_it = ((cf - ci) * t_ratio) + ci

            # Cache g_best in y-space once per epoch
            y_gbest = T @ g_best_x

            for idx in range(pop_size):
                if tracker.nfe >= max_fe:
                    break

                # Transform current position and pbest to y-space on-the-fly
                y_i = T @ x_pop[idx]
                y_pbest = T @ pbest_x[idx]

                # HPSO-TVAC stochastic acceleration coefficients
                idx_k = rng.integers(0, pop_size)
                w = rng.normal()
                while np.abs(w - 1.0) < 0.01:
                    w = rng.normal()
                c1_it = np.abs(w) ** (c_it * w)
                c2_it = np.abs(1 - w) ** (c_it / (1 - w))

                y_k_pbest = T @ pbest_x[idx_k]
                r1 = rng.uniform(0, 1, ndim)
                r2 = rng.uniform(0, 1, ndim)

                # Velocity update in y-space
                v_y = (
                    c1_it * r1 * (y_pbest - y_i)
                    + c2_it * r2 * (y_gbest + y_k_pbest - 2 * y_i)
                )
                v_y = np.where(
                    v_y == 0,
                    np.sign(0.5 - rng.uniform()) * rng.uniform() * v_max_y,
                    v_y,
                )
                v_y = np.clip(v_y, -v_max_y, v_max_y)

                # Transform velocity back to x-space, update position in x-space
                v_x = T_inv @ v_y
                x_new = x_pop[idx] + v_x
                x_new = np.clip(x_new, func.lb, func.ub)

                try:
                    fit_new = tracker(x_new)
                except OptimumReached:
                    finished = True
                    break

                if fit_new < fit_pop[idx]:
                    x_pop[idx] = x_new
                    fit_pop[idx] = fit_new
                if fit_new < pbest_fit[idx]:
                    pbest_x[idx] = x_new.copy()
                    pbest_fit[idx] = fit_new
                if fit_new < g_best_fit:
                    g_best_x = x_new.copy()
                    g_best_fit = fit_new
                    # Update cached y_gbest for remaining particles this epoch
                    y_gbest = T @ g_best_x

    elapsed = time.time() - start
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "Hybrid",
        "algorithm": algo_label, "pop_size": pop_size,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
    }


def run_lsrtde(bf, func, max_fe, seed):
    """Run L-SRTDE: Success Rate-based adaptive DE (CEC 2024 winner).

    Port of Stanovov & Semenkin's C++ reference implementation from
    github.com/P-N-Suganthan/2024-CEC (BC-SOP-L-SRTDE-Codes.zip).

    Key innovations vs standard LSHADE:
    - F ~ Normal(mF, 0.02) where mF = 0.4 + tanh(SR*5)*0.25 (not Cauchy)
    - CR ~ Normal(M_CR, 0.05) with M_CR init to 1.0 (not 0.5)
    - pbest size = max(2, int(N * 0.7 * exp(-SR*7)))
    - Rand1 selected with exponential rank weighting
    - CR memory stores actual crossover rate (dims_crossed/total)
    """
    tracker = TrackingObjective(func.evaluate, func.f_global)
    rng = np.random.default_rng(seed)
    ndim = func.ndim
    lb = np.asarray(func.lb, dtype=np.float64)
    ub = np.asarray(func.ub, dtype=np.float64)

    start = time.time()

    # Population init — 20*D as in reference code
    N_init = 20 * ndim
    N_min = 4
    N = N_init
    pop = rng.uniform(lb, ub, (N_init, ndim))
    fitness = np.array([tracker(x) for x in pop])

    # Memory for CR — H=5, init to 1.0 (per reference code)
    H = 5
    M_CR = np.ones(H)
    mem_idx = 0

    # Success rate — init to 0.5
    SR = 0.5

    # Archive — successful parent vectors (up to N_init size)
    archive = np.empty((0, ndim))
    archive_fit = np.empty(0)

    gen = 0
    while tracker.nfe < max_fe:
        # Compute mF and sigmaF from success rate
        mean_F = 0.4 + np.tanh(SR * 5) * 0.25
        sigma_F = 0.02

        # Compute pbest size from success rate
        psizeval = max(2, int(N * 0.7 * np.exp(-SR * 7)))

        # Sort population by fitness
        sort_idx = np.argsort(fitness[:N])
        pop = pop[sort_idx]
        fitness = fitness[sort_idx]

        # Build exponential rank weights for Rand1 selection
        rank_weights = np.exp(-np.arange(N) / N * 3)
        rank_weights /= rank_weights.sum()

        # Combined population for Rand2 selection (pop + archive)
        if len(archive) > 0:
            combined = np.vstack([pop, archive])
        else:
            combined = pop.copy()
        n_combined = len(combined)

        success_cr = []
        success_delta = []
        n_success = 0

        trial_pop = np.empty((N, ndim))
        trial_fit = np.full(N, np.inf)

        for i in range(N):
            if tracker.nfe >= max_fe:
                break

            # Generate F ~ Normal(meanF, sigmaF), truncated to (0, 1)
            while True:
                F = rng.normal(mean_F, sigma_F)
                if 0.0 < F <= 1.0:
                    break

            # Generate CR ~ Normal(M_CR[k], 0.05), clipped to [0, 1]
            k = rng.integers(0, H)
            CR = np.clip(rng.normal(M_CR[k], 0.05), 0.0, 1.0)

            # Select pbest from top psizeval
            p_idx = sort_idx[rng.integers(0, psizeval)] if psizeval <= N else rng.integers(0, N)
            # Map back: after sorting, pbest is pop[rng.integers(0, psizeval)]
            p_idx = rng.integers(0, psizeval)

            # Select Rand1 with exponential rank weighting
            r1 = rng.choice(N, p=rank_weights)
            while r1 == p_idx:
                r1 = rng.choice(N, p=rank_weights)

            # Select Rand2 from combined (pop + archive)
            r2 = rng.integers(0, n_combined)
            while r2 == p_idx or r2 == r1:
                r2 = rng.integers(0, n_combined)

            # Mutation: current-to-pbest/1 with archive
            # v = x_i + F*(x_pbest - x_i) + F*(x_r1 - x_r2)
            mutant = pop[i] + F * (pop[p_idx] - pop[i]) + F * (pop[r1] - combined[r2])

            # Binomial crossover
            j_rand = rng.integers(0, ndim)
            mask = rng.random(ndim) < CR
            mask[j_rand] = True
            actual_cr = mask.sum() / ndim
            trial = np.where(mask, mutant, pop[i])

            # Boundary handling: random resampling (per reference code)
            oob = (trial < lb) | (trial > ub)
            if np.any(oob):
                trial[oob] = rng.uniform(lb[oob], ub[oob])

            # Evaluate
            trial_fit_val = tracker(trial)
            trial_pop[i] = trial
            trial_fit[i] = trial_fit_val

            # Greedy selection
            if trial_fit_val <= fitness[i]:
                # Store old individual in archive
                archive = np.vstack([archive, pop[i:i+1]]) if len(archive) > 0 else pop[i:i+1].copy()
                # Track success
                success_cr.append(actual_cr)  # actual CR, per reference
                success_delta.append(abs(fitness[i] - trial_fit_val))
                n_success += 1
                # Replace
                pop[i] = trial
                fitness[i] = trial_fit_val

        # Update success rate
        SR = n_success / N if N > 0 else 0.0

        # Trim archive to N_init
        if len(archive) > N_init:
            keep_idx = rng.choice(len(archive), N_init, replace=False)
            archive = archive[keep_idx]

        # Update CR memory — weighted Lehmer mean mixed 50-50 with previous
        if len(success_cr) > 0:
            s_cr = np.array(success_cr)
            s_delta = np.array(success_delta)
            total_delta = s_delta.sum()
            if total_delta > 0:
                weights = s_delta / total_delta
                wl_num = np.sum(weights * s_cr * s_cr)
                wl_den = np.sum(weights * s_cr)
                if abs(wl_den) > 1e-8:
                    lehmer = wl_num / wl_den
                else:
                    lehmer = 1.0
                M_CR[mem_idx] = 0.5 * (lehmer + M_CR[mem_idx])
            mem_idx = (mem_idx + 1) % H

        # Linear population size reduction: N_init → N_min
        new_N = max(N_min, int(N_init + (N_min - N_init) * tracker.nfe / max_fe))
        if new_N < N:
            # Keep best new_N individuals
            best_idx = np.argsort(fitness[:N])[:new_N]
            pop = pop[best_idx]
            fitness = fitness[best_idx]
            N = new_N

        gen += 1

    elapsed = time.time() - start
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "DE",
        "algorithm": "L-SRTDE", "pop_size": N_init,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
    }


def run_mlshade_rl_lite(bf, func, max_fe, seed, stag_window=50):
    """Run mLSHADE-RL-lite: multi-strategy LSHADE with restart + local search.

    Simplified version of mLSHADE-RL (Stanovov 2023) combining:
    1. Three mutation strategies with credit-based selection
    2. Stagnation-triggered restart mechanism
    3. Late-stage Nelder-Mead local search (after 80% budget)

    Base LSHADE mechanics: success-history F/CR, binomial crossover,
    archive, linear population reduction.
    """
    tracker = TrackingObjective(func.evaluate, func.f_global)
    rng = np.random.default_rng(seed)
    ndim = func.ndim
    lb = np.asarray(func.lb, dtype=np.float64)
    ub = np.asarray(func.ub, dtype=np.float64)

    start = time.time()

    # Population init — 18*D (standard LSHADE)
    N_init = 18 * ndim
    N_min = 4
    N = N_init
    pop = rng.uniform(lb, ub, (N_init, ndim))
    fitness = np.array([tracker(x) for x in pop])

    # Memory for F and CR — H=6
    H = 6
    M_F = np.full(H, 0.5)
    M_CR = np.full(H, 0.5)
    mem_idx = 0

    # Archive
    archive = np.empty((0, ndim))

    # Strategy credits — 3 strategies with sliding window
    n_strategies = 3
    strategy_credits = np.ones(n_strategies)  # start equal
    credit_window = 20
    strategy_success_history = [[] for _ in range(n_strategies)]

    # Restart tracking
    restart_count = 0
    best_so_far = float(np.min(fitness))
    stag_counter = 0

    # Local search params
    ls_interval = 10  # generations between LS calls after 80% budget
    ls_gen_counter = 0

    gen = 0
    while tracker.nfe < max_fe:
        sort_idx = np.argsort(fitness[:N])

        # Strategy selection via roulette wheel
        strategy_probs = strategy_credits / strategy_credits.sum()

        success_f = []
        success_cr = []
        success_delta = []
        strategy_successes = [0] * n_strategies

        # Combined population for r2
        if len(archive) > 0:
            combined = np.vstack([pop[:N], archive])
        else:
            combined = pop[:N].copy()
        n_combined = len(combined)

        for i in range(N):
            if tracker.nfe >= max_fe:
                break

            # Select strategy
            strat = rng.choice(n_strategies, p=strategy_probs)

            # Generate F ~ Cauchy(M_F[k], 0.1), truncated to (0, 1]
            k = rng.integers(0, H)
            while True:
                F = M_F[k] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
                if F < 0:
                    continue
                if F > 1:
                    F = 1.0
                break

            # Generate CR ~ Normal(M_CR[k], 0.1), clipped to [0, 1]
            CR = np.clip(rng.normal(M_CR[k], 0.1), 0.0, 1.0)

            # pbest ratio
            p = max(2, int(N * rng.uniform(0.05, 0.2)))
            p_idx = sort_idx[rng.integers(0, p)]

            if strat == 0:
                # Strategy 1: DE/current-to-pbest-weight/1 WITH archive
                r1 = rng.integers(0, N)
                while r1 == i:
                    r1 = rng.integers(0, N)
                r2 = rng.integers(0, n_combined)
                while r2 == i or r2 == r1:
                    r2 = rng.integers(0, n_combined)
                Fw = F * (1.0 + 0.1 * rng.standard_normal())  # weighted F
                mutant = pop[i] + Fw * (pop[p_idx] - pop[i]) + F * (pop[r1] - combined[r2])

            elif strat == 1:
                # Strategy 2: DE/current-to-pbest/1 WITHOUT archive (r2 from pop only)
                r1 = rng.integers(0, N)
                while r1 == i:
                    r1 = rng.integers(0, N)
                r2 = rng.integers(0, N)
                while r2 == i or r2 == r1:
                    r2 = rng.integers(0, N)
                mutant = pop[i] + F * (pop[p_idx] - pop[i]) + F * (pop[r1] - pop[r2])

            else:
                # Strategy 3: DE/current-to-ordpbest-weight/1
                # Use three ranked vectors from top-p
                if p >= 3:
                    sel = sort_idx[rng.choice(p, 3, replace=False)]
                    # Order by fitness
                    sel_fit = fitness[sel]
                    order = np.argsort(sel_fit)
                    x1, x2, x3 = pop[sel[order[0]]], pop[sel[order[1]]], pop[sel[order[2]]]
                    Fw = F * (1.0 + 0.1 * rng.standard_normal())
                    mutant = pop[i] + Fw * (x1 - pop[i]) + F * (x2 - x3)
                else:
                    # Fallback to standard current-to-pbest/1
                    r1 = rng.integers(0, N)
                    while r1 == i:
                        r1 = rng.integers(0, N)
                    r2 = rng.integers(0, n_combined)
                    while r2 == i or r2 == r1:
                        r2 = rng.integers(0, n_combined)
                    mutant = pop[i] + F * (pop[p_idx] - pop[i]) + F * (pop[r1] - combined[r2])

            # Binomial crossover
            j_rand = rng.integers(0, ndim)
            mask = rng.random(ndim) < CR
            mask[j_rand] = True
            trial = np.where(mask, mutant, pop[i])

            # Boundary handling: midpoint reflection
            below = trial < lb
            above = trial > ub
            trial[below] = (lb[below] + pop[i][below]) / 2
            trial[above] = (ub[above] + pop[i][above]) / 2

            # Evaluate
            trial_fit = tracker(trial)

            # Greedy selection
            if trial_fit <= fitness[i]:
                # Archive old
                archive = np.vstack([archive, pop[i:i+1]]) if len(archive) > 0 else pop[i:i+1].copy()
                success_f.append(F)
                success_cr.append(CR)
                success_delta.append(abs(fitness[i] - trial_fit))
                strategy_successes[strat] += 1
                pop[i] = trial
                fitness[i] = trial_fit

        # Trim archive
        if len(archive) > N_init:
            keep = rng.choice(len(archive), N_init, replace=False)
            archive = archive[keep]

        # Update F/CR memory — weighted Lehmer mean
        if len(success_f) > 0:
            s_f = np.array(success_f)
            s_cr = np.array(success_cr)
            s_delta = np.array(success_delta)
            total = s_delta.sum()
            if total > 0:
                w = s_delta / total
                # Weighted Lehmer mean for F
                f_num = np.sum(w * s_f * s_f)
                f_den = np.sum(w * s_f)
                M_F[mem_idx] = f_num / f_den if abs(f_den) > 1e-8 else 0.5
                # Weighted mean for CR
                M_CR[mem_idx] = np.sum(w * s_cr)
            mem_idx = (mem_idx + 1) % H

        # Update strategy credits (sliding window)
        for s in range(n_strategies):
            strategy_success_history[s].append(strategy_successes[s])
            if len(strategy_success_history[s]) > credit_window:
                strategy_success_history[s].pop(0)
            strategy_credits[s] = max(1.0, sum(strategy_success_history[s]))

        # Linear population reduction
        new_N = max(N_min, int(N_init + (N_min - N_init) * tracker.nfe / max_fe))
        if new_N < N:
            best_idx = np.argsort(fitness[:N])[:new_N]
            pop = pop[best_idx]
            fitness = fitness[best_idx]
            N = new_N

        # Restart check — stagnation detection
        current_best = float(np.min(fitness[:N]))
        if current_best < best_so_far - 1e-12:
            best_so_far = current_best
            stag_counter = 0
        else:
            stag_counter += 1

        if stag_counter >= stag_window and N > N_min * 2:
            # Restart: re-initialize worst 50%
            half = N // 2
            worst_idx = np.argsort(fitness[:N])[half:]
            for wi in worst_idx:
                pop[wi] = rng.uniform(lb, ub)
                fitness[wi] = tracker(pop[wi])
                if tracker.nfe >= max_fe:
                    break
            # Reset strategy credits
            strategy_credits = np.ones(n_strategies)
            strategy_success_history = [[] for _ in range(n_strategies)]
            stag_counter = 0
            restart_count += 1
            best_so_far = float(np.min(fitness[:N]))

        # Late-stage local search (after 80% budget)
        if tracker.nfe >= 0.8 * max_fe:
            ls_gen_counter += 1
            if ls_gen_counter >= ls_interval:
                ls_gen_counter = 0
                best_i = np.argmin(fitness[:N])
                x_best = pop[best_i].copy()
                ls_maxfev = min(50 * ndim, max_fe - tracker.nfe)
                if ls_maxfev > ndim:
                    from scipy.optimize import minimize as scipy_minimize
                    try:
                        res = scipy_minimize(
                            tracker, x_best, method='Nelder-Mead',
                            options={'maxfev': ls_maxfev, 'xatol': 1e-10, 'fatol': 1e-10}
                        )
                        if res.fun < fitness[best_i]:
                            pop[best_i] = np.clip(res.x, lb, ub)
                            fitness[best_i] = res.fun
                    except (OptimumReached, Exception):
                        pass

        gen += 1

    elapsed = time.time() - start
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "DE",
        "algorithm": "mLSHADE-RL-lite", "pop_size": N_init,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
        "restart_count": restart_count,
    }


def run_whitened_mlshade_rl(bf, func, max_fe, seed, update_freq=25,
                            ema_alpha=0.3, freeze_below_pop=100):
    """mLSHADE-RL with online whitening from population covariance (P34).

    Periodically estimates covariance from the population, updates an EMA
    covariance matrix, and performs mutation/crossover in whitened y-space.
    This should improve performance on rotated/ill-conditioned functions
    without requiring a separate CMA phase.

    Args:
        bf: BenchmarkFunction object.
        func: Function object with .evaluate(), .lb, .ub, .f_global.
        max_fe: Total function evaluation budget.
        seed: Random seed.
        update_freq: Generations between covariance updates.
        ema_alpha: EMA smoothing factor for covariance (0=no update, 1=replace).
        freeze_below_pop: Freeze transform when pop_size < this value.
    """
    tracker = TrackingObjective(func.evaluate, func.f_global)
    rng = np.random.default_rng(seed)
    ndim = func.ndim
    lb = np.asarray(func.lb, dtype=np.float64)
    ub = np.asarray(func.ub, dtype=np.float64)

    start = time.time()
    display_name = f"WhitenMLSH f{update_freq} a{ema_alpha}"

    # Population init — 18*D (standard LSHADE)
    N_init = 18 * ndim
    N_min = 4
    N = N_init
    pop = rng.uniform(lb, ub, (N_init, ndim))
    fitness = np.array([tracker(x) for x in pop])

    # Memory for F and CR — H=6
    H = 6
    M_F = np.full(H, 0.5)
    M_CR = np.full(H, 0.5)
    mem_idx = 0

    # Archive
    archive = np.empty((0, ndim))

    # Strategy credits — 3 strategies
    n_strategies = 3
    strategy_credits = np.ones(n_strategies)
    credit_window = 20
    strategy_success_history = [[] for _ in range(n_strategies)]

    # Restart tracking
    restart_count = 0
    best_so_far = float(np.min(fitness))
    stag_counter = 0
    stag_window = 50

    # Local search params
    ls_interval = 10
    ls_gen_counter = 0

    # === Whitening state ===
    T = np.eye(ndim)       # Whitening transform y = T @ x
    T_inv = np.eye(ndim)   # Inverse: x = T_inv @ y
    C_ema = np.eye(ndim)   # EMA covariance
    n_transform_updates = 0
    transform_frozen = False

    # Helper: transform pop to y-space
    def to_y(x):
        return T @ x

    def to_x(y):
        return T_inv @ y

    gen = 0
    while tracker.nfe < max_fe:
        # === Periodic covariance update ===
        if gen > 0 and gen % update_freq == 0 and N >= freeze_below_pop and not transform_frozen:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    pop_centered = pop[:N] - np.mean(pop[:N], axis=0)
                    C_pop = (pop_centered.T @ pop_centered) / max(N - 1, 1)
                    # EMA update
                    C_ema = (1 - ema_alpha) * C_ema + ema_alpha * C_pop
                    # Eigendecompose
                    eigenvalues, eigenvectors = np.linalg.eigh(C_ema)
                    eigenvalues = np.maximum(eigenvalues, 1e-20)
                    inv_sqrt_d = 1.0 / np.sqrt(eigenvalues)
                    sqrt_d = np.sqrt(eigenvalues)
                    # T = V @ diag(1/sqrt(D)) whitens: y = T @ x has unit cov
                    T_new = eigenvectors.T * inv_sqrt_d[:, np.newaxis]
                    T_inv_new = eigenvectors * sqrt_d[np.newaxis, :]
                    if np.all(np.isfinite(T_new)) and np.all(np.isfinite(T_inv_new)):
                        T = T_new
                        T_inv = T_inv_new
                        n_transform_updates += 1
                except Exception:
                    pass  # Keep previous transform

        # Freeze check
        if N < freeze_below_pop:
            transform_frozen = True

        sort_idx = np.argsort(fitness[:N])

        # Strategy selection
        strategy_probs = strategy_credits / strategy_credits.sum()

        success_f = []
        success_cr = []
        success_delta = []
        strategy_successes = [0] * n_strategies

        # Combined pop + archive for r2
        if len(archive) > 0:
            combined = np.vstack([pop[:N], archive])
        else:
            combined = pop[:N].copy()
        n_combined = len(combined)

        # Transform current pop and combined to y-space
        pop_y = np.array([to_y(pop[j]) for j in range(N)])
        combined_y = np.array([to_y(combined[j]) for j in range(n_combined)])

        for i in range(N):
            if tracker.nfe >= max_fe:
                break

            # Select strategy
            strat = rng.choice(n_strategies, p=strategy_probs)

            # Generate F ~ Cauchy(M_F[k], 0.1), truncated to (0, 1]
            k = rng.integers(0, H)
            while True:
                F = M_F[k] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
                if F < 0:
                    continue
                if F > 1:
                    F = 1.0
                break

            # Generate CR ~ Normal(M_CR[k], 0.1), clipped to [0, 1]
            CR = np.clip(rng.normal(M_CR[k], 0.1), 0.0, 1.0)

            # pbest ratio
            p = max(2, int(N * rng.uniform(0.05, 0.2)))
            p_idx = sort_idx[rng.integers(0, p)]

            # === Mutation in y-space ===
            if strat == 0:
                r1 = rng.integers(0, N)
                while r1 == i:
                    r1 = rng.integers(0, N)
                r2 = rng.integers(0, n_combined)
                while r2 == i or r2 == r1:
                    r2 = rng.integers(0, n_combined)
                Fw = F * (1.0 + 0.1 * rng.standard_normal())
                mutant_y = pop_y[i] + Fw * (pop_y[p_idx] - pop_y[i]) + F * (pop_y[r1] - combined_y[r2])

            elif strat == 1:
                r1 = rng.integers(0, N)
                while r1 == i:
                    r1 = rng.integers(0, N)
                r2 = rng.integers(0, N)
                while r2 == i or r2 == r1:
                    r2 = rng.integers(0, N)
                mutant_y = pop_y[i] + F * (pop_y[p_idx] - pop_y[i]) + F * (pop_y[r1] - pop_y[r2])

            else:
                if p >= 3:
                    sel = sort_idx[rng.choice(p, 3, replace=False)]
                    sel_fit = fitness[sel]
                    order = np.argsort(sel_fit)
                    y1, y2, y3 = pop_y[sel[order[0]]], pop_y[sel[order[1]]], pop_y[sel[order[2]]]
                    Fw = F * (1.0 + 0.1 * rng.standard_normal())
                    mutant_y = pop_y[i] + Fw * (y1 - pop_y[i]) + F * (y2 - y3)
                else:
                    r1 = rng.integers(0, N)
                    while r1 == i:
                        r1 = rng.integers(0, N)
                    r2 = rng.integers(0, n_combined)
                    while r2 == i or r2 == r1:
                        r2 = rng.integers(0, n_combined)
                    mutant_y = pop_y[i] + F * (pop_y[p_idx] - pop_y[i]) + F * (pop_y[r1] - combined_y[r2])

            # Binomial crossover in y-space
            j_rand = rng.integers(0, ndim)
            mask = rng.random(ndim) < CR
            mask[j_rand] = True
            trial_y = np.where(mask, mutant_y, pop_y[i])

            # Map back to x-space for evaluation
            trial = to_x(trial_y)

            # Boundary handling in x-space: midpoint reflection
            below = trial < lb
            above = trial > ub
            trial[below] = (lb[below] + pop[i][below]) / 2
            trial[above] = (ub[above] + pop[i][above]) / 2

            # Evaluate in x-space
            trial_fit = tracker(trial)

            # Greedy selection
            if trial_fit <= fitness[i]:
                archive = np.vstack([archive, pop[i:i+1]]) if len(archive) > 0 else pop[i:i+1].copy()
                success_f.append(F)
                success_cr.append(CR)
                success_delta.append(abs(fitness[i] - trial_fit))
                strategy_successes[strat] += 1
                pop[i] = trial
                pop_y[i] = to_y(trial)  # Update y-space representation
                fitness[i] = trial_fit

        # Trim archive
        if len(archive) > N_init:
            keep = rng.choice(len(archive), N_init, replace=False)
            archive = archive[keep]

        # Update F/CR memory
        if len(success_f) > 0:
            s_f = np.array(success_f)
            s_cr = np.array(success_cr)
            s_delta = np.array(success_delta)
            total = s_delta.sum()
            if total > 0:
                w = s_delta / total
                f_num = np.sum(w * s_f * s_f)
                f_den = np.sum(w * s_f)
                M_F[mem_idx] = f_num / f_den if abs(f_den) > 1e-8 else 0.5
                M_CR[mem_idx] = np.sum(w * s_cr)
            mem_idx = (mem_idx + 1) % H

        # Update strategy credits
        for s in range(n_strategies):
            strategy_success_history[s].append(strategy_successes[s])
            if len(strategy_success_history[s]) > credit_window:
                strategy_success_history[s].pop(0)
            strategy_credits[s] = max(1.0, sum(strategy_success_history[s]))

        # Linear population reduction
        new_N = max(N_min, int(N_init + (N_min - N_init) * tracker.nfe / max_fe))
        if new_N < N:
            best_idx = np.argsort(fitness[:N])[:new_N]
            pop = pop[best_idx]
            fitness = fitness[best_idx]
            N = new_N

        # Restart check
        current_best = float(np.min(fitness[:N]))
        if current_best < best_so_far - 1e-12:
            best_so_far = current_best
            stag_counter = 0
        else:
            stag_counter += 1

        if stag_counter >= stag_window and N > N_min * 2:
            half = N // 2
            worst_idx = np.argsort(fitness[:N])[half:]
            for wi in worst_idx:
                pop[wi] = rng.uniform(lb, ub)
                fitness[wi] = tracker(pop[wi])
                if tracker.nfe >= max_fe:
                    break
            strategy_credits = np.ones(n_strategies)
            strategy_success_history = [[] for _ in range(n_strategies)]
            stag_counter = 0
            restart_count += 1
            best_so_far = float(np.min(fitness[:N]))

        # Late-stage local search (after 80% budget) — in x-space
        if tracker.nfe >= 0.8 * max_fe:
            ls_gen_counter += 1
            if ls_gen_counter >= ls_interval:
                ls_gen_counter = 0
                best_i = np.argmin(fitness[:N])
                x_best = pop[best_i].copy()
                ls_maxfev = min(50 * ndim, max_fe - tracker.nfe)
                if ls_maxfev > ndim:
                    from scipy.optimize import minimize as scipy_minimize
                    try:
                        res = scipy_minimize(
                            tracker, x_best, method='Nelder-Mead',
                            options={'maxfev': ls_maxfev, 'xatol': 1e-10, 'fatol': 1e-10}
                        )
                        if res.fun < fitness[best_i]:
                            pop[best_i] = np.clip(res.x, lb, ub)
                            fitness[best_i] = res.fun
                    except (OptimumReached, Exception):
                        pass

        gen += 1

    elapsed = time.time() - start
    return {
        "function": bf.name, "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class, "family": "DE",
        "algorithm": display_name, "pop_size": N_init,
        "best_fitness": float(tracker.best_fitness),
        "nfe_used": int(tracker.nfe), "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2), "max_fe": max_fe,
        "ndim": NDIM, "status": "OK",
        "restart_count": restart_count,
        "n_transform_updates": n_transform_updates,
        "update_freq": update_freq,
        "ema_alpha": ema_alpha,
        "freeze_below_pop": freeze_below_pop,
    }


def run_mealpy(bf, func, family, algo_name, max_fe, seed, cma_ratio=None):
    """Run a mealpy algorithm and return result dict."""
    from mealpy import FloatVar

    # Lazy imports — only import the algorithm we need
    # The cma_ratio is specifically for CMAPreconditionedPSO and AdaptiveCMAPSO (as max_cma_ratio)
    _adaptive_cma_kwargs = {"max_cma_ratio": cma_ratio or 0.5}
    constructors = {
        "OriginalPSO": lambda: __import__("mealpy.swarm_based.PSO", fromlist=["OriginalPSO"]).OriginalPSO(epoch=_MAX_EPOCH),
        "CL_PSO": lambda: __import__("mealpy.swarm_based.PSO", fromlist=["CL_PSO"]).CL_PSO(epoch=_MAX_EPOCH),
        "C_PSO": lambda: __import__("mealpy.swarm_based.PSO", fromlist=["C_PSO"]).C_PSO(epoch=_MAX_EPOCH),
        "HPSO_TVAC": lambda: __import__("mealpy.swarm_based.PSO", fromlist=["HPSO_TVAC"]).HPSO_TVAC(epoch=_MAX_EPOCH),
        "OriginalDE": lambda: __import__("mealpy.evolutionary_based.DE", fromlist=["OriginalDE"]).OriginalDE(epoch=_MAX_EPOCH, wf=0.8, cr=0.9, strategy=0),
        "JADE": lambda: __import__("mealpy.evolutionary_based.DE", fromlist=["JADE"]).JADE(epoch=_MAX_EPOCH),
        "SADE": lambda: __import__("mealpy.evolutionary_based.DE", fromlist=["SADE"]).SADE(epoch=_MAX_EPOCH),
        "OriginalSHADE": lambda: __import__("mealpy.evolutionary_based.SHADE", fromlist=["OriginalSHADE"]).OriginalSHADE(epoch=_MAX_EPOCH),
        "L_SHADE": lambda: __import__("mealpy.evolutionary_based.SHADE", fromlist=["L_SHADE"]).L_SHADE(epoch=_MAX_EPOCH),
        "LSHADEcnEpSin": lambda: __import__("mealpy.sota_based.LSHADEcnEpSin", fromlist=["OriginalLSHADEcnEpSin"]).OriginalLSHADEcnEpSin(epoch=_MAX_EPOCH),
        "L_SHADE_SF001": lambda: L_SHADE_SF001.create(epoch=_MAX_EPOCH),
        # Rotation-Invariant PSO variants
        "SymmetricBoundaryPSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["SymmetricBoundaryPSO"]).SymmetricBoundaryPSO(epoch=_MAX_EPOCH),
        "AntitheticDirectionPSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["AntitheticDirectionPSO"]).AntitheticDirectionPSO(epoch=_MAX_EPOCH),
        "SparseRotationPSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["SparseRotationPSO"]).SparseRotationPSO(epoch=_MAX_EPOCH),
        "InvariantCoefficientPSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["InvariantCoefficientPSO"]).InvariantCoefficientPSO(epoch=_MAX_EPOCH),
        "AngleBasedNeighborhoodPSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["AngleBasedNeighborhoodPSO"]).AngleBasedNeighborhoodPSO(epoch=_MAX_EPOCH),
        "RotationSensitivityPSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["RotationSensitivityPSO"]).RotationSensitivityPSO(epoch=_MAX_EPOCH),
        "SuccessAdaptiveFramePSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["SuccessAdaptiveFramePSO"]).SuccessAdaptiveFramePSO(epoch=_MAX_EPOCH),
        "RadialTangentialPSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["RadialTangentialPSO"]).RadialTangentialPSO(epoch=_MAX_EPOCH),
        "LowRankOperatorPSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["LowRankOperatorPSO"]).LowRankOperatorPSO(epoch=_MAX_EPOCH),
        "AdaptiveSubspacePSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["AdaptiveSubspacePSO"]).AdaptiveSubspacePSO(epoch=_MAX_EPOCH),
        "WhitenedPSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["WhitenedPSO"]).WhitenedPSO(epoch=_MAX_EPOCH),
        "MultiFrameIslandPSO": lambda: __import__("mealpy.swarm_based.RotationInvariantPSO", fromlist=["MultiFrameIslandPSO"]).MultiFrameIslandPSO(epoch=_MAX_EPOCH),
        "CMAPreconditionedPSO": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedPSO"]).CMAPreconditionedPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio),
        "AdaptiveCMAPSO": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["AdaptiveCMAPSO"]).AdaptiveCMAPSO(epoch=_MAX_EPOCH, **_adaptive_cma_kwargs),
        # PulseCMAPSO variants: periodic CMA pulses during PSO phase
        "PulseCMAPSO_sw20_pl5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PulseCMAPSO"]).PulseCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, stagnation_window=20, pulse_length=5, max_pulses=10),
        "PulseCMAPSO_sw10_pl5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PulseCMAPSO"]).PulseCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, stagnation_window=10, pulse_length=5, max_pulses=10),
        "PulseCMAPSO_sw20_pl10": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PulseCMAPSO"]).PulseCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, stagnation_window=20, pulse_length=10, max_pulses=5),
        # LMCMAPreconditionedPSO variants: limited-memory CMA metric learning + PSO
        "LMCMA_PSO_m5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["LMCMAPreconditionedPSO"]).LMCMAPreconditionedPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, m_len=5),
        "LMCMA_PSO_m15": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["LMCMAPreconditionedPSO"]).LMCMAPreconditionedPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, m_len=15),
        "LMCMA_PSO_m50": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["LMCMAPreconditionedPSO"]).LMCMAPreconditionedPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, m_len=50),
        # SpectralCMAPSO variants: eigenvector-aligned whitening + eigenvalue-scaled v_max
        "SpectralCMAPSO_a0.0": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["SpectralCMAPSO"]).SpectralCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, vmax_alpha=0.0),
        "SpectralCMAPSO_a0.25": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["SpectralCMAPSO"]).SpectralCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, vmax_alpha=0.25),
        "SpectralCMAPSO_a0.5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["SpectralCMAPSO"]).SpectralCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, vmax_alpha=0.5),
        "SpectralCMAPSO_a1.0": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["SpectralCMAPSO"]).SpectralCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, vmax_alpha=1.0),
        # CMAPreconditionedSHADE variants: CMA metric learning + L_SHADE in whitened space
        "CMA_L_SHADE_5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedSHADE"]).CMAPreconditionedSHADE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05),
        "CMA_L_SHADE_15": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedSHADE"]).CMAPreconditionedSHADE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15),
        # CMAPreconditionedDE variants: CMA metric learning + DE with configurable mutation geometry
        "CMA_DE_STANDARD_5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedDE"]).CMAPreconditionedDE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, precond_mode="standard"),
        "CMA_DE_FULL_Y_5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedDE"]).CMAPreconditionedDE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, precond_mode="full_y"),
        "CMA_DE_PRECOND_5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedDE"]).CMAPreconditionedDE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, precond_mode="precond"),
        # CMAPreconditionedDE at higher budgets (resolving P10 inconclusive finding)
        "CMA_DE_STANDARD_15": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedDE"]).CMAPreconditionedDE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, precond_mode="standard"),
        "CMA_DE_FULL_Y_15": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedDE"]).CMAPreconditionedDE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, precond_mode="full_y"),
        "CMA_DE_PRECOND_15": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedDE"]).CMAPreconditionedDE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, precond_mode="precond"),
        "CMA_DE_STANDARD_30": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedDE"]).CMAPreconditionedDE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.30, precond_mode="standard"),
        "CMA_DE_FULL_Y_30": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedDE"]).CMAPreconditionedDE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.30, precond_mode="full_y"),
        "CMA_DE_PRECOND_30": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedDE"]).CMAPreconditionedDE(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.30, precond_mode="precond"),
        # Active CMA+PSO variants: negative covariance updates
        "ActiveCMA_PSO_5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedPSO"]).CMAPreconditionedPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, active_cma=True),
        "ActiveCMA_PSO_10": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedPSO"]).CMAPreconditionedPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.10, active_cma=True),
        "ActiveCMA_PSO_15": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedPSO"]).CMAPreconditionedPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, active_cma=True),
        # Population sizing sweep: CMA+PSO with non-default pop_size
        "CMA_PSO_5_P30": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedPSO"]).CMAPreconditionedPSO(epoch=_MAX_EPOCH, pop_size=30, cma_ratio=cma_ratio or 0.05),
        "CMA_PSO_5_P50": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedPSO"]).CMAPreconditionedPSO(epoch=_MAX_EPOCH, pop_size=50, cma_ratio=cma_ratio or 0.05),
        "CMA_PSO_5_P200": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["CMAPreconditionedPSO"]).CMAPreconditionedPSO(epoch=_MAX_EPOCH, pop_size=200, cma_ratio=cma_ratio or 0.05),
        # RuntimeSelectionCMAPSO variants: runtime Phase 2 selection based on CMA features
        "RuntimeSel_default": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["RuntimeSelectionCMAPSO"]).RuntimeSelectionCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15),
        "RuntimeSel_k5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["RuntimeSelectionCMAPSO"]).RuntimeSelectionCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, kappa_threshold=5.0),
        "RuntimeSel_k3": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["RuntimeSelectionCMAPSO"]).RuntimeSelectionCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, kappa_threshold=3.0),
        "RuntimeSel_ent08": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["RuntimeSelectionCMAPSO"]).RuntimeSelectionCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, entropy_threshold=0.8),
        "RuntimeSel_allPSO": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["RuntimeSelectionCMAPSO"]).RuntimeSelectionCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, kappa_threshold=8.0, entropy_threshold=0.11),
        # PycmaCMAPSO variants: pycma CMA-ES Phase 1 + HPSO-TVAC Phase 2
        "PycmaCMA_PSO_5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PycmaCMAPSO"]).PycmaCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, cma_popsize=0),
        "PycmaCMA_PSO_5_P100": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PycmaCMAPSO"]).PycmaCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, cma_popsize=100),
        "PycmaCMA_PSO_10": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PycmaCMAPSO"]).PycmaCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.10, cma_popsize=0),
        "PycmaCMA_PSO_15": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PycmaCMAPSO"]).PycmaCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, cma_popsize=0),
        "PycmaCMA_PSO_15_P100": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PycmaCMAPSO"]).PycmaCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, cma_popsize=100),
        # PycmaRuntimeSelectionCMAPSO variants: pycma features + runtime Phase 2 selection
        "PycmaRtSel_default": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PycmaRuntimeSelectionCMAPSO"]).PycmaRuntimeSelectionCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, cma_popsize=0, kappa_threshold=4.0),
        "PycmaRtSel_k3": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PycmaRuntimeSelectionCMAPSO"]).PycmaRuntimeSelectionCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, cma_popsize=0, kappa_threshold=3.0),
        "PycmaRtSel_k5": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PycmaRuntimeSelectionCMAPSO"]).PycmaRuntimeSelectionCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, cma_popsize=0, kappa_threshold=5.0),
        "PycmaRtSel_allPSO": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["PycmaRuntimeSelectionCMAPSO"]).PycmaRuntimeSelectionCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, cma_popsize=0, kappa_threshold=8.0, entropy_threshold=0.11),
        # WindowedCMAPSO variants: alternating CMA/PSO windows with warm-start
        "WindowedCMA_w5_p20": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["WindowedCMAPSO"]).WindowedCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, cma_window=5, pso_window=20),
        "WindowedCMA_w10_p30": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["WindowedCMAPSO"]).WindowedCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, cma_window=10, pso_window=30),
        "WindowedCMA_w2_p8": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["WindowedCMAPSO"]).WindowedCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.05, cma_window=2, pso_window=8),
        "WindowedCMA_w5_p20_10": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["WindowedCMAPSO"]).WindowedCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.10, cma_window=5, pso_window=20),
        # WindowedDDCMAPSO variants: alternating DDCMA/PSO windows with state preservation
        "WinDDCMA_w5_p20": lambda: __import__("mealpy.swarm_based.DDCMAPreconditionedPSO", fromlist=["WindowedDDCMAPSO"]).WindowedDDCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.10, ddcma_window=5, pso_window=20),
        "WinDDCMA_w5_p30": lambda: __import__("mealpy.swarm_based.DDCMAPreconditionedPSO", fromlist=["WindowedDDCMAPSO"]).WindowedDDCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.10, ddcma_window=5, pso_window=30),
        "WinDDCMA_w10_p30": lambda: __import__("mealpy.swarm_based.DDCMAPreconditionedPSO", fromlist=["WindowedDDCMAPSO"]).WindowedDDCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.10, ddcma_window=10, pso_window=30),
        "WinDDCMA_w10_p20_15": lambda: __import__("mealpy.swarm_based.DDCMAPreconditionedPSO", fromlist=["WindowedDDCMAPSO"]).WindowedDDCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, ddcma_window=10, pso_window=20),
        # DecoupledCMAPSO variants: decoupled CMA/PSO population sizes (P20)
        "DecoupledCMA_p15": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["DecoupledCMAPSO"]).DecoupledCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, cma_pop_size=15),
        "DecoupledCMA_p30": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["DecoupledCMAPSO"]).DecoupledCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.15, cma_pop_size=30),
        # P20.5: larger populations and active CMA variants
        "DecoupledCMA_p40": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["DecoupledCMAPSO"]).DecoupledCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.30, cma_pop_size=40),
        "DecoupledCMA_p50": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["DecoupledCMAPSO"]).DecoupledCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.30, cma_pop_size=50),
        "DecoupledCMA_p30_active": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["DecoupledCMAPSO"]).DecoupledCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.30, cma_pop_size=30, active_cma=True),
        "DecoupledCMA_p40_active": lambda: __import__("mealpy.swarm_based.CMAPreconditionedPSO", fromlist=["DecoupledCMAPSO"]).DecoupledCMAPSO(epoch=_MAX_EPOCH, cma_ratio=cma_ratio or 0.30, cma_pop_size=40, active_cma=True),
    }

    if algo_name == "CMAPreconditionedPSO":
        if cma_ratio is None:
            raise ValueError("cma_ratio must be provided for CMAPreconditionedPSO")
        algo = constructors[algo_name]()
    elif algo_name == "AdaptiveCMAPSO":
        algo = constructors[algo_name]()
    elif algo_name.startswith("PulseCMAPSO"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("LMCMA_PSO"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("SpectralCMAPSO"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("CMA_L_SHADE"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("CMA_DE_"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("ActiveCMA_PSO"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("CMA_PSO_5_P"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("RuntimeSel"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("PycmaCMA_PSO"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("PycmaRtSel_"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("WindowedCMA_"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("WinDDCMA_"):
        algo = constructors[algo_name]()
    elif algo_name.startswith("DecoupledCMA_"):
        algo = constructors[algo_name]()
    else:
        algo = constructors[algo_name]()

    # Fix epoch for CMA+PSO variants under NFE termination:
    # cma_epochs = max(2, int(cma_ratio * epoch)), so epoch must reflect
    # the actual number of epochs available, not the _MAX_EPOCH ceiling.
    if hasattr(algo, 'cma_ratio') and max_fe is not None:
        actual_epochs = max_fe // algo.pop_size
        algo.epoch = actual_epochs

    tracker = TrackingObjective(func.evaluate, func.f_global, stop_on_optimum=True)

    problem = {
        "bounds": FloatVar(lb=func.lb, ub=func.ub),
        "obj_func": tracker,
        "minmax": "min",
        "name": bf.name,
        "log_to": None,
    }
    termination = {"max_fe": max_fe}

    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            g_best = algo.solve(problem, seed=seed, termination=termination)
            best_fitness = float(g_best.target.fitness)
            nfe_used = int(algo.nfe_counter)
        except OptimumReached:
            best_fitness = float(tracker.best_fitness)
            nfe_used = int(tracker.nfe)
    elapsed = time.time() - start

    result = {
        "function": bf.name,
        "bbob_id": bf.bbob_id,
        "difficulty_class": bf.difficulty_class,
        "family": family,
        "algorithm": algo_name,
        "pop_size": int(algo.pop_size),
        "best_fitness": best_fitness,
        "nfe_used": nfe_used,
        "nfe_at_optimum": tracker.nfe_at_optimum,
        "time_seconds": round(elapsed, 2),
        "max_fe": max_fe,
        "ndim": NDIM,
        "status": "OK",
    }

    # Phase telemetry for CMA+PSO variants (P19 instrumentation)
    if hasattr(algo, '_best_at_transition') and algo._best_at_transition is not None:
        phase1_nfe = int(algo.cma_epochs * algo.pop_size)
        result["nfe_phase1"] = phase1_nfe
        result["nfe_phase2"] = int(nfe_used - phase1_nfe)
        result["best_end_phase1"] = float(algo._best_at_transition)
        result["phase2_improved"] = bool(best_fitness < algo._best_at_transition)
        result["phase2_improvement"] = float(algo._best_at_transition - best_fitness)

    return result


def main():
    global NDIM, BENCHMARK_FUNCTIONS

    algo_name = sys.argv[1]
    family = sys.argv[2]
    bf_index = int(sys.argv[3])
    max_fe = int(sys.argv[4])
    seed = int(sys.argv[5])
    cma_ratio = None # Initialize cma_ratio to None
    if len(sys.argv) > 6: # Optional cma_ratio argument
        try:
            cma_ratio = float(sys.argv[6])
        except ValueError:
            pass # Keep cma_ratio as None if parsing fails, will be caught by CMAPreconditionedPSO constructor if needed

    n_ensembles = None
    if len(sys.argv) > 7:
        try:
            n_ensembles = int(sys.argv[7])
        except ValueError:
            pass

    # Optional ndim override (position 8) for multi-dimension experiments
    if len(sys.argv) > 8:
        try:
            override_ndim = int(sys.argv[8])
            if override_ndim > 0:
                NDIM = override_ndim
                from pso_de_hard_functions import create_benchmark_functions
                BENCHMARK_FUNCTIONS = create_benchmark_functions(NDIM)
        except ValueError:
            pass

    # Optional suite selection (position 9) for hard-mode experiments
    if len(sys.argv) > 9:
        suite_name = sys.argv[9]
        if suite_name in ("hardmode", "p19", "p22", "p25"):
            from hardmode_functions import create_hardmode_functions
            BENCHMARK_FUNCTIONS = create_hardmode_functions(NDIM)
        elif suite_name in ("p24", "p26", "p28", "p29", "p30", "p31", "p32", "p33", "p34", "p35", "p36", "p38", "p41", "p44", "p46", "p47", "p48", "p49"):
            # Combined suite: standard (already loaded) + hard-mode
            from hardmode_functions import create_hardmode_functions
            hm_funcs = create_hardmode_functions(NDIM)
            BENCHMARK_FUNCTIONS = list(BENCHMARK_FUNCTIONS) + list(hm_funcs)

    bf = BENCHMARK_FUNCTIONS[bf_index]
    func = bf.create_func()

    try:
        if algo_name == "CMA-ES":
            result = run_cmaes(bf, func, max_fe, seed)
        elif algo_name == "BIPOP-CMA-ES":
            result = run_bipop_cmaes(bf, func, max_fe, seed)
        elif algo_name == "HT-DDCMA":
            hp = float(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 0.1
            hd = int(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 3
            result = run_ht_ddcma(
                bf, func, max_fe, seed, ht_prob=hp, ht_df=hd)
        elif algo_name == "SR-DDCMA":
            bk = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 5
            wc = float(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 10.0
            result = run_sr_ddcma(
                bf, func, max_fe, seed, buffer_k=bk, weight_clip=wc)
        elif algo_name == "CC-DDCMA-RG":
            gs = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 10
            nc = int(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 15
            result = run_cc_ddcma(
                bf, func, max_fe, seed, group_size=gs, n_cycles=nc,
                variant="random")
        elif algo_name == "CC-DDCMA-DG":
            nc = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 15
            result = run_cc_ddcma(
                bf, func, max_fe, seed, n_cycles=nc, variant="dg")
        elif algo_name == "TabuDDCMA":
            cov = float(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 0.1
            inh = sys.argv[11].lower() == "true" if len(sys.argv) > 11 else False
            result = run_tabu_ddcma(bf, func, max_fe, seed, coverage=cov, inherit=inh)
        elif algo_name == "BIPOP-DDCMA":
            result = run_bipop_ddcma(bf, func, max_fe, seed)
        elif family == "pypop7":
            result = run_pypop7(bf, func, algo_name, max_fe, seed)
        elif algo_name == "ddCMA+PSO":
            result = run_ddcma_pso(bf, func, max_fe, seed, cma_ratio)
        elif algo_name == "xNES+PSO":
            result = run_xnes_pso(bf, func, max_fe, seed, cma_ratio)
        elif algo_name == "EnsembleCMA+PSO":
            result = run_ensemble_cma_pso(bf, func, max_fe, seed, cma_ratio,
                                          n_ensembles=n_ensembles or 2)
        elif algo_name == "FullSpace+PSO":
            result = run_fullspace_cma_pso(bf, func, max_fe, seed, cma_ratio)
        elif algo_name == "DualSpace+PSO":
            result = run_dualspace_cma_pso(bf, func, max_fe, seed, cma_ratio)
        elif algo_name == "CapFirstPycma":
            result = run_capfirst_pycma_pso(bf, func, max_fe, seed, cma_ratio)
        elif algo_name == "BIPOP+PSO":
            result = run_bipop_pso(bf, func, max_fe, seed, cma_ratio)
        elif algo_name == "IPOP+PSO":
            result = run_bipop_pso(bf, func, max_fe, seed, cma_ratio, ipop_only=True)
        elif algo_name == "BlockDiagCMA+PSO":
            bd_tau = float(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 0.2
            bd_cap = int(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 20
            result = run_block_diagonal_cma_pso(bf, func, max_fe, seed,
                                                 cma_ratio=cma_ratio or 0.02,
                                                 tau=bd_tau, block_cap=bd_cap)
        elif algo_name == "PilotPortfolio":
            pb = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 5000
            mg = float(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 0.05
            result = run_pilot_portfolio(bf, func, max_fe, seed,
                                          pilot_budget=pb, margin=mg)
        elif algo_name == "PilotPortfolio3":
            pb = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 5000
            mg = float(sys.argv[11]) if len(sys.argv) > 11 else 0.0
            result = run_pilot_portfolio_3(bf, func, max_fe, seed,
                                            pilot_budget=pb, margin=float(mg))
        elif algo_name == "InheritPortfolio3":
            pb = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 3000
            mg = float(sys.argv[11]) if len(sys.argv) > 11 else 0.0
            result = run_inherit_portfolio_3(bf, func, max_fe, seed,
                                              pilot_budget=pb, margin=float(mg))
        elif algo_name == "StagnPort3":
            pb = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 3000
            mg = float(sys.argv[11]) if len(sys.argv) > 11 else 0.0
            st = float(sys.argv[12]) if len(sys.argv) > 12 else 0.01
            sw = float(sys.argv[13]) if len(sys.argv) > 13 else 0.10
            fc = float(sys.argv[14]) if len(sys.argv) > 14 else 0.25
            result = run_stagnation_portfolio_3(
                bf, func, max_fe, seed, pilot_budget=pb, margin=float(mg),
                stag_threshold=st, stag_window_frac=sw, first_check_frac=fc)
        elif algo_name == "CurvePortfolio3":
            ip = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 3000
            ec = int(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 15000
            es = int(sys.argv[12]) if len(sys.argv) > 12 and sys.argv[12] != "0" else 2000
            result = run_curve_portfolio_3(bf, func, max_fe, seed,
                                            initial_pilot=ip, extend_cap=ec,
                                            extend_step=es)
        elif algo_name == "HedgePortfolio3":
            pb = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 3000
            al = float(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 0.7
            result = run_hedge_portfolio_3(bf, func, max_fe, seed,
                                            pilot_budget=pb, alpha=al)
        elif algo_name == "PilotPortfolio4":
            pb = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 2000
            mg = float(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 0.0
            cr4 = float(sys.argv[12]) if len(sys.argv) > 12 and sys.argv[12] != "0" else 0.20
            result = run_pilot_portfolio_4(
                bf, func, max_fe, seed, pilot_budget=pb, margin=mg,
                fourth_cma_ratio=cr4)
        elif algo_name == "ProjPort3":
            pb = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 1500
            pd = int(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 0
            kt = float(sys.argv[12]) if len(sys.argv) > 12 and sys.argv[12] != "0" else 100.0
            result = run_projected_pilot_portfolio_3(
                bf, func, max_fe, seed, pilot_budget=pb,
                proj_dim=pd if pd > 0 else None, kappa_threshold=kt)
        elif algo_name == "WhitenMLSH":
            uf = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 25
            ea = float(sys.argv[12]) if len(sys.argv) > 12 and sys.argv[12] != "0" else 0.3
            fp = int(float(sys.argv[13])) if len(sys.argv) > 13 and sys.argv[13] != "0" else 100
            result = run_whitened_mlshade_rl(
                bf, func, max_fe, seed, update_freq=uf, ema_alpha=ea,
                freeze_below_pop=fp)
        elif algo_name == "DDCMA+mLSH":
            cr = cma_ratio if cma_ratio is not None else 0.20
            result = run_ddcma_mlshade(bf, func, max_fe, seed, cma_ratio=cr)
        elif algo_name == "HeteroBIPOP":
            sched = sys.argv[10] if len(sys.argv) > 10 and sys.argv[10] != "0" else "round_robin"
            mr = int(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 9
            result = run_heterogeneous_bipop(
                bf, func, max_fe, seed, schedule=sched, max_restarts=mr)
        elif algo_name == "AdaptPilot3":
            mn = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] != "0" else 500
            mx = int(sys.argv[11]) if len(sys.argv) > 11 and sys.argv[11] != "0" else 3000
            ss = int(sys.argv[12]) if len(sys.argv) > 12 and sys.argv[12] != "0" else 500
            sr = float(sys.argv[13]) if len(sys.argv) > 13 else 0.8
            result = run_adaptive_pilot_portfolio_3(
                bf, func, max_fe, seed,
                min_pilot=mn, max_pilot=mx, step_size=ss, stop_ratio=sr)
        elif algo_name == "L-SRTDE":
            result = run_lsrtde(bf, func, max_fe, seed)
        elif algo_name == "mLSHADE-RL-lite":
            result = run_mlshade_rl_lite(bf, func, max_fe, seed)
        else:
            result = run_mealpy(bf, func, family, algo_name, max_fe, seed, cma_ratio=cma_ratio)
    except Exception as e:
        import traceback
        result = {
            "function": bf.name,
            "family": family,
            "algorithm": algo_name,
            "status": f"ERROR: {type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
            "max_fe": max_fe,
            "ndim": NDIM,
        }

    print("__RESULT__" + json.dumps(result))


if __name__ == "__main__":
    main()
