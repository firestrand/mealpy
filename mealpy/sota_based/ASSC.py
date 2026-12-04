#!/usr/bin/env python
# Created by "Gemini" based on the paper "Morphological-Spectral Evolution"
# --------------------------------------------------%

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent
from scipy.optimize import minimize
from scipy import stats
from scipy.interpolate import interp1d
import numpy.fft as fft
import cma
from sklearn.mixture import GaussianMixture


class _PolishBudgetReached(Exception):
    """Stop L-BFGS-B before a finite difference exceeds the evaluation budget."""


class ASSC(Optimizer):
    """
    The original version of: Adaptive Spectral-Spatial Coevolution (ASSC)
    """

    def __init__(self, epoch: int = 2000, pop_size: int = 100, n_min: int = 4,
                 p_best_rate: float = 0.1, kp: float = 3.0,
                 n_ela_samples: int = 100, decomp_freq: int = 10,
                 gmm_max_components: int = 5, final_polish_budget_rate: float = 0.1,
                 cma_generations: int = 20, spectral_smoothing_cutoff: float = 0.5, **kwargs) -> None:
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.n_min = self.validator.check_int("n_min", n_min, [3, 100])
        self.p_best_rate = self.validator.check_float("p_best_rate", p_best_rate, (0, 1.0))
        self.kp = self.validator.check_float("kp", kp, (0, 10.0))
        self.n_ela_samples = self.validator.check_int("n_ela_samples", n_ela_samples, [10, 1000])
        self.decomp_freq = self.validator.check_int("decomp_freq", decomp_freq, [1, 100])
        self.gmm_max_components = self.validator.check_int("gmm_max_components", gmm_max_components, [1, 20])
        self.final_polish_budget_rate = self.validator.check_float("final_polish_budget_rate", final_polish_budget_rate, (0, 1.0))
        self.cma_generations = self.validator.check_int("cma_generations", cma_generations, [5, 200])
        self.spectral_smoothing_cutoff = self.validator.check_float("spectral_smoothing_cutoff", spectral_smoothing_cutoff, (0.0, 1.0))
        self.force_ela_type = kwargs.get("force_ela_type", None)

        self.set_parameters(["epoch", "pop_size", "n_min", "p_best_rate", "kp",
                             "n_ela_samples", "decomp_freq", "gmm_max_components", "final_polish_budget_rate",
                             "cma_generations", "spectral_smoothing_cutoff"])
        self.sort_flag = True

    def check_problem(self, problem, seed) -> None:
        super().check_problem(problem, seed)
        self.seed = seed

    def initialize_variables(self):
        self.pop_size = self.get_parameters()["pop_size"]
        self.final_polish_done = False
        if self.termination and self.termination.max_fe is not None:
            self.max_nfe = self.termination.max_fe
            if self.max_nfe < self.pop_size:
                raise ValueError("max_fe must cover the initial ASSC population")
        else:
            self.max_nfe = self.epoch * self.pop_size
            if self.termination is None:
                self.nfe_counter = 1
        self.final_polish_nfe_start = self.max_nfe * (1 - self.final_polish_budget_rate)
        self.x_top = []
        self.subgroups = []
        self.subgroup_solvers = []
        self.variable_sensitivities = np.array([])
        self.sorted_dims = []
        self.landscape_features = {}
        self.n_init = self.pop_size
        self.miu_f = 0.5
        self.miu_cr = 0.5
        self.H = 5
        self.f_memory = np.ones(self.H) * 0.5
        self.cr_memory = np.ones(self.H) * 0.5
        self.memory_pos = 0

    def _remaining_evaluations(self) -> int:
        if self.termination and self.termination.max_fe is not None:
            return max(0, self.termination.max_fe - self.nfe_counter)
        return self.max_nfe

    def _neur_ela_analysis(self, sample_pop):
        self.logger.info("Performing NeurELA Analysis (simplified)...")
        if self.force_ela_type:
            self.landscape_features['type'] = self.force_ela_type
            self.logger.info(f"ELA type forced to: '{self.force_ela_type}'")
            return
        fitness_values = np.array([agent.target.fitness for agent in sample_pop])
        skewness = stats.skew(fitness_values)
        kurt = stats.kurtosis(fitness_values)
        self.landscape_features['skewness'] = skewness
        self.landscape_features['kurtosis'] = kurt
        if kurt > 1.0:
            self.landscape_features['type'] = 'multimodal'
        elif abs(skewness) > 1.0:
            self.landscape_features['type'] = 'rotated'
        else:
            self.landscape_features['type'] = 'unimodal'
        self.logger.info(f"ELA results: skewness={skewness:.2f}, kurtosis={kurt:.2f} -> classified as '{self.landscape_features['type']}'")

    def _sensitivity_analysis(self, n_samples=3):
        self.logger.info("Performing Sensitivity Analysis...")
        sensitivities = np.zeros(self.problem.n_dims)
        sample_pop = self.get_sorted_population(self.pop, self.problem.minmax)[0][:n_samples]
        remaining = self._remaining_evaluations()
        for base_agent in sample_pop:
            if remaining < self.problem.n_dims:
                break
            base_fitness = base_agent.target.fitness
            for i in range(self.problem.n_dims):
                perturbed_solution = base_agent.solution.copy()
                perturbation = (self.problem.ub[i] - self.problem.lb[i]) * 0.01
                perturbed_solution[i] += perturbation
                perturbed_solution = self.correct_solution(perturbed_solution)
                perturbed_fitness = self.get_target(perturbed_solution).fitness
                sensitivities[i] += abs(base_fitness - perturbed_fitness)
            remaining -= self.problem.n_dims
        self.variable_sensitivities = sensitivities / n_samples
        self.sorted_dims = np.argsort(self.variable_sensitivities)[::-1]

    def _pv_dg_decomposition(self):
        self._sensitivity_analysis()
        self.subgroups = [self.sorted_dims]
        landscape_type = self.landscape_features.get('type', 'unimodal')
        if self.problem.n_dims > 1 and landscape_type in ['rotated', 'multimodal']:
            solver = 'wscma'
        else:
            solver = 'lsrtde'
        self.subgroup_solvers = [solver]
        self.logger.info(f"Performing Pv-DG Decomposition (simplified). Found {len(self.subgroups)} subgroups. Assigned solver: '{solver}'")

    def _run_lsrtde_engine(self, epoch, subgroup_pop, subgroup_dims):
        trial_pop = []
        pop_size = len(subgroup_pop)
        if not self.x_top:
            self.x_top = self.get_sorted_population(self.pop, self.problem.minmax)[0]
        p_best_count = max(1, int(len(self.x_top) * self.p_best_rate))

        list_f = []
        list_cr = []

        for i in range(min(pop_size, self._remaining_evaluations())):
            cr = stats.norm.rvs(loc=self.miu_cr, scale=0.1, random_state=self.generator)
            cr = np.clip(cr, 0, 1)
            f = stats.cauchy.rvs(loc=self.miu_f, scale=0.1, random_state=self.generator)
            if f <= 0:
                f = stats.cauchy.rvs(loc=self.miu_f, scale=0.1, random_state=self.generator)
            f = np.clip(f, 0, 1)

            list_f.append(f)
            list_cr.append(cr)

            x_i = subgroup_pop[i]
            p_best_idx = self.generator.integers(0, p_best_count)
            x_p_best = self.x_top[p_best_idx]
            r1, r2 = self.generator.choice(list(set(range(pop_size)) - {i}), 2, replace=False)
            x_r1, x_r2 = subgroup_pop[r1], subgroup_pop[r2]
            r3_idx = self.generator.integers(0, len(self.x_top))
            x_r3 = self.x_top[r3_idx]
            mutant_vector = x_r1.solution + f * (x_p_best.solution - x_i.solution) + f * (x_r2.solution - x_r3.solution)

            j_rand = self.generator.integers(0, self.problem.n_dims)
            crossover_mask = self.generator.random(self.problem.n_dims) < cr
            crossover_mask[j_rand] = True
            trial_solution = np.where(crossover_mask, mutant_vector, x_i.solution)

            trial_agent = self.generate_empty_agent(self.correct_solution(trial_solution))
            trial_pop.append(trial_agent)

        return trial_pop, list_f, list_cr

    def _run_wscma_engine(self, epoch, subgroup_pop, subgroup_dims):
        self.logger.info(f"Running WS-CMA Engine on dims: {subgroup_dims}.")
        n_gmm_samples = max(10, int(0.2 * len(self.x_top)))
        top_solutions = np.array([agent.solution for agent in self.x_top[:n_gmm_samples]])

        best_gmm = None
        best_bic = np.inf

        n_components_range = range(1, self.gmm_max_components + 1)
        for n_components in n_components_range:
            if n_components > len(top_solutions): break
            try:
                gmm = GaussianMixture(n_components=n_components, random_state=self.seed)
                gmm.fit(top_solutions)
                bic = gmm.bic(top_solutions)
                if bic < best_bic:
                    best_bic = bic
                    best_gmm = gmm
            except ValueError:
                continue

        cma_opts = {'seed': self.seed, 'verbose': -9, 'verb_log': 0, 'bounds': [self.problem.lb, self.problem.ub]}

        x0 = self.g_best.solution
        sigma0 = (self.problem.ub[0] - self.problem.lb[0]) / 5
        es = cma.CMAEvolutionStrategy(x0, sigma0, cma_opts)

        if best_gmm is not None:
            best_component_idx = best_gmm.predict(x0.reshape(1, -1))[0]
            cov = best_gmm.covariances_[best_component_idx]
            if cov.ndim == 2 and cov.shape == (self.problem.n_dims, self.problem.n_dims):
                cov = cov + np.eye(self.problem.n_dims) * 1e-8
                es.sm.C = cov
                es.sm.update_now(-1)
                es._updateBDfromSM()
                self.logger.info(f"Warm-starting CMA-ES with GMM covariance (k={best_gmm.n_components}).")
            else:
                self.logger.warning("GMM covariance matrix has incorrect shape, using default.")

        direction = 1 if self.problem.minmax == 'min' else -1
        best = self.g_best
        for _ in range(self.cma_generations):
            remaining = self._remaining_evaluations()
            if es.stop() or remaining == 0:
                break
            solutions = es.ask()
            agents = [self.generate_agent(self.correct_solution(s)) for s in solutions[:remaining]]
            for agent in agents:
                if agent.is_better_than(best, self.problem.minmax):
                    best = agent
            if len(agents) < len(solutions):
                break
            es.tell(solutions, [direction * agent.target.fitness for agent in agents])
        return best


    def _local_search_chain(self, best_agent: Agent) -> Agent:
        self.logger.info("Performing final polish with Local Search Chain (L-BFGS-B).")
        best = best_agent
        direction = 1 if self.problem.minmax == 'min' else -1

        def objective(x: np.ndarray) -> float:
            nonlocal best
            if self._remaining_evaluations() == 0:
                raise _PolishBudgetReached
            candidate = self.generate_agent(self.correct_solution(x.copy()))
            if candidate.is_better_than(best, self.problem.minmax):
                best = candidate
            return direction * candidate.target.fitness

        bounds = list(zip(self.problem.lb, self.problem.ub))
        try:
            minimize(objective, best_agent.solution, method='L-BFGS-B', bounds=bounds, options={'maxiter': 100, 'ftol': 1e-8})
        except _PolishBudgetReached:
            return best
        return best

    def greedy_selection_and_adaptation(self, pop, trial_pop, list_f, list_cr):
        pop_new = []
        successful_f = []
        successful_cr = []
        for i, (agent, trial) in enumerate(zip(pop, trial_pop)):
            if trial.is_better_than(agent, self.problem.minmax):
                pop_new.append(trial)
                successful_f.append(list_f[i])
                successful_cr.append(list_cr[i])
            else:
                pop_new.append(agent)

        if len(successful_f) > 0:
            self.f_memory[self.memory_pos] = np.mean(successful_f)
            self.cr_memory[self.memory_pos] = np.mean(successful_cr)
            self.memory_pos = (self.memory_pos + 1) % self.H
            self.miu_f = np.mean(self.f_memory)
            self.miu_cr = np.mean(self.cr_memory)
        return pop_new + pop[len(trial_pop):]


    def evolve(self, epoch):
        if epoch == 1:
            self._neur_ela_analysis(self.pop)
            self._pv_dg_decomposition()
            self.x_top = self.get_sorted_population(self.pop, self.problem.minmax)[0]
        progress = min(1.0, self.nfe_counter / self.max_nfe)
        current_pop_size = round(self.n_init - (self.n_init - self.n_min) * progress)
        if len(self.pop) > current_pop_size:
            self.pop = self.get_sorted_population(self.pop, self.problem.minmax)[0][:current_pop_size]
            self.pop_size = len(self.pop)
        if (epoch > 1) and (epoch % self.decomp_freq == 0):
             self._pv_dg_decomposition()
        if self.nfe_counter < self.final_polish_nfe_start:
            if self.subgroup_solvers[0] == 'lsrtde':
                trial_pop, list_f, list_cr = self._run_lsrtde_engine(epoch, self.pop, self.subgroups[0])
                if self.mode not in self.AVAILABLE_MODES:
                    for agent in trial_pop:
                        agent.target = self.get_target(agent.solution)
                else:
                    trial_pop = self.update_target_for_population(trial_pop)
                self.pop = self.greedy_selection_and_adaptation(self.pop, trial_pop, list_f, list_cr)
            else:
                candidate = self._run_wscma_engine(epoch, self.pop, self.subgroups[0])
                if candidate.is_better_than(self.pop[-1], self.problem.minmax):
                    self.pop[-1] = candidate
            self.x_top = self.get_sorted_and_trimmed_population(self.x_top + self.pop, self.n_init, self.problem.minmax)
        else:
            if not self.final_polish_done:
                candidate = self._local_search_chain(self.g_best)
                if candidate.is_better_than(self.g_best, self.problem.minmax):
                    self.pop[-1] = candidate
                self.final_polish_done = True
