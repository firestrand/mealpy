#!/usr/bin/env python
# Created by: Firestrand
# Email: firestrand@gmail.com
# License: GNU General Public License v3.0
# --------------------------------------------------%

import numpy as np
import warnings
from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent


class DDCMAPreconditionedPSO(Optimizer):
    """
    dd-CMA-Preconditioned Particle Swarm Optimization

    Runs dd-CMA (Diagonal Decoding CMA-ES) for an initial fraction of the budget to
    estimate the landscape's covariance structure via separate diagonal scaling d and
    correlation matrix sqrt_c, then freezes the whitening transform T = inv_sqrt_c @ diag(1/d)
    and runs HPSO-TVAC in the whitened coordinate space for the remaining budget.

    dd-CMA is particularly effective because it adapts per-coordinate scaling (diagonal)
    separately from rotation (correlation), giving it faster convergence on problems
    with mixed separable/non-separable structure.

    Hyper-parameters should fine-tune in approximate range to get faster convergence:
        + cma_ratio (float): [0.01, 0.5], fraction of epochs for dd-CMA phase, default=0.05
        + ci (float): [0.3, 1.0], HPSO-TVAC c initial, default=0.5
        + cf (float): [0.0, 0.3], HPSO-TVAC c final, default=0.1

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar
    >>> from mealpy.swarm_based import DDCMAPreconditionedPSO
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30, name="delta"),
    >>>     "obj_func": objective_function,
    >>>     "minmax": "min",
    >>> }
    >>>
    >>> model = DDCMAPreconditionedPSO.DDCMAPreconditionedPSO(epoch=1000, pop_size=50)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")

    References
    ~~~~~~~~~~
    [1] Akimoto, Y. and Hansen, N., 2020. Diagonal acceleration for covariance matrix
    adaptation evolution strategies. Evolutionary Computation, 28(3), pp.405-435.
    [2] Ghasemi, M., Aghaei, J. and Hadipour, M., 2017. New self-organising hierarchical
    PSO with jumping time-varying acceleration coefficients. Electronics Letters, 53(20).
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.05, ci=0.5, cf=0.1, **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            cma_ratio: fraction of epochs used for dd-CMA phase, default = 0.05
            ci: HPSO-TVAC c initial, default = 0.5
            cf: HPSO-TVAC c final, default = 0.1
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.cma_ratio = self.validator.check_float("cma_ratio", cma_ratio, [0.01, 0.5])
        self.ci = self.validator.check_float("ci", ci, [0.3, 1.0])
        self.cf = self.validator.check_float("cf", cf, [0, 0.3])
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "ci", "cf"])
        self.sort_flag = False
        self.is_parallelizable = False

    def initialize_variables(self):
        ndim = self.problem.n_dims
        self.cma_epochs = max(2, int(self.cma_ratio * self.epoch))

        # --- dd-CMA state ---
        # Selection weights (positive and negative)
        n_ind = self.pop_size
        w_apo = np.log((n_ind + 1.0) / 2.0) - np.log(np.arange(n_ind) + 1.0)
        pos_w = w_apo > 0
        neg_w = w_apo < 0
        w_apo[pos_w] /= np.sum(np.abs(w_apo[pos_w]))
        w_apo[neg_w] /= np.sum(np.abs(w_apo[neg_w]))
        self._mu_eff = 1.0 / np.sum(w_apo[pos_w] ** 2)
        self._mu_eff_neg = 1.0 / np.sum(w_apo[neg_w] ** 2)

        # Step-size adaptation
        self._c_s = (self._mu_eff + 2.0) / (ndim + self._mu_eff + 5.0)
        self._d_s = 1.0 + self._c_s + 2.0 * max(0.0, np.sqrt((self._mu_eff - 1.0) / (ndim + 1.0)) - 1.0)
        self._e_chi = np.sqrt(ndim) * (1.0 - 1.0 / (4.0 * ndim) + 1.0 / (21.0 * ndim ** 2))

        # Covariance (correlation matrix) adaptation
        mu_apo = self._mu_eff + 1.0 / self._mu_eff - 2.0 + n_ind / (2.0 * (n_ind + 5.0))
        m_full = ndim * (ndim + 1) / 2
        self._c_1 = 1.0 / (2.0 * (m_full / ndim + 1.0) * (ndim + 1.0) ** 0.75 + self._mu_eff / 2.0)
        self._c_w = min(mu_apo * self._c_1, 1.0 - self._c_1)
        self._c_c = np.sqrt(self._mu_eff * self._c_1) / 2.0

        self._w = w_apo.copy()
        self._w[neg_w] *= min(1.0 + self._c_1 / self._c_w, 1.0 + 2.0 * self._mu_eff_neg / (self._mu_eff + 2.0))

        # Diagonal adaptation
        m_diag = ndim
        self._c_1_d = 1.0 / (2.0 * (m_diag / ndim + 1.0) * (ndim + 1.0) ** 0.75 + self._mu_eff / 2.0)
        self._c_w_d = min(mu_apo * self._c_1_d, 1.0 - self._c_1_d)
        self._c_c_d = np.sqrt(self._mu_eff * self._c_1_d) / 2.0

        self._w_d = w_apo.copy()
        self._w_d[neg_w] *= min(1.0 + self._c_1_d / self._c_w_d, 1.0 + 2.0 * self._mu_eff_neg / (self._mu_eff + 2.0))

        # Eigen update frequency
        self._beta_eig = 10 * ndim
        self._t_eig = max(1, int(1.0 / (self._beta_eig * (self._c_1 + self._c_w))))

        # dd-CMA dynamic state
        self._dd_sigma = 0.25 * np.mean(self.problem.ub - self.problem.lb)
        self._dd_d = self._dd_sigma * np.ones(ndim)  # diagonal scaling
        self._dd_sigma = 1.0  # sigma absorbed into d
        self._dd_mean = None
        self._dd_sqrt_c = np.eye(ndim)      # sqrt of correlation matrix
        self._dd_inv_sqrt_c = np.eye(ndim)  # inverse sqrt of correlation matrix
        self._dd_p_s = np.zeros(ndim)       # conjugate evolution path for sigma
        self._dd_p_c = np.zeros(ndim)       # evolution path for covariance
        self._dd_p_c_d = np.zeros(ndim)     # evolution path for diagonal
        self._dd_cm = np.zeros((ndim, ndim))  # cumulative correlation update
        self._dd_sqrt_eig_va = np.ones(ndim)
        self._dd_gamma_s = 0.0
        self._dd_gamma_c = 0.0
        self._dd_gamma_d = 0.0
        self._dd_n_gen = 0

        # --- PSO state (set at transition) ---
        self._cma_initialized = False
        self._pso_initialized = False
        self.transform = None       # T = inv_sqrt_c @ diag(1/d)
        self.inv_transform = None   # T^{-1} = diag(d) @ sqrt_c
        self.v_max_y = None

    def generate_empty_agent(self, solution=None):
        if solution is None:
            solution = self.problem.generate_solution(encoded=True)
        velocity = np.zeros(self.problem.n_dims)
        local_pos = solution.copy()
        return Agent(solution=solution, velocity=velocity, local_solution=local_pos)

    def generate_agent(self, solution=None):
        agent = self.generate_empty_agent(solution)
        agent.target = self.get_target(agent.solution)
        agent.local_target = agent.target.copy()
        return agent

    def amend_solution(self, solution):
        condition = np.logical_and(self.problem.lb <= solution, solution <= self.problem.ub)
        pos_rand = self.generator.uniform(self.problem.lb, self.problem.ub)
        return np.where(condition, solution, pos_rand)

    def evolve(self, epoch):
        if not self._cma_initialized:
            pop_solutions = np.array([a.solution for a in self.pop])
            self._dd_mean = np.mean(pop_solutions, axis=0)
            self._cma_initialized = True

        if epoch <= self.cma_epochs:
            self._evolve_ddcma(epoch)
        else:
            if not self._pso_initialized:
                self._transition_to_pso()
            self._evolve_pso(epoch)

    # ------------------------------------------------------------------
    # Phase 1: dd-CMA (diagonal decoding CMA-ES)
    # ------------------------------------------------------------------

    def _evolve_ddcma(self, epoch):
        ndim = self.problem.n_dims
        n_ind = self.pop_size
        d = self._dd_d
        sigma = self._dd_sigma
        sqrt_c = self._dd_sqrt_c
        inv_sqrt_c = self._dd_inv_sqrt_c
        mean = self._dd_mean

        # Sample offspring: x = mean + sigma * d * (z @ sqrt_c)
        z_all = np.empty((n_ind, ndim))
        cz_all = np.empty((n_ind, ndim))
        pop_new = []
        for k in range(n_ind):
            z_all[k] = self.generator.standard_normal(ndim)
            cz_all[k] = z_all[k] @ sqrt_c
            x = mean + sigma * d * cz_all[k]
            pos = self.correct_solution(x)
            agent = self.generate_agent(pos)
            pop_new.append(agent)

        # Sort by fitness
        pop_new = self.get_sorted_population(pop_new, self.problem.minmax)[0]

        # Reorder z and cz to match sorted population
        # We need to match pop_new order to the original sampling order
        # Since get_sorted_population returns sorted agents, we need the fitness ordering
        fitnesses = np.array([a.target.fitness for a in pop_new])
        # Actually, pop_new is already sorted. We need to track which original index each came from.
        # Simpler: re-extract z from (x - mean) / (sigma * d)
        order_z = np.empty((n_ind, ndim))
        for k in range(n_ind):
            # Recover the z that generated this solution
            diff = (pop_new[k].solution - mean) / (sigma * d + 1e-30)
            order_z[k] = diff @ inv_sqrt_c
        zz = order_z

        # Weighted recombination
        pos_w = self._w > 0
        wz = np.dot(self._w[pos_w], zz[:np.sum(pos_w)])
        wcz = np.zeros(ndim)
        for i in range(np.sum(pos_w)):
            wcz += self._w[pos_w][i] * (zz[i] @ sqrt_c)

        old_mean = mean.copy()
        mean = mean + sigma * d * wcz

        # Update step-size via CSA
        self._dd_p_s = (1.0 - self._c_s) * self._dd_p_s + \
            np.sqrt(self._c_s * (2.0 - self._c_s) * self._mu_eff) * wz
        self._dd_gamma_s = (1.0 - self._c_s) ** 2 * self._dd_gamma_s + self._c_s * (2.0 - self._c_s)
        norm_ps = np.linalg.norm(self._dd_p_s)
        sigma *= np.exp(self._c_s / self._d_s * (norm_ps / self._e_chi - np.sqrt(self._dd_gamma_s)))

        # h_sigma indicator
        h_s = float(norm_ps ** 2 / self._dd_gamma_s < (2.0 + 4.0 / (ndim + 1.0)) * ndim)

        # Evolution path for correlation
        self._dd_p_c = (1.0 - self._c_c) * self._dd_p_c + \
            h_s * np.sqrt(self._c_c * (2.0 - self._c_c) * self._mu_eff) * d * wcz
        self._dd_gamma_c = (1.0 - self._c_c) ** 2 * self._dd_gamma_c + h_s * self._c_c * (2.0 - self._c_c)

        # Covariance matrix update (correlation part via cm)
        d_p = (self._dd_p_c / d) @ inv_sqrt_c
        pw = self._w > 0
        nw = self._w < 0
        n_pos = np.sum(pw)
        n_neg = np.sum(nw)

        rank_mu_pos = np.dot(zz[:n_pos].T * self._w[pw], zz[:n_pos]) - np.sum(self._w[pw]) * np.eye(ndim)

        if n_neg > 0:
            z_neg = zz[n_pos:n_pos + n_neg]
            norms_neg = np.linalg.norm(z_neg, axis=1)
            norms_neg = np.maximum(norms_neg, 1e-30)
            rank_mu_neg = np.dot(
                (z_neg.T * (self._w[nw] * ndim / norms_neg ** 2)), z_neg
            ) - np.sum(self._w[nw]) * np.eye(ndim)
        else:
            rank_mu_neg = np.zeros((ndim, ndim))

        self._dd_cm += self._c_1 * (np.outer(d_p, d_p) - self._dd_gamma_c * np.eye(ndim)) + \
            self._c_w * (rank_mu_pos + rank_mu_neg)

        # Diagonal evolution path
        self._dd_p_c_d = (1.0 - self._c_c_d) * self._dd_p_c_d + \
            h_s * np.sqrt(self._c_c_d * (2.0 - self._c_c_d) * self._mu_eff) * d * wcz
        self._dd_gamma_d = (1.0 - self._c_c_d) ** 2 * self._dd_gamma_d + h_s * self._c_c_d * (2.0 - self._c_c_d)

        # Diagonal update
        pwd = self._w_d > 0
        nwd = self._w_d < 0
        n_pos_d = np.sum(pwd)
        n_neg_d = np.sum(nwd)

        eig_va = self._c_1_d * ((self._dd_p_c_d / d) @ inv_sqrt_c) ** 2 - self._c_1_d * self._dd_gamma_d
        eig_va += self._c_w_d * np.dot(self._w_d[pwd], zz[:n_pos_d] ** 2)
        if n_neg_d > 0:
            z_neg_d = zz[n_pos_d:n_pos_d + n_neg_d]
            norms_neg_d = np.linalg.norm(z_neg_d, axis=1)
            norms_neg_d = np.maximum(norms_neg_d, 1e-30)
            eig_va += self._c_w_d * np.dot(
                self._w_d[nwd] * ndim / norms_neg_d ** 2, z_neg_d ** 2
            )
        eig_va -= self._c_w_d * np.sum(self._w_d)

        # Diagonal update with safeguard (Eq.29 + Eq.31)
        cond_ratio = max(1.0, np.max(self._dd_sqrt_eig_va) / max(np.min(self._dd_sqrt_eig_va), 1e-30) - 2.0 + 1.0)
        d *= np.exp(eig_va / (2.0 * cond_ratio))

        # Periodic eigen decomposition of cumulative correlation update
        self._dd_n_gen += 1
        if self._dd_n_gen % self._t_eig == 0:
            try:
                min_eig = np.min(np.linalg.eigvalsh(self._dd_cm))
                alpha = min(0.75 / max(abs(min_eig), 1e-30), 1.0)
                c = sqrt_c @ (np.eye(ndim) + alpha * self._dd_cm) @ sqrt_c

                sqrt_diag = np.sqrt(np.maximum(np.diag(c), 1e-30))
                d *= sqrt_diag
                c = (c / sqrt_diag[:, None]) / sqrt_diag[None, :]  # correlation matrix

                eig_vals, eig_vecs = np.linalg.eigh(c)
                eig_vals = np.maximum(eig_vals, 1e-20)
                self._dd_sqrt_eig_va = np.sqrt(eig_vals)
                sqrt_c = (eig_vecs * self._dd_sqrt_eig_va) @ eig_vecs.T
                inv_sqrt_c = (eig_vecs / self._dd_sqrt_eig_va) @ eig_vecs.T

                if np.all(np.isfinite(sqrt_c)) and np.all(np.isfinite(inv_sqrt_c)):
                    self._dd_sqrt_c = sqrt_c
                    self._dd_inv_sqrt_c = inv_sqrt_c
                # Reset cumulative update
                self._dd_cm = np.zeros((ndim, ndim))
            except np.linalg.LinAlgError:
                pass  # keep existing sqrt_c / inv_sqrt_c

        # Store updated state
        self._dd_d = d
        self._dd_sigma = sigma
        self._dd_mean = mean

        # Elitist selection
        self.pop = self.get_sorted_population(
            self.pop + pop_new, self.problem.minmax
        )[0][:self.pop_size]

    # ------------------------------------------------------------------
    # Transition: freeze whitening transform from dd-CMA's d and sqrt_c
    # ------------------------------------------------------------------

    def _transition_to_pso(self):
        """Compute whitening transform from dd-CMA's diagonal d and correlation sqrt_c."""
        self._pso_initialized = True
        ndim = self.problem.n_dims

        d = self._dd_d
        inv_sqrt_c = self._dd_inv_sqrt_c
        sqrt_c = self._dd_sqrt_c

        try:
            # Whitening: T = inv_sqrt_c @ diag(1/d)
            inv_d = 1.0 / np.maximum(np.abs(d), 1e-30)
            self.transform = inv_sqrt_c * inv_d[np.newaxis, :]

            # Inverse: T^{-1} = diag(d) @ sqrt_c
            self.inv_transform = d[:, np.newaxis] * sqrt_c

            if not (np.all(np.isfinite(self.transform)) and
                    np.all(np.isfinite(self.inv_transform))):
                raise ValueError("Non-finite transform")
        except (np.linalg.LinAlgError, ValueError):
            self.transform = np.eye(ndim)
            self.inv_transform = np.eye(ndim)

        # Velocity bounds in y-space
        x_range = self.problem.ub - self.problem.lb
        self.v_max_y = 0.5 * np.abs(self.transform) @ x_range
        self.v_max_y = np.maximum(self.v_max_y, 1e-10)

        # Initialize PSO personal bests and y-space velocities
        for agent in self.pop:
            agent.velocity = self.generator.uniform(-0.1, 0.1, ndim) * self.v_max_y
            agent.local_solution = agent.solution.copy()
            agent.local_target = agent.target.copy()

    # ------------------------------------------------------------------
    # Phase 2: HPSO-TVAC in whitened coordinates y = T x
    # ------------------------------------------------------------------

    def _evolve_pso(self, epoch):
        ndim = self.problem.n_dims

        pso_epoch = epoch - self.cma_epochs - 1
        pso_total = max(1, self.epoch - self.cma_epochs)
        c_it = ((self.cf - self.ci) * (pso_epoch / pso_total)) + self.ci

        g_best_y = self.transform @ self.g_best.solution

        for idx in range(self.pop_size):
            y_i = self.transform @ self.pop[idx].solution
            y_pbest = self.transform @ self.pop[idx].local_solution

            idx_k = self.generator.integers(0, self.pop_size)
            w = self.generator.normal()
            while np.abs(w - 1.0) < 0.01:
                w = self.generator.normal()
            c1_it = np.abs(w) ** (c_it * w)
            c2_it = np.abs(1 - w) ** (c_it / (1 - w))

            y_k_pbest = self.transform @ self.pop[idx_k].local_solution
            r1 = self.generator.uniform(0, 1, ndim)
            r2 = self.generator.uniform(0, 1, ndim)

            v_new = (
                c1_it * r1 * (y_pbest - y_i)
                + c2_it * r2 * (g_best_y + y_k_pbest - 2 * y_i)
            )

            v_new = np.where(
                v_new == 0,
                np.sign(0.5 - self.generator.uniform()) * self.generator.uniform() * self.v_max_y,
                v_new,
            )
            v_new = np.clip(v_new, -self.v_max_y, self.v_max_y)

            y_new = y_i + v_new
            x_new = self.inv_transform @ y_new
            x_new = self.correct_solution(x_new)
            target = self.get_target(x_new)

            self.pop[idx].velocity = v_new
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=x_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=x_new.copy(), local_target=target.copy())


class WindowedDDCMAPSO(DDCMAPreconditionedPSO):
    """
    Windowed dd-CMA-Preconditioned PSO

    Alternates between short DDCMA windows and PSO windows in a repeating cycle,
    preserving all DDCMA internal state (diagonal scaling d, correlation sqrt_c,
    evolution paths, cumulative updates) across windows. Unlike WindowedCMAPSO
    (which must reset CMA evolution paths between windows), DDCMA's diagonal-decoding
    structure naturally supports state preservation, avoiding the cold-start problem.

    State machine: ddcma -> pso -> ddcma -> pso -> ... -> pso_tail
    The whitening transform is recomputed after each DDCMA window, so PSO operates
    in a progressively refined preconditioned space.

    Links:
        1. Akimoto, Y. and Hansen, N. (2020). Diagonal Acceleration for Covariance
           Matrix Adaptation Evolution Strategies.

    Notes:
        - Total DDCMA budget is controlled by `cma_ratio` (fraction of total epochs)
        - DDCMA state is fully preserved between windows (no path reset, no sigma
          recalibration) — only the mean is re-centered on the current global best
        - PSO HPSO-TVAC coefficients are scheduled by cumulative PSO epoch count
          (not wall-clock epoch) to maintain proper exploration-exploitation balance
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.10,
                 ddcma_window=5, pso_window=20,
                 ci=0.5, cf=0.1, **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            cma_ratio: total fraction of epochs used for dd-CMA, default = 0.10
            ddcma_window: number of DDCMA epochs per window, default = 5
            pso_window: number of PSO epochs per window, default = 20
            ci: HPSO-TVAC c initial, default = 0.5
            cf: HPSO-TVAC c final, default = 0.1
        """
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=ci, cf=cf, **kwargs)
        self.ddcma_window = self.validator.check_int("ddcma_window", ddcma_window, [2, 50])
        self.pso_window = self.validator.check_int("pso_window", pso_window, [5, 200])
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "ddcma_window",
                             "pso_window", "ci", "cf"])
        self.is_parallelizable = False

    def initialize_variables(self):
        super().initialize_variables()
        # Total DDCMA budget across all windows
        self.total_ddcma_budget = max(2, int(self.cma_ratio * self.epoch))
        self._ddcma_epochs_used = 0
        self._total_pso_epochs = 0
        self._expected_total_pso = max(1, self.epoch - self.total_ddcma_budget)

        # Window state machine
        self._phase = "ddcma"  # start in DDCMA
        self._window_epochs_remaining = min(self.ddcma_window, self.total_ddcma_budget)
        self._window_count = 0

        # Diagnostics
        self.window_transitions = []  # list of (epoch, from_phase, to_phase)

    def _warm_start_ddcma(self):
        """Resume DDCMA from preserved state, re-centering on current best.

        Unlike WindowedCMAPSO which resets evolution paths and recalibrates sigma,
        we preserve ALL DDCMA state. Only the mean is updated to the current
        global best so DDCMA samples near the search frontier.
        """
        # Re-center mean on current best position
        self._dd_mean = self.g_best.solution.copy()
        # All other state preserved: _dd_d, _dd_sqrt_c, _dd_inv_sqrt_c,
        # _dd_p_s, _dd_p_c, _dd_p_c_d, _dd_cm, _dd_sigma,
        # _dd_sqrt_eig_va, _dd_gamma_s/c/d, _dd_n_gen

        # Reset PSO initialized flag so _transition_to_pso() runs after this window
        self._pso_initialized = False

    def _evolve_pso_windowed(self, epoch):
        """PSO with TVAC coefficients based on cumulative PSO epoch count."""
        ndim = self.problem.n_dims

        # Use cumulative PSO epochs for TVAC scheduling (not wall-clock epoch)
        pso_epoch = self._total_pso_epochs
        pso_total = max(1, self._expected_total_pso)
        c_it = ((self.cf - self.ci) * (pso_epoch / pso_total)) + self.ci

        g_best_y = self.transform @ self.g_best.solution

        for idx in range(self.pop_size):
            y_i = self.transform @ self.pop[idx].solution
            y_pbest = self.transform @ self.pop[idx].local_solution

            idx_k = self.generator.integers(0, self.pop_size)
            w = self.generator.normal()
            while np.abs(w - 1.0) < 0.01:
                w = self.generator.normal()
            c1_it = np.abs(w) ** (c_it * w)
            c2_it = np.abs(1 - w) ** (c_it / (1 - w))

            y_k_pbest = self.transform @ self.pop[idx_k].local_solution
            r1 = self.generator.uniform(0, 1, ndim)
            r2 = self.generator.uniform(0, 1, ndim)

            v_new = (
                c1_it * r1 * (y_pbest - y_i)
                + c2_it * r2 * (g_best_y + y_k_pbest - 2 * y_i)
            )

            v_new = np.where(
                v_new == 0,
                np.sign(0.5 - self.generator.uniform()) * self.generator.uniform() * self.v_max_y,
                v_new,
            )
            v_new = np.clip(v_new, -self.v_max_y, self.v_max_y)

            y_new = y_i + v_new
            x_new = self.inv_transform @ y_new
            x_new = self.correct_solution(x_new)
            target = self.get_target(x_new)

            self.pop[idx].velocity = v_new
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=x_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=x_new.copy(), local_target=target.copy())

    def evolve(self, epoch):
        if not self._cma_initialized:
            pop_solutions = np.array([a.solution for a in self.pop])
            self._dd_mean = np.mean(pop_solutions, axis=0)
            self._cma_initialized = True

        if self._phase == "ddcma":
            self._evolve_ddcma(epoch)
            self._ddcma_epochs_used += 1
            self._window_epochs_remaining -= 1

            if self._window_epochs_remaining <= 0:
                # DDCMA window finished -> transition to PSO
                self._transition_to_pso()
                self._phase = "pso"
                self._window_epochs_remaining = self.pso_window
                self._window_count += 1
                self.window_transitions.append((int(epoch), "ddcma", "pso"))

        elif self._phase == "pso":
            self._evolve_pso_windowed(epoch)
            self._total_pso_epochs += 1
            self._window_epochs_remaining -= 1

            if self._window_epochs_remaining <= 0:
                if self._ddcma_epochs_used < self.total_ddcma_budget:
                    # DDCMA budget remains -> warm-start DDCMA
                    self._warm_start_ddcma()
                    self._phase = "ddcma"
                    remaining_ddcma = self.total_ddcma_budget - self._ddcma_epochs_used
                    self._window_epochs_remaining = min(self.ddcma_window, remaining_ddcma)
                    self.window_transitions.append((int(epoch), "pso", "ddcma"))
                else:
                    # DDCMA budget exhausted -> pure PSO tail
                    self._phase = "pso_tail"
                    self.window_transitions.append((int(epoch), "pso", "pso_tail"))

        elif self._phase == "pso_tail":
            self._evolve_pso_windowed(epoch)
            self._total_pso_epochs += 1
