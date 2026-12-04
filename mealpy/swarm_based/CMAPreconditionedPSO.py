#!/usr/bin/env python
# Created by: Firestrand
# Email: firestrand@gmail.com
# License: GNU General Public License v3.0
# --------------------------------------------------%

import numpy as np
import warnings
from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent


class CMAPreconditionedPSO(Optimizer):
    """
    CMA-Preconditioned Particle Swarm Optimization

    Runs CMA-ES for an initial fraction of the budget to estimate the landscape's
    covariance structure C, then freezes the whitening transform T = C^{-1/2} and
    runs HPSO-TVAC in the whitened coordinate space y = Tx for the remaining budget.

    This hybrid answers whether PSO's weakness on rotated functions stems from lack
    of preconditioning (fixable) versus fundamental swarm dynamics limitations (not
    fixable without changing the algorithm family).

    Hyper-parameters should fine-tune in approximate range to get faster convergence:
        + cma_ratio (float): [0.05, 0.5], fraction of epochs for CMA-ES phase, default=0.15
        + ci (float): [0.3, 1.0], HPSO-TVAC c initial, default=0.5
        + cf (float): [0.0, 0.3], HPSO-TVAC c final, default=0.1

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar
    >>> from mealpy.swarm_based import CMAPreconditionedPSO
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
    >>> model = CMAPreconditionedPSO.CMAPreconditionedPSO(epoch=1000, pop_size=50)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")

    References
    ~~~~~~~~~~
    [1] Hansen, N. and Ostermeier, A., 2001. Completely derandomized self-adaptation
    in evolution strategies. Evolutionary computation, 9(2), pp.159-195.
    [2] Ghasemi, M., Aghaei, J. and Hadipour, M., 2017. New self-organising hierarchical
    PSO with jumping time-varying acceleration coefficients. Electronics Letters, 53(20).
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.15, ci=0.5, cf=0.1, active_cma=False, **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            cma_ratio: fraction of epochs used for CMA-ES phase, default = 0.15
            ci: HPSO-TVAC c initial, default = 0.5
            cf: HPSO-TVAC c final, default = 0.1
            active_cma: if True, use active CMA-ES with negative covariance updates, default = False
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.cma_ratio = self.validator.check_float("cma_ratio", cma_ratio, [0.001, 0.5])
        self.ci = self.validator.check_float("ci", ci, [0.3, 1.0])
        self.cf = self.validator.check_float("cf", cf, [0, 0.3])
        self.active_cma = bool(active_cma)
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "ci", "cf", "active_cma"])
        self.sort_flag = False
        self.is_parallelizable = False

    def initialize_variables(self):
        ndim = self.problem.n_dims
        # Epochs 1..epoch, CMA phase runs for first cma_epochs of them
        self.cma_epochs = max(2, int(self.cma_ratio * self.epoch))

        # --- CMA-ES state (population-independent parts) ---
        self.cma_sigma = 0.3 * np.mean(self.problem.ub - self.problem.lb)
        self.cma_C = np.eye(ndim)
        self.cma_p_sigma = np.zeros(ndim)
        self.cma_p_c = np.zeros(ndim)

        # Selection and recombination weights
        mu = self.pop_size // 2
        self.cma_mu = mu
        raw_w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.cma_weights = raw_w / raw_w.sum()
        self.cma_mu_eff = 1.0 / np.sum(self.cma_weights ** 2)

        # Adaptation learning rates (from Hansen 2001)
        cs = (self.cma_mu_eff + 2) / (ndim + self.cma_mu_eff + 5)
        self.cma_cs = cs
        self.cma_ds = 1 + 2 * max(0, np.sqrt((self.cma_mu_eff - 1) / (ndim + 1)) - 1) + cs
        self.cma_cc = (4 + self.cma_mu_eff / ndim) / (ndim + 4 + 2 * self.cma_mu_eff / ndim)
        self.cma_c1 = 2 / ((ndim + 1.3) ** 2 + self.cma_mu_eff)
        self.cma_cmu = min(
            1 - self.cma_c1,
            2 * (self.cma_mu_eff - 2 + 1 / self.cma_mu_eff) / ((ndim + 2) ** 2 + self.cma_mu_eff),
        )
        self.cma_chi_n = np.sqrt(ndim) * (1 - 1 / (4 * ndim) + 1 / (21 * ndim ** 2))

        # --- Active CMA: negative weights for worst-ranked solutions ---
        if self.active_cma:
            n_neg = self.pop_size - mu
            # Raw log weights for worst-ranked individuals (negative values)
            raw_w_neg = np.log(mu + 0.5) - np.log(np.arange(1, n_neg + 1))
            # Normalize absolute values to sum to 1
            w_neg_abs_norm = raw_w_neg / raw_w_neg.sum()
            # mu_eff for negative weights
            self.cma_mu_eff_neg = 1.0 / np.sum(w_neg_abs_norm ** 2)
            # Alpha scaling for positive-definiteness (Hansen 2016)
            alpha_mu = 1 + self.cma_c1 / self.cma_cmu
            alpha_mu_eff = 1 + 2 * self.cma_mu_eff_neg / (self.cma_mu_eff + 2)
            alpha_posdef = (1 - self.cma_c1 - self.cma_cmu) / (ndim * self.cma_cmu)
            self.cma_alpha_neg = min(alpha_mu, alpha_mu_eff, alpha_posdef)
            # Final negative weights: negative sign, scaled by alpha
            self.cma_weights_neg = -self.cma_alpha_neg * w_neg_abs_norm
        else:
            self.cma_weights_neg = None
            self.cma_alpha_neg = 0.0
            self.cma_mu_eff_neg = 0.0

        # --- PSO state (set at transition) ---
        self._cma_initialized = False
        self._pso_initialized = False
        self.cma_mean = None
        self.transform = None       # T = C^{-1/2}
        self.inv_transform = None   # T^{-1} = C^{1/2}
        self.v_max_y = None         # velocity clamp in y-space
        # --- Phase telemetry (P19 instrumentation) ---
        self._best_at_transition = None
        self._transition_epoch = None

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
        # epoch starts at 1 in mealpy's solve() loop
        if not self._cma_initialized:
            pop_solutions = np.array([a.solution for a in self.pop])
            self.cma_mean = np.mean(pop_solutions, axis=0)
            self._cma_initialized = True

        if epoch <= self.cma_epochs:
            self._evolve_cma(epoch)
        else:
            if not self._pso_initialized:
                self._transition_to_pso(epoch)
            self._evolve_pso(epoch)

    # ------------------------------------------------------------------
    # Phase 1: CMA-ES  (estimate landscape covariance)
    # ------------------------------------------------------------------

    def _evolve_cma(self, epoch):
        ndim = self.problem.n_dims

        # Eigendecomposition of C for sampling
        try:
            eigenvalues, B = np.linalg.eigh(self.cma_C)
            eigenvalues = np.maximum(eigenvalues, 1e-20)
        except np.linalg.LinAlgError:
            eigenvalues = np.ones(ndim)
            B = np.eye(ndim)

        D = np.sqrt(eigenvalues)
        inv_D = 1.0 / D
        # BD = B @ diag(D) via broadcasting
        # invsqrtC = B @ diag(1/D) @ B.T
        invsqrtC = (B * inv_D[np.newaxis, :]) @ B.T

        # Sample new population from N(mean, sigma^2 * C)
        pop_new = []
        for _ in range(self.pop_size):
            z = self.generator.standard_normal(ndim)
            x = self.cma_mean + self.cma_sigma * ((B * D[np.newaxis, :]) @ z)
            pos = self.correct_solution(x)
            agent = self.generate_agent(pos)
            pop_new.append(agent)

        pop_new = self.get_sorted_population(pop_new, self.problem.minmax)[0]

        # Weighted recombination of mu best
        old_mean = self.cma_mean.copy()
        self.cma_mean = np.zeros(ndim)
        for i in range(self.cma_mu):
            self.cma_mean += self.cma_weights[i] * pop_new[i].solution
        diff = (self.cma_mean - old_mean) / self.cma_sigma

        # Cumulative step-size adaptation path
        self.cma_p_sigma = (1 - self.cma_cs) * self.cma_p_sigma + \
            np.sqrt(self.cma_cs * (2 - self.cma_cs) * self.cma_mu_eff) * (invsqrtC @ diff)

        norm_ps = np.linalg.norm(self.cma_p_sigma)
        threshold = (1.4 + 2 / (ndim + 1)) * self.cma_chi_n * \
            np.sqrt(1 - (1 - self.cma_cs) ** (2 * (epoch + 1)))
        h_sigma = 1.0 if norm_ps < threshold else 0.0

        # Evolution path for covariance
        self.cma_p_c = (1 - self.cma_cc) * self.cma_p_c + \
            h_sigma * np.sqrt(self.cma_cc * (2 - self.cma_cc) * self.cma_mu_eff) * diff

        # Rank-mu update vectors (mu best)
        artmp = np.column_stack(
            [(pop_new[i].solution - old_mean) / self.cma_sigma for i in range(self.cma_mu)]
        )

        # Covariance matrix update
        self.cma_C = (
            (1 - self.cma_c1 - self.cma_cmu +
             (1 - h_sigma) * self.cma_c1 * self.cma_cc * (2 - self.cma_cc)) * self.cma_C
            + self.cma_c1 * np.outer(self.cma_p_c, self.cma_p_c)
            + self.cma_cmu * (artmp * self.cma_weights[np.newaxis, :]) @ artmp.T
        )

        # Active CMA: subtract weighted worst-direction outer products
        # Per-vector Mahalanobis clipping (Hansen 2016): w_j *= n / max(||C^{-1/2} y_j||^2, n)
        # This prevents any single negative direction from dominating the update.
        if self.active_cma and self.cma_weights_neg is not None:
            n_neg = self.pop_size - self.cma_mu
            for i in range(n_neg):
                y_j = (pop_new[self.pop_size - 1 - i].solution - old_mean) / self.cma_sigma
                # Mahalanobis norm squared: ||C^{-1/2} y_j||^2
                z_j = invsqrtC @ y_j
                mahal_sq = np.dot(z_j, z_j)
                # Clip weight: scale by n/max(mahal^2, n) to bound contribution
                clip_factor = ndim / max(mahal_sq, ndim)
                w_clip = np.abs(self.cma_weights_neg[i]) * clip_factor
                self.cma_C -= self.cma_cmu * w_clip * np.outer(y_j, y_j)

        self.cma_C = (self.cma_C + self.cma_C.T) / 2  # enforce symmetry

        # Step-size update
        self.cma_sigma *= np.exp(
            (self.cma_cs / self.cma_ds) * (norm_ps / self.cma_chi_n - 1)
        )

        # Elitist selection
        self.pop = self.get_sorted_population(
            self.pop + pop_new, self.problem.minmax
        )[0][:self.pop_size]

    # ------------------------------------------------------------------
    # Transition: freeze whitening transform
    # ------------------------------------------------------------------

    def _transition_to_pso(self, epoch=None):
        """Compute T = C^{-1/2} from CMA covariance and initialize PSO velocities."""
        self._pso_initialized = True
        # Phase telemetry: record best fitness and epoch at transition
        self._best_at_transition = self.g_best.target.fitness
        self._transition_epoch = epoch
        ndim = self.problem.n_dims

        # Regularize and symmetrize
        C = (self.cma_C + self.cma_C.T) / 2
        reg = 1e-8 * max(np.trace(C) / ndim, 1e-10)
        C += reg * np.eye(ndim)

        try:
            eigenvalues, V = np.linalg.eigh(C)
            eigenvalues = np.maximum(eigenvalues, 1e-20)

            inv_sqrt_D = 1.0 / np.sqrt(eigenvalues)
            self.transform = (V * inv_sqrt_D[np.newaxis, :]) @ V.T

            sqrt_D = np.sqrt(eigenvalues)
            self.inv_transform = (V * sqrt_D[np.newaxis, :]) @ V.T

            if not (np.all(np.isfinite(self.transform)) and
                    np.all(np.isfinite(self.inv_transform))):
                raise ValueError("Non-finite transform")
        except (np.linalg.LinAlgError, ValueError):
            self.transform = np.eye(ndim)
            self.inv_transform = np.eye(ndim)

        # Velocity bounds in y-space: interval-arithmetic bound on transformed range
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

        # Time-varying c parameter (same schedule as HPSO_TVAC)
        pso_epoch = epoch - self.cma_epochs - 1  # 0-based within PSO phase
        pso_total = max(1, self.epoch - self.cma_epochs)
        c_it = ((self.cf - self.ci) * (pso_epoch / pso_total)) + self.ci

        # Transform global best once per iteration
        g_best_y = self.transform @ self.g_best.solution

        for idx in range(self.pop_size):
            # Transform positions to whitened space
            y_i = self.transform @ self.pop[idx].solution
            y_pbest = self.transform @ self.pop[idx].local_solution

            # HPSO-TVAC stochastic acceleration coefficients
            idx_k = self.generator.integers(0, self.pop_size)
            w = self.generator.normal()
            while np.abs(w - 1.0) < 0.01:
                w = self.generator.normal()
            c1_it = np.abs(w) ** (c_it * w)
            c2_it = np.abs(1 - w) ** (c_it / (1 - w))

            y_k_pbest = self.transform @ self.pop[idx_k].local_solution
            r1 = self.generator.uniform(0, 1, ndim)
            r2 = self.generator.uniform(0, 1, ndim)

            # Velocity in whitened space (HPSO-TVAC equation, no inertia)
            v_new = (
                c1_it * r1 * (y_pbest - y_i)
                + c2_it * r2 * (g_best_y + y_k_pbest - 2 * y_i)
            )

            # Replace zero velocities with small random perturbation
            v_new = np.where(
                v_new == 0,
                np.sign(0.5 - self.generator.uniform()) * self.generator.uniform() * self.v_max_y,
                v_new,
            )
            v_new = np.clip(v_new, -self.v_max_y, self.v_max_y)

            # Position update in y-space, then back to x-space
            y_new = y_i + v_new
            x_new = self.inv_transform @ y_new
            x_new = self.correct_solution(x_new)
            target = self.get_target(x_new)

            self.pop[idx].velocity = v_new
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=x_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=x_new.copy(), local_target=target.copy())


class AdaptiveCMAPSO(CMAPreconditionedPSO):
    """
    Adaptive CMA-Preconditioned PSO with metric convergence detection.

    Extends CMAPreconditionedPSO by replacing the fixed CMA budget ratio with an
    adaptive switching policy. Monitors eigenvalue ratio stability and step-size
    stability during the CMA phase, switching to PSO when the metric has converged.

    On easy landscapes (identity-like covariance), CMA converges quickly and the
    algorithm switches early, spending most budget on PSO exploitation. On hard
    ill-conditioned landscapes, CMA needs longer to learn the metric, so the
    algorithm continues CMA until the covariance stabilizes or the max budget is
    reached.

    Hyper-parameters:
        + min_cma_ratio (float): [0.01, 0.5], minimum CMA budget fraction, default=0.05
        + max_cma_ratio (float): [0.1, 0.95], maximum CMA budget fraction, default=0.5
        + stability_window (int): [2, 50], epochs to check for stability, default=5
        + stability_threshold (float): (0, 1], relative change threshold, default=0.01
        + ci (float): [0.3, 1.0], HPSO-TVAC c initial, default=0.5
        + cf (float): [0.0, 0.3], HPSO-TVAC c final, default=0.1

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar
    >>> from mealpy.swarm_based.CMAPreconditionedPSO import AdaptiveCMAPSO
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30),
    >>>     "obj_func": objective_function,
    >>>     "minmax": "min",
    >>> }
    >>>
    >>> model = AdaptiveCMAPSO(epoch=1000, pop_size=50)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")

    References
    ~~~~~~~~~~
    [1] Hansen, N. and Ostermeier, A., 2001. Completely derandomized self-adaptation
    in evolution strategies. Evolutionary computation, 9(2), pp.159-195.
    [2] Ghasemi, M., Aghaei, J. and Hadipour, M., 2017. New self-organising hierarchical
    PSO with jumping time-varying acceleration coefficients. Electronics Letters, 53(20).
    """

    def __init__(self, epoch=10000, pop_size=100, min_cma_ratio=0.05, max_cma_ratio=0.5,
                 stability_window=5, stability_threshold=0.01, ci=0.5, cf=0.1, **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            min_cma_ratio: minimum fraction of epochs for CMA phase, default = 0.05
            max_cma_ratio: maximum fraction of epochs for CMA phase, default = 0.5
            stability_window: number of recent epochs to check for metric stability, default = 5
            stability_threshold: relative change threshold for convergence, default = 0.01
            ci: HPSO-TVAC c initial, default = 0.5
            cf: HPSO-TVAC c final, default = 0.1
        """
        # Pass capped cma_ratio to parent (parent validates [0.05, 0.5]).
        # AdaptiveCMAPSO overrides cma_epochs in initialize_variables using its own max_cma_ratio.
        parent_cma_ratio = min(max_cma_ratio, 0.5)
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=parent_cma_ratio,
                         ci=ci, cf=cf, **kwargs)
        self.min_cma_ratio = self.validator.check_float("min_cma_ratio", min_cma_ratio, [0.01, 0.5])
        self.max_cma_ratio = self.validator.check_float("max_cma_ratio", max_cma_ratio, [0.1, 0.95])
        if self.min_cma_ratio >= self.max_cma_ratio:
            raise ValueError(
                f"min_cma_ratio ({self.min_cma_ratio}) must be less than "
                f"max_cma_ratio ({self.max_cma_ratio})"
            )
        self.stability_window = self.validator.check_int("stability_window", stability_window, [2, 50])
        if stability_threshold <= 0:
            raise ValueError(f"stability_threshold must be positive, got {stability_threshold}")
        self.stability_threshold = stability_threshold
        self.set_parameters(["epoch", "pop_size", "min_cma_ratio", "max_cma_ratio",
                             "stability_window", "stability_threshold", "ci", "cf", "active_cma"])

    def initialize_variables(self):
        super().initialize_variables()
        # Override cma_epochs to use max_cma_ratio (parent set it from cma_ratio)
        self.min_cma_epochs = max(2, int(self.min_cma_ratio * self.epoch))
        self.max_cma_epochs = max(self.min_cma_epochs + 1, int(self.max_cma_ratio * self.epoch))
        self.cma_epochs = self.max_cma_epochs  # will be shortened if metric converges

        # Convergence tracking
        self.condition_history = []
        self.sigma_history = []
        self.cov_change_history = []  # relative Frobenius norm change in C per epoch
        self._prev_cma_C = None
        self.switch_epoch = None
        self._metric_converged = False
        # Eigenvector tracking for detecting rotation convergence
        from collections import deque
        self._eigvec_buffer = deque(maxlen=max(self.stability_window, 2))
        # Mean displacement tracking — detect if CMA is still actively searching
        self._mean_buffer = deque(maxlen=max(self.stability_window, 2))

    def _check_metric_convergence(self, epoch):
        """Check if CMA has fully converged: covariance shape AND search progress.

        Three-stage check:
        1. Condition number slope is flat (eigenvalues stabilized)
        2. If condition is high (>10), eigenvectors must also be stable
        3. CMA mean must have settled (displacement < 1 search radius over window)

        Stage 3 catches cases where covariance converges but CMA is still
        making useful optimization progress (e.g. Schwefel 2.13 where the
        covariance is near-isotropic but the mean is still moving toward
        the basin of attraction).
        """
        if len(self.condition_history) < self.stability_window:
            return False
        if epoch < self.min_cma_epochs:
            return False

        # Stage 1: condition number slope must be flat
        recent_cond = self.condition_history[-self.stability_window:]
        log_cond = np.log(np.maximum(recent_cond, 1e-20))
        x = np.arange(self.stability_window, dtype=float)
        x_mean = x.mean()
        y_mean = log_cond.mean()
        slope = np.sum((x - x_mean) * (log_cond - y_mean)) / max(np.sum((x - x_mean) ** 2), 1e-20)

        if abs(slope) >= self.stability_threshold:
            return False  # eigenvalues still trending

        # Stage 2: for high-condition (anisotropic) cases, check eigenvector stability
        current_condition = self.condition_history[-1]
        if current_condition > 10.0 and len(self._eigvec_buffer) >= self.stability_window:
            V_old = self._eigvec_buffer[0]   # from stability_window epochs ago
            V_new = self._eigvec_buffer[-1]  # current
            # Guard against non-finite eigenvectors from ill-conditioned C
            if not (np.all(np.isfinite(V_old)) and np.all(np.isfinite(V_new))):
                return False
            # Best-matching alignment handles eigenvalue reordering/sign flips
            A = np.abs(V_old.T @ V_new)
            max_per_col = A.max(axis=0)
            alignment = float(max_per_col.min())
            if alignment < 0.95:
                return False  # eigenvectors still rotating

        # Stage 3: CMA mean must have settled — still-moving mean means CMA
        # is actively searching and switching would lose optimization progress.
        # Normalize displacement by search radius (sigma * sqrt(ndim)).
        if len(self._mean_buffer) >= self.stability_window:
            mean_old = self._mean_buffer[0]
            mean_new = self._mean_buffer[-1]
            if np.all(np.isfinite(mean_old)) and np.all(np.isfinite(mean_new)):
                displacement = np.linalg.norm(mean_new - mean_old)
                search_radius = self.cma_sigma * np.sqrt(len(mean_new))
                if search_radius > 1e-20 and displacement > search_radius:
                    return False  # mean still moving > 1 search radius

        return True

    def evolve(self, epoch):
        # epoch starts at 1 in mealpy's solve() loop
        if not self._cma_initialized:
            pop_solutions = np.array([a.solution for a in self.pop])
            self.cma_mean = np.mean(pop_solutions, axis=0)
            self._cma_initialized = True

        if not self._pso_initialized:
            if epoch <= self.max_cma_epochs:
                # Save C before CMA step for change tracking
                C_before = self.cma_C.copy()

                self._evolve_cma(epoch)

                # Track mean position after CMA step
                self._mean_buffer.append(self.cma_mean.copy())

                # Track metric state after CMA step
                try:
                    eigenvalues, eigenvectors = np.linalg.eigh(self.cma_C)
                    eigenvalues = np.maximum(eigenvalues, 1e-20)
                    condition = eigenvalues[-1] / eigenvalues[0]
                    self._eigvec_buffer.append(eigenvectors.copy())
                except np.linalg.LinAlgError:
                    condition = 1.0
                self.condition_history.append(float(condition))
                self.sigma_history.append(float(self.cma_sigma))

                # Track relative covariance change
                c_norm = np.linalg.norm(self.cma_C, 'fro')
                delta_norm = np.linalg.norm(self.cma_C - C_before, 'fro')
                rel_change = delta_norm / max(c_norm, 1e-20)
                self.cov_change_history.append(float(rel_change))

                # Check if metric has converged (only after min_cma_epochs)
                if not self._metric_converged and self._check_metric_convergence(epoch):
                    self._metric_converged = True
                    self.switch_epoch = epoch
                    self.cma_epochs = epoch  # override so PSO phase timing uses actual switch
                    self._transition_to_pso()
                elif epoch == self.max_cma_epochs:
                    # Max CMA budget exhausted on this epoch — force switch
                    self.switch_epoch = epoch
                    self.cma_epochs = epoch
                    self._transition_to_pso()
            else:
                # Safety fallback (should not normally reach here)
                if self.switch_epoch is None:
                    self.switch_epoch = epoch
                    self.cma_epochs = epoch
                self._transition_to_pso()
        else:
            self._evolve_pso(epoch)


class PulseCMAPSO(CMAPreconditionedPSO):
    """
    Pulse CMA-Preconditioned PSO with periodic CMA refreshes during PSO.

    Extends CMAPreconditionedPSO by periodically re-entering short CMA "pulses"
    when PSO stagnates, refreshing the whitening transform with updated covariance
    information. CMA is warm-started from its previous state (covariance preserved,
    evolution paths reset, sigma recalibrated).

    This addresses the fundamental limitation of fixed CMA+PSO where the transform
    is frozen after the initial CMA phase. On functions requiring ongoing adaptation
    (e.g., Schwefel 2.13 with trigonometric coupling, rotated Rosenbrock with curved
    valleys), periodic refreshes allow the metric to track landscape curvature changes
    as PSO explores different regions.

    State machine: Initial CMA Phase -> PSO Phase <-> CMA Pulse (on stagnation)

    Hyper-parameters:
        + pulse_length (int): [2, 50], CMA epochs per pulse, default=5
        + stagnation_window (int): [5, 100], PSO epochs without improvement to trigger pulse, default=20
        + max_pulses (int): [1, 50], maximum number of CMA pulses, default=10
        + cma_ratio (float): [0.05, 0.5], fraction of epochs for initial CMA phase, default=0.15
        + ci (float): [0.3, 1.0], HPSO-TVAC c initial, default=0.5
        + cf (float): [0.0, 0.3], HPSO-TVAC c final, default=0.1

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar
    >>> from mealpy.swarm_based.CMAPreconditionedPSO import PulseCMAPSO
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30),
    >>>     "obj_func": objective_function,
    >>>     "minmax": "min",
    >>> }
    >>>
    >>> model = PulseCMAPSO(epoch=1000, pop_size=50)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")

    References
    ~~~~~~~~~~
    [1] Hansen, N. and Ostermeier, A., 2001. Completely derandomized self-adaptation
    in evolution strategies. Evolutionary computation, 9(2), pp.159-195.
    [2] Ghasemi, M., Aghaei, J. and Hadipour, M., 2017. New self-organising hierarchical
    PSO with jumping time-varying acceleration coefficients. Electronics Letters, 53(20).
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.15,
                 pulse_length=5, stagnation_window=20, max_pulses=10,
                 ci=0.5, cf=0.1, **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            cma_ratio: fraction of epochs for initial CMA phase, default = 0.15
            pulse_length: CMA epochs per pulse, default = 5
            stagnation_window: PSO epochs without improvement to trigger pulse, default = 20
            max_pulses: maximum number of CMA pulses, default = 10
            ci: HPSO-TVAC c initial, default = 0.5
            cf: HPSO-TVAC c final, default = 0.1
        """
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=ci, cf=cf, **kwargs)
        self.pulse_length = self.validator.check_int("pulse_length", pulse_length, [2, 50])
        self.stagnation_window = self.validator.check_int("stagnation_window", stagnation_window, [5, 100])
        self.max_pulses = self.validator.check_int("max_pulses", max_pulses, [1, 50])
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "pulse_length",
                             "stagnation_window", "max_pulses", "ci", "cf", "active_cma"])

    def initialize_variables(self):
        super().initialize_variables()
        # Pulse tracking state
        self._pulse_count = 0
        self._in_pulse = False
        self._pulse_epochs_remaining = 0
        # Rolling window of population-best fitness for rate-of-improvement check
        from collections import deque
        self._fitness_window = deque(maxlen=self.stagnation_window)
        # Diagnostic lists
        self.pulse_trigger_epochs = []
        self.pulse_sigma_resets = []

    def evolve(self, epoch):
        # epoch starts at 1 in mealpy's solve() loop
        if not self._cma_initialized:
            pop_solutions = np.array([a.solution for a in self.pop])
            self.cma_mean = np.mean(pop_solutions, axis=0)
            self._cma_initialized = True

        if epoch <= self.cma_epochs:
            # Initial CMA phase (same as parent)
            self._evolve_cma(epoch)
        elif self._in_pulse:
            # CMA pulse phase
            self._evolve_cma(epoch)
            self._pulse_epochs_remaining -= 1
            if self._pulse_epochs_remaining <= 0:
                self._end_pulse()
        else:
            # PSO phase
            if not self._pso_initialized:
                self._transition_to_pso()
            self._evolve_pso(epoch)
            self._check_and_trigger_pulse(epoch)

    def _check_and_trigger_pulse(self, epoch):
        """Check for PSO stagnation and trigger a CMA pulse if needed.

        Uses rate-of-improvement over the stagnation window rather than
        any-improvement-at-all. This correctly detects slow convergence
        on smooth functions where PSO makes tiny improvements each epoch
        but isn't making meaningful progress.
        """
        if self._pulse_count >= self.max_pulses:
            return

        # Record current population best
        best = min if self.problem.minmax == "min" else max
        current_best = best(a.target.fitness for a in self.pop)
        self._fitness_window.append(current_best)

        if len(self._fitness_window) < self.stagnation_window:
            return

        # Compare oldest to newest in the window
        old_best = self._fitness_window[0]
        improvement = old_best - current_best if self.problem.minmax == "min" else current_best - old_best

        # Relative improvement over the entire window, normalized by scale
        scale = max(abs(old_best), abs(current_best))

        # Trigger pulse if improvement rate is negligible
        # 0.01 = less than 1% total improvement over the window
        if scale == 0 or improvement < 0.01 * scale:
            self._start_pulse(epoch)

    def _start_pulse(self, epoch):
        """Begin a CMA pulse: warm-start CMA from current state."""
        ndim = self.problem.n_dims

        # Record diagnostics
        self.pulse_trigger_epochs.append(int(epoch))
        self._pulse_count += 1

        # Warm-start CMA
        # 1. Center on global best
        self.cma_mean = self.g_best.solution.copy()
        # 2. Keep cma_C (warm-start; previous metric is approximately correct)
        # 3. Reset stale evolution path momentum
        self.cma_p_sigma = np.zeros(ndim)
        self.cma_p_c = np.zeros(ndim)
        # 4. Recalibrate sigma from population spread
        pop_solutions = np.array([a.solution for a in self.pop])
        pop_std = np.std(pop_solutions, axis=0)
        mean_range = np.mean(self.problem.ub - self.problem.lb)
        new_sigma = max(float(np.median(pop_std)), 0.01 * mean_range)
        self.cma_sigma = new_sigma
        self.pulse_sigma_resets.append(float(new_sigma))

        # Enter pulse state
        self._in_pulse = True
        self._pulse_epochs_remaining = self.pulse_length
        self._pso_initialized = False  # will be re-initialized after pulse

    def _end_pulse(self):
        """End CMA pulse: recompute transform and resume PSO."""
        self._in_pulse = False
        self._transition_to_pso()
        # Clear fitness window so stagnation tracking restarts fresh
        self._fitness_window.clear()


class WindowedCMAPSO(CMAPreconditionedPSO):
    """Alternating-window CMA+PSO hybrid.

    Interleaves short CMA windows with PSO windows so the whitening transform
    stays alive throughout optimization, without increasing total CMA budget.

    Schedule: CMA(w1) -> PSO(w2) -> CMA(w1) -> PSO(w2) -> ... -> pure PSO tail

    The CMA covariance C is preserved across windows (warm-start), while evolution
    paths are reset and sigma is recalibrated from population spread.

    Args:
        epoch: Maximum number of iterations (default: 10000)
        pop_size: Population size (default: 100)
        cma_ratio: Total fraction of epochs allocated to CMA (default: 0.05)
        cma_window: Number of CMA epochs per window (default: 5)
        pso_window: Number of PSO epochs per window (default: 20)
        ci: Initial c for HPSO-TVAC schedule (default: 0.5)
        cf: Final c for HPSO-TVAC schedule (default: 0.1)
        active_cma: Whether to use active CMA with negative weights (default: False)
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.05,
                 cma_window=5, pso_window=20,
                 ci=0.5, cf=0.1, active_cma=False, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=ci, cf=cf, active_cma=active_cma, **kwargs)
        self.cma_window = self.validator.check_int("cma_window", cma_window, [2, 50])
        self.pso_window = self.validator.check_int("pso_window", pso_window, [5, 200])
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "cma_window",
                             "pso_window", "ci", "cf", "active_cma"])
        self.is_parallelizable = False

    def initialize_variables(self):
        super().initialize_variables()
        # Total CMA budget across all windows
        self.total_cma_budget = max(2, int(self.cma_ratio * self.epoch))
        self._cma_epochs_used = 0
        self._total_pso_epochs = 0
        self._expected_total_pso = max(1, self.epoch - self.total_cma_budget)

        # Window state machine
        self._phase = "cma"  # start in CMA
        self._window_epochs_remaining = min(self.cma_window, self.total_cma_budget)
        self._window_count = 0

        # Diagnostics
        self.window_transitions = []  # list of (epoch, from_phase, to_phase)

    def evolve(self, epoch):
        # epoch starts at 1 in mealpy's solve() loop
        if not self._cma_initialized:
            pop_solutions = np.array([a.solution for a in self.pop])
            self.cma_mean = np.mean(pop_solutions, axis=0)
            self._cma_initialized = True

        if self._phase == "cma":
            self._evolve_cma(epoch)
            self._cma_epochs_used += 1
            self._window_epochs_remaining -= 1

            if self._window_epochs_remaining <= 0:
                # CMA window finished -> transition to PSO
                self._transition_to_pso()
                self._phase = "pso"
                self._window_epochs_remaining = self.pso_window
                self._window_count += 1
                self.window_transitions.append((int(epoch), "cma", "pso"))

        elif self._phase == "pso":
            self._evolve_pso_windowed(epoch)
            self._total_pso_epochs += 1
            self._window_epochs_remaining -= 1

            if self._window_epochs_remaining <= 0:
                if self._cma_epochs_used < self.total_cma_budget:
                    # CMA budget remains -> warm-start CMA
                    self._warm_start_cma()
                    self._phase = "cma"
                    remaining_cma = self.total_cma_budget - self._cma_epochs_used
                    self._window_epochs_remaining = min(self.cma_window, remaining_cma)
                    self.window_transitions.append((int(epoch), "pso", "cma"))
                else:
                    # CMA budget exhausted -> pure PSO tail
                    self._phase = "pso_tail"
                    self.window_transitions.append((int(epoch), "pso", "pso_tail"))

        elif self._phase == "pso_tail":
            self._evolve_pso_windowed(epoch)
            self._total_pso_epochs += 1

    def _warm_start_cma(self):
        """Warm-start CMA for a new window: mean=g_best, keep C, reset paths, recalibrate sigma."""
        ndim = self.problem.n_dims

        # 1. Center on global best
        self.cma_mean = self.g_best.solution.copy()
        # 2. Keep cma_C unchanged (warm-start; previous metric is approximately correct)
        # 3. Reset stale evolution path momentum
        self.cma_p_sigma = np.zeros(ndim)
        self.cma_p_c = np.zeros(ndim)
        # 4. Recalibrate sigma from population spread
        pop_solutions = np.array([a.solution for a in self.pop])
        pop_std = np.std(pop_solutions, axis=0)
        mean_range = np.mean(self.problem.ub - self.problem.lb)
        new_sigma = max(float(np.median(pop_std)), 0.01 * mean_range)
        self.cma_sigma = new_sigma

        # Reset PSO initialized flag so _transition_to_pso() runs after this CMA window
        self._pso_initialized = False

    def _evolve_pso_windowed(self, epoch):
        """PSO evolution with HPSO-TVAC schedule based on cumulative PSO epochs."""
        ndim = self.problem.n_dims

        # Time-varying c parameter: use cumulative PSO epochs, not global epoch
        pso_epoch = self._total_pso_epochs  # 0-based cumulative
        pso_total = max(1, self._expected_total_pso)
        c_it = ((self.cf - self.ci) * (pso_epoch / pso_total)) + self.ci

        # Transform global best once per iteration
        g_best_y = self.transform @ self.g_best.solution

        for idx in range(self.pop_size):
            # Transform positions to whitened space
            y_i = self.transform @ self.pop[idx].solution
            y_pbest = self.transform @ self.pop[idx].local_solution

            # HPSO-TVAC stochastic acceleration coefficients
            idx_k = self.generator.integers(0, self.pop_size)
            w = self.generator.normal()
            while np.abs(w - 1.0) < 0.01:
                w = self.generator.normal()
            c1_it = np.abs(w) ** (c_it * w)
            c2_it = np.abs(1 - w) ** (c_it / (1 - w))

            y_k_pbest = self.transform @ self.pop[idx_k].local_solution
            r1 = self.generator.uniform(0, 1, ndim)
            r2 = self.generator.uniform(0, 1, ndim)

            # Velocity in whitened space (HPSO-TVAC equation, no inertia)
            v_new = (
                c1_it * r1 * (y_pbest - y_i)
                + c2_it * r2 * (g_best_y + y_k_pbest - 2 * y_i)
            )

            # Replace zero velocities with small random perturbation
            v_new = np.where(
                v_new == 0,
                np.sign(0.5 - self.generator.uniform()) * self.generator.uniform() * self.v_max_y,
                v_new,
            )
            v_new = np.clip(v_new, -self.v_max_y, self.v_max_y)

            # Position update in y-space, then back to x-space
            y_new = y_i + v_new
            x_new = self.inv_transform @ y_new
            x_new = self.correct_solution(x_new)
            target = self.get_target(x_new)

            self.pop[idx].velocity = v_new
            if self.compare_target(target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx].update(solution=x_new.copy(), target=target.copy())
            if self.compare_target(target, self.pop[idx].local_target, self.problem.minmax):
                self.pop[idx].update(local_solution=x_new.copy(), local_target=target.copy())


class LMCMAPreconditionedPSO(CMAPreconditionedPSO):
    """
    Limited-Memory CMA-Preconditioned PSO.

    Replaces the full CMA-ES covariance update with a limited-memory variant that stores
    only `m_len` direction vectors and reconstructs the covariance from them. At transition,
    the reconstructed C becomes the whitening transform for PSO.

    This tests whether PSO needs the full eigenstructure from CMA, or whether a low-rank
    approximation (capturing only the dominant selection gradient directions) is sufficient.

    Each CMA epoch stores 2 vectors in a bounded deque:
        1. (p_c, c1 * h_sigma) — the evolution path (rank-one contribution)
        2. (y_w, c_mu)         — the weighted recombination direction

    With `m_len` total slots at 2 vectors per epoch, we retain `m_len / 2` epochs of history.

    Hyper-parameters:
        + m_len (int): [2, 1000], memory size (direction vectors). Default = 4 + floor(3*log(n)).

    References:
        Loshchilov, I. (2017). LM-CMA: An alternative to L-BFGS for large-scale black-box
        optimization. Evolutionary Computation, 25(1), 143-171.

    Examples:
        >>> from mealpy import FloatVar
        >>> problem = {
        ...     "obj_func": lambda x: sum(x**2),
        ...     "bounds": FloatVar(lb=(-10,)*30, ub=(10,)*30),
        ...     "minmax": "min",
        ... }
        >>> model = LMCMAPreconditionedPSO(epoch=1000, pop_size=50, m_len=15)
        >>> g_best = model.solve(problem)
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.15, ci=0.5, cf=0.1,
                 m_len=None, **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            cma_ratio: fraction of epochs used for CMA-ES phase, default = 0.15
            ci: HPSO-TVAC c initial, default = 0.5
            cf: HPSO-TVAC c final, default = 0.1
            m_len: memory size (direction vectors), default = 4 + floor(3*log(n))
                   Set to None for automatic sizing based on problem dimension.
        """
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=ci, cf=cf, **kwargs)
        if m_len is not None:
            self.m_len = self.validator.check_int("m_len", m_len, [2, 1000])
        else:
            self.m_len = None  # Will be set in initialize_variables based on ndim
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "ci", "cf", "m_len"])

    def initialize_variables(self):
        super().initialize_variables()
        ndim = self.problem.n_dims

        # Set default m_len based on dimension if not provided
        if self.m_len is None:
            self.m_len = 4 + int(3 * np.log(ndim))

        # Replace full covariance with memory deque of (vector, weight, epoch) tuples
        from collections import deque
        self.cma_memory = deque(maxlen=self.m_len)

        # Decay factor per epoch: in full CMA, old C gets multiplied by (1 - c1 - c_mu)
        self._cma_decay = 1.0 - self.cma_c1 - self.cma_cmu

        # Initialize eigendecomposition cache (identity-derived)
        self.cma_B = np.eye(ndim)
        self.cma_D = np.ones(ndim)
        self.cma_inv_sqrt_C = np.eye(ndim)

    def _reconstruct_C_from_memory(self, current_epoch):
        """Reconstruct covariance C from stored direction vectors with geometric decay.

        In full CMA-ES, C_new = decay * C_old + c1 * outer(p_c) + c_mu * outer(y_w).
        After t epochs from insertion, the contribution of a stored vector decays by decay^t.
        The identity component decays by decay^(current_epoch) from the initial C = I.
        """
        ndim = self.problem.n_dims

        if len(self.cma_memory) == 0:
            self.cma_C = np.eye(ndim)
            self.cma_B = np.eye(ndim)
            self.cma_D = np.ones(ndim)
            self.cma_inv_sqrt_C = np.eye(ndim)
            return

        decay = self._cma_decay

        # Identity component: decayed from epoch 0
        C = (decay ** current_epoch) * np.eye(ndim)

        # Each stored entry: (vector, weight, epoch_stored)
        # Its contribution decays by decay^(current_epoch - epoch_stored)
        for v, w, ep in self.cma_memory:
            age = current_epoch - ep
            decayed_w = w * (decay ** age)
            C += decayed_w * np.outer(v, v)

        # Ensure minimum diagonal loading for numerical stability
        min_diag = 1e-10 * np.eye(ndim)
        C = np.maximum(C, min_diag)  # element-wise, but we need matrix PSD

        # Enforce symmetry
        C = (C + C.T) / 2

        # Regularize if any diagonal is too small
        diag_min = np.min(np.diag(C))
        if diag_min < 1e-10:
            C += 1e-10 * np.eye(ndim)

        self.cma_C = C

        # Eigendecompose
        try:
            eigenvalues, B = np.linalg.eigh(C)
            eigenvalues = np.maximum(eigenvalues, 1e-20)
        except np.linalg.LinAlgError:
            eigenvalues = np.ones(ndim)
            B = np.eye(ndim)

        self.cma_B = B
        self.cma_D = np.sqrt(eigenvalues)
        inv_D = 1.0 / self.cma_D
        self.cma_inv_sqrt_C = (B * inv_D[np.newaxis, :]) @ B.T

    def _evolve_cma(self, epoch):
        ndim = self.problem.n_dims

        # Reconstruct C from memory and eigendecompose
        self._reconstruct_C_from_memory(epoch)
        B = self.cma_B
        D = self.cma_D
        invsqrtC = self.cma_inv_sqrt_C

        # Sample new population from N(mean, sigma^2 * C)
        pop_new = []
        for _ in range(self.pop_size):
            z = self.generator.standard_normal(ndim)
            x = self.cma_mean + self.cma_sigma * ((B * D[np.newaxis, :]) @ z)
            pos = self.correct_solution(x)
            agent = self.generate_agent(pos)
            pop_new.append(agent)

        pop_new = self.get_sorted_population(pop_new, self.problem.minmax)[0]

        # Weighted recombination of mu best
        old_mean = self.cma_mean.copy()
        self.cma_mean = np.zeros(ndim)
        for i in range(self.cma_mu):
            self.cma_mean += self.cma_weights[i] * pop_new[i].solution
        diff = (self.cma_mean - old_mean) / self.cma_sigma

        # Cumulative step-size adaptation path
        self.cma_p_sigma = (1 - self.cma_cs) * self.cma_p_sigma + \
            np.sqrt(self.cma_cs * (2 - self.cma_cs) * self.cma_mu_eff) * (invsqrtC @ diff)

        norm_ps = np.linalg.norm(self.cma_p_sigma)
        threshold = (1.4 + 2 / (ndim + 1)) * self.cma_chi_n * \
            np.sqrt(1 - (1 - self.cma_cs) ** (2 * (epoch + 1)))
        h_sigma = 1.0 if norm_ps < threshold else 0.0

        # Evolution path for covariance
        self.cma_p_c = (1 - self.cma_cc) * self.cma_p_c + \
            h_sigma * np.sqrt(self.cma_cc * (2 - self.cma_cc) * self.cma_mu_eff) * diff

        # Weighted mean direction (captures rank-mu selection gradient in one vector)
        y_w = np.zeros(ndim)
        for i in range(self.cma_mu):
            y_w += self.cma_weights[i] * (pop_new[i].solution - old_mean) / self.cma_sigma

        # Memory update: store (vector, weight, epoch) tuples
        # h_sigma=0 means p_c not reliable; still store but with zero weight
        self.cma_memory.append((self.cma_p_c.copy(), self.cma_c1 * h_sigma, epoch))
        self.cma_memory.append((y_w.copy(), self.cma_cmu, epoch))

        # Step-size update
        self.cma_sigma *= np.exp(
            (self.cma_cs / self.cma_ds) * (norm_ps / self.cma_chi_n - 1)
        )

        # Store reconstructed C for transition (will be used by parent's _transition_to_pso)
        self._reconstruct_C_from_memory(epoch)

        # Elitist selection
        self.pop = self.get_sorted_population(
            self.pop + pop_new, self.problem.minmax
        )[0][:self.pop_size]


class SpectralCMAPSO(CMAPreconditionedPSO):
    """
    CMA-Preconditioned PSO with eigenvector-aligned whitening and eigenvalue-scaled velocity bounds.

    Instead of symmetric whitening T = V D^{-1/2} V^T (where each y-dimension is a mixture of ALL
    principal components), this variant uses eigenvector-aligned whitening T = D^{-1/2} V^T where
    y[j] = (1/sqrt(lambda_j)) * (v_j^T @ x) — each y-dimension directly corresponds to a single
    principal component. PSO's per-dimension random vectors and velocity clamping then act on
    individual eigenaxes.

    Additionally, per-dimension velocity bounds are scaled by eigenvalues: directions with larger
    eigenvalues (flatter landscape) get proportionally larger velocity bounds, encouraging more
    exploration where the landscape permits.

    Hyper-parameters:
        + epoch (int): maximum number of iterations, default = 10000
        + pop_size (int): number of population size, default = 100
        + cma_ratio (float): fraction of epochs used for CMA-ES phase, default = 0.05
        + vmax_alpha (float): eigenvalue-proportional v_max scaling strength [0.0, 2.0], default = 0.5
            - 0.0: pure eigenvector-aligned whitening, uniform v_max (control)
            - 0.5: moderate eigenvalue scaling (default)
            - 1.0: full eigenvalue-proportional scaling
        + ci (float): HPSO-TVAC c initial, default = 0.5
        + cf (float): HPSO-TVAC c final, default = 0.1

    References:
        1. Based on CMAPreconditionedPSO with eigenvector-aligned transform.
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.05, vmax_alpha=0.5,
                 ci=0.5, cf=0.1, **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            cma_ratio: fraction of epochs used for CMA-ES phase, default = 0.05
            vmax_alpha: eigenvalue-proportional v_max scaling strength, default = 0.5
            ci: HPSO-TVAC c initial, default = 0.5
            cf: HPSO-TVAC c final, default = 0.1
        """
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=ci, cf=cf, **kwargs)
        self.vmax_alpha = self.validator.check_float("vmax_alpha", vmax_alpha, [0.0, 2.0])
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "vmax_alpha", "ci", "cf"])

    def initialize_variables(self):
        super().initialize_variables()
        self.eigenvalues = None
        self.condition_number = None

    def _transition_to_pso(self, epoch=None):
        """Compute eigenvector-aligned whitening T = D^{-1/2} V^T and initialize PSO velocities."""
        self._pso_initialized = True
        # Phase telemetry: record best fitness and epoch at transition
        self._best_at_transition = self.g_best.target.fitness
        self._transition_epoch = epoch
        ndim = self.problem.n_dims

        # Regularize and symmetrize
        C = (self.cma_C + self.cma_C.T) / 2
        reg = 1e-8 * max(np.trace(C) / ndim, 1e-10)
        C += reg * np.eye(ndim)

        try:
            eigenvalues, V = np.linalg.eigh(C)
            eigenvalues = np.maximum(eigenvalues, 1e-20)

            # Store eigenvalues and condition number for diagnostics
            self.eigenvalues = eigenvalues.copy()
            self.condition_number = float(eigenvalues[-1] / eigenvalues[0])

            # Eigenvector-aligned transform: T = D^{-1/2} V^T
            # y[j] = (1/sqrt(lambda_j)) * (v_j . x) — each y-dim is one principal component
            inv_sqrt_D = 1.0 / np.sqrt(eigenvalues)
            self.transform = inv_sqrt_D[:, np.newaxis] * V.T  # D^{-1/2} @ V^T

            # Inverse: T^{-1} = V D^{1/2}
            sqrt_D = np.sqrt(eigenvalues)
            self.inv_transform = V * sqrt_D[np.newaxis, :]  # V @ D^{1/2}

            if not (np.all(np.isfinite(self.transform)) and
                    np.all(np.isfinite(self.inv_transform))):
                raise ValueError("Non-finite transform")
        except (np.linalg.LinAlgError, ValueError):
            self.transform = np.eye(ndim)
            self.inv_transform = np.eye(ndim)
            self.eigenvalues = np.ones(ndim)
            self.condition_number = 1.0

        # Velocity bounds in y-space: interval-arithmetic bound on transformed range
        x_range = self.problem.ub - self.problem.lb
        self.v_max_y = 0.5 * np.abs(self.transform) @ x_range
        self.v_max_y = np.maximum(self.v_max_y, 1e-10)

        # Apply eigenvalue-proportional scaling if alpha > 0
        if self.vmax_alpha > 0 and self.eigenvalues is not None:
            log_eig = np.log(self.eigenvalues)
            log_geo_mean = np.mean(log_eig)
            scale = np.exp(self.vmax_alpha * (log_eig - log_geo_mean))
            self.v_max_y *= scale

        # Initialize PSO personal bests and y-space velocities
        for agent in self.pop:
            agent.velocity = self.generator.uniform(-0.1, 0.1, ndim) * self.v_max_y
            agent.local_solution = agent.solution.copy()
            agent.local_target = agent.target.copy()


class CMAPreconditionedSHADE(CMAPreconditionedPSO):
    """
    CMA-Preconditioned L_SHADE: CMA-ES metric learning + L_SHADE in whitened space.

    Phase 1 (CMA-ES): Learns the covariance structure C of the landscape.
    Phase 2 (L_SHADE): Runs L_SHADE's DE/current-to-pbest/1 mutation and binomial
    crossover in whitened y-space (y = T @ x, where T = C^{-1/2}), so that binomial
    crossover operates on principal components instead of raw coordinates.

    This fixes L_SHADE's main weakness on rotated/ill-conditioned problems: swapping
    individual x-coordinates is meaningless when the function's structure is along
    rotated principal axes.

    Hyper-parameters:
        + epoch (int): maximum number of iterations, default = 10000
        + pop_size (int): number of population size, default = 100
        + cma_ratio (float): [0.05, 0.5], fraction of epochs for CMA-ES phase, default = 0.15
        + miu_f (float): (0, 1), initial mean for F memory, default = 0.5
        + miu_cr (float): (0, 1), initial mean for CR memory, default = 0.5

    References:
        1. Based on CMAPreconditionedPSO for Phase 1 CMA-ES.
        2. L_SHADE: Tanabe & Fukunaga, 2014. Improving the search performance of SHADE
           using linear population size reduction.
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.15,
                 miu_f=0.5, miu_cr=0.5, **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            cma_ratio: fraction of epochs used for CMA-ES phase, default = 0.15
            miu_f: initial mean for F memory, default = 0.5
            miu_cr: initial mean for CR memory, default = 0.5
        """
        # Pass ci/cf with defaults but don't expose them (not used by SHADE)
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=0.5, cf=0.1, **kwargs)
        self.miu_f = self.validator.check_float("miu_f", miu_f, (0, 1.0))
        self.miu_cr = self.validator.check_float("miu_cr", miu_cr, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "miu_f", "miu_cr"])

    def initialize_variables(self):
        super().initialize_variables()
        # SHADE state (initialized at transition)
        self._shade_initialized = False
        self.dyn_miu_f = None
        self.dyn_miu_cr = None
        self.dyn_pop_archive = None
        self.dyn_pop_size = None
        self.k_counter = None
        self.n_min = None

    @staticmethod
    def weighted_lehmer_mean(list_objects, list_weights):
        """Weighted Lehmer mean for F adaptation."""
        up = np.sum(list_weights * list_objects ** 2)
        down = np.sum(list_weights * list_objects)
        return up / down if down != 0 else 0.5

    def _transition_to_shade(self):
        """Compute T = C^{-1/2} from CMA covariance and initialize SHADE state."""
        self._shade_initialized = True
        ndim = self.problem.n_dims

        # Reuse parent's regularization + eigendecomp logic for transform
        C = (self.cma_C + self.cma_C.T) / 2
        reg = 1e-8 * max(np.trace(C) / ndim, 1e-10)
        C += reg * np.eye(ndim)

        try:
            eigenvalues, V = np.linalg.eigh(C)
            eigenvalues = np.maximum(eigenvalues, 1e-20)

            inv_sqrt_D = 1.0 / np.sqrt(eigenvalues)
            self.transform = (V * inv_sqrt_D[np.newaxis, :]) @ V.T

            sqrt_D = np.sqrt(eigenvalues)
            self.inv_transform = (V * sqrt_D[np.newaxis, :]) @ V.T

            if not (np.all(np.isfinite(self.transform)) and
                    np.all(np.isfinite(self.inv_transform))):
                raise ValueError("Non-finite transform")
        except (np.linalg.LinAlgError, ValueError):
            self.transform = np.eye(ndim)
            self.inv_transform = np.eye(ndim)

        # Initialize SHADE memory buffers
        self.dyn_miu_f = self.miu_f * np.ones(self.pop_size)
        self.dyn_miu_cr = self.miu_cr * np.ones(self.pop_size)
        self.dyn_pop_archive = []
        self.dyn_pop_size = self.pop_size
        self.k_counter = 0
        self.n_min = max(4, self.pop_size // 5)

    def evolve(self, epoch):
        """Dispatch to CMA-ES (Phase 1) or L_SHADE (Phase 2)."""
        if not self._cma_initialized:
            pop_solutions = np.array([a.solution for a in self.pop])
            self.cma_mean = np.mean(pop_solutions, axis=0)
            self._cma_initialized = True

        if epoch <= self.cma_epochs:
            self._evolve_cma(epoch)
        else:
            if not self._shade_initialized:
                self._transition_to_shade()
            self._evolve_shade(epoch)

    def _evolve_shade(self, epoch):
        """L_SHADE mutation + binomial crossover in CMA-whitened y-space."""
        from scipy.stats import cauchy as cauchy_dist

        ndim = self.problem.n_dims

        list_f = []
        list_cr = []
        list_f_index = []
        list_cr_index = []
        list_f_new = np.ones(self.pop_size)
        list_cr_new = np.ones(self.pop_size)
        pop_old = [agent.copy() for agent in self.pop]
        pop_sorted = self.get_sorted_population(self.pop, self.problem.minmax)[0]

        pop_new = []
        for idx in range(self.pop_size):
            # Adaptive F and CR from memory
            idx_rand = self.generator.integers(0, self.pop_size)
            cr = self.generator.normal(self.dyn_miu_cr[idx_rand], 0.1)
            cr = np.clip(cr, 0, 1)
            while True:
                f = cauchy_dist.rvs(self.dyn_miu_f[idx_rand], 0.1,
                                    random_state=self.generator.integers(0, 2**31))
                if f < 0:
                    continue
                elif f > 1:
                    f = 1
                break
            list_cr_new[idx] = cr
            list_f_new[idx] = f

            # Select pbest from top-p% (in x-space, will transform below)
            p = self.generator.uniform(0.15, 0.2)
            top = int(np.ceil(self.dyn_pop_size * p))
            x_best = pop_sorted[self.generator.integers(0, top)]

            # Select r1 from population (not idx)
            r1_idx = self.generator.choice(
                list(set(range(0, self.pop_size)) - {idx}))
            # Select r2 from population + archive (not idx, not r1)
            combined_pop = self.pop + self.dyn_pop_archive
            r2_idx = self.generator.choice(
                list(set(range(0, len(combined_pop))) - {idx, r1_idx}))

            # Transform to y-space
            y_i = self.transform @ self.pop[idx].solution
            y_best = self.transform @ x_best.solution
            y_r1 = self.transform @ self.pop[r1_idx].solution
            y_r2 = self.transform @ combined_pop[r2_idx].solution

            # DE/current-to-pbest/1 mutation in y-space
            y_mutant = y_i + f * (y_best - y_i) + f * (y_r1 - y_r2)

            # Binomial crossover in y-space (operates on principal components!)
            y_trial = np.where(self.generator.random(ndim) < cr, y_mutant, y_i)
            j_rand = self.generator.integers(0, ndim)
            y_trial[j_rand] = y_mutant[j_rand]

            # Transform back to x-space for evaluation
            x_trial = self.inv_transform @ y_trial
            pos_new = self.correct_solution(x_trial)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                pop_new[-1].target = self.get_target(pos_new)

        pop_new = self.update_target_for_population(pop_new)

        # Greedy selection
        for idx in range(self.pop_size):
            if self.compare_target(pop_new[idx].target, self.pop[idx].target,
                                   self.problem.minmax):
                list_cr.append(list_cr_new[idx])
                list_f.append(list_f_new[idx])
                list_f_index.append(idx)
                list_cr_index.append(idx)
                self.dyn_pop_archive.append(self.pop[idx].copy())
                self.pop[idx] = pop_new[idx].copy()

        # Trim archive to pop_size
        temp = len(self.dyn_pop_archive) - self.pop_size
        if temp > 0:
            idx_list = self.generator.choice(
                range(0, len(self.dyn_pop_archive)), temp, replace=False)
            archive_new = []
            for i, agent in enumerate(self.dyn_pop_archive):
                if i not in idx_list:
                    archive_new.append(agent.copy())
            self.dyn_pop_archive = archive_new

        # Update F/CR memory
        if len(list_f) != 0 and len(list_cr) != 0:
            list_fit_old = np.ones(len(list_cr_index))
            list_fit_new = np.ones(len(list_cr_index))
            idx_increase = 0
            for idx in range(self.pop_size):
                if idx in list_cr_index:
                    list_fit_old[idx_increase] = pop_old[idx].target.fitness
                    list_fit_new[idx_increase] = self.pop[idx].target.fitness
                    idx_increase += 1
            total_fit = np.sum(np.abs(list_fit_new - list_fit_old))
            list_weights = (0 if total_fit == 0
                            else np.abs(list_fit_new - list_fit_old) / total_fit)
            self.dyn_miu_cr[self.k_counter] = np.sum(
                list_weights * np.array(list_cr))
            self.dyn_miu_f[self.k_counter] = self.weighted_lehmer_mean(
                np.array(list_f), list_weights)
            self.k_counter += 1
            if self.k_counter >= self.pop_size:
                self.k_counter = 0

        # Linear population size reduction over SHADE-phase epochs
        shade_epoch = epoch - self.cma_epochs  # 1-based within SHADE phase
        shade_total = max(1, self.epoch - self.cma_epochs)
        self.dyn_pop_size = round(
            self.pop_size + shade_epoch * ((self.n_min - self.pop_size) / shade_total))
        self.dyn_pop_size = max(self.n_min, self.dyn_pop_size)


class CMAPreconditionedDE(CMAPreconditionedPSO):
    """
    CMA-Preconditioned DE: CMA-ES metric learning + fixed-parameter DE with configurable
    mutation geometry.

    Phase 1 (CMA-ES): Learns the covariance structure C of the landscape.
    Phase 2 (DE): Runs DE with one of three mutation geometry modes:

        - "standard":  Standard DE in x-space. CMA provides initialization only.
        - "full_y":    Mutation and crossover both in y-space (y = T @ x, where T = C^{-1/2}).
                       Binomial crossover swaps principal components instead of raw coordinates.
        - "precond":   Asymmetric mutation preconditioning in x-space:
                       donor = x_i + F * M @ (x_best - x_i) + F * M @ (x_r1 - x_r2)
                       where M = C^{-1/2}. Crossover remains in x-space.
                       This makes mutation steps isotropic in the CMA-learned metric.

    Uses fixed F and CR (no adaptation) and no archive or population reduction,
    deliberately simple to isolate geometry effects.

    Hyper-parameters:
        + epoch (int): maximum number of iterations, default = 10000
        + pop_size (int): number of population size, default = 100
        + cma_ratio (float): [0.05, 0.5], fraction of epochs for CMA-ES phase, default = 0.15
        + wf (float): [-3.0, 3.0], DE scaling factor F, default = 0.7
        + cr (float): (0, 1.0), crossover rate, default = 0.9
        + strategy (int): [0, 5], DE mutation strategy, default = 4 (current-to-best/1)
        + precond_mode (str): one of "standard", "full_y", "precond", default = "full_y"

    References:
        1. Based on CMAPreconditionedPSO for Phase 1 CMA-ES.
        2. Storn & Price, 1997. Differential Evolution.
    """

    VALID_MODES = ("standard", "full_y", "precond")

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.15,
                 wf=0.7, cr=0.9, strategy=4, precond_mode="full_y", **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            cma_ratio: fraction of epochs used for CMA-ES phase, default = 0.15
            wf: DE scaling factor F, default = 0.7
            cr: crossover rate, default = 0.9
            strategy: DE mutation strategy (0-5), default = 4
            precond_mode: mutation geometry mode, default = "full_y"
        """
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=0.5, cf=0.1, **kwargs)
        self.wf = self.validator.check_float("wf", wf, [-3.0, 3.0])
        self.cr = self.validator.check_float("cr", cr, (0, 1.0))
        self.strategy = self.validator.check_int("strategy", strategy, [0, 5])
        if precond_mode not in self.VALID_MODES:
            raise ValueError(f"precond_mode must be one of {self.VALID_MODES}, got '{precond_mode}'")
        self.precond_mode = precond_mode
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "wf", "cr", "strategy", "precond_mode"])

    def initialize_variables(self):
        super().initialize_variables()
        self._de_initialized = False

    def _transition_to_de(self):
        """Compute T = C^{-1/2} from CMA covariance for DE preconditioning."""
        self._de_initialized = True
        ndim = self.problem.n_dims

        if self.precond_mode == "standard":
            # No transform needed for standard mode
            self.transform = np.eye(ndim)
            self.inv_transform = np.eye(ndim)
            return

        # Regularize and symmetrize
        C = (self.cma_C + self.cma_C.T) / 2
        reg = 1e-8 * max(np.trace(C) / ndim, 1e-10)
        C += reg * np.eye(ndim)

        try:
            eigenvalues, V = np.linalg.eigh(C)
            eigenvalues = np.maximum(eigenvalues, 1e-20)

            inv_sqrt_D = 1.0 / np.sqrt(eigenvalues)
            self.transform = (V * inv_sqrt_D[np.newaxis, :]) @ V.T

            sqrt_D = np.sqrt(eigenvalues)
            self.inv_transform = (V * sqrt_D[np.newaxis, :]) @ V.T

            if not (np.all(np.isfinite(self.transform)) and
                    np.all(np.isfinite(self.inv_transform))):
                raise ValueError("Non-finite transform")
        except (np.linalg.LinAlgError, ValueError):
            self.transform = np.eye(ndim)
            self.inv_transform = np.eye(ndim)

    def evolve(self, epoch):
        """Dispatch to CMA-ES (Phase 1) or DE (Phase 2)."""
        if not self._cma_initialized:
            pop_solutions = np.array([a.solution for a in self.pop])
            self.cma_mean = np.mean(pop_solutions, axis=0)
            self._cma_initialized = True

        if epoch <= self.cma_epochs:
            self._evolve_cma(epoch)
        else:
            if not self._de_initialized:
                self._transition_to_de()
            self._evolve_de(epoch)

    def _mutation_donor(self, idx):
        """Generate DE donor vector using the configured strategy and preconditioning mode.

        Strategies:
            0: DE/current-to-rand/1 (rand base + diff)
            1: DE/best/1 (best + diff)
            2: DE/best/2 (best + 2 diffs)
            3: DE/rand/2 (rand base + 2 diffs)
            4: DE/current-to-best/1 (current + F*(best-current) + F*diff)
            5: DE/current-to-rand/1 (current + F*(rand-current) + F*diff)
        """
        pop_size = self.pop_size
        x_i = self.pop[idx].solution
        x_best = self.g_best.solution

        if self.strategy == 0:
            r = self.generator.choice(list(set(range(pop_size)) - {idx}), 3, replace=False)
            base = self.pop[r[0]].solution
            diff = self.pop[r[1]].solution - self.pop[r[2]].solution
            return self._apply_precond_mutation(x_i, base, [diff])
        elif self.strategy == 1:
            r = self.generator.choice(list(set(range(pop_size)) - {idx}), 2, replace=False)
            diff = self.pop[r[0]].solution - self.pop[r[1]].solution
            return self._apply_precond_mutation(x_i, x_best, [diff])
        elif self.strategy == 2:
            r = self.generator.choice(list(set(range(pop_size)) - {idx}), 4, replace=False)
            diff1 = self.pop[r[0]].solution - self.pop[r[1]].solution
            diff2 = self.pop[r[2]].solution - self.pop[r[3]].solution
            return self._apply_precond_mutation(x_i, x_best, [diff1, diff2])
        elif self.strategy == 3:
            r = self.generator.choice(list(set(range(pop_size)) - {idx}), 5, replace=False)
            base = self.pop[r[0]].solution
            diff1 = self.pop[r[1]].solution - self.pop[r[2]].solution
            diff2 = self.pop[r[3]].solution - self.pop[r[4]].solution
            return self._apply_precond_mutation(x_i, base, [diff1, diff2])
        elif self.strategy == 4:
            r = self.generator.choice(list(set(range(pop_size)) - {idx}), 2, replace=False)
            diff_best = x_best - x_i
            diff_rand = self.pop[r[0]].solution - self.pop[r[1]].solution
            return self._apply_precond_current_to(x_i, [diff_best, diff_rand])
        else:  # strategy == 5
            r = self.generator.choice(list(set(range(pop_size)) - {idx}), 3, replace=False)
            diff_rand1 = self.pop[r[0]].solution - x_i
            diff_rand2 = self.pop[r[1]].solution - self.pop[r[2]].solution
            return self._apply_precond_current_to(x_i, [diff_rand1, diff_rand2])

    def _apply_precond_mutation(self, x_i, base, diffs):
        """Apply preconditioning to strategies where donor = base + F*sum(diffs).

        For "standard": donor = base + F*sum(diffs) in x-space.
        For "full_y":   donor = T_inv @ (T@base + F*sum(T@diffs)) in y-space.
        For "precond":  donor = base + F*sum(M@diffs) where M = C^{-1/2}.
        """
        if self.precond_mode == "standard":
            result = base.copy()
            for d in diffs:
                result = result + self.wf * d
            return result
        elif self.precond_mode == "full_y":
            y_base = self.transform @ base
            y_result = y_base.copy()
            for d in diffs:
                y_result = y_result + self.wf * (self.transform @ d)
            return self.inv_transform @ y_result
        else:  # precond
            result = base.copy()
            for d in diffs:
                result = result + self.wf * (self.transform @ d)
            return result

    def _apply_precond_current_to(self, x_i, diffs):
        """Apply preconditioning to current-to-X strategies: donor = x_i + F*sum(diffs).

        For "standard": donor = x_i + F*sum(diffs).
        For "full_y":   donor = T_inv @ (y_i + F*sum(T@diffs)) in y-space.
        For "precond":  donor = x_i + F*sum(M@diffs) where M = C^{-1/2}.
        """
        if self.precond_mode == "standard":
            result = x_i.copy()
            for d in diffs:
                result = result + self.wf * d
            return result
        elif self.precond_mode == "full_y":
            y_i = self.transform @ x_i
            y_result = y_i.copy()
            for d in diffs:
                y_result = y_result + self.wf * (self.transform @ d)
            return self.inv_transform @ y_result
        else:  # precond
            result = x_i.copy()
            for d in diffs:
                result = result + self.wf * (self.transform @ d)
            return result

    def _evolve_de(self, epoch):
        """DE loop: donor generation, binomial crossover (with j_rand), greedy selection."""
        ndim = self.problem.n_dims

        pop_new = []
        for idx in range(self.pop_size):
            # Generate donor
            donor = self._mutation_donor(idx)

            # Binomial crossover
            x_i = self.pop[idx].solution
            if self.precond_mode == "full_y":
                # Crossover in y-space
                y_donor = self.transform @ donor
                y_i = self.transform @ x_i
                mask = self.generator.random(ndim) < self.cr
                j_rand = self.generator.integers(0, ndim)
                mask[j_rand] = True
                y_trial = np.where(mask, y_donor, y_i)
                x_trial = self.inv_transform @ y_trial
            else:
                # Crossover in x-space (standard and precond)
                mask = self.generator.random(ndim) < self.cr
                j_rand = self.generator.integers(0, ndim)
                mask[j_rand] = True
                x_trial = np.where(mask, donor, x_i)

            pos_new = self.correct_solution(x_trial)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                pop_new[-1].target = self.get_target(pos_new)

        pop_new = self.update_target_for_population(pop_new)

        # Greedy selection
        for idx in range(self.pop_size):
            if self.compare_target(pop_new[idx].target, self.pop[idx].target,
                                   self.problem.minmax):
                self.pop[idx] = pop_new[idx].copy()


class RuntimeSelectionCMAPSO(CMAPreconditionedPSO):
    """CMA-Preconditioned optimizer with runtime Phase 2 algorithm selection.

    During CMA Phase 1, landscape features (condition number, eigenvalue entropy,
    mean displacement, covariance change rate) are tracked. At the transition point,
    these features drive a threshold-based decision tree that selects one of:
    - **PSO** (default): standard HPSO-TVAC in whitened space
    - **continue_CMA**: extend CMA-ES to the full budget (for extreme kappa)
    - **L_SHADE**: differential evolution with adaptive F/CR (for complex anisotropic landscapes)
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.15, ci=0.5, cf=0.1,
                 kappa_threshold=4.0, cov_change_threshold=0.05,
                 entropy_threshold=0.7, displacement_threshold=0.5,
                 miu_f=0.5, miu_cr=0.5, **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            cma_ratio: fraction of epochs used for CMA-ES phase, default = 0.15
            ci: HPSO-TVAC c initial, default = 0.5
            cf: HPSO-TVAC c final, default = 0.1
            kappa_threshold: log10(condition_number) above which continue_CMA is considered, default = 4.0
            cov_change_threshold: covariance change rate above which CMA is "still learning", default = 0.05
            entropy_threshold: eigenvalue entropy below which landscape is strongly anisotropic, default = 0.7
            displacement_threshold: normalized mean displacement above which CMA mean is still moving, default = 0.5
            miu_f: initial mean for F memory (SHADE), default = 0.5
            miu_cr: initial mean for CR memory (SHADE), default = 0.5
        """
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=ci, cf=cf, **kwargs)
        self.kappa_threshold = self.validator.check_float("kappa_threshold", kappa_threshold, [1.0, 8.0])
        self.cov_change_threshold = self.validator.check_float("cov_change_threshold", cov_change_threshold, [0.001, 0.5])
        self.entropy_threshold = self.validator.check_float("entropy_threshold", entropy_threshold, (0.1, 1.0))
        self.displacement_threshold = self.validator.check_float("displacement_threshold", displacement_threshold, [0.01, 2.0])
        self.miu_f = self.validator.check_float("miu_f", miu_f, (0, 1.0))
        self.miu_cr = self.validator.check_float("miu_cr", miu_cr, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "ci", "cf",
                             "kappa_threshold", "cov_change_threshold",
                             "entropy_threshold", "displacement_threshold",
                             "miu_f", "miu_cr"])

    def initialize_variables(self):
        super().initialize_variables()
        from collections import deque
        # Metric tracking during CMA phase
        self.condition_history = []
        self.sigma_history = []
        self.cov_change_history = []
        self._prev_cma_C = None
        self._mean_buffer = deque(maxlen=5)

        # Phase 2 selection state
        self._extracted_features = None
        self._selected_phase2 = None
        self._actual_cma_epochs = 0

        # SHADE state (initialized only if SHADE selected)
        self._shade_initialized = False
        self.dyn_miu_f = None
        self.dyn_miu_cr = None
        self.dyn_pop_archive = None
        self.dyn_pop_size = None
        self.k_counter = None
        self.n_min = None

    def _extract_features(self):
        """Extract landscape features from CMA state at transition point."""
        ndim = self.problem.n_dims
        features = {}

        try:
            C = (self.cma_C + self.cma_C.T) / 2
            eigenvalues = np.linalg.eigvalsh(C)
            eigenvalues = np.maximum(eigenvalues, 1e-20)

            # log10 condition number
            features['log_kappa'] = float(np.log10(eigenvalues[-1] / eigenvalues[0]))

            # Normalized Shannon entropy of eigenvalues
            ev_norm = eigenvalues / np.sum(eigenvalues)
            raw_entropy = -np.sum(ev_norm * np.log(ev_norm + 1e-30))
            max_entropy = np.log(ndim)
            features['entropy'] = float(raw_entropy / max_entropy) if max_entropy > 0 else 1.0

        except np.linalg.LinAlgError:
            features['log_kappa'] = 0.0
            features['entropy'] = 1.0

        # Mean displacement (normalized)
        if len(self._mean_buffer) >= 2:
            mean_new = self._mean_buffer[-1]
            mean_old = self._mean_buffer[0]
            disp = np.linalg.norm(mean_new - mean_old)
            normalizer = self.cma_sigma * np.sqrt(ndim)
            features['mean_displacement'] = float(disp / max(normalizer, 1e-20))
        else:
            features['mean_displacement'] = 0.0

        # Covariance change rate (average of last 3 epochs)
        if len(self.cov_change_history) >= 1:
            recent = self.cov_change_history[-min(3, len(self.cov_change_history)):]
            features['cov_change_rate'] = float(np.mean(recent))
        else:
            features['cov_change_rate'] = 0.0

        self._extracted_features = features
        return features

    def _select_phase2(self, features):
        """Threshold-based decision tree for Phase 2 selection."""
        if (features['log_kappa'] > self.kappa_threshold and
                features['cov_change_rate'] > self.cov_change_threshold):
            self._selected_phase2 = "continue_cma"
        elif (features['entropy'] < self.entropy_threshold and
              features['mean_displacement'] > self.displacement_threshold):
            self._selected_phase2 = "shade"
        else:
            self._selected_phase2 = "pso"
        return self._selected_phase2

    def _transition_to_shade(self):
        """Compute T = C^{-1/2} from CMA covariance and initialize SHADE state."""
        self._shade_initialized = True
        ndim = self.problem.n_dims

        C = (self.cma_C + self.cma_C.T) / 2
        reg = 1e-8 * max(np.trace(C) / ndim, 1e-10)
        C += reg * np.eye(ndim)

        try:
            eigenvalues, V = np.linalg.eigh(C)
            eigenvalues = np.maximum(eigenvalues, 1e-20)

            inv_sqrt_D = 1.0 / np.sqrt(eigenvalues)
            self.transform = (V * inv_sqrt_D[np.newaxis, :]) @ V.T

            sqrt_D = np.sqrt(eigenvalues)
            self.inv_transform = (V * sqrt_D[np.newaxis, :]) @ V.T

            if not (np.all(np.isfinite(self.transform)) and
                    np.all(np.isfinite(self.inv_transform))):
                raise ValueError("Non-finite transform")
        except (np.linalg.LinAlgError, ValueError):
            self.transform = np.eye(ndim)
            self.inv_transform = np.eye(ndim)

        self.dyn_miu_f = self.miu_f * np.ones(self.pop_size)
        self.dyn_miu_cr = self.miu_cr * np.ones(self.pop_size)
        self.dyn_pop_archive = []
        self.dyn_pop_size = self.pop_size
        self.k_counter = 0
        self.n_min = max(4, self.pop_size // 5)

    @staticmethod
    def weighted_lehmer_mean(list_objects, list_weights):
        """Weighted Lehmer mean for F adaptation."""
        up = np.sum(list_weights * list_objects ** 2)
        down = np.sum(list_weights * list_objects)
        return up / down if down != 0 else 0.5

    def _evolve_shade(self, epoch):
        """L_SHADE mutation + binomial crossover in CMA-whitened y-space."""
        from scipy.stats import cauchy as cauchy_dist

        ndim = self.problem.n_dims

        list_f = []
        list_cr = []
        list_f_index = []
        list_cr_index = []
        list_f_new = np.ones(self.pop_size)
        list_cr_new = np.ones(self.pop_size)
        pop_old = [agent.copy() for agent in self.pop]
        pop_sorted = self.get_sorted_population(self.pop, self.problem.minmax)[0]

        pop_new = []
        for idx in range(self.pop_size):
            idx_rand = self.generator.integers(0, self.pop_size)
            cr = self.generator.normal(self.dyn_miu_cr[idx_rand], 0.1)
            cr = np.clip(cr, 0, 1)
            while True:
                f = cauchy_dist.rvs(self.dyn_miu_f[idx_rand], 0.1,
                                    random_state=self.generator.integers(0, 2**31))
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

            r1_idx = self.generator.choice(
                list(set(range(0, self.pop_size)) - {idx}))
            combined_pop = self.pop + self.dyn_pop_archive
            r2_idx = self.generator.choice(
                list(set(range(0, len(combined_pop))) - {idx, r1_idx}))

            y_i = self.transform @ self.pop[idx].solution
            y_best = self.transform @ x_best.solution
            y_r1 = self.transform @ self.pop[r1_idx].solution
            y_r2 = self.transform @ combined_pop[r2_idx].solution

            y_mutant = y_i + f * (y_best - y_i) + f * (y_r1 - y_r2)

            y_trial = np.where(self.generator.random(ndim) < cr, y_mutant, y_i)
            j_rand = self.generator.integers(0, ndim)
            y_trial[j_rand] = y_mutant[j_rand]

            x_trial = self.inv_transform @ y_trial
            pos_new = self.correct_solution(x_trial)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                pop_new[-1].target = self.get_target(pos_new)

        pop_new = self.update_target_for_population(pop_new)

        for idx in range(self.pop_size):
            if self.compare_target(pop_new[idx].target, self.pop[idx].target,
                                   self.problem.minmax):
                list_cr.append(list_cr_new[idx])
                list_f.append(list_f_new[idx])
                list_f_index.append(idx)
                list_cr_index.append(idx)
                self.dyn_pop_archive.append(self.pop[idx].copy())
                self.pop[idx] = pop_new[idx].copy()

        temp = len(self.dyn_pop_archive) - self.pop_size
        if temp > 0:
            idx_list = self.generator.choice(
                range(0, len(self.dyn_pop_archive)), temp, replace=False)
            archive_new = []
            for i, agent in enumerate(self.dyn_pop_archive):
                if i not in idx_list:
                    archive_new.append(agent.copy())
            self.dyn_pop_archive = archive_new

        if len(list_f) != 0 and len(list_cr) != 0:
            list_fit_old = np.ones(len(list_cr_index))
            list_fit_new = np.ones(len(list_cr_index))
            idx_increase = 0
            for idx in range(self.pop_size):
                if idx in list_cr_index:
                    list_fit_old[idx_increase] = pop_old[idx].target.fitness
                    list_fit_new[idx_increase] = self.pop[idx].target.fitness
                    idx_increase += 1
            total_fit = np.sum(np.abs(list_fit_new - list_fit_old))
            list_weights = (0 if total_fit == 0
                            else np.abs(list_fit_new - list_fit_old) / total_fit)
            self.dyn_miu_cr[self.k_counter] = np.sum(
                list_weights * np.array(list_cr))
            self.dyn_miu_f[self.k_counter] = self.weighted_lehmer_mean(
                np.array(list_f), list_weights)
            self.k_counter += 1
            if self.k_counter >= self.pop_size:
                self.k_counter = 0

        shade_epoch = epoch - self.cma_epochs
        shade_total = max(1, self.epoch - self.cma_epochs)
        self.dyn_pop_size = round(
            self.pop_size + shade_epoch * ((self.n_min - self.pop_size) / shade_total))
        self.dyn_pop_size = max(self.n_min, self.dyn_pop_size)

    def evolve(self, epoch):
        """Dispatch to CMA Phase 1, then runtime-selected Phase 2."""
        if not self._cma_initialized:
            pop_solutions = np.array([a.solution for a in self.pop])
            self.cma_mean = np.mean(pop_solutions, axis=0)
            self._cma_initialized = True

        # Phase 1: CMA-ES with metric tracking
        if epoch <= self.cma_epochs and self._selected_phase2 is None:
            C_before = self.cma_C.copy()

            self._evolve_cma(epoch)
            self._actual_cma_epochs = epoch

            # Track mean position
            self._mean_buffer.append(self.cma_mean.copy())

            # Track condition number and sigma
            try:
                eigenvalues = np.linalg.eigvalsh(self.cma_C)
                eigenvalues = np.maximum(eigenvalues, 1e-20)
                condition = eigenvalues[-1] / eigenvalues[0]
            except np.linalg.LinAlgError:
                condition = 1.0
            self.condition_history.append(float(condition))
            self.sigma_history.append(float(self.cma_sigma))

            # Track relative covariance change
            c_norm = np.linalg.norm(self.cma_C, 'fro')
            delta_norm = np.linalg.norm(self.cma_C - C_before, 'fro')
            rel_change = delta_norm / max(c_norm, 1e-20)
            self.cov_change_history.append(float(rel_change))

            # At the transition point, extract features and select Phase 2
            if epoch == self.cma_epochs:
                features = self._extract_features()
                selection = self._select_phase2(features)

                if selection == "pso":
                    self._transition_to_pso()
                elif selection == "shade":
                    self._transition_to_shade()
                # continue_cma: just keep going, no transition needed

        # Phase 2: selected algorithm
        elif self._selected_phase2 == "continue_cma":
            self._evolve_cma(epoch)
            self._actual_cma_epochs = epoch

        elif self._selected_phase2 == "shade":
            if not self._shade_initialized:
                self._transition_to_shade()
            self._evolve_shade(epoch)

        elif self._selected_phase2 == "pso":
            if not self._pso_initialized:
                self._transition_to_pso()
            self._evolve_pso(epoch)

        else:
            # Safety fallback: if somehow we're past cma_epochs with no selection
            if self._selected_phase2 is None:
                features = self._extract_features()
                self._select_phase2(features)
                if self._selected_phase2 == "pso":
                    self._transition_to_pso()
                elif self._selected_phase2 == "shade":
                    self._transition_to_shade()
            # Dispatch
            if self._selected_phase2 == "continue_cma":
                self._evolve_cma(epoch)
                self._actual_cma_epochs = epoch
            elif self._selected_phase2 == "shade":
                self._evolve_shade(epoch)
            else:
                self._evolve_pso(epoch)


class PycmaCMAPSO(CMAPreconditionedPSO):
    """
    Pycma CMA-Preconditioned PSO: pycma's CMA-ES as Phase 1, HPSO-TVAC as Phase 2.

    Replaces the internal CMA-ES implementation with pycma's CMAEvolutionStrategy.
    Key differences from parent CMAPreconditionedPSO:
    - Active CMA (negative updates) enabled by default via pycma
    - Configurable CMA population size (default: pycma's optimal 4+floor(3*ln(n)))
    - Multiple pycma generations per mealpy epoch to maintain NFE budget semantics
    - Proper numerical handling from pycma's battle-tested implementation

    With pop_size=100 and default cma_popsize~15 for 50D, each mealpy epoch runs
    ~6 pycma ask/tell cycles (consuming ~90 NFE), giving 6x more CMA generations
    than the internal implementation for the same NFE budget.

    Hyper-parameters:
        + cma_ratio (float): [0.01, 0.5], CMA Phase 1 budget fraction, default=0.05
        + cma_popsize (int): [0, 1000], pycma population per generation (0=auto), default=0
        + sigma0_ratio (float): [0.01, 1.0], initial sigma / mean domain width, default=0.25
        + ci (float): [0.3, 1.0], HPSO-TVAC c initial, default=0.5
        + cf (float): [0.0, 0.3], HPSO-TVAC c final, default=0.1

    Examples
    ~~~~~~~~
    >>> from mealpy import FloatVar
    >>> from mealpy.swarm_based.CMAPreconditionedPSO import PycmaCMAPSO
    >>> problem = {
    ...     "bounds": FloatVar(lb=(-10,)*20, ub=(10,)*20),
    ...     "obj_func": lambda x: sum(x**2),
    ...     "minmax": "min",
    ... }
    >>> model = PycmaCMAPSO(epoch=500, pop_size=100, cma_ratio=0.05)
    >>> g_best = model.solve(problem, seed=42)
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.05,
                 cma_popsize=0, sigma0_ratio=0.25,
                 ci=0.5, cf=0.1, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=ci, cf=cf, **kwargs)
        self.cma_popsize = self.validator.check_int("cma_popsize", cma_popsize, [0, 1000])
        self.sigma0_ratio = self.validator.check_float("sigma0_ratio", sigma0_ratio, [0.01, 1.0])
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "cma_popsize", "sigma0_ratio", "ci", "cf"])
        self.is_parallelizable = False

    def initialize_variables(self):
        super().initialize_variables()
        ndim = self.problem.n_dims

        # Determine actual pycma population size
        if self.cma_popsize == 0:
            self._actual_cma_popsize = 4 + int(3 * np.log(ndim))
        else:
            self._actual_cma_popsize = self.cma_popsize

        # Number of pycma ask/tell cycles per mealpy epoch
        # Each cycle evaluates _actual_cma_popsize solutions
        # Target: approximately pop_size NFE per epoch
        self._pycma_iters_per_epoch = max(1, self.pop_size // self._actual_cma_popsize)

        # Initial sigma from domain width
        self._pycma_sigma0 = self.sigma0_ratio * np.mean(self.problem.ub - self.problem.lb)

        # pycma ES instance — deferred to first _evolve_cma call (needs cma_mean)
        self._pycma_es = None

    def _create_pycma_es(self):
        """Create pycma CMAEvolutionStrategy from current CMA mean."""
        import cma
        import os

        pycma_seed = int(self.generator.integers(0, 2**31))

        opts = cma.CMAOptions()
        opts["seed"] = pycma_seed
        opts["popsize"] = self._actual_cma_popsize
        opts["bounds"] = [self.problem.lb.tolist(), self.problem.ub.tolist()]
        opts["verbose"] = -9
        opts["verb_disp"] = 0
        opts["verb_log"] = 0
        opts["verb_filenameprefix"] = os.devnull
        # CMA_active=True is pycma's default — active CMA with negative updates
        # Set very high limits so pycma doesn't auto-stop
        opts["maxfevals"] = int(1e18)
        opts["maxiter"] = int(1e9)

        self._pycma_es = cma.CMAEvolutionStrategy(
            self.cma_mean.tolist(),
            self._pycma_sigma0,
            opts,
        )

    def _evolve_cma(self, epoch):
        """Run N pycma ask/tell cycles, routing evaluations through mealpy's get_target."""
        import warnings

        if self._pycma_es is None:
            self._create_pycma_es()

        pop_new = []

        for _ in range(self._pycma_iters_per_epoch):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    solutions = self._pycma_es.ask()
                except Exception:
                    break  # CMA degenerated, stop early

            fitnesses = []
            for sol in solutions:
                pos = self.correct_solution(np.array(sol))
                agent = self.generate_agent(pos)
                fitnesses.append(agent.target.fitness)
                pop_new.append(agent)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    self._pycma_es.tell(solutions, fitnesses)
                except Exception:
                    break

        # Transfer pycma state to parent's CMA variables for _transition_to_pso
        if self._pycma_es is not None:
            try:
                self.cma_C = np.array(self._pycma_es.sm.C).copy()
                self.cma_mean = np.array(self._pycma_es.mean).copy()
                self.cma_sigma = float(self._pycma_es.sigma)
            except Exception:
                pass  # Keep existing cma_C if pycma state extraction fails

        # Elitist selection: merge new agents with existing population
        if pop_new:
            self.pop = self.get_sorted_population(
                self.pop + pop_new, self.problem.minmax
            )[0][:self.pop_size]


class PycmaRuntimeSelectionCMAPSO(RuntimeSelectionCMAPSO):
    """
    Pycma Runtime-Selection CMA-Preconditioned PSO: pycma CMA-ES Phase 1 with
    decision-tree-based Phase 2 selection (PSO / continue_cma / SHADE).

    Combines pycma's richer CMA features (300+ generations with active CMA)
    with RuntimeSelectionCMAPSO's feature-based Phase 2 operator selection.

    Motivation: Mealpy's internal CMA with pop_size=100 produces uninformative
    features at 15% budget (log_kappa max ~0.49, entropy ~0.97). Pycma with
    default popsize (~15) runs 6x more CMA generations per epoch, producing
    discriminative eigenvalue structure that the decision tree can act on.

    Hyper-parameters:
        + cma_ratio (float): [0.01, 0.5], CMA Phase 1 budget fraction, default=0.15
        + cma_popsize (int): [0, 1000], pycma population per generation (0=auto), default=0
        + sigma0_ratio (float): [0.01, 1.0], initial sigma / mean domain width, default=0.25
        + kappa_threshold (float): [1.0, 10.0], log10(condition) for continue_cma, default=4.0
        + cov_change_threshold (float): [0.001, 1.0], covariance change rate threshold, default=0.05
        + entropy_threshold (float): (0.1, 1.0), eigenvalue entropy for SHADE path, default=0.7
        + displacement_threshold (float): [0.01, 5.0], normalized mean displacement, default=0.5
        + miu_f (float): (0, 1.0), SHADE F memory mean, default=0.5
        + miu_cr (float): (0, 1.0), SHADE CR memory mean, default=0.5
        + ci (float): [0.3, 1.0], HPSO-TVAC c initial, default=0.5
        + cf (float): [0.0, 0.3], HPSO-TVAC c final, default=0.1

    Examples
    ~~~~~~~~
    >>> from mealpy import FloatVar
    >>> from mealpy.swarm_based.CMAPreconditionedPSO import PycmaRuntimeSelectionCMAPSO
    >>> problem = {
    ...     "bounds": FloatVar(lb=(-10,)*20, ub=(10,)*20),
    ...     "obj_func": lambda x: sum(x**2),
    ...     "minmax": "min",
    ... }
    >>> model = PycmaRuntimeSelectionCMAPSO(epoch=500, pop_size=100, cma_ratio=0.15)
    >>> g_best = model.solve(problem, seed=42)
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.15,
                 cma_popsize=0, sigma0_ratio=0.25,
                 kappa_threshold=4.0, cov_change_threshold=0.05,
                 entropy_threshold=0.7, displacement_threshold=0.5,
                 miu_f=0.5, miu_cr=0.5, ci=0.5, cf=0.1, **kwargs):
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=ci, cf=cf,
                         kappa_threshold=kappa_threshold,
                         cov_change_threshold=cov_change_threshold,
                         entropy_threshold=entropy_threshold,
                         displacement_threshold=displacement_threshold,
                         miu_f=miu_f, miu_cr=miu_cr, **kwargs)
        self.cma_popsize = self.validator.check_int("cma_popsize", cma_popsize, [0, 1000])
        self.sigma0_ratio = self.validator.check_float("sigma0_ratio", sigma0_ratio, [0.01, 1.0])
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "cma_popsize", "sigma0_ratio",
                             "ci", "cf", "kappa_threshold", "cov_change_threshold",
                             "entropy_threshold", "displacement_threshold",
                             "miu_f", "miu_cr"])
        self.is_parallelizable = False

    def initialize_variables(self):
        super().initialize_variables()
        ndim = self.problem.n_dims

        # Determine actual pycma population size
        if self.cma_popsize == 0:
            self._actual_cma_popsize = 4 + int(3 * np.log(ndim))
        else:
            self._actual_cma_popsize = self.cma_popsize

        # Number of pycma ask/tell cycles per mealpy epoch
        self._pycma_iters_per_epoch = max(1, self.pop_size // self._actual_cma_popsize)

        # Initial sigma from domain width
        self._pycma_sigma0 = self.sigma0_ratio * np.mean(self.problem.ub - self.problem.lb)

        # pycma ES instance — deferred to first _evolve_cma call
        self._pycma_es = None

    def _create_pycma_es(self):
        """Create pycma CMAEvolutionStrategy from current CMA mean."""
        import cma
        import os

        pycma_seed = int(self.generator.integers(0, 2**31))

        opts = cma.CMAOptions()
        opts["seed"] = pycma_seed
        opts["popsize"] = self._actual_cma_popsize
        opts["bounds"] = [self.problem.lb.tolist(), self.problem.ub.tolist()]
        opts["verbose"] = -9
        opts["verb_disp"] = 0
        opts["verb_log"] = 0
        opts["verb_filenameprefix"] = os.devnull
        opts["maxfevals"] = int(1e18)
        opts["maxiter"] = int(1e9)

        self._pycma_es = cma.CMAEvolutionStrategy(
            self.cma_mean.tolist(),
            self._pycma_sigma0,
            opts,
        )

    def _evolve_cma(self, epoch):
        """Run N pycma ask/tell cycles, routing evaluations through mealpy's get_target."""
        import warnings

        if self._pycma_es is None:
            self._create_pycma_es()

        pop_new = []

        for _ in range(self._pycma_iters_per_epoch):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    solutions = self._pycma_es.ask()
                except Exception:
                    break

            fitnesses = []
            for sol in solutions:
                pos = self.correct_solution(np.array(sol))
                agent = self.generate_agent(pos)
                fitnesses.append(agent.target.fitness)
                pop_new.append(agent)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    self._pycma_es.tell(solutions, fitnesses)
                except Exception:
                    break

        # Transfer pycma state to parent's CMA variables
        # RuntimeSelectionCMAPSO.evolve() reads these for feature extraction
        if self._pycma_es is not None:
            try:
                self.cma_C = np.array(self._pycma_es.sm.C).copy()
                self.cma_mean = np.array(self._pycma_es.mean).copy()
                self.cma_sigma = float(self._pycma_es.sigma)
            except Exception:
                pass

        # Elitist selection: merge new agents with existing population
        if pop_new:
            self.pop = self.get_sorted_population(
                self.pop + pop_new, self.problem.minmax
            )[0][:self.pop_size]


class DecoupledCMAPSO(CMAPreconditionedPSO):
    """CMA-Preconditioned PSO with decoupled CMA and PSO population sizes.

    The key insight: CMA-ES convergence depends on number of iterations, not
    population size. A standard CMA+PSO with pop_size=100 and 20% budget gets
    only 200 CMA iterations. By using a smaller CMA population (e.g., 15) and
    doing multiple CMA steps per mealpy epoch, we get 6-7x more CMA iterations
    within the same function evaluation budget.

    CMA population is independent of PSO population. CMA uses its own
    population size (default: 4 + floor(3*ln(n))) and learning rates, while
    the PSO phase still uses pop_size particles.

    Links:
        1) Hansen, N., 2001.  Completely Derandomized Self-Adaptation in Evolution Strategies.
        2) Original CMA+PSO architecture from CMAPreconditionedPSO.

    Notes:
        - `cma_pop_size=0` (default) uses standard CMA-ES default: 4 + floor(3*ln(n))
        - Multiple CMA iterations per mealpy epoch: steps = round(pop_size / cma_pop_size)
        - Total FE per CMA epoch ≈ pop_size (unchanged from mealpy's perspective)
        - PSO phase is completely unchanged from parent class
    """

    def __init__(self, epoch=10000, pop_size=100, cma_ratio=0.15,
                 cma_pop_size=0, ci=0.5, cf=0.1, active_cma=False, **kwargs):
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: PSO population size (and mealpy epoch structure), default = 100
            cma_ratio: fraction of epochs used for CMA-ES phase, default = 0.15
            cma_pop_size: CMA-ES population size per iteration; 0 = use 4+floor(3*ln(n)), default = 0
            ci: HPSO-TVAC c initial, default = 0.5
            cf: HPSO-TVAC c final, default = 0.1
            active_cma: if True, use active CMA-ES with negative covariance updates, default = False
        """
        super().__init__(epoch=epoch, pop_size=pop_size, cma_ratio=cma_ratio,
                         ci=ci, cf=cf, active_cma=active_cma, **kwargs)
        self.cma_pop_size = self.validator.check_int("cma_pop_size", cma_pop_size, [0, 10000])
        self.set_parameters(["epoch", "pop_size", "cma_ratio", "cma_pop_size",
                             "ci", "cf", "active_cma"])
        self.is_parallelizable = False

    def initialize_variables(self):
        super().initialize_variables()
        ndim = self.problem.n_dims

        # Determine actual CMA population size
        if self.cma_pop_size == 0:
            self._actual_cma_pop = 4 + int(3 * np.log(ndim))
        else:
            self._actual_cma_pop = self.cma_pop_size

        # Number of CMA iterations per mealpy epoch
        self._steps_per_epoch = max(1, round(self.pop_size / self._actual_cma_pop))

        # Recompute CMA parameters for the smaller population
        mu = self._actual_cma_pop // 2
        self.cma_mu = mu
        raw_w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.cma_weights = raw_w / raw_w.sum()
        self.cma_mu_eff = 1.0 / np.sum(self.cma_weights ** 2)

        # Adaptation learning rates (Hansen 2001) — based on small-pop mu_eff
        cs = (self.cma_mu_eff + 2) / (ndim + self.cma_mu_eff + 5)
        self.cma_cs = cs
        self.cma_ds = 1 + 2 * max(0, np.sqrt((self.cma_mu_eff - 1) / (ndim + 1)) - 1) + cs
        self.cma_cc = (4 + self.cma_mu_eff / ndim) / (ndim + 4 + 2 * self.cma_mu_eff / ndim)
        self.cma_c1 = 2 / ((ndim + 1.3) ** 2 + self.cma_mu_eff)
        self.cma_cmu = min(
            1 - self.cma_c1,
            2 * (self.cma_mu_eff - 2 + 1 / self.cma_mu_eff) / ((ndim + 2) ** 2 + self.cma_mu_eff),
        )

        # Active CMA negative weights for smaller population
        if self.active_cma:
            n_neg = self._actual_cma_pop - mu
            raw_w_neg = np.log(mu + 0.5) - np.log(np.arange(1, n_neg + 1))
            w_neg_abs_norm = raw_w_neg / raw_w_neg.sum()
            self.cma_mu_eff_neg = 1.0 / np.sum(w_neg_abs_norm ** 2)
            alpha_mu = 1 + self.cma_c1 / self.cma_cmu
            alpha_mu_eff = 1 + 2 * self.cma_mu_eff_neg / (self.cma_mu_eff + 2)
            alpha_posdef = (1 - self.cma_c1 - self.cma_cmu) / (ndim * self.cma_cmu)
            self.cma_alpha_neg = min(alpha_mu, alpha_mu_eff, alpha_posdef)
            self.cma_weights_neg = -self.cma_alpha_neg * w_neg_abs_norm

    def _evolve_cma(self, epoch):
        """Run multiple CMA-ES iterations per mealpy epoch with small population."""
        ndim = self.problem.n_dims
        all_new_agents = []

        # Fine-grained CMA iteration counter for h_sigma threshold
        base_cma_iter = (epoch - 1) * self._steps_per_epoch

        for step in range(self._steps_per_epoch):
            cma_iter = base_cma_iter + step + 1  # 1-based

            # Eigendecomposition of C for sampling
            try:
                eigenvalues, B = np.linalg.eigh(self.cma_C)
                eigenvalues = np.maximum(eigenvalues, 1e-20)
            except np.linalg.LinAlgError:
                eigenvalues = np.ones(ndim)
                B = np.eye(ndim)

            D = np.sqrt(eigenvalues)
            inv_D = 1.0 / D
            invsqrtC = (B * inv_D[np.newaxis, :]) @ B.T

            # Sample _actual_cma_pop candidates from N(mean, sigma^2 * C)
            step_pop = []
            for _ in range(self._actual_cma_pop):
                z = self.generator.standard_normal(ndim)
                x = self.cma_mean + self.cma_sigma * ((B * D[np.newaxis, :]) @ z)
                pos = self.correct_solution(x)
                agent = self.generate_agent(pos)
                step_pop.append(agent)

            step_pop = self.get_sorted_population(step_pop, self.problem.minmax)[0]

            # Weighted recombination of mu best
            old_mean = self.cma_mean.copy()
            self.cma_mean = np.zeros(ndim)
            for i in range(self.cma_mu):
                self.cma_mean += self.cma_weights[i] * step_pop[i].solution
            diff = (self.cma_mean - old_mean) / self.cma_sigma

            # Cumulative step-size adaptation path
            self.cma_p_sigma = (1 - self.cma_cs) * self.cma_p_sigma + \
                np.sqrt(self.cma_cs * (2 - self.cma_cs) * self.cma_mu_eff) * (invsqrtC @ diff)

            norm_ps = np.linalg.norm(self.cma_p_sigma)
            threshold = (1.4 + 2 / (ndim + 1)) * self.cma_chi_n * \
                np.sqrt(1 - (1 - self.cma_cs) ** (2 * cma_iter))
            h_sigma = 1.0 if norm_ps < threshold else 0.0

            # Evolution path for covariance
            self.cma_p_c = (1 - self.cma_cc) * self.cma_p_c + \
                h_sigma * np.sqrt(self.cma_cc * (2 - self.cma_cc) * self.cma_mu_eff) * diff

            # Rank-mu update vectors
            artmp = np.column_stack(
                [(step_pop[i].solution - old_mean) / self.cma_sigma for i in range(self.cma_mu)]
            )

            # Covariance matrix update
            self.cma_C = (
                (1 - self.cma_c1 - self.cma_cmu +
                 (1 - h_sigma) * self.cma_c1 * self.cma_cc * (2 - self.cma_cc)) * self.cma_C
                + self.cma_c1 * np.outer(self.cma_p_c, self.cma_p_c)
                + self.cma_cmu * (artmp * self.cma_weights[np.newaxis, :]) @ artmp.T
            )

            # Active CMA: subtract weighted worst-direction outer products
            if self.active_cma and self.cma_weights_neg is not None:
                n_neg = self._actual_cma_pop - self.cma_mu
                for i in range(n_neg):
                    y_j = (step_pop[self._actual_cma_pop - 1 - i].solution - old_mean) / self.cma_sigma
                    z_j = invsqrtC @ y_j
                    mahal_sq = np.dot(z_j, z_j)
                    clip_factor = ndim / max(mahal_sq, ndim)
                    w_clip = np.abs(self.cma_weights_neg[i]) * clip_factor
                    self.cma_C -= self.cma_cmu * w_clip * np.outer(y_j, y_j)

            self.cma_C = (self.cma_C + self.cma_C.T) / 2  # enforce symmetry

            # Step-size update
            self.cma_sigma *= np.exp(
                (self.cma_cs / self.cma_ds) * (norm_ps / self.cma_chi_n - 1)
            )

            all_new_agents.extend(step_pop)

        # Elitist selection: merge all new agents with existing population
        self.pop = self.get_sorted_population(
            self.pop + all_new_agents, self.problem.minmax
        )[0][:self.pop_size]
