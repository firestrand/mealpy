#!/usr/bin/env python
# Created by "Thieu" at 09:48, 16/03/2020 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import warnings

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent
from collections import deque
from math import log, sqrt, floor


class OriginalLMCMAES(Optimizer):
    """
    The original version of: Limited-Memory Covariance Matrix Adaptation Evolution Strategy (LM-CMA-ES)

    Links:
        [1] http://cma.gforge.inria.fr/
        [2] https://arxiv.org/pdf/1612.05260.pdf

    Hyper-parameters should fine-tune in approximate range to get faster convergence toward the global optimum:
        + lambda_ (int): The number of offspring generated in each generation, default = 4 + floor(3 * log(D))
        + mu_rule (str): Rule to calculate mu. "auto" or "custom".
        + weights_rule (str): Rule to calculate weights. "auto" or "custom".
        + c_c (float): Learning rate for the evolution path `p_c`
        + c_sigma (float): Learning rate for the evolution path `p_sigma`
        + d_sigma (float): Damping factor for the step size `sigma`
        + c_1 (float): Learning rate for the rank-one update of the covariance matrix
        + c_mu (float): Learning rate for the rank-mu update of the covariance matrix
        + m_len (int): Memory size for low-rank updates (number of past `p_c` vectors to store)
        + initial_sigma (float): Initial step size, default = 1.0

    Examples
    ~~~~~~~~
    >>> import numpy as np
    >>> from mealpy import FloatVar, evolutionary_based
    >>>
    >>> def objective_function(solution):
    >>>     return np.sum(solution**2)
    >>>
    >>> problem_dict = {
    >>>     "bounds": FloatVar(lb=(-10.,) * 30, ub=(10.,) * 30, name="delta"),
    >>>     "minmax": "min",
    >>>     "obj_func": objective_function
    >>> }
    >>>
    >>> model = evolutionary_based.OriginalLMCMAES(epoch=1000, problem_size=30, pop_size=None, lambda_=None,
    >>>                                            m_len=10, initial_sigma=1.0)
    >>> g_best = model.solve(problem_dict)
    >>> print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")
    >>> print(f"Solution: {model.g_best.solution}, Fitness: {model.g_best.target.fitness}")
    """

    def __init__(self, epoch: int = 10000, pop_size: int = None, lambda_: int = None,
                 mu_rule: str = "auto", weights_rule: str = "auto",
                 c_c: float = None, c_sigma: float = None, d_sigma: float = None,
                 c_1: float = None, c_mu: float = None, m_len: int = 10,
                 initial_sigma: float = 1.0, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): DEPRECATED. Use lambda_ instead.
            lambda_ (int): The number of offspring generated in each generation, default = 4 + floor(3 * log(D))
            mu_rule (str): Rule to calculate mu. "auto" or "custom".
            weights_rule (str): Rule to calculate weights. "auto" or "custom".
            c_c (float): Learning rate for the evolution path `p_c`
            c_sigma (float): Learning rate for the evolution path `p_sigma`
            d_sigma (float): Damping factor for the step size `sigma`
            c_1 (float): Learning rate for the rank-one update of the covariance matrix
            c_mu (float): Learning rate for the rank-mu update of the covariance matrix
            m_len (int): Memory size for low-rank updates (number of past `p_c` vectors to store), default = 10
            initial_sigma (float): Initial step size, default = 1.0
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        if pop_size is not None:
            # self.logger does not exist until solve() is given a problem
            warnings.warn("Parameter 'pop_size' is deprecated, please use 'lambda_' instead.", DeprecationWarning, stacklevel=2)
            self.lambda_ = self.validator.check_int("lambda_", pop_size, [5, 10000])
        elif lambda_ is not None:
            self.lambda_ = self.validator.check_int("lambda_", lambda_, [5, 10000])
        else:
            self.lambda_ = None # Will be set in initialize_variables based on problem.n_dims

        self.mu_rule = self.validator.check_str("mu_rule", mu_rule, ["auto", "custom"])
        self.weights_rule = self.validator.check_str("weights_rule", weights_rule, ["auto", "custom"])

        self.c_c = c_c
        self.c_sigma = c_sigma
        self.d_sigma = d_sigma
        self.c_1 = c_1
        self.c_mu = c_mu

        self.m_len = self.validator.check_int("m_len", m_len, [1, 1000])
        self.initial_sigma = self.validator.check_float("initial_sigma", initial_sigma, [0.000001, 1000.0])

        self.set_parameters(["epoch", "lambda_", "mu_rule", "weights_rule", "c_c", "c_sigma", "d_sigma", "c_1", "c_mu", "m_len", "initial_sigma"])
        self.sort_flag = True

        # Internal variables, initialized in initialize_variables
        self.mu = None
        self.weights = None
        self.mu_eff = None
        self.chi_n = None

        self.mean = None
        self.sigma = None
        self.p_c = None
        self.p_sigma = None
        self.C_memory = None # deque of update vectors (p_c or similar)

        # For implicit C matrix and sampling
        self.B = None # Basis of the covariance matrix (identity initially)
        self.D = None # Diagonal scaling (all ones initially)
        self.C_inv_sqrt = None # Inverse square root of C (needed for p_sigma update)

    def initialize_variables(self):
        problem_n_dims = self.problem.n_dims

        if self.lambda_ is None:
            self.lambda_ = 4 + floor(3 * log(problem_n_dims))
            self.pop_size = self.lambda_ # For consistency with Optimizer's pop_size usage

        if self.mu_rule == "auto":
            self.mu = floor(self.lambda_ / 2)
        else:
            self.mu = self.validator.check_int("mu", self.mu, [1, self.lambda_ - 1]) # Assuming self.mu is set by user for "custom"

        if self.weights_rule == "auto":
            self.weights = np.array([log(self.mu + 0.5) - log(i + 1) for i in range(self.mu)])
            self.weights = self.weights / np.sum(self.weights)
        else:
            # Assuming self.weights is set by user for "custom"
            if self.weights is None or len(self.weights) != self.mu or not np.isclose(np.sum(self.weights), 1.0):
                raise ValueError("Custom weights must be a list/array of length mu and sum to 1.0")

        self.mu_eff = np.sum(self.weights) ** 2 / np.sum(self.weights ** 2)
        self.chi_n = sqrt(problem_n_dims) * (1 - 1 / (4 * problem_n_dims) + 1 / (21 * problem_n_dims ** 2))

        # Default learning rates if not provided
        if self.c_c is None:
            self.c_c = (4 + self.mu_eff / problem_n_dims) / (problem_n_dims + 4 + 2 * self.mu_eff / problem_n_dims)
        if self.c_1 is None:
            self.c_1 = 2 / ((problem_n_dims + 1.3)**2 + self.mu_eff)
        if self.c_mu is None:
            self.c_mu = 2 * (self.mu_eff - 2 + 1 / self.mu_eff) / ((problem_n_dims + 2)**2 + 2 * self.mu_eff / 2)
        if self.c_sigma is None:
            self.c_sigma = (self.mu_eff + 2) / (problem_n_dims + self.mu_eff + 5)
        if self.d_sigma is None:
            self.d_sigma = 1 + 2 * max(0, sqrt((self.mu_eff - 1) / (problem_n_dims + 1)) - 1) + self.c_sigma

        # Initialize core CMA-ES state variables
        self.mean = self.problem.generate_solution(encoded=True) # Initial solution guess
        self.sigma = self.initial_sigma
        self.p_c = np.zeros(problem_n_dims)
        self.p_sigma = np.zeros(problem_n_dims)

        # For LM-CMA-ES: store past update vectors
        self.C_memory = deque(maxlen=self.m_len)

        # For implicit C matrix and sampling
        self.B = np.eye(problem_n_dims) # Initial basis matrix (identity)
        self.D = np.ones(problem_n_dims) # Initial diagonal scaling (all ones)
        self.C_inv_sqrt = np.eye(problem_n_dims) # Inverse square root of C, identity initially

        # Ensure that pop_size of Optimizer is set to lambda_ for consistency
        self.pop_size = self.lambda_

    def reconstruct_C_from_memory(self, problem_n_dims):
        """
        Reconstructs the covariance matrix C implicitly from the stored memory of update vectors.
        This function computes C as a sum of outer products of stored vectors and then performs
        eigenvalue decomposition to get B, D, and C_inv_sqrt.
        """
        # Background covariance matrix (identity scaled by (1 - c_1 - c_mu))
        C_temp = (1.0 - self.c_1 - self.c_mu) * np.eye(problem_n_dims)

        # Add contributions from memory
        for vec, weight_scalar in self.C_memory:
            C_temp += weight_scalar * np.outer(vec, vec)

        # Perform eigenvalue decomposition
        D_squared, B = np.linalg.eigh(C_temp)

        # Ensure eigenvalues are non-negative
        self.D = np.sqrt(np.maximum(0, D_squared))
        self.B = B

        # Compute C_inv_sqrt = B * diag(1/D) * B^T
        self.C_inv_sqrt = np.dot(B, np.dot(np.diag(1.0 / self.D), B.T))

    def evolve(self, epoch):
        """
        The main operations (equations) of LM-CMA-ES algorithm.
        """
        problem_n_dims = self.problem.n_dims

        # Call reconstruct_C_from_memory at the beginning of each epoch
        # to update self.B, self.D, self.C_inv_sqrt based on the memory from previous epoch.
        self.reconstruct_C_from_memory(problem_n_dims)

        # 1. Sample new population
        new_pop_with_y = []
        for _ in range(self.lambda_):
            z_k = self.generator.normal(0, 1, problem_n_dims)

            # Sampling: x_k = mean + sigma * B * D * z_k
            # np.dot(self.B, self.D * z_k) is equivalent to np.dot(self.B * np.diag(self.D), z_k)
            y_k = np.dot(self.B, self.D * z_k)
            x_k = self.mean + self.sigma * y_k

            agent = self.generate_empty_agent(x_k)
            new_pop_with_y.append((agent, y_k))

        # Evaluate fitness for all sampled solutions
        pop_to_evaluate = [item[0] for item in new_pop_with_y]
        if self.mode not in self.AVAILABLE_MODES: # Single mode, evaluate sequentially
            for agent in pop_to_evaluate:
                agent.target = self.get_target(agent.solution)
        else: # Parallel mode
            pop_to_evaluate = self.update_target_for_population(pop_to_evaluate)

        # 2. Evaluate and select
        # Combine agents with their y_k, then sort by fitness
        evaluated_pop_with_y = []
        for i, (agent, y_k) in enumerate(new_pop_with_y):
            evaluated_pop_with_y.append((pop_to_evaluate[i], y_k))

        evaluated_pop_with_y.sort(key=lambda item: item[0].target.fitness, reverse=self.problem.minmax == "max")

        # Select mu best solutions
        selected_agents_with_y = evaluated_pop_with_y[:self.mu]
        # selected_agents = [item[0] for item in selected_agents_with_y] # Not directly used for updating pop
        selected_y_vectors = [item[1] for item in selected_agents_with_y]

        # 3. Recombination (Update mean)
        # y_w = sum_{i=1 to mu} (w_i * y_i:lambda_)
        y_w = np.sum([self.weights[i] * selected_y_vectors[i] for i in range(self.mu)], axis=0)
        self.mean = self.mean + self.sigma * y_w

        # 4. Update evolution paths
        # p_sigma update (requires C_inv_sqrt)
        term_h_sigma_num = np.linalg.norm(self.p_sigma)
        term_h_sigma_den = sqrt(1 - (1 - self.c_sigma)**(2 * (epoch + 1))) # Use (epoch + 1) as current iteration starts from 1
        h_sigma_cond = term_h_sigma_num / term_h_sigma_den / self.chi_n < (1.4 + 2 / (problem_n_dims + 1))
        h_sigma = 1.0 if h_sigma_cond else 0.0

        # p_sigma = (1 - c_sigma) * p_sigma + h_sigma * sqrt(c_sigma * (2 - c_sigma) * mu_eff) * C_inv_sqrt * y_w
        self.p_sigma = (1 - self.c_sigma) * self.p_sigma + h_sigma * sqrt(self.c_sigma * (2 - self.c_sigma) * self.mu_eff) * np.dot(self.C_inv_sqrt, y_w)

        # p_c update
        # p_c = (1 - c_c) * p_c + h_sigma * sqrt(c_c * (2 - c_c) * mu_eff) * y_w
        self.p_c = (1 - self.c_c) * self.p_c + h_sigma * sqrt(self.c_c * (2 - self.c_c) * self.mu_eff) * y_w

        # 5. Update step size sigma
        # sigma = sigma * exp((c_sigma / d_sigma) * (||p_sigma|| / chi_n - 1))
        self.sigma = self.sigma * np.exp((self.c_sigma / self.d_sigma) * (np.linalg.norm(self.p_sigma) / self.chi_n - 1))

        # 6. Low-rank update of covariance matrix memory
        # Only update memory if c_1 + c_mu < 1 (decaying identity is base)
        if (self.c_1 + self.c_mu) < 1.0:
            # Rank-one update contribution (from p_c)
            self.C_memory.append((self.p_c, self.c_1 * h_sigma)) # h_sigma acts as success indicator

            # Rank-mu update contribution (from selected y_k vectors)
            for i in range(self.mu):
                self.C_memory.append((selected_y_vectors[i], self.c_mu * self.weights[i]))

        # Update self.pop for next iteration (resample entirely from new mean and C)
        self.pop = pop_to_evaluate
