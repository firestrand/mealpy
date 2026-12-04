from mealpy.optimizer import Optimizer


class UnbiasedRandomWalk(Optimizer):
    """
    An unbiased random walk optimization algorithm.

    This algorithm performs optimization by randomly moving each solution in each dimension.
    It's a simple stochastic optimization method that can be used as a baseline for comparison
    or for educational purposes.

    References:
    - Pearson, K. (1905). The problem of the random walk. Nature, 72(1867), 342-342.
    - Codling, E. A., Plank, M. J., & Benhamou, S. (2008). Random walk models in biology.
      Journal of the Royal Society Interface, 5(25), 813-834.
    """

    def __init__(self, epoch=10000, pop_size=100, step_size=1.0, **kwargs):
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
            step_size (float): size of each step in the random walk, default = 1.0
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [10, 10000])
        self.step_size = self.validator.check_float("step_size", step_size, (0, 10.0))
        self.set_parameters(["epoch", "pop_size", "step_size"])
        self.sort_flag = False

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        pop_new = []
        for idx in range(0, self.pop_size):
            # Move every dimension by an independent random amount in [-step_size, step_size]
            pos_new = self.pop[idx].solution + self.generator.uniform(-1, 1, self.problem.n_dims) * self.step_size
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(agent, self.pop[idx], self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)