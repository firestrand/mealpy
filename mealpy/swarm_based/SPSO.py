import numpy as np

from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent


class SPSO2011(Optimizer):
    """
    Particle swarm with the adaptive random topology and coefficients of Standard PSO 2011 (Maurice Clerc).

    Every particle informs itself and, on average, k others. Each particle is pulled towards its own best
    position and towards the best position of its best informant. The links are re-drawn whenever an
    iteration fails to improve the global best.
    """

    def __init__(
        self,
        epoch: int = 10000,
        pop_size: int = 40,
        c1: float = 1.193147180559945,
        w: float = 0.721347520444482,
        k: int = 3,
        **kwargs,
    ):
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 40
            c1 (float): [0-5] local and social coefficient, default 0.5 + ln(2)
            w (float): [0-2] inertia weight, default = 1/(2 * ln(2))
            k (int): average number of particles each particle informs, default = 3
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [10, 10000])
        self.k = k
        self.c = self.validator.check_float("c", c1, (0, 5.0))
        self.w = self.validator.check_float("w", w, (0, 2.0))
        self.p = 1 - pow(1 - 1.0 / self.pop_size, self.k)
        self.set_parameters(["epoch", "pop_size", "c", "w", "k"])
        self.sort_flag = False
        self.is_parallelizable = False

    def initialize_variables(self):
        self.v_max = self.problem.ub
        self.v_min = -self.v_max
        self.links = None  # links[i, j]: particle i informs particle j
        self.prev_best = None

    def generate_empty_agent(self, solution: np.ndarray = None) -> Agent:
        if solution is None:
            solution = self.problem.generate_solution(encoded=True)
        velocity = self.generator.uniform(self.v_min, self.v_max)
        return Agent(
            solution=solution, velocity=velocity, local_solution=solution.copy()
        )

    def generate_agent(self, solution: np.ndarray = None) -> Agent:
        agent = self.generate_empty_agent(solution)
        agent.target = self.get_target(agent.solution)
        agent.local_target = agent.target.copy()
        return agent

    def amend_solution(self, solution: np.ndarray) -> np.ndarray:
        condition = np.logical_and(
            self.problem.lb <= solution, solution <= self.problem.ub
        )
        pos_rand = self.generator.uniform(self.problem.lb, self.problem.ub)
        return np.where(condition, solution, pos_rand)

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        # Work on sign * fitness, so that lower is always better
        sign = 1 if self.problem.minmax == "min" else -1
        best = sign * self.g_best.target.fitness
        if self.links is None or not best < self.prev_best:
            self.links = (
                self.generator.random((self.pop_size, self.pop_size)) < self.p
            ) | np.eye(self.pop_size, dtype=bool)
        self.prev_best = best

        local_fits = sign * np.array([agent.local_target.fitness for agent in self.pop])
        best_informants = np.argmin(
            np.where(self.links, local_fits[:, np.newaxis], np.inf), axis=0
        )

        for idx, agent in enumerate(self.pop):
            informant = self.pop[best_informants[idx]]
            agent.velocity = (
                self.w * agent.velocity
                + self.c
                * self.generator.random()
                * (agent.local_solution - agent.solution)
                + self.c
                * self.generator.random()
                * (informant.local_solution - agent.solution)
            )
            agent.solution = self.correct_solution(agent.solution + agent.velocity)
            agent.target = self.get_target(agent.solution)
            if self.compare_target(
                agent.target, agent.local_target, self.problem.minmax
            ):
                agent.update(
                    local_solution=agent.solution.copy(),
                    local_target=agent.target.copy(),
                )
