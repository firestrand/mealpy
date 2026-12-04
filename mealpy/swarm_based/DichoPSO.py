import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent


class DichoPSO(Optimizer):
    """
    Dichotomic Particle Swarm Optimization
    Adapted from the Matlab code: http://clerc.maurice.free.fr/pso/SPSO_Dicho.zip
    (Maurice Clerc 2023-03)

    At each iteration:
    1) define two subswarms
    2) keep the "best" one
    3) replace the other by random particles
    There are several options for each step
    """

    def __init__(self, epoch=10000, pop_size=100, w=0.7213, c1=1.193, c2=1.193,
                 dicho=True, dich_dist=0, dich_option=-1, rand_option=1, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [10, 10000])
        self.w = self.validator.check_float("w", w, (0, 1.0))
        self.c1 = self.validator.check_float("c1", c1, (0, 5.0))
        self.c2 = self.validator.check_float("c2", c2, (0, 5.0))
        self.dicho = self.validator.check_bool("dicho", dicho)
        self.dich_dist = self.validator.check_int("dich_dist", dich_dist, [0, 2])
        self.dich_option = self.validator.check_int("dich_option", dich_option, [-1, 2])
        self.rand_option = self.validator.check_int("rand_option", rand_option, [0, 2])
        self.set_parameters(["epoch", "pop_size", "w", "c1", "c2", "dicho", "dich_dist", "dich_option", "rand_option"])
        self.sort_flag = False
        self.is_parallelizable = False

    def generate_empty_agent(self, solution: np.ndarray = None) -> Agent:
        if solution is None:
            solution = self.problem.generate_solution(encoded=True)
        velocity = 0.5 * (self.problem.generate_solution(encoded=True) - solution)
        return Agent(solution=solution, velocity=velocity, local_solution=solution.copy())

    def generate_agent(self, solution: np.ndarray = None) -> Agent:
        agent = self.generate_empty_agent(solution)
        agent.target = self.get_target(agent.solution)
        agent.local_target = agent.target.copy()
        return agent

    def amend_solution(self, solution: np.ndarray) -> np.ndarray:
        condition = np.logical_and(self.problem.lb <= solution, solution <= self.problem.ub)
        pos_rand = self.generator.uniform(self.problem.lb, self.problem.ub)
        return np.where(condition, solution, pos_rand)

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        pop_new = []
        for idx in range(0, self.pop_size):
            agent = self.pop[idx].copy()

            # Find the best informant among 3 random particles
            idx_list = self.generator.choice(self.pop_size, 3, replace=False)
            informant, _ = self.get_best_agent([self.pop[i] for i in idx_list], self.problem.minmax)

            # Velocity update
            agent.velocity = self.w * agent.velocity + self.c1 * self.generator.random() * (agent.local_solution - agent.solution) + \
                             self.c2 * self.generator.random() * (informant.solution - agent.solution)

            # Position update, out-of-bound dimensions are re-drawn at random
            agent.solution = self.correct_solution(agent.solution + agent.velocity)

            # Evaluate the new position
            agent.target = self.get_target(agent.solution)

            # Update local best
            if self.compare_target(agent.target, agent.local_target, self.problem.minmax):
                agent.update(local_solution=agent.solution.copy(), local_target=agent.target.copy())
            pop_new.append(agent)

        # Dichotomy: replace the worst particle by a random one
        if self.dicho:
            _, worst_idx = self.get_worst_agent(pop_new, self.problem.minmax)
            pop_new[worst_idx] = self.generate_agent()

        self.pop = pop_new

    def topology(self, pop_size, topo=0, k=3):
        if topo == 0:  # Random topology
            l = np.zeros((pop_size, pop_size))
            for i in range(pop_size):
                idx_list = self.generator.choice(pop_size, k, replace=False)
                l[i, idx_list] = 1
        elif topo == 1:  # Ring topology
            l = np.zeros((pop_size, pop_size))
            for i in range(pop_size):
                l[i, (i - 1) % pop_size] = 1
                l[i, (i + 1) % pop_size] = 1
        return l