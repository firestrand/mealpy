import numpy as np
import time
from dataclasses import dataclass


@dataclass
class Particle:
    position: np.ndarray
    fitness: float
    velocity: np.ndarray
    best_position: np.ndarray
    best_fitness: float


def original_version(pop, links):
    best_informants = []
    for idx in range(len(pop)):
        informants = [i for i in range(len(pop)) if links[i, idx] == 1]
        g_best = min(informants, key=lambda i: pop[i].best_fitness)
        best_informants.append(g_best)
    return best_informants


def intermediate_version(pop, links):
    best_informants = []
    for idx in range(len(pop)):
        informants = np.where(links[:, idx] == 1)[0]
        g_best = min(informants, key=lambda i: pop[i].best_fitness)
        best_informants.append(g_best)
    return best_informants


def optimized_version(pop, links):
    local_best_fitness = np.array([particle.best_fitness for particle in pop])
    masked_fitness = np.where(links == 1, local_best_fitness[:, np.newaxis], np.inf)
    best_informant_indices = np.argmin(masked_fitness, axis=0)
    return best_informant_indices


def get_best_position_and_fitness(pop, best_informants):
    return [(pop[i].best_position, pop[i].best_fitness) for i in best_informants]


def validate_results(pop, links, original, intermediate, optimized):
    original_results = get_best_position_and_fitness(pop, original)
    intermediate_results = get_best_position_and_fitness(pop, intermediate)
    optimized_results = get_best_position_and_fitness(pop, optimized)

    return (original_results == intermediate_results == optimized_results,
            all(links[o, i] == 1 for i, o in enumerate(original)))


def run_benchmark(pop_sizes, p, num_runs):
    results = {}

    for pop_size in pop_sizes:
        print(f"Running benchmark for population size: {pop_size}")
        results[pop_size] = {"original": [], "intermediate": [], "optimized": []}

        for _ in range(num_runs):
            # Generate random population and links
            pop = [Particle(np.random.rand(10), np.random.rand(), np.random.rand(10),
                            np.random.rand(10), np.random.rand()) for _ in range(pop_size)]
            links = np.random.random((pop_size, pop_size)) < p
            np.fill_diagonal(links, True)

            # Run original version
            start_time = time.time()
            original_result = original_version(pop, links)
            results[pop_size]["original"].append(time.time() - start_time)

            # Run intermediate version
            start_time = time.time()
            intermediate_result = intermediate_version(pop, links)
            results[pop_size]["intermediate"].append(time.time() - start_time)

            # Run optimized version
            start_time = time.time()
            optimized_result = optimized_version(pop, links)
            results[pop_size]["optimized"].append(time.time() - start_time)

            # Validate results
            results_match, links_valid = validate_results(pop, links, original_result, intermediate_result,
                                                          optimized_result)
            if not (results_match and links_valid):
                print(f"Validation failed for population size {pop_size}")
                return None

    return results


def print_results(results):
    if results is None:
        print("Benchmark aborted due to validation failure.")
        return

    for pop_size, timings in results.items():
        print(f"\nPopulation size: {pop_size}")
        for version, times in timings.items():
            avg_time = np.mean(times)
            std_time = np.std(times)
            print(f"{version.capitalize()} version - Avg time: {avg_time:.6f}s, Std dev: {std_time:.6f}s")


def demo_usage(pop, best_informants):
    print("\nDemonstrating usage of best informants:")
    for idx, informant_idx in enumerate(best_informants):
        informant = pop[informant_idx]
        print(f"Particle {idx} best informant:")
        print(f"  Best position: {informant.best_position}")
        print(f"  Best fitness: {informant.best_fitness}")


if __name__ == "__main__":
    pop_sizes = [10, 50, 100, 500]
    p = 0.2  # probability of connection between particles
    num_runs = 100

    results = run_benchmark(pop_sizes, p, num_runs)
    print_results(results)

    # Demonstrate usage with a small population
    demo_pop = [Particle(np.random.rand(3), np.random.rand(), np.random.rand(3),
                         np.random.rand(3), np.random.rand()) for _ in range(5)]
    demo_links = np.random.random((5, 5)) < p
    np.fill_diagonal(demo_links, True)
    demo_best_informants = original_version(demo_pop, demo_links)
    demo_usage(demo_pop, demo_best_informants)