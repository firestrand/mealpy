import numpy as np
import time

def optimized_array_version(pop_size, p, iterations):

    connection_counts = np.zeros(pop_size)

    start_time = time.time()
    for _ in range(iterations):
        # Generate random connections only for non-self connections
        random_links = (np.random.random((pop_size, pop_size)) < p)
        # Add self-connections
        links = random_links | np.eye(pop_size, dtype=bool)

        # Count connections
        connection_counts += np.sum(links, axis=1)

    end_time = time.time()
    avg_connections = connection_counts / iterations
    return end_time - start_time, avg_connections, 1.0

def original_array_version(pop_size, p, iterations):
    # Create a mask for non-self connections
    mask = ~np.eye(pop_size, dtype=bool)

    connection_counts = np.zeros(pop_size)

    start_time = time.time()
    for _ in range(iterations):
        # Generate random connections only for non-self connections
        random_links = (np.random.random((pop_size, pop_size)) < p) & mask
        # Add self-connections
        links = random_links | np.eye(pop_size, dtype=bool)

        # Count connections
        connection_counts += np.sum(links, axis=1)

    end_time = time.time()
    avg_connections = connection_counts / iterations
    return end_time - start_time, avg_connections, 1.0


def original_array_version_0(pop_size, p, iterations):
    connection_counts = np.zeros(pop_size)

    start_time = time.time()
    for _ in range(iterations):
        links = np.eye(pop_size, dtype=bool)
        for s in range(pop_size):
            for m in range(pop_size):
                if m != s:
                    links[m, s] = np.random.random() < p

        connection_counts += np.sum(links, axis=0)

    end_time = time.time()
    avg_connections = connection_counts / iterations
    return end_time - start_time, avg_connections, 1.0

def original_array_version_2(pop_size, p, iterations):
    connection_counts = np.zeros(pop_size)

    start_time = time.time()
    for _ in range(iterations):
        # Generate random connections for all particles at once
        links = np.random.random((pop_size, pop_size)) < p
        # Ensure self-connections
        np.fill_diagonal(links, True)

        # Count connections for all particles at once
        connection_counts += np.sum(links, axis=1)

    end_time = time.time()
    avg_connections = connection_counts / iterations
    return end_time - start_time, avg_connections, 1.0  # Self-connection rate is always 1.0


def original_array_version_1(pop_size, p, iterations):
    connection_counts = np.zeros(pop_size)

    start_time = time.time()
    for _ in range(iterations):
        links = np.eye(pop_size, dtype=bool)
        random_links = np.random.random((pop_size, pop_size)) < p
        links |= random_links

        connection_counts += np.sum(links, axis=0)

    end_time = time.time()
    avg_connections = connection_counts / iterations
    return end_time - start_time, avg_connections, 1.0  # Self-connection rate is always 1.0


def validate_results(opt_counts, orig_counts, opt_self, orig_self, tolerance=0.01):
    counts_match = np.allclose(opt_counts, orig_counts, rtol=tolerance, atol=tolerance)
    self_match = abs(opt_self - orig_self) < tolerance
    return counts_match and self_match, (counts_match, self_match)


# Test parameters
pop_sizes = [10, 50, 100, 500]
informants = 3
iterations = 10000  # High number for statistical significance

print("Benchmark and Validation Results:")
print("---------------------------------")
for pop_size in pop_sizes:
    p: float = 1 - pow(1 - 1. / pop_size, informants)
    opt_time, opt_counts, opt_self = optimized_array_version(pop_size, p, iterations)
    orig_time, orig_counts, orig_self = original_array_version(pop_size, p, iterations)

    is_valid, (counts_match, self_match) = validate_results(opt_counts, orig_counts, opt_self, orig_self)

    print(f"Population size: {pop_size}")
    print(f"Optimized version time: {opt_time:.4f} seconds")
    print(f"Original version time: {orig_time:.4f} seconds")
    print(f"Speed-up: {orig_time / opt_time:.2f}x")
    print(f"Results are valid: {is_valid}")
    print(f"  Connection counts match: {counts_match}")
    print(f"  Self-connection match: {self_match}")
    print(f"Avg. connections (opt vs orig): {np.mean(opt_counts):.2f} vs {np.mean(orig_counts):.2f}")
    print(f"Self-connection rate (opt vs orig): {opt_self:.4f} vs {orig_self:.4f}")
    print()