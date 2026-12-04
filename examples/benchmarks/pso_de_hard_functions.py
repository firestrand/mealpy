"""
Benchmark Functions Where PSO/DE Struggle Most (50+ Dimensions)

Functions ranked by severity of performance gap relative to CMA-ES
in high-dimensional settings. These functions expose weaknesses in
coordinate-aligned, separability-assuming search operators.

Key patterns:
- Ill-conditioning: CMA-ES adapts a full covariance matrix (n(n+1)/2 = 1,275
  degrees of freedom at n=50), while PSO/DE have O(n) adaptive parameters.
- Rotation: DE's binomial crossover and PSO's per-dimension velocity updates
  assume approximate separability, which rotation completely breaks.
- Multimodality + structure: CMA-ES with restarts degrades more gracefully
  than population-based methods on rugged landscapes.

Sources:
- BBOB/COCO benchmark suite (Hansen et al., 2009-2024)
- CEC 2014/2017 competition results
- Hansen, N. "The CMA Evolution Strategy: A Tutorial" (2016)
- Piotrowski, A.P. "Review of Differential Evolution variants" (2017)
"""

from dataclasses import dataclass
from typing import Callable

# CEC 2013 - direct BBOB analogs with rotation matrices
from opfunu.cec_based.cec2013 import (
    F22013,   # Rotated High Conditioned Elliptic (BBOB f10)
    F32013,   # Rotated Bent Cigar (BBOB f12)
    F42013,   # Rotated Discus (BBOB f11)
    F52013,   # Different Powers (BBOB f14)
    F62013,   # Rotated Rosenbrock (BBOB f9)
    F72013,   # Rotated Griewank-Rosenbrock (valley + multimodal)
    F102013,  # Rotated Griewank
    F122013,  # Rotated Rastrigin (BBOB f15)
    F142013,  # Composition Function 4 (mixed landscapes)
    F172013,  # Lunacek Bi-Rastrigin (BBOB f24)
)

# CEC 2005 - Schwefel variants not available in later suites
from opfunu.cec_based.cec2005 import (
    F22005,   # Shifted Schwefel 1.2
    F122005,  # Schwefel 2.13
)


@dataclass
class BenchmarkFunction:
    """A benchmark function with metadata about its difficulty for PSO/DE."""
    name: str
    bbob_id: str
    difficulty_class: str
    condition_number: str
    key_difficulty: str
    approx_slowdown_vs_cmaes: str
    create_func: Callable
    notes: str = ""


# All functions configured for 50 dimensions
NDIM = 50


def create_benchmark_functions(ndim):
    """Create benchmark function list for the given dimensionality.

    Args:
        ndim: Number of dimensions (e.g., 20, 50, 100).

    Returns:
        list[BenchmarkFunction]: Benchmark functions configured for ndim dimensions.
    """
    return [
        # --- Ill-conditioned functions (largest gap vs CMA-ES) ---
        BenchmarkFunction(
            name="Rotated Discus",
            bbob_id="f11",
            difficulty_class="Ill-conditioned",
            condition_number="1e6",
            key_difficulty="Single sensitive direction embedded in flat landscape; "
                           "coordinate-based search wastes budget on irrelevant axes",
            approx_slowdown_vs_cmaes="100-1000x",
            create_func=lambda _n=ndim: F42013(ndim=_n),
        ),
        BenchmarkFunction(
            name="Rotated Bent Cigar",
            bbob_id="f12",
            difficulty_class="Ill-conditioned",
            condition_number="1e6",
            key_difficulty="One wide direction, all others extremely narrow; "
                           "PSO velocity updates overshoot in narrow dims",
            approx_slowdown_vs_cmaes="100-1000x",
            create_func=lambda _n=ndim: F32013(ndim=_n),
        ),
        BenchmarkFunction(
            name="Different Powers",
            bbob_id="f14",
            difficulty_class="Ill-conditioned",
            condition_number="Variable (dim-dependent)",
            key_difficulty="Sensitivity varies per-dimension with different exponents; "
                           "uniform step sizes are catastrophically inefficient",
            approx_slowdown_vs_cmaes="50-500x",
            create_func=lambda _n=ndim: F52013(ndim=_n),
        ),
        BenchmarkFunction(
            name="Rotated High Conditioned Elliptic",
            bbob_id="f10",
            difficulty_class="Ill-conditioned",
            condition_number="1e6",
            key_difficulty="Axes of conditioning misaligned with coordinate axes; "
                           "DE crossover operates in wrong basis",
            approx_slowdown_vs_cmaes="100-1000x",
            create_func=lambda _n=ndim: F22013(ndim=_n),
        ),
        BenchmarkFunction(
            name="Rotated Rosenbrock",
            bbob_id="f9",
            difficulty_class="Ill-conditioned / Valley",
            condition_number="~1e2 per step",
            key_difficulty="Narrow curved valley; each local step requires adapting "
                           "to changing curvature",
            approx_slowdown_vs_cmaes="20-200x",
            create_func=lambda _n=ndim: F62013(ndim=_n),
        ),
        BenchmarkFunction(
            name="Shifted Schwefel 1.2",
            bbob_id="CEC",
            difficulty_class="Non-separable",
            condition_number="Moderate",
            key_difficulty="Full variable interdependence via cumulative sum structure; "
                           "binomial crossover destroys good partial solutions",
            approx_slowdown_vs_cmaes="20-100x",
            create_func=lambda _n=ndim: F22005(ndim=_n),
        ),
        # --- Multimodal / Rugged functions ---
        BenchmarkFunction(
            name="Rotated Griewank-Rosenbrock",
            bbob_id="CEC",
            difficulty_class="Valley / Multimodal",
            condition_number="Moderate-High",
            key_difficulty="Combines narrow curved valley (Rosenbrock) with multimodal "
                           "traps (Griewank); requires both valley-following and basin escaping",
            approx_slowdown_vs_cmaes="5-20x",
            create_func=lambda _n=ndim: F72013(ndim=_n),
        ),
        BenchmarkFunction(
            name="Rotated Rastrigin",
            bbob_id="f15",
            difficulty_class="Multimodal / Ill-conditioned",
            condition_number="10-100",
            key_difficulty="Combines multimodality with rotated conditioning; "
                           "DE crossover disrupts good basins after rotation",
            approx_slowdown_vs_cmaes="10-50x",
            create_func=lambda _n=ndim: F122013(ndim=_n),
        ),
        BenchmarkFunction(
            name="Lunacek Bi-Rastrigin",
            bbob_id="f24",
            difficulty_class="Deceptive / Multimodal",
            condition_number="Moderate",
            key_difficulty="Two funnels with different optima; requires population "
                           "diversity AND local precision",
            approx_slowdown_vs_cmaes="5-20x",
            create_func=lambda _n=ndim: F172013(ndim=_n),
        ),
        BenchmarkFunction(
            name="Schwefel 2.13",
            bbob_id="CEC",
            difficulty_class="Non-separable",
            condition_number="Moderate-High",
            key_difficulty="Trigonometric coupling across all variables; "
                           "coordinate-wise perturbation is structurally wrong",
            approx_slowdown_vs_cmaes="20-100x",
            create_func=lambda _n=ndim: F122005(ndim=_n),
        ),
        BenchmarkFunction(
            name="Composition 4",
            bbob_id="CEC",
            difficulty_class="Composition / Heterogeneous",
            condition_number="Variable",
            key_difficulty="Mixture of multiple component landscapes with different optima; "
                           "requires adapting search strategy to heterogeneous local structure",
            approx_slowdown_vs_cmaes="10-100x",
            create_func=lambda _n=ndim: F142013(ndim=_n),
        ),
        BenchmarkFunction(
            name="Rotated Griewank",
            bbob_id="CEC",
            difficulty_class="Non-separable / Multimodal",
            condition_number="Moderate",
            key_difficulty="Cosine interaction terms couple all variables after rotation",
            approx_slowdown_vs_cmaes="10-50x",
            create_func=lambda _n=ndim: F102013(ndim=_n),
        ),
    ]


def get_benchmark_suite_for_ndim(ndim):
    """Create all benchmark function instances for a given dimensionality.

    Args:
        ndim: Number of dimensions.

    Returns:
        tuple: (benchmarks, suite) where benchmarks is list[BenchmarkFunction]
               and suite is list[tuple[BenchmarkFunction, object]].
    """
    benchmarks = create_benchmark_functions(ndim)
    suite = []
    for bf in benchmarks:
        func = bf.create_func()
        suite.append((bf, func))
    return benchmarks, suite


BENCHMARK_FUNCTIONS = [
    # --- Ill-conditioned functions (largest gap vs CMA-ES) ---
    BenchmarkFunction(
        name="Rotated Discus",
        bbob_id="f11",
        difficulty_class="Ill-conditioned",
        condition_number="1e6",
        key_difficulty="Single sensitive direction embedded in flat landscape; "
                       "coordinate-based search wastes budget on 49 irrelevant axes",
        approx_slowdown_vs_cmaes="100-1000x",
        create_func=lambda: F42013(ndim=NDIM),
        notes="DE binomial crossover is nearly blind to the one relevant dimension",
    ),
    BenchmarkFunction(
        name="Rotated Bent Cigar",
        bbob_id="f12",
        difficulty_class="Ill-conditioned",
        condition_number="1e6",
        key_difficulty="One wide direction, all others extremely narrow; "
                       "PSO velocity updates overshoot in narrow dims",
        approx_slowdown_vs_cmaes="100-1000x",
        create_func=lambda: F32013(ndim=NDIM),
        notes="Exponential crossover in DE helps slightly but not enough",
    ),
    BenchmarkFunction(
        name="Different Powers",
        bbob_id="f14",
        difficulty_class="Ill-conditioned",
        condition_number="Variable (dim-dependent)",
        key_difficulty="Sensitivity varies per-dimension with different exponents; "
                       "uniform step sizes are catastrophically inefficient",
        approx_slowdown_vs_cmaes="50-500x",
        create_func=lambda: F52013(ndim=NDIM),
        notes="Condition effectively grows with dimensionality",
    ),
    BenchmarkFunction(
        name="Rotated High Conditioned Elliptic",
        bbob_id="f10",
        difficulty_class="Ill-conditioned",
        condition_number="1e6",
        key_difficulty="Axes of conditioning misaligned with coordinate axes; "
                       "DE crossover operates in wrong basis",
        approx_slowdown_vs_cmaes="100-1000x",
        create_func=lambda: F22013(ndim=NDIM),
        notes="Non-rotated version is much easier for DE",
    ),
    BenchmarkFunction(
        name="Rotated Rosenbrock",
        bbob_id="f9",
        difficulty_class="Ill-conditioned / Valley",
        condition_number="~1e2 per step",
        key_difficulty="Narrow curved valley; each local step requires adapting "
                       "to changing curvature",
        approx_slowdown_vs_cmaes="20-200x",
        create_func=lambda: F62013(ndim=NDIM),
        notes="PSO/DE reach valley quickly but crawl along it",
    ),
    BenchmarkFunction(
        name="Shifted Schwefel 1.2",
        bbob_id="CEC",
        difficulty_class="Non-separable",
        condition_number="Moderate",
        key_difficulty="Full variable interdependence via cumulative sum structure; "
                       "binomial crossover destroys good partial solutions",
        approx_slowdown_vs_cmaes="20-100x",
        create_func=lambda: F22005(ndim=NDIM),
        notes="Exponential crossover or eigenvector-based DE helps",
    ),
    # --- Multimodal / Rugged functions ---
    BenchmarkFunction(
        name="Rotated Griewank-Rosenbrock",
        bbob_id="CEC",
        difficulty_class="Valley / Multimodal",
        condition_number="Moderate-High",
        key_difficulty="Combines narrow curved valley (Rosenbrock) with multimodal "
                       "traps (Griewank); requires both valley-following and basin escaping",
        approx_slowdown_vs_cmaes="5-20x",
        create_func=lambda: F72013(ndim=NDIM),
        notes="Replaces Katsuura (non-differentiator at 50D). 6.4x CMA/PSO gap.",
    ),
    BenchmarkFunction(
        name="Rotated Rastrigin",
        bbob_id="f15",
        difficulty_class="Multimodal / Ill-conditioned",
        condition_number="10-100",
        key_difficulty="Combines multimodality with rotated conditioning; "
                       "DE crossover disrupts good basins after rotation",
        approx_slowdown_vs_cmaes="10-50x",
        create_func=lambda: F122013(ndim=NDIM),
        notes="Non-rotated Rastrigin is much more DE-friendly",
    ),
    BenchmarkFunction(
        name="Lunacek Bi-Rastrigin",
        bbob_id="f24",
        difficulty_class="Deceptive / Multimodal",
        condition_number="Moderate",
        key_difficulty="Two funnels with different optima; requires population "
                       "diversity AND local precision",
        approx_slowdown_vs_cmaes="5-20x",
        create_func=lambda: F172013(ndim=NDIM),
        notes="Large-population DE can sometimes match CMA-ES here",
    ),
    BenchmarkFunction(
        name="Schwefel 2.13",
        bbob_id="CEC",
        difficulty_class="Non-separable",
        condition_number="Moderate-High",
        key_difficulty="Trigonometric coupling across all variables; "
                       "coordinate-wise perturbation is structurally wrong",
        approx_slowdown_vs_cmaes="20-100x",
        create_func=lambda: F122005(ndim=NDIM),
        notes="One of DE's worst CEC functions",
    ),
    BenchmarkFunction(
        name="Composition 4",
        bbob_id="CEC",
        difficulty_class="Composition / Heterogeneous",
        condition_number="Variable",
        key_difficulty="Mixture of multiple component landscapes with different optima; "
                       "requires adapting search strategy to heterogeneous local structure",
        approx_slowdown_vs_cmaes="10-100x",
        create_func=lambda: F142013(ndim=NDIM),
        notes="Replaces Weierstrass (weak differentiator). 7,345 CMA/PSO gap.",
    ),
    BenchmarkFunction(
        name="Rotated Griewank",
        bbob_id="CEC",
        difficulty_class="Non-separable / Multimodal",
        condition_number="Moderate",
        key_difficulty="Cosine interaction terms couple all variables after rotation",
        approx_slowdown_vs_cmaes="10-50x",
        create_func=lambda: F102013(ndim=NDIM),
        notes="Separable Griewank is trivial; rotation breaks DE",
    ),
]


def get_benchmark_suite():
    """
    Create all benchmark function instances for the PSO/DE-hard suite.

    Returns:
        list[tuple[BenchmarkFunction, object]]: List of (metadata, opfunu_func) pairs.
    """
    suite = []
    for bf in BENCHMARK_FUNCTIONS:
        func = bf.create_func()
        suite.append((bf, func))
    return suite


def get_mealpy_problems(log_to=None):
    """
    Create mealpy-compatible problem dicts for all benchmark functions.

    Args:
        log_to: Logging destination ("console", "file", or None).

    Returns:
        list[tuple[BenchmarkFunction, dict]]: List of (metadata, problem_dict) pairs.
    """
    from mealpy import FloatVar

    problems = []
    for bf, func in get_benchmark_suite():
        problem = {
            "bounds": FloatVar(lb=func.lb, ub=func.ub),
            "obj_func": func.evaluate,
            "minmax": "min",
            "name": bf.name,
            "log_to": log_to,
        }
        problems.append((bf, problem))
    return problems


def print_suite_info():
    """Print a summary table of the benchmark suite."""
    print(f"PSO/DE-Hard Benchmark Suite ({NDIM}D)")
    print("=" * 100)
    print(f"{'Function':<35} {'BBOB':<6} {'Class':<30} {'Slowdown vs CMA-ES':<20}")
    print("-" * 100)
    for bf in BENCHMARK_FUNCTIONS:
        print(f"{bf.name:<35} {bf.bbob_id:<6} {bf.difficulty_class:<30} {bf.approx_slowdown_vs_cmaes:<20}")
    print(f"\nTotal: {len(BENCHMARK_FUNCTIONS)} functions at {NDIM} dimensions")


if __name__ == "__main__":
    print_suite_info()
    print()

    # Verify all functions instantiate correctly and can be evaluated
    suite = get_benchmark_suite()
    print("Verifying function instantiation and evaluation...")
    for bf, func in suite:
        x = func.create_solution()
        fitness = func.evaluate(x)
        print(f"  {bf.name:<35} f(random) = {fitness:>15.6f}  bounds: [{func.lb[0]:.0f}, {func.ub[0]:.0f}]^{func.ndim}")
    print("\nAll functions OK.")
