"""
Hard-Mode Benchmark Functions for Metric-Learning Hybrid Evaluation

10 functions from CEC2014/CEC2017 targeting specific failure modes NOT covered
by the standard 12-function suite. Designed to maximize discrimination among
the top-10 algorithms from Projects 1-17.

Key novelty:
- Hybrid functions (variable-subspace partitioning): different dimensions need
  different optimization strategies; a single CMA covariance is wrong for each.
- Complex compositions: hierarchical multi-basin structure with variable-depth
  basins and multi-scale sigma parameters.
- Non-smooth/discontinuous landscapes: CMA covariance estimation relies on
  smoothness; these functions test whether CMA preconditioning hurts.

Sources: CEC 2014 (Liang et al.), CEC 2017 (Awad et al.)

Note: Schaffer F7 (F52017) and Composition 4 (F232017) were dropped after P18
analysis showed they provide insufficient discrimination among top algorithms.
"""

from pso_de_hard_functions import BenchmarkFunction

# CEC 2017 functions
from opfunu.cec_based.cec2017 import (
    F62017,   # Lunacek Bi-Rastrigin (shifted + rotated)
    F72017,   # Non-Continuous Rastrigin (shifted + rotated)
    F92017,   # Modified Schwefel (shifted + rotated)
    F102017,  # Hybrid 1 (3 subspaces)
    F122017,  # Hybrid 3 (with Lunacek subspace)
    F142017,  # Hybrid 5
    F182017,  # Hybrid 9
    F262017,  # Composition 7
    F292017,  # Composition 10
)

# CEC 2014 functions
from opfunu.cec_based.cec2014 import (
    F222014,  # Hybrid 6
)


NDIM = 50


def create_hardmode_functions(ndim):
    """Create hard-mode benchmark function list for the given dimensionality.

    Args:
        ndim: Number of dimensions (e.g., 20, 50, 100).

    Returns:
        list[BenchmarkFunction]: Hard-mode functions configured for ndim dimensions.
    """
    return [
        # --- Hybrid functions (variable-subspace partitioning) ---
        BenchmarkFunction(
            name="Hybrid 1 (CEC2017)",
            bbob_id="CEC2017-F10",
            difficulty_class="Hybrid / Variable-Subspace",
            condition_number="Mixed (3 subspaces)",
            key_difficulty="3 subspaces (zakharov 20% + rosenbrock 20% + rastrigin 60%); "
                           "simpler hybrid baseline — tests whether even 3-way subspace "
                           "partitioning defeats single CMA covariance",
            approx_slowdown_vs_cmaes="Unknown",
            create_func=lambda _n=ndim: F102017(ndim=_n),
            notes="Simpler hybrid baseline for comparison with 4-5 subspace variants",
        ),
        BenchmarkFunction(
            name="Hybrid 3 (CEC2017)",
            bbob_id="CEC2017-F12",
            difficulty_class="Hybrid / Deceptive-Subspace",
            condition_number="Mixed (bent_cigar + Lunacek)",
            key_difficulty="3 subspaces (bent_cigar 30% + rosenbrock 30% + lunacek_bi_rastrigin "
                           "40%); uniquely combines ill-conditioning with deceptive dual-funnel "
                           "structure within a hybrid — Lunacek subspace may trap CMA",
            approx_slowdown_vs_cmaes="Unknown",
            create_func=lambda _n=ndim: F122017(ndim=_n),
            notes="Hybrid with embedded deceptive structure (not just multimodal/smooth mix)",
        ),
        BenchmarkFunction(
            name="Hybrid 5 (CEC2017)",
            bbob_id="CEC2017-F14",
            difficulty_class="Hybrid / Variable-Subspace",
            condition_number="Mixed (1e6 in bent_cigar subspace)",
            key_difficulty="4 subspaces (bent_cigar + hgbat + rastrigin + rosenbrock); "
                           "single CMA covariance optimal for one subspace, wrong for others",
            approx_slowdown_vs_cmaes="Unknown",
            create_func=lambda _n=ndim: F142017(ndim=_n),
            notes="Tests whether partial-correct transform beats no transform",
        ),
        BenchmarkFunction(
            name="Hybrid 9 (CEC2017)",
            bbob_id="CEC2017-F18",
            difficulty_class="Hybrid / Variable-Subspace",
            condition_number="Mixed (5 diverse subspaces)",
            key_difficulty="5 equal subspaces (bent_cigar + rastrigin + griewank_rosenbrock "
                           "+ weierstrass + schaffer_f6); maximum component diversity including "
                           "non-differentiable and oscillatory terms",
            approx_slowdown_vs_cmaes="Unknown",
            create_func=lambda _n=ndim: F182017(ndim=_n),
            notes="At what subspace diversity does CMA become net-negative?",
        ),
        BenchmarkFunction(
            name="Hybrid 6 (CEC2014)",
            bbob_id="CEC2014-F22",
            difficulty_class="Hybrid / Variable-Subspace",
            condition_number="Mixed (katsuura is non-differentiable)",
            key_difficulty="5 subspaces (katsuura + happy_cat + griewank_rosenbrock "
                           "+ modified_schwefel + ackley); katsuura is highly non-differentiable "
                           "and may poison CMA covariance estimation",
            approx_slowdown_vs_cmaes="Unknown",
            create_func=lambda _n=ndim: F222014(ndim=_n),
            notes="Does a non-differentiable subspace corrupt the full covariance?",
        ),

        # --- Complex compositions ---
        BenchmarkFunction(
            name="Composition 7 (CEC2017)",
            bbob_id="CEC2017-F26",
            difficulty_class="Composition / Multi-Scale",
            condition_number="Variable (6 components)",
            key_difficulty="6 components (hgbat + rastrigin + schwefel + bent_cigar + elliptic "
                           "+ schaffer_f6) with sigma=[10..60]; widest sigma range creates "
                           "multi-scale basins testing basin selection ability",
            approx_slowdown_vs_cmaes="Unknown",
            create_func=lambda _n=ndim: F262017(ndim=_n),
            notes="CMA basin selection vs population diversity",
        ),
        BenchmarkFunction(
            name="Composition 10 (CEC2017)",
            bbob_id="CEC2017-F29",
            difficulty_class="Composition / Hierarchical",
            condition_number="Variable (3 hybrid components)",
            key_difficulty="3 wrapped HYBRID functions (Hybrid5 + Hybrid8 + Hybrid9) as "
                           "composition components; two-level hierarchy: global composition "
                           "(which basin?) + local hybrid (which subspace?)",
            approx_slowdown_vs_cmaes="Unknown",
            create_func=lambda _n=ndim: F292017(ndim=_n),
            notes="Maximum complexity: hierarchical structure",
        ),

        # --- Deceptive multimodal ---
        BenchmarkFunction(
            name="Lunacek Bi-Rastrigin (CEC2017)",
            bbob_id="CEC2017-F6",
            difficulty_class="Deceptive / Dual-Funnel",
            condition_number="Moderate",
            key_difficulty="Dual-funnel structure: two Rastrigin-like basins at different "
                           "locations; global optimum surrounded by multimodal landscape. "
                           "Different deception mechanism from Modified Schwefel (boundary "
                           "optima) — tests whether CMA locks onto the wrong funnel",
            approx_slowdown_vs_cmaes="Unknown",
            create_func=lambda _n=ndim: F62017(ndim=_n),
            notes="Dual-funnel deception vs single-funnel deception of Modified Schwefel",
        ),
        BenchmarkFunction(
            name="Modified Schwefel (CEC2017)",
            bbob_id="CEC2017-F9",
            difficulty_class="Deceptive / Multimodal",
            condition_number="Moderate",
            key_difficulty="Deceptive near-boundary optima; second-best basin far from global; "
                           "CMA may lock onto wrong attractor. Different mechanism from "
                           "Schwefel 2.13 (trig coupling) and Schwefel 1.2 (unimodal)",
            approx_slowdown_vs_cmaes="Unknown",
            create_func=lambda _n=ndim: F92017(ndim=_n),
            notes="Does CMA lock onto the deceptive basin?",
        ),

        # --- Discontinuous landscape ---
        BenchmarkFunction(
            name="NC Rastrigin (CEC2017)",
            bbob_id="CEC2017-F7",
            difficulty_class="Discontinuous / Multimodal",
            condition_number="Moderate",
            key_difficulty="round(2z)/2 creates step-function plateaus with zero gradient; "
                           "breaks CMA covariance updates that assume smooth gradients. "
                           "Different from continuous Rotated Rastrigin in standard suite",
            approx_slowdown_vs_cmaes="Unknown",
            create_func=lambda _n=ndim: F72017(ndim=_n),
            notes="Do plateaus kill covariance signal?",
        ),
    ]


HARDMODE_FUNCTIONS = create_hardmode_functions(NDIM)


if __name__ == "__main__":
    print(f"Hard-Mode Benchmark Suite ({NDIM}D)")
    print("=" * 100)
    print(f"{'Function':<35} {'ID':<14} {'Class':<35}")
    print("-" * 100)
    for bf in HARDMODE_FUNCTIONS:
        print(f"{bf.name:<35} {bf.bbob_id:<14} {bf.difficulty_class:<35}")

    print(f"\nTotal: {len(HARDMODE_FUNCTIONS)} functions at {NDIM} dimensions")
    print("\nVerifying instantiation and evaluation...")
    for bf in HARDMODE_FUNCTIONS:
        func = bf.create_func()
        import numpy as np
        x = np.zeros(NDIM)
        fitness = func.evaluate(x)
        print(f"  {bf.name:<35} f(0) = {fitness:>20.2f}  f* = {func.f_global:.2f}")
    print("\nAll functions OK.")
