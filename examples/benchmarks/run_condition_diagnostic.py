"""P27 Phase A: Condition number diagnostic.

Runs BIPOP pilot (3k NFE) on all 22 benchmark functions × 5 seeds,
extracts CMA condition number from pycma's es.sm.D, and outputs CSV.

This tells us whether the condition number at pilot time cleanly separates
ill-conditioned functions (where mLSH-RL should NOT be selected) from
others (where it should be allowed).

Usage:
    python run_condition_diagnostic.py
"""
import csv
import os
import sys
import time
import warnings

import numpy as np

# Add this directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pso_de_hard_functions import create_benchmark_functions
from hardmode_functions import create_hardmode_functions

NDIM = 50
PILOT_BUDGET = 3000
SEEDS = [42, 43, 44, 45, 46]
OUTPUT_CSV = "history/p27_condition_diagnostic.csv"


def run_bipop_pilot(func, seed, pilot_budget):
    """Run BIPOP pilot and extract condition number from CMA covariance."""
    import cma
    from _benchmark_worker import TrackingObjective, _OPTIMUM_TOL

    tracker = TrackingObjective(func.evaluate, func.f_global)
    rng = np.random.default_rng(seed)
    sigma0 = (func.ub[0] - func.lb[0]) / 4.0

    opts = cma.CMAOptions()
    opts["seed"] = int(seed)
    opts["maxfevals"] = pilot_budget
    opts["bounds"] = [func.lb.tolist(), func.ub.tolist()]
    opts["verbose"] = -9
    opts["verb_disp"] = 0
    opts["verb_log"] = 0
    opts["verb_filenameprefix"] = os.devnull
    opts["ftarget"] = func.f_global + _OPTIMUM_TOL

    condition = 1.0
    es = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            x0_fn = lambda: rng.uniform(func.lb, func.ub)
            _, es = cma.fmin2(
                tracker, x0_fn, sigma0, opts,
                restarts=9, bipop=True,
            )
        except Exception as e:
            print(f"  BIPOP error: {e}", file=sys.stderr)

    # Extract condition number from CMA covariance
    if es is not None:
        try:
            D = np.array(es.sm.D)
            D_pos = D[D > 0]
            if len(D_pos) > 1:
                condition = float((D_pos.max() / D_pos.min()) ** 2)
        except Exception as e:
            print(f"  Condition extraction error: {e}", file=sys.stderr)

    return {
        "bipop_condition": condition,
        "bipop_fitness": tracker.best_fitness,
        "bipop_nfe": tracker.nfe,
        "bipop_sigma": float(es.sigma) if es is not None else 0.0,
    }


def main():
    # Create all 22 functions
    standard_funcs = create_benchmark_functions(NDIM)
    hardmode_funcs = create_hardmode_functions(NDIM)
    all_funcs = list(standard_funcs) + list(hardmode_funcs)

    print(f"Running condition diagnostic: {len(all_funcs)} functions × {len(SEEDS)} seeds")
    print(f"Pilot budget: {PILOT_BUDGET} NFE, {NDIM}D")

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    results = []
    total = len(all_funcs) * len(SEEDS)
    done = 0

    for bf in all_funcs:
        func = bf.create_func()
        for seed in SEEDS:
            t0 = time.time()
            r = run_bipop_pilot(func, seed, PILOT_BUDGET)
            elapsed = time.time() - t0
            done += 1

            row = {
                "function": bf.name,
                "difficulty_class": bf.difficulty_class,
                "condition_number_spec": bf.condition_number,
                "seed": seed,
                "bipop_condition": r["bipop_condition"],
                "bipop_fitness": r["bipop_fitness"],
                "bipop_nfe": r["bipop_nfe"],
                "bipop_sigma": r["bipop_sigma"],
                "time_seconds": round(elapsed, 1),
            }
            results.append(row)

            cond_str = f"{r['bipop_condition']:.2e}"
            print(f"  [{done}/{total}] {bf.name[:40]:40s} seed={seed} "
                  f"cond={cond_str:>10s} fit={r['bipop_fitness']:12.2f} "
                  f"({elapsed:.1f}s)")

    # Write CSV
    fieldnames = list(results[0].keys())
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults written to {OUTPUT_CSV}")

    # Summary analysis
    print("\n=== CONDITION NUMBER SUMMARY ===")
    from collections import defaultdict
    func_conds = defaultdict(list)
    for row in results:
        func_conds[row["function"]].append(row["bipop_condition"])

    # Sort by mean condition (descending)
    sorted_funcs = sorted(func_conds.items(),
                          key=lambda x: np.mean(x[1]), reverse=True)

    print(f"\n{'Function':50s} {'Mean Cond':>12s} {'Std Cond':>12s} "
          f"{'Min Cond':>12s} {'Max Cond':>12s} {'Difficulty':>20s}")
    print("-" * 120)

    for func_name, conds in sorted_funcs:
        # Find difficulty class
        diff_class = ""
        for row in results:
            if row["function"] == func_name:
                diff_class = row["difficulty_class"]
                break
        print(f"{func_name[:50]:50s} {np.mean(conds):12.2e} {np.std(conds):12.2e} "
              f"{min(conds):12.2e} {max(conds):12.2e} {diff_class:>20s}")

    # Threshold analysis
    print("\n=== THRESHOLD ANALYSIS ===")
    for threshold in [10, 100, 1000, 1e4, 1e5, 1e6]:
        above = [fn for fn, cs in func_conds.items() if np.mean(cs) > threshold]
        below = [fn for fn, cs in func_conds.items() if np.mean(cs) <= threshold]
        print(f"\n  Threshold={threshold:.0e}:")
        print(f"    ABOVE ({len(above)}): {', '.join(a[:30] for a in sorted(above))}")
        print(f"    BELOW ({len(below)}): {len(below)} functions")


if __name__ == "__main__":
    main()
