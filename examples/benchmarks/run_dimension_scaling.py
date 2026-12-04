"""
Project 17: Dimension-scaling study of CMA budget phase transition.

Tests whether the 5% CMA budget threshold found at 50D holds at 20D and 100D.

Experiment matrix:
- Dimensions: 20, 50, 100
- CMA budgets: 0%, 2%, 5%, 10%, 20%
- Reference algorithms: CMA-ES, BIPOP-CMA-ES, HPSO_TVAC
- Functions: 6 core (3 ill-conditioned + 3 multimodal)
- Trials: 3
- NFE: 100,000 (fixed across dimensions)
- Pop_size: 100 (fixed across dimensions)

Total: 8 algorithms x 6 functions x 3 dimensions x 3 trials = 432 runs

Usage:
    python run_dimension_scaling.py
    python run_dimension_scaling.py --quick       # 10k NFE, 1 trial
    python run_dimension_scaling.py --jobs 8
    python run_dimension_scaling.py --no-incremental  # force re-run
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from pandas import DataFrame, read_csv

# Ensure project root is on the path
_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pso_de_hard_functions import create_benchmark_functions

_WORKER_SCRIPT = str(Path(__file__).resolve().parent / "_benchmark_worker.py")

# === EXPERIMENT CONFIGURATION ===

DIMENSIONS = [20, 50]  # 100D omitted: mealpy CMA+PSO at 100D exceeds 1h timeout

# Function indices in BENCHMARK_FUNCTIONS list (same ordering at any ndim)
CORE_FUNCTION_INDICES = {
    0: "Rotated Discus",                      # Ill-conditioned
    1: "Rotated Bent Cigar",                   # Ill-conditioned
    3: "Rotated High Conditioned Elliptic",    # Ill-conditioned
    7: "Rotated Rastrigin",                    # Multimodal
    8: "Lunacek Bi-Rastrigin",                 # Multimodal
    9: "Schwefel 2.13",                        # Non-separable
}

CMA_BUDGETS = [0.0, 0.02, 0.05, 0.10, 0.20]

# Build algorithm list
ALGORITHMS = []

# CMA+PSO at various budgets
for budget in CMA_BUDGETS:
    pct = int(budget * 100)
    if budget == 0.0:
        ALGORITHMS.append({
            "algo_name": "HPSO_TVAC",
            "family": "PSO",
            "cma_ratio": None,
            "display_name": f"CMA+PSO ({pct}%)",
        })
    else:
        ALGORITHMS.append({
            "algo_name": "CMAPreconditionedPSO",
            "family": "Hybrid",
            "cma_ratio": budget,
            "display_name": f"CMA+PSO ({pct}%)",
        })

# Reference baselines
ALGORITHMS.extend([
    {
        "algo_name": "CMA-ES",
        "family": "CMA-ES",
        "cma_ratio": None,
        "display_name": "CMA-ES",
    },
    {
        "algo_name": "BIPOP-CMA-ES",
        "family": "ES",
        "cma_ratio": None,
        "display_name": "BIPOP-CMA-ES",
    },
    {
        "algo_name": "HPSO_TVAC",
        "family": "PSO",
        "cma_ratio": None,
        "display_name": "HPSO_TVAC",
    },
])


def _run_subprocess_job(algo_name, family, bf_index, max_fe, seed,
                        cma_ratio=None, display_name=None, ndim=50):
    """Run a single benchmark job in a subprocess with dimension override."""
    cmd = [
        sys.executable, _WORKER_SCRIPT,
        algo_name, family, str(bf_index), str(max_fe), str(seed),
    ]
    # cma_ratio (position 6) — always pass, use "0" as placeholder
    cmd.append(str(cma_ratio) if cma_ratio is not None else "0")
    # n_ensembles (position 7) — always pass placeholder
    cmd.append("0")
    # ndim (position 8) — always pass for dimension scaling
    cmd.append(str(ndim))

    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=3600,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("__RESULT__"):
                result = json.loads(line[len("__RESULT__"):])
                if display_name:
                    result["algorithm"] = display_name
                return result

        return {
            "algorithm": display_name or algo_name,
            "family": family,
            "status": f"ERROR: no result. stderr: {proc.stderr[-500:] if proc.stderr else 'none'}",
            "max_fe": max_fe,
            "ndim": ndim,
        }
    except subprocess.TimeoutExpired:
        return {
            "algorithm": display_name or algo_name,
            "family": family,
            "status": "ERROR: timeout (1h)",
            "max_fe": max_fe,
            "ndim": ndim,
        }
    except Exception as e:
        return {
            "algorithm": display_name or algo_name,
            "family": family,
            "status": f"ERROR: {type(e).__name__}: {e}",
            "max_fe": max_fe,
            "ndim": ndim,
        }


def _load_existing_results(output_dir):
    """Load existing raw_results.csv and return DataFrame + set of completed keys."""
    raw_path = Path(output_dir) / "raw_results.csv"
    if raw_path.exists():
        df = read_csv(raw_path)
        completed = set()
        for _, row in df.iterrows():
            key = (row["algorithm"], row["function"], int(row["ndim"]), int(row["trial"]))
            completed.add(key)
        print(f"Loaded {len(df)} existing results ({len(completed)} unique combos)")
        return df, completed
    return DataFrame(), set()


def run_dimension_scaling(max_fe, n_trials, output_dir, n_jobs=4, seed_base=42,
                          incremental=True):
    """Run the dimension scaling experiment."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load existing results for incremental mode
    existing_df = DataFrame()
    completed = set()
    if incremental:
        existing_df, completed = _load_existing_results(output_dir)

    # Verify function names at each dimension (sanity check)
    for ndim in DIMENSIONS:
        benchmarks = create_benchmark_functions(ndim)
        for idx in CORE_FUNCTION_INDICES:
            expected = CORE_FUNCTION_INDICES[idx]
            actual = benchmarks[idx].name
            assert actual == expected, f"Index {idx} at {ndim}D: expected '{expected}', got '{actual}'"

    # Build job list
    jobs = []
    skipped = 0
    for ndim in DIMENSIONS:
        for trial in range(1, n_trials + 1):
            for bf_idx, bf_name in CORE_FUNCTION_INDICES.items():
                seed = seed_base + trial * 1000 + hash(bf_name) % 1000

                for algo in ALGORITHMS:
                    display = algo["display_name"]
                    key = (display, bf_name, ndim, trial)
                    if key in completed:
                        skipped += 1
                        continue

                    jobs.append({
                        "trial": trial,
                        "ndim": ndim,
                        "algo_name": algo["algo_name"],
                        "family": algo["family"],
                        "bf_index": bf_idx,
                        "bf_name": bf_name,
                        "max_fe": max_fe,
                        "seed": seed,
                        "cma_ratio": algo["cma_ratio"],
                        "display_name": display,
                    })

    if skipped > 0:
        print(f"Incremental mode: skipping {skipped} already-completed jobs")

    if len(jobs) == 0:
        print("All jobs already completed. Use --no-incremental to force re-run.")
        if len(existing_df) > 0:
            print_summary(existing_df)
        return existing_df

    total_runs = len(jobs)
    print(f"Dispatching {total_runs} new jobs across {n_jobs} subprocess workers...")

    # Execute via subprocess isolation
    new_results = []
    completed_count = 0
    error_count = 0

    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        future_to_job = {}
        for job in jobs:
            future = executor.submit(
                _run_subprocess_job,
                job["algo_name"], job["family"],
                job["bf_index"], job["max_fe"], job["seed"],
                job["cma_ratio"], job["display_name"],
                job["ndim"],
            )
            future_to_job[future] = job

        for future in as_completed(future_to_job):
            job = future_to_job[future]
            result = future.result()
            completed_count += 1
            desc = f"Trial {job['trial']} | {job['ndim']}D | {job['display_name']} | {job['bf_name']}"

            if result.get("status") == "OK":
                result["trial"] = job["trial"]
                new_results.append(result)
                print(f"  [{completed_count}/{total_runs}] {desc:<70} "
                      f"fitness={result['best_fitness']:>15.6f} | "
                      f"{result['time_seconds']:.1f}s")
            else:
                error_count += 1
                status = result.get("status", "UNKNOWN ERROR")
                print(f"  [{completed_count}/{total_runs}] {desc:<70} {status}")

    if error_count > 0:
        print(f"\n{error_count} jobs failed out of {total_runs}")

    # Combine with existing results
    new_df = DataFrame(new_results)
    if len(existing_df) > 0 and len(new_df) > 0:
        df = pd.concat([existing_df, new_df], ignore_index=True)
    elif len(new_df) > 0:
        df = new_df
    else:
        df = existing_df

    if len(df) > 0:
        raw_path = output_dir / "raw_results.csv"
        df.to_csv(raw_path, index=False)
        print(f"\nRaw results saved to {raw_path} ({len(df)} total rows)")
        print_summary(df)

    return df


def print_summary(df):
    """Print dimension scaling summary tables."""
    ok_df = df[df["status"] == "OK"] if "status" in df.columns else df

    print("\n" + "=" * 120)
    print("DIMENSION SCALING RESULTS (median best_fitness, lower is better)")
    print("=" * 120)

    algorithms = sorted(ok_df["algorithm"].unique())
    functions = sorted(ok_df["function"].unique())

    for ndim in sorted(ok_df["ndim"].unique()):
        dim_df = ok_df[ok_df["ndim"] == ndim]
        print(f"\n--- {int(ndim)}D ---")

        # Header
        header = f"{'Function':<35}"
        for algo in algorithms:
            short = algo.replace("CMA+PSO ", "").replace("BIPOP-CMA-ES", "BIPOP")
            header += f" {short:>12}"
        print(header)
        print("-" * 120)

        for func_name in functions:
            row = f"{func_name:<35}"
            func_data = dim_df[dim_df["function"] == func_name]
            medians = {}
            for algo in algorithms:
                algo_data = func_data[func_data["algorithm"] == algo]
                if len(algo_data) > 0:
                    medians[algo] = algo_data["best_fitness"].median()

            best_val = min(medians.values()) if medians else float("inf")
            for algo in algorithms:
                if algo in medians:
                    val = medians[algo]
                    marker = "*" if val == best_val else " "
                    row += f" {val:>11.2e}{marker}"
                else:
                    row += f" {'N/A':>12}"
            print(row)

    # Budget effectiveness summary
    print("\n" + "=" * 120)
    print("BUDGET EFFECTIVENESS: median fitness by CMA budget and dimension")
    print("(averaged across all 6 functions; lower is better)")
    print("=" * 120)

    budget_algos = [a for a in algorithms if a.startswith("CMA+PSO")]
    for func_name in functions:
        print(f"\n  {func_name}:")
        header = f"    {'Budget':<12}"
        for ndim in sorted(ok_df["ndim"].unique()):
            header += f" {int(ndim):>8}D"
        print(header)
        for algo in budget_algos:
            row = f"    {algo:<12}"
            for ndim in sorted(ok_df["ndim"].unique()):
                mask = (ok_df["ndim"] == ndim) & (ok_df["function"] == func_name) & (ok_df["algorithm"] == algo)
                subset = ok_df[mask]
                if len(subset) > 0:
                    row += f" {subset['best_fitness'].median():>9.2e}"
                else:
                    row += f" {'N/A':>9}"
            print(row)

    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Project 17: Dimension-scaling study of CMA budget phase transition")
    parser.add_argument("--max-fe", type=int, default=100_000,
                        help="Max function evaluations per run (default: 100000)")
    parser.add_argument("--trials", type=int, default=3,
                        help="Independent trials (default: 3)")
    parser.add_argument("--output", type=str, default="history/dimension_scaling",
                        help="Output directory (default: history/dimension_scaling)")
    parser.add_argument("--jobs", type=int, default=4,
                        help="Parallel subprocess workers (default: 4)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick run: 10k NFE, 1 trial")
    parser.add_argument("--no-incremental", action="store_true",
                        help="Force full re-run, ignoring existing results")
    args = parser.parse_args()

    if args.quick:
        args.max_fe = 10_000
        args.trials = 1

    n_algorithms = len(ALGORITHMS)
    n_functions = len(CORE_FUNCTION_INDICES)
    n_dims = len(DIMENSIONS)
    total_runs = n_algorithms * n_functions * n_dims * args.trials

    print(f"Dimension Scaling Study")
    print(f"  Dimensions: {DIMENSIONS}")
    print(f"  CMA budgets: {[f'{int(b*100)}%' for b in CMA_BUDGETS]}")
    print(f"  Algorithms: {n_algorithms} ({len(CMA_BUDGETS)} CMA+PSO budgets + 3 baselines)")
    print(f"  Functions: {n_functions} core")
    print(f"  NFE: {args.max_fe:,} | Trials: {args.trials} | Jobs: {args.jobs}")
    print(f"  Total possible runs: {total_runs}")
    if not args.no_incremental:
        print(f"  Incremental mode: ON")
    print()

    run_dimension_scaling(
        args.max_fe, args.trials, args.output,
        n_jobs=args.jobs,
        incremental=not args.no_incremental,
    )
