#!/usr/bin/env python
"""
Safe memory diagnostic for RI-PSO variants.

Runs each variant in a SEPARATE SUBPROCESS so the OS fully reclaims memory
after each test. This prevents Python's pymalloc from accumulating unreturned
heap pages across sequential runs.

Usage:
    python examples/benchmarks/diagnose_memory.py
    python examples/benchmarks/diagnose_memory.py --variant WhitenedPSO
    python examples/benchmarks/diagnose_memory.py --max-fe 100000 --func-idx 0
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path


_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent.parent

VARIANT_NAMES = [
    "SymmetricBoundaryPSO",
    "AntitheticDirectionPSO",
    "SparseRotationPSO",
    "InvariantCoefficientPSO",
    "AngleBasedNeighborhoodPSO",
    "RotationSensitivityPSO",
    "SuccessAdaptiveFramePSO",
    "RadialTangentialPSO",
    "LowRankOperatorPSO",
    "AdaptiveSubspacePSO",
    "WhitenedPSO",
    "MultiFrameIslandPSO",
]


def get_rss_mb():
    """Get current process RSS in MB."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return usage.ru_maxrss / (1024 * 1024)  # bytes on macOS
    return usage.ru_maxrss / 1024  # KB on Linux


# ---------------------------------------------------------------------------
# Worker script executed in a subprocess
# ---------------------------------------------------------------------------
_WORKER_SCRIPT = r'''
import gc
import json
import os
import resource
import sys
import time
import warnings
from pathlib import Path

os.environ["TQDM_DISABLE"] = "1"

_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from mealpy import FloatVar
from pso_de_hard_functions import BENCHMARK_FUNCTIONS

from mealpy.swarm_based.RotationInvariantPSO import (
    SymmetricBoundaryPSO, AntitheticDirectionPSO, SparseRotationPSO,
    InvariantCoefficientPSO, AngleBasedNeighborhoodPSO, RotationSensitivityPSO,
    SuccessAdaptiveFramePSO, RadialTangentialPSO, LowRankOperatorPSO,
    AdaptiveSubspacePSO, WhitenedPSO, MultiFrameIslandPSO,
)

_MAX_EPOCH = 100000

_CONSTRUCTORS = {
    "SymmetricBoundaryPSO": lambda: SymmetricBoundaryPSO(epoch=_MAX_EPOCH),
    "AntitheticDirectionPSO": lambda: AntitheticDirectionPSO(epoch=_MAX_EPOCH),
    "SparseRotationPSO": lambda: SparseRotationPSO(epoch=_MAX_EPOCH),
    "InvariantCoefficientPSO": lambda: InvariantCoefficientPSO(epoch=_MAX_EPOCH),
    "AngleBasedNeighborhoodPSO": lambda: AngleBasedNeighborhoodPSO(epoch=_MAX_EPOCH),
    "RotationSensitivityPSO": lambda: RotationSensitivityPSO(epoch=_MAX_EPOCH),
    "SuccessAdaptiveFramePSO": lambda: SuccessAdaptiveFramePSO(epoch=_MAX_EPOCH),
    "RadialTangentialPSO": lambda: RadialTangentialPSO(epoch=_MAX_EPOCH),
    "LowRankOperatorPSO": lambda: LowRankOperatorPSO(epoch=_MAX_EPOCH),
    "AdaptiveSubspacePSO": lambda: AdaptiveSubspacePSO(epoch=_MAX_EPOCH),
    "WhitenedPSO": lambda: WhitenedPSO(epoch=_MAX_EPOCH),
    "MultiFrameIslandPSO": lambda: MultiFrameIslandPSO(epoch=_MAX_EPOCH),
}


def _get_rss_mb():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return usage.ru_maxrss / (1024 * 1024)
    return usage.ru_maxrss / 1024


def run(variant_name, bf_index, max_fe, seed=42):
    bf = BENCHMARK_FUNCTIONS[bf_index]
    func = bf.create_func()

    problem = {
        "bounds": FloatVar(lb=func.lb, ub=func.ub),
        "obj_func": func.evaluate,
        "minmax": "min",
        "name": bf.name,
        "log_to": None,  # suppress all logging
    }

    algo = _CONSTRUCTORS[variant_name]()
    termination = {"max_fe": max_fe}

    gc.collect()
    rss_before = _get_rss_mb()

    start = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g_best = algo.solve(problem, seed=seed, termination=termination)
        elapsed = time.time() - start

        hist = algo.history
        epochs_run = len(hist.list_diversity)
        hist_global_best = len(hist.list_global_best)

        rss_after = _get_rss_mb()

        result = {
            "variant": variant_name,
            "function": bf.name,
            "status": "OK",
            "fitness": float(g_best.target.fitness),
            "nfe_used": int(algo.nfe_counter),
            "epochs_run": epochs_run,
            "elapsed_sec": round(elapsed, 2),
            "rss_before_mb": round(rss_before, 1),
            "rss_after_mb": round(rss_after, 1),
            "rss_delta_mb": round(rss_after - rss_before, 1),
            "hist_global_best_len": hist_global_best,
        }
    except Exception as e:
        elapsed = time.time() - start
        import traceback
        result = {
            "variant": variant_name,
            "function": bf.name,
            "status": f"ERROR: {type(e).__name__}: {e}",
            "elapsed_sec": round(elapsed, 2),
            "traceback": traceback.format_exc(),
        }

    # Print JSON to stdout for the parent to parse
    print("__RESULT__" + json.dumps(result))


if __name__ == "__main__":
    variant_name = sys.argv[1]
    bf_index = int(sys.argv[2])
    max_fe = int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
    run(variant_name, bf_index, max_fe, seed)
'''


def run_variant_subprocess(variant_name, bf_index, max_fe, seed=42, timeout=300):
    """
    Run a single variant in a separate subprocess.
    Returns parsed result dict, or error dict if subprocess fails.
    """
    # Write the worker script to a temp file next to this script
    worker_path = _SCRIPT_DIR / "_diag_worker.py"
    if not worker_path.exists():
        worker_path.write_text(_WORKER_SCRIPT)

    cmd = [
        sys.executable, str(worker_path),
        variant_name, str(bf_index), str(max_fe), str(seed),
    ]
    env = os.environ.copy()
    env["TQDM_DISABLE"] = "1"
    env["PYTHONPATH"] = str(_PROJECT_ROOT) + os.pathsep + str(_SCRIPT_DIR)

    start = time.time()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=timeout, env=env, cwd=str(_PROJECT_ROOT),
        )
        elapsed = time.time() - start

        # Parse the result from stdout
        for line in proc.stdout.splitlines():
            if line.startswith("__RESULT__"):
                return json.loads(line[len("__RESULT__"):])

        # No result line found
        return {
            "variant": variant_name,
            "status": f"ERROR: no result (exit code {proc.returncode})",
            "elapsed_sec": round(elapsed, 2),
            "stderr": proc.stderr[-2000:] if proc.stderr else "",
            "stdout": proc.stdout[-2000:] if proc.stdout else "",
        }

    except subprocess.TimeoutExpired:
        return {
            "variant": variant_name,
            "status": f"ERROR: timeout after {timeout}s",
            "elapsed_sec": timeout,
        }
    except Exception as e:
        return {
            "variant": variant_name,
            "status": f"ERROR: {type(e).__name__}: {e}",
            "elapsed_sec": time.time() - start,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Memory-safe diagnostic for RI-PSO variants (subprocess isolation)")
    parser.add_argument("--variant", type=str, default=None,
                        help="Test a specific variant (default: test all)")
    parser.add_argument("--max-fe", type=int, default=10000,
                        help="Max function evaluations (default: 10000)")
    parser.add_argument("--func-idx", type=int, default=0,
                        help="Benchmark function index (default: 0 = Rotated Discus)")
    parser.add_argument("--all-funcs", action="store_true",
                        help="Test across all benchmark functions")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Timeout per variant in seconds (default: 300)")
    args = parser.parse_args()

    # Lazy-import just to get function count
    sys.path.insert(0, str(_SCRIPT_DIR))
    from pso_de_hard_functions import BENCHMARK_FUNCTIONS, NDIM

    variants_to_test = [args.variant] if args.variant else VARIANT_NAMES
    func_indices = list(range(len(BENCHMARK_FUNCTIONS))) if args.all_funcs else [args.func_idx]

    print(f"Memory Diagnostic for RI-PSO Variants (subprocess isolation)")
    print(f"=" * 110)
    print(f"Config: {NDIM}D | max_fe={args.max_fe} | functions={len(func_indices)} "
          f"| variants={len(variants_to_test)} | timeout={args.timeout}s")
    print(f"Parent RSS: {get_rss_mb():.1f} MB")
    print(f"=" * 110)

    results = []

    for variant_name in variants_to_test:
        for func_idx in func_indices:
            bf = BENCHMARK_FUNCTIONS[func_idx]
            print(f"\n{'─' * 80}")
            print(f"Testing: {variant_name} on {bf.name} (subprocess)")
            sys.stdout.flush()

            result = run_variant_subprocess(
                variant_name, func_idx, args.max_fe, timeout=args.timeout)
            results.append(result)

            if result.get("status") == "OK":
                print(f"  Status: OK | fitness={result['fitness']:.6e}")
                print(f"  NFE: {result['nfe_used']} | epochs: {result['epochs_run']} "
                      f"| time: {result['elapsed_sec']:.1f}s")
                print(f"  RSS: before={result['rss_before_mb']:.1f}MB, "
                      f"after={result['rss_after_mb']:.1f}MB, "
                      f"delta={result['rss_delta_mb']:.1f}MB")
                print(f"  History entries: {result.get('hist_global_best_len', '?')}")
            else:
                print(f"  {result['status']}")
                if "stderr" in result and result["stderr"]:
                    # Show last few lines of stderr
                    lines = result["stderr"].strip().splitlines()
                    for line in lines[-10:]:
                        print(f"    {line}")
                if "traceback" in result:
                    print(f"  {result['traceback']}")

    # Summary
    print(f"\n{'=' * 110}")
    print("SUMMARY")
    print(f"{'=' * 110}")
    print(f"{'Variant':<30} {'Status':<8} {'Epochs':>7} {'RSS delta':>10} "
          f"{'Hist Entries':>12} {'Time':>8}")
    print("-" * 110)

    for r in results:
        status = "OK" if r.get("status") == "OK" else "ERROR"
        epochs = r.get("epochs_run", "?")
        rss = r.get("rss_delta_mb", 0)
        hist_len = r.get("hist_global_best_len", "?")
        elapsed = r.get("elapsed_sec", 0)
        print(f"{r['variant']:<30} {status:<8} {epochs:>7} {rss:>9.1f}M "
              f"{hist_len:>12} {elapsed:>7.1f}s")

    # Flag problems
    print()
    for r in results:
        if r.get("status") != "OK":
            print(f"  *** {r['variant']} FAILED: {r['status']}")
        elif r.get("rss_delta_mb", 0) > 200:
            print(f"  *** {r['variant']} used {r['rss_delta_mb']:.1f}MB RSS delta (suspicious)")
        elif r.get("epochs_run", 0) > 2 * (args.max_fe // 100):
            print(f"  *** {r['variant']} ran {r['epochs_run']} epochs "
                  f"(expected ~{args.max_fe // 100})")

    # Cleanup worker script
    worker_path = _SCRIPT_DIR / "_diag_worker.py"
    if worker_path.exists():
        worker_path.unlink()


if __name__ == "__main__":
    main()
