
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
