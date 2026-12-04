#!/usr/bin/env python
# Created by "Gemini"

import numpy as np
from mealpy.sota_based.ASSC import ASSC
from mealpy.evolutionary_based import L_SHADE
from mealpy.utils.space import FloatVar
from mealpy.utils.termination import Termination
from opfunu.cec_based import cec2014, cec2017

def run_assc_benchmark():
    """
    This script runs the ASSC algorithm on the 12 "hard-mode" benchmark functions
    described in the user's document and compares it with L-SHADE.
    """
    # Benchmark Configuration from the document
    dims = 50
    max_nfe = 100000
    pop_size = 100

    # Map benchmark names to opfunu functions
    benchmark_functions = {
        "Hybrid 1 (F10-2017)": cec2017.F102017,
        "Hybrid 3 (F12-2017)": cec2017.F122017,
        "Hybrid 5 (F14-2017)": cec2017.F142017,
        "Hybrid 9 (F18-2017)": cec2017.F182017,
        "Hybrid 6 (F22-2014)": cec2014.F222014,
        "Composition 4 (F23-2017)": cec2017.F232017,
        "Composition 7 (F26-2017)": cec2017.F262017,
        "Composition 10 (F29-2017)": cec2017.F292017,
        "Schaffer F7 (F5-2017)": cec2017.F52017,
        "Lunacek Bi-Rastrigin (F6-2017)": cec2017.F62017,
        "Modified Schwefel (F9-2017)": cec2017.F92017,
        "NC Rastrigin (F7-2017)": cec2017.F72017,
    }

    optimizers = {
        "ASSC": ASSC,
        "L-SHADE": L_SHADE
    }

    print("===============================================================")
    print(f"Starting Benchmark on {len(benchmark_functions)} Hard-Mode Functions")
    print(f"Dimensions: {dims}, Max NFE: {max_nfe}, Pop Size: {pop_size}")
    print("===============================================================")

    results = {}

    for opt_name, opt_class in optimizers.items():
        results[opt_name] = {}
        print(f"\n===== Running Optimizer: {opt_name} =====")
        for func_name, func in benchmark_functions.items():
            print(f"----- Running on: {func_name} -----")

            problem_instance = func(ndim=dims)

            lb = [item[0] for item in problem_instance.bounds]
            ub = [item[1] for item in problem_instance.bounds]
            bounds = FloatVar(lb=lb, ub=ub)

            problem_dict = {
                "bounds": bounds,
                "minmax": "min",
                "obj_func": problem_instance.evaluate,
                "log_to": "console",
                "n_dims": dims
            }

            termination = Termination(max_fe=max_nfe)
            epoch = int(max_nfe / pop_size)

            model = opt_class(epoch=epoch, pop_size=pop_size)

            g_best = model.solve(problem=problem_dict, termination=termination, seed=42)

            best_fitness = g_best.target.fitness
            results[opt_name][func_name] = best_fitness
            print(f"  -> Best Fitness: {best_fitness}")

    print("\n==================== BENCHMARK SUMMARY ====================")
    header = f"| {'Function':<28} |"
    header += "".join([f" {opt_name:<15} |" for opt_name in optimizers.keys()])
    print(header)
    print(f"|{'-'*30}|" + "".join([f"{'-'*17}|" for _ in optimizers]))

    for func_name in benchmark_functions.keys():
        row = f"| {func_name:<28} |"
        for opt_name in optimizers.keys():
            row += f" {results[opt_name][func_name]:<15.4f} |"
        print(row)
    print("===========================================================")

if __name__ == "__main__":
    run_assc_benchmark()
