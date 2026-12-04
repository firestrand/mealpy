#!/usr/bin/env python3
"""Comprehensive LMCMA analysis: per-function stats, head-to-head, and ranking."""

import csv
import statistics
from collections import defaultdict

CSV_PATH = "/Users/firestrand/Projects/mealpy/examples/benchmarks/history/benchmark_results/raw_results.csv"

# -- Algorithm groups --
LMCMA_VARIANTS = [
    "LMCMA+PSO (m=5)",
    "LMCMA+PSO (m=15)",
    "LMCMA+PSO (m=50)",
]

COMPARISON_ALGOS = [
    "CMA+PSO (5%)",
    "CMA+PSO (10%)",
    "CMA+PSO (15%)",
    "DDCMA",
    "BIPOP-CMA-ES",
    "CMA-ES",
    "AdaptiveCMA+PSO (<=30%)",
    "AdaptiveCMA+PSO (<=50%)",
    "AdaptiveCMA+PSO (<=80%)",
    "PulseCMA+PSO (sw=10,pl=5)",
    "PulseCMA+PSO (sw=20,pl=5)",
    "PulseCMA+PSO (sw=20,pl=10)",
    "JADE",
    "L_SHADE",
]

ALL_FOCUS = LMCMA_VARIANTS + COMPARISON_ALGOS


def load_data(path):
    """Return {algo: {func: [fitness_values]}}."""
    data = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            algo = row["algorithm"]
            func = row["function"]
            fit = float(row["best_fitness"])
            data[algo][func].append(fit)
    return data


def fmt(v, width=14):
    """Format a number for table display."""
    if v is None:
        return " " * width
    if abs(v) < 0.01 and v != 0:
        return f"{v:{width}.4e}"
    if abs(v) >= 1e6:
        return f"{v:{width}.4e}"
    return f"{v:{width}.4f}"


def main():
    data = load_data(CSV_PATH)

    # Fix unicode matching: the CSV uses the actual unicode char
    # Remap our constants to match whatever is in the data
    actual_algos = set(data.keys())
    remap = {}
    for a in actual_algos:
        if "AdaptiveCMA+PSO" in a and "30" in a:
            remap["AdaptiveCMA+PSO (<=30%)"] = a
        elif "AdaptiveCMA+PSO" in a and "50" in a:
            remap["AdaptiveCMA+PSO (<=50%)"] = a
        elif "AdaptiveCMA+PSO" in a and "80" in a:
            remap["AdaptiveCMA+PSO (<=80%)"] = a

    # Apply remapping
    global COMPARISON_ALGOS, ALL_FOCUS
    COMPARISON_ALGOS = [remap.get(a, a) for a in COMPARISON_ALGOS]
    ALL_FOCUS = LMCMA_VARIANTS + COMPARISON_ALGOS

    functions = sorted({f for a in data for f in data[a]})
    all_algos = sorted(data.keys())

    # ======================================================================
    # 1. LMCMA per-function statistics (mean, median, individual trials)
    # ======================================================================
    print("=" * 120)
    print("SECTION 1: LMCMA VARIANT PER-FUNCTION STATISTICS")
    print("=" * 120)

    for variant in LMCMA_VARIANTS:
        print(f"\n{'-' * 110}")
        print(f"  {variant}")
        print(f"{'-' * 110}")
        header = f"{'Function':<35} {'Mean':>14} {'Median':>14} {'Trial 1':>14} {'Trial 2':>14} {'Trial 3':>14}"
        print(header)
        print("-" * len(header))

        for func in functions:
            vals = data[variant].get(func, [])
            if not vals:
                print(f"{func:<35} {'N/A':>14} {'N/A':>14}")
                continue
            mean = statistics.mean(vals)
            med = statistics.median(vals)
            trials = [fmt(v) for v in vals]
            while len(trials) < 3:
                trials.append(" " * 14)
            print(f"{func:<35} {fmt(mean)} {fmt(med)} {trials[0]} {trials[1]} {trials[2]}")

    # ======================================================================
    # 2. Mean fitness per function for all focus algorithms
    # ======================================================================
    print("\n\n" + "=" * 120)
    print("SECTION 2: MEAN FITNESS PER FUNCTION (ALL FOCUS ALGORITHMS)")
    print("=" * 120)

    mean_fitness = {}
    for algo in ALL_FOCUS:
        mean_fitness[algo] = {}
        for func in functions:
            vals = data[algo].get(func, [])
            if vals:
                mean_fitness[algo][func] = statistics.mean(vals)

    for func in functions:
        print(f"\n{'-' * 80}")
        print(f"  {func}")
        print(f"{'-' * 80}")
        print(f"  {'Algorithm':<45} {'Mean Fitness':>16}")
        print(f"  {'-' * 45} {'-' * 16}")

        entries = []
        for algo in ALL_FOCUS:
            mf = mean_fitness[algo].get(func)
            if mf is not None:
                entries.append((algo, mf))
        entries.sort(key=lambda x: x[1])

        for algo, mf in entries:
            marker = " ***" if algo in LMCMA_VARIANTS else ""
            print(f"  {algo:<45} {fmt(mf, 16)}{marker}")

    # ======================================================================
    # 3. Head-to-head: LMCMA m=15 vs each comparison algorithm
    # ======================================================================
    print("\n\n" + "=" * 120)
    print("SECTION 3: HEAD-TO-HEAD -- LMCMA+PSO (m=15) vs EACH COMPARISON ALGORITHM")
    print("  Win/Tie/Loss based on mean fitness per function (tie if within 1%)")
    print("=" * 120)

    lm15 = "LMCMA+PSO (m=15)"

    def head_to_head(lm_algo, comp_algo, funcs, mf):
        wins, ties, losses = 0, 0, 0
        details = []
        for func in funcs:
            lm_val = mf[lm_algo].get(func)
            co_val = mf.get(comp_algo, {}).get(func)
            if lm_val is None or co_val is None:
                details.append((func, lm_val, co_val, "N/A"))
                continue
            if co_val == 0 and lm_val == 0:
                result = "TIE"
                ties += 1
            else:
                denom = min(abs(lm_val), abs(co_val)) if min(abs(lm_val), abs(co_val)) > 0 else max(abs(lm_val), abs(co_val))
                if denom == 0:
                    denom = 1.0
                rel_diff = abs(lm_val - co_val) / denom
                if rel_diff <= 0.01:
                    result = "TIE"
                    ties += 1
                elif lm_val < co_val:
                    result = "WIN"
                    wins += 1
                else:
                    result = "LOSS"
                    losses += 1
            details.append((func, lm_val, co_val, result))
        return wins, ties, losses, details

    for comp in COMPARISON_ALGOS:
        wins, ties, losses, details = head_to_head(lm15, comp, functions, mean_fitness)
        print(f"\n{'-' * 100}")
        print(f"  LMCMA+PSO (m=15) vs {comp}   =>   W={wins}  T={ties}  L={losses}")
        print(f"{'-' * 100}")
        print(f"  {'Function':<35} {'LMCMA m=15':>16} {comp[-25:]:>25} {'Result':>8}")
        print(f"  {'-' * 35} {'-' * 16} {'-' * 25} {'-' * 8}")

        for func, lm_val, co_val, result in details:
            lm_str = fmt(lm_val, 16) if lm_val is not None else "N/A".rjust(16)
            co_str = fmt(co_val, 25) if co_val is not None else "N/A".rjust(25)
            print(f"  {func:<35} {lm_str} {co_str} {result:>8}")

    # 3b. vs other LMCMA variants
    print("\n\n" + "=" * 100)
    print("SECTION 3b: HEAD-TO-HEAD -- LMCMA+PSO (m=15) vs OTHER LMCMA VARIANTS")
    print("=" * 100)

    for comp in ["LMCMA+PSO (m=5)", "LMCMA+PSO (m=50)"]:
        wins, ties, losses, details = head_to_head(lm15, comp, functions, mean_fitness)
        print(f"\n{'-' * 100}")
        print(f"  LMCMA+PSO (m=15) vs {comp}   =>   W={wins}  T={ties}  L={losses}")
        print(f"{'-' * 100}")
        print(f"  {'Function':<35} {'LMCMA m=15':>16} {comp:>25} {'Result':>8}")
        print(f"  {'-' * 35} {'-' * 16} {'-' * 25} {'-' * 8}")

        for func, lm_val, co_val, result in details:
            lm_str = fmt(lm_val, 16) if lm_val is not None else "N/A".rjust(16)
            co_str = fmt(co_val, 25) if co_val is not None else "N/A".rjust(25)
            print(f"  {func:<35} {lm_str} {co_str} {result:>8}")

    # ======================================================================
    # 4. Average rank across ALL algorithms per function
    # ======================================================================
    print("\n\n" + "=" * 120)
    print("SECTION 4: AVERAGE RANK ACROSS ALL ALGORITHMS")
    print("  (Rank 1 = best mean fitness on that function, among all algorithms in dataset)")
    print("=" * 120)

    all_mean = {}
    for algo in all_algos:
        all_mean[algo] = {}
        for func in functions:
            vals = data[algo].get(func, [])
            if vals:
                all_mean[algo][func] = statistics.mean(vals)

    ranks = defaultdict(list)
    for func in functions:
        entries = [(algo, all_mean[algo][func]) for algo in all_algos if func in all_mean[algo]]
        entries.sort(key=lambda x: x[1])
        i = 0
        while i < len(entries):
            j = i
            while j < len(entries) and entries[j][1] == entries[i][1]:
                j += 1
            avg_rank = (i + 1 + j) / 2.0
            for k in range(i, j):
                ranks[entries[k][0]].append(avg_rank)
            i = j

    avg_ranks = []
    for algo in all_algos:
        if ranks[algo]:
            avg_ranks.append((algo, statistics.mean(ranks[algo]), len(ranks[algo])))
    avg_ranks.sort(key=lambda x: x[1])

    print(f"\n  {'Rank':>4}  {'Algorithm':<45} {'Avg Rank':>10} {'Functions':>10}")
    print(f"  {'----':>4}  {'-' * 45} {'-' * 10} {'-' * 10}")
    for i, (algo, ar, nf) in enumerate(avg_ranks, 1):
        marker = " <---" if algo in LMCMA_VARIANTS else ""
        print(f"  {i:>4}  {algo:<45} {ar:>10.2f} {nf:>10}{marker}")

    # ======================================================================
    # 4b. Rank table per function (focus algorithms only)
    # ======================================================================
    print("\n\n" + "=" * 120)
    print("SECTION 4b: RANK PER FUNCTION (FOCUS ALGORITHMS ONLY)")
    print("=" * 120)

    focus_ranks = {}
    for func in functions:
        entries = [(algo, mean_fitness[algo][func]) for algo in ALL_FOCUS if func in mean_fitness.get(algo, {})]
        entries.sort(key=lambda x: x[1])
        for rank_idx, (algo, _) in enumerate(entries, 1):
            if algo not in focus_ranks:
                focus_ranks[algo] = {}
            focus_ranks[algo][func] = rank_idx

    short_funcs = [f[:18] for f in functions]
    print(f"\n  {'Algorithm':<40}", end="")
    for sf in short_funcs:
        print(f" {sf:>18}", end="")
    print(f" {'Avg Rank':>10}")

    print(f"  {'-' * 40}", end="")
    for _ in functions:
        print(f" {'-' * 18}", end="")
    print(f" {'-' * 10}")

    focus_avg = []
    for algo in ALL_FOCUS:
        r = focus_ranks.get(algo, {})
        vals = [r.get(f) for f in functions]
        valid = [v for v in vals if v is not None]
        avg = statistics.mean(valid) if valid else 999
        focus_avg.append((algo, avg, vals))

    focus_avg.sort(key=lambda x: x[1])

    for algo, avg, vals in focus_avg:
        print(f"  {algo:<40}", end="")
        for v in vals:
            if v is not None:
                print(f" {v:>18}", end="")
            else:
                print(f" {'N/A':>18}", end="")
        print(f" {avg:>10.2f}")

    # ======================================================================
    # 5. Best algorithm per function (winner)
    # ======================================================================
    print("\n\n" + "=" * 120)
    print("SECTION 5: WINNER PER FUNCTION (BEST MEAN FITNESS AMONG ALL ALGORITHMS)")
    print("=" * 120)

    print(f"\n  {'Function':<35} {'Winner':<45} {'Mean Fitness':>16}  {'LMCMA m=15 Rank':>16}")
    print(f"  {'-' * 35} {'-' * 45} {'-' * 16}  {'-' * 16}")

    for func in functions:
        entries = [(algo, all_mean[algo][func]) for algo in all_algos if func in all_mean[algo]]
        entries.sort(key=lambda x: x[1])
        if entries:
            winner, best_val = entries[0]
            lm15_rank = "N/A"
            for rank_idx, (a, _) in enumerate(entries, 1):
                if a == lm15:
                    lm15_rank = f"{rank_idx}/{len(entries)}"
                    break
            marker = " ***" if winner in LMCMA_VARIANTS else ""
            print(f"  {func:<35} {winner:<45} {fmt(best_val, 16)}  {lm15_rank:>16}{marker}")

    # ======================================================================
    # 6. Summary statistics
    # ======================================================================
    print("\n\n" + "=" * 120)
    print("SECTION 6: SUMMARY")
    print("=" * 120)

    print(f"\n  LMCMA+PSO (m=15) Head-to-Head Summary:")
    print(f"  {'Opponent':<45} {'W':>4} {'T':>4} {'L':>4}")
    print(f"  {'-' * 45} {'-' * 4} {'-' * 4} {'-' * 4}")

    for comp in COMPARISON_ALGOS + ["LMCMA+PSO (m=5)", "LMCMA+PSO (m=50)"]:
        w, t, l, _ = head_to_head(lm15, comp, functions, mean_fitness)
        print(f"  {comp:<45} {w:>4} {t:>4} {l:>4}")

    print(f"\n  Functions won (best mean fitness among ALL {len(all_algos)} algorithms):")
    for variant in LMCMA_VARIANTS:
        win_count = 0
        for func in functions:
            entries = [(algo, all_mean[algo][func]) for algo in all_algos if func in all_mean[algo]]
            if entries:
                entries.sort(key=lambda x: x[1])
                if entries[0][0] == variant:
                    win_count += 1
        print(f"    {variant}: {win_count}/{len(functions)} functions")

    print(f"\n  Overall average rank (among {len(all_algos)} algorithms, {len(functions)} functions):")
    for variant in LMCMA_VARIANTS:
        for idx, (algo, ar, nf) in enumerate(avg_ranks, 1):
            if algo == variant:
                print(f"    {variant}: {ar:.2f} (position {idx}/{len(avg_ranks)})")
                break

    print()


if __name__ == "__main__":
    main()
