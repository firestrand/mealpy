from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


def _holm_bonferroni(pvals: list[tuple[str, str, float]]) -> list[tuple[str, str, float, float]]:
    m = len(pvals)
    sorted_items = sorted(pvals, key=lambda item: item[2])
    adjusted: list[tuple[str, str, float, float]] = []
    for i, (left, right, p) in enumerate(sorted_items, start=1):
        adj = min(1.0, p * (m - i + 1))
        adjusted.append((left, right, p, adj))
    return adjusted


def _compute_hit_nfe(curves: pd.DataFrame, summary: pd.DataFrame, target_error: float) -> pd.DataFrame:
    key_cols = ["suite", "function_id", "dimension", "seed", "method", "n_init_factor", "latent_dim"]
    merged = curves.merge(
        summary[key_cols + ["optimum", "n_total_budget"]],
        on=key_cols,
        how="left",
    )
    merged["error"] = merged["best_so_far"] - merged["optimum"]
    merged["hit"] = merged["error"] <= target_error

    rows: list[dict] = []
    for _, g in merged.groupby(key_cols, sort=False):
        n_budget = int(g["n_total_budget"].iloc[0])
        hit_rows = g[g["hit"]]
        hit_nfe = int(hit_rows["nfe"].iloc[0]) if not hit_rows.empty else np.nan
        rows.append(
            {
                **{col: g[col].iloc[0] for col in key_cols},
                "n_total_budget": n_budget,
                "hit_nfe": hit_nfe,
                "success": int(not np.isnan(hit_nfe)),
                "evals_for_ert": hit_nfe if not np.isnan(hit_nfe) else n_budget,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze latent benchmark summary/curve CSV outputs.")
    parser.add_argument("--summary", type=str, required=True)
    parser.add_argument("--curves", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--target-error", type=float, default=1e-8)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(args.summary)
    curves = pd.read_csv(args.curves)

    # Core aggregate table
    agg = (
        summary.groupby(["suite", "dimension", "method", "n_init_factor", "latent_dim"], as_index=False)
        .agg(
            runs=("method", "size"),
            success_rate=("success", "mean"),
            mean_best_f=("best_f", "mean"),
            median_best_f=("best_f", "median"),
            mean_final_error=("final_error", "mean"),
            median_final_error=("final_error", "median"),
        )
    )
    agg.to_csv(out / "aggregate_summary.csv", index=False)

    # ERT-style table for target hitting
    hit_df = _compute_hit_nfe(curves=curves, summary=summary, target_error=args.target_error)
    ert_table = (
        hit_df.groupby(["suite", "dimension", "method", "n_init_factor", "latent_dim"], as_index=False)
        .agg(
            success_rate=("success", "mean"),
            mean_hit_nfe=("hit_nfe", "mean"),
            ert=("evals_for_ert", lambda x: np.mean(x)),
        )
    )
    ert_table.to_csv(out / "ert_table.csv", index=False)

    # Rank-based comparison per function
    rank_rows: list[dict] = []
    grouped = summary.groupby(["suite", "dimension", "function_id", "seed", "n_init_factor", "latent_dim"])
    for _, g in grouped:
        ranked = rankdata(g["final_error"].to_numpy(), method="average")
        for i, (_, row) in enumerate(g.iterrows()):
            rank_rows.append(
                {
                    "suite": row["suite"],
                    "dimension": row["dimension"],
                    "function_id": row["function_id"],
                    "seed": row["seed"],
                    "n_init_factor": row["n_init_factor"],
                    "latent_dim": row["latent_dim"],
                    "method": row["method"],
                    "rank": float(ranked[i]),
                }
            )
    rank_df = pd.DataFrame(rank_rows)
    if not rank_df.empty:
        rank_summary = (
            rank_df.groupby(["suite", "dimension", "method", "n_init_factor", "latent_dim"], as_index=False)
            .agg(mean_rank=("rank", "mean"), median_rank=("rank", "median"))
        )
        rank_summary.to_csv(out / "rank_summary.csv", index=False)

    # Pairwise Wilcoxon tests across methods on per-function median final error
    stats_rows: list[tuple[str, str, float]] = []
    methods = sorted(summary["method"].unique())
    pivot = (
        summary.groupby(["suite", "dimension", "function_id", "method"], as_index=False)
        .agg(value=("final_error", "median"))
        .pivot(index=["suite", "dimension", "function_id"], columns="method", values="value")
    )
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            m1, m2 = methods[i], methods[j]
            pair = pivot[[m1, m2]].dropna()
            if len(pair) < 2:
                continue
            _, p = wilcoxon(pair[m1], pair[m2], zero_method="wilcox", correction=False)
            stats_rows.append((m1, m2, float(p)))
    if stats_rows:
        corrected = _holm_bonferroni(stats_rows)
        stats_df = pd.DataFrame(corrected, columns=["method_a", "method_b", "p_value", "p_value_holm"])
        stats_df.to_csv(out / "wilcoxon_holm.csv", index=False)

    print(f"Wrote analysis outputs to: {out}")


if __name__ == "__main__":
    main()
