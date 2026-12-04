from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .benchmarks import load_suite
from .runner import RunConfig, available_methods, run_single_method


def default_latent_dims_for_dimension(dimension: int) -> list[int]:
    if dimension <= 50:
        return [8, 16, 32]
    if dimension <= 100:
        return [16, 32, 64]
    return [32, 64, 128]


def _parse_int_list(raw: str) -> list[int]:
    values: list[int] = []
    for chunk in raw.split(","):
        token = chunk.strip()
        if not token:
            continue
        if "-" in token:
            left, right = token.split("-", 1)
            start, end = int(left), int(right)
            step = 1 if start <= end else -1
            values.extend(list(range(start, end + step, step)))
        else:
            values.append(int(token))
    return values


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Latent-space benchmark runner (M0/M1/M2/M3) for CEC2017/BBOB."
    )
    parser.add_argument("--suite", type=str, default="bbob", choices=["bbob", "cec2017"])
    parser.add_argument("--dims", type=str, default="50", help="Comma-separated dimensions, e.g. '50,100'")
    parser.add_argument(
        "--functions",
        type=str,
        default="",
        help="Function ids (e.g. '1-24' for BBOB or '1-30' for CEC); empty means all available.",
    )
    parser.add_argument("--seeds", type=str, default="0-2", help="Seed range/list, e.g. '0-24'.")
    parser.add_argument(
        "--methods",
        type=str,
        default="m0_cma_x,m0_de_x,m1_vae_x_cma_z,m2_vae_xy_cma_z,m3_vae_xy_surrogate_de_z",
        help="Comma-separated method ids.",
    )
    parser.add_argument("--output", type=str, default="history/latent_space_benchmark")
    parser.add_argument("--n-total-factor", type=int, default=200, help="Total budget = factor * D")
    parser.add_argument(
        "--n-init-factors",
        type=str,
        default="20",
        help="Comma-separated DOE factors (e.g. '20,50').",
    )
    parser.add_argument(
        "--latent-dims",
        type=str,
        default="",
        help="Optional latent dims list. Empty uses D-aware defaults (50->8,16,32; 100->16,32,64).",
    )
    parser.add_argument("--pop-size", type=int, default=40)
    parser.add_argument("--target-error", type=float, default=1e-8)
    parser.add_argument("--doe-method", type=str, default="sobol", choices=["sobol", "lhs"])
    parser.add_argument("--bbob-instance-id", type=int, default=1)
    parser.add_argument(
        "--bbob-observer-dir",
        type=str,
        default="",
        help="Optional COCO observer output root directory for BBOB logs.",
    )
    parser.add_argument("--retrain-every", type=int, default=0, help="0 = use D-aware defaults.")
    parser.add_argument("--retrain-epochs", type=int, default=20)
    parser.add_argument("--vae-max-epochs", type=int, default=200, help="Maximum epochs for VAE training.")
    parser.add_argument("--vae-patience", type=int, default=20, help="Early-stopping patience for VAE training.")
    parser.add_argument("--vae-batch-size", type=int, default=256, help="Batch size for VAE training.")
    parser.add_argument("--vae-y-transform", type=str, default="log1p", choices=["log1p", "rank"])
    parser.add_argument("--vae-predictor-dropout", type=float, default=0.1)
    parser.add_argument("--m3-oversample-factor", type=int, default=10, help="Candidates multiplier for M3 ask() phase.")
    parser.add_argument("--m3-topk-frac", type=float, default=0.6, help="Fraction of population selected by predictor in M3.")
    parser.add_argument("--m3-explore-frac", type=float, default=0.2, help="Fraction of random exploration picks in M3.")
    parser.add_argument("--m3-use-uncertainty", action="store_true", help="Use MC-dropout uncertainty-aware M3 acquisition.")
    parser.add_argument("--m3-uncertainty-samples", type=int, default=8, help="MC-dropout forward passes for M3 uncertainty.")
    parser.add_argument("--m3-uncertainty-beta", type=float, default=1.0, help="LCB beta for M3 uncertainty-aware acquisition.")
    args = parser.parse_args()

    dims = _parse_int_list(args.dims)
    functions = _parse_int_list(args.functions) if args.functions else None
    seeds = _parse_int_list(args.seeds)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    init_factors = _parse_int_list(args.n_init_factors)
    latent_dims = _parse_int_list(args.latent_dims) if args.latent_dims else []
    function_ids = functions if functions is not None else (list(range(1, 25)) if args.suite == "bbob" else list(range(1, 31)))

    unknown = sorted(set(methods) - set(available_methods()))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}. Available: {available_methods()}")

    summary_rows: list[dict] = []
    curve_rows: list[dict] = []
    output_dir = Path(args.output)

    for dim in dims:
        latent_choices = latent_dims if latent_dims else default_latent_dims_for_dimension(dim)
        for n_init_factor in init_factors:
            for latent_dim in latent_choices:
                cfg = RunConfig(
                    n_total_factor=args.n_total_factor,
                    n_init_factor=n_init_factor,
                    doe_method=args.doe_method,
                    pop_size=args.pop_size,
                    latent_dim=latent_dim,
                    target_error=args.target_error,
                    retrain_every=args.retrain_every if args.retrain_every > 0 else max(1, 4 * dim),
                    retrain_epochs=args.retrain_epochs,
                    m3_oversample_factor=args.m3_oversample_factor,
                    m3_topk_frac=args.m3_topk_frac,
                    m3_explore_frac=args.m3_explore_frac,
                    m3_use_uncertainty=args.m3_use_uncertainty,
                    m3_uncertainty_samples=args.m3_uncertainty_samples,
                    m3_uncertainty_beta=args.m3_uncertainty_beta,
                )
                cfg.vae.max_epochs = args.vae_max_epochs
                cfg.vae.patience = args.vae_patience
                cfg.vae.batch_size = args.vae_batch_size
                cfg.vae.y_transform = args.vae_y_transform
                cfg.vae.predictor_dropout = args.vae_predictor_dropout
                for function_id in function_ids:
                    for seed in seeds:
                        for method in methods:
                            observer_dir = None
                            if args.suite == "bbob" and args.bbob_observer_dir:
                                observer_dir = str(
                                    Path(args.bbob_observer_dir)
                                    / f"dim{dim}"
                                    / f"fid{function_id:02d}"
                                    / f"seed{seed}"
                                    / method
                                )
                            problems = load_suite(
                                suite=args.suite,
                                dimension=dim,
                                function_ids=[function_id],
                                bbob_instance_id=args.bbob_instance_id,
                                bbob_observer_result_folder=observer_dir,
                            )
                            if not problems:
                                continue
                            problem = problems[0]
                            result = run_single_method(
                                problem=problem,
                                method=method,
                                config=cfg,
                                seed=seed,
                            )
                            summary = result.summary.copy()
                            summary["n_init_factor"] = n_init_factor
                            summary["latent_dim"] = latent_dim
                            summary_rows.append(summary)
                            for point in result.curve:
                                row = {
                                    "suite": problem.suite,
                                    "function_id": problem.function_id,
                                    "dimension": problem.dimension,
                                    "seed": seed,
                                    "method": method,
                                    "n_init_factor": n_init_factor,
                                    "latent_dim": latent_dim,
                                }
                                row.update(point)
                                curve_rows.append(row)
                            print(
                                f"[done] suite={problem.suite} dim={dim} func={problem.function_id} "
                                f"seed={seed} method={method} init={n_init_factor}D L={latent_dim} "
                                f"best={summary['best_f']:.6e} nfe={summary['nfe_used']}"
                            )

    _write_csv(output_dir / "summary.csv", summary_rows)
    _write_csv(output_dir / "curves.csv", curve_rows)
    print(f"\nWrote summary to: {output_dir / 'summary.csv'}")
    print(f"Wrote curves to:  {output_dir / 'curves.csv'}")


if __name__ == "__main__":
    main()
