from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .benchmarks import BenchmarkProblem
from .doe import sample_doe
from .models import TrainedVAE, VAETrainingConfig, train_vae
from .optimizers import CMAESOptimizer, DifferentialEvolution


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class RunConfig:
    n_total_factor: int = 200
    n_init_factor: int = 20
    doe_method: str = "sobol"
    pop_size: int = 40
    latent_dim: int = 16
    target_error: float = 1e-8
    ood_mode: str = "clamp"  # clamp | l2_penalty | none
    ood_penalty_alpha: float = 1e-4
    retrain_every: int = 200
    retrain_epochs: int = 20
    m3_oversample_factor: int = 10
    m3_topk_frac: float = 0.6
    m3_explore_frac: float = 0.2
    m3_use_uncertainty: bool = False
    m3_uncertainty_samples: int = 8
    m3_uncertainty_beta: float = 1.0
    vae: VAETrainingConfig = field(default_factory=lambda: VAETrainingConfig(latent_dim=16))

    def with_dimension_defaults(self, dimension: int, latent_dim: Optional[int] = None) -> "RunConfig":
        latent = latent_dim if latent_dim is not None else self.latent_dim
        copied = RunConfig(
            n_total_factor=self.n_total_factor,
            n_init_factor=self.n_init_factor,
            doe_method=self.doe_method,
            pop_size=self.pop_size,
            latent_dim=latent,
            target_error=self.target_error,
            ood_mode=self.ood_mode,
            ood_penalty_alpha=self.ood_penalty_alpha,
            retrain_every=max(1, int(4 * dimension)),
            retrain_epochs=self.retrain_epochs,
            m3_oversample_factor=self.m3_oversample_factor,
            m3_topk_frac=self.m3_topk_frac,
            m3_explore_frac=self.m3_explore_frac,
            m3_use_uncertainty=self.m3_use_uncertainty,
            m3_uncertainty_samples=self.m3_uncertainty_samples,
            m3_uncertainty_beta=self.m3_uncertainty_beta,
            vae=VAETrainingConfig(
                latent_dim=latent,
                hidden_dim=self.vae.hidden_dim,
                beta=self.vae.beta,
                lambda_x=self.vae.lambda_x,
                lambda_y=self.vae.lambda_y,
                learning_rate=self.vae.learning_rate,
                batch_size=self.vae.batch_size,
                max_epochs=self.vae.max_epochs,
                patience=self.vae.patience,
                val_fraction=self.vae.val_fraction,
                y_transform=self.vae.y_transform,
                predictor_dropout=self.vae.predictor_dropout,
            ),
        )
        return copied


@dataclass
class MethodRunResult:
    summary: dict[str, Any]
    curve: list[dict[str, Any]]


class EvaluationArchive:
    def __init__(self, problem: BenchmarkProblem, budget_total: int):
        self.problem = problem
        self.budget_total = int(budget_total)
        self.xs: list[np.ndarray] = []
        self.ys: list[float] = []
        self.curve: list[dict[str, Any]] = []
        self.best_y = float("inf")

    @property
    def nfe(self) -> int:
        return len(self.ys)

    @property
    def remaining(self) -> int:
        return self.budget_total - self.nfe

    def evaluate(self, x: np.ndarray, phase: str, method: str) -> float:
        if self.nfe >= self.budget_total:
            raise BudgetExhausted("NFE budget exhausted.")
        clipped = np.clip(np.asarray(x, dtype=float), self.problem.lb, self.problem.ub)
        y = float(self.problem.evaluate(clipped))
        self.xs.append(clipped.copy())
        self.ys.append(y)
        if y < self.best_y:
            self.best_y = y
        self.curve.append(
            {
                "nfe": self.nfe,
                "best_so_far": self.best_y,
                "current_y": y,
                "phase": phase,
                "method": method,
            }
        )
        return y


def available_methods() -> list[str]:
    return [
        "m0_de_x",
        "m0_cma_x",
        "m1_vae_x_cma_z",
        "m2_vae_xy_cma_z",
        "m3_vae_xy_surrogate_de_z",
    ]


def run_single_method(
    problem: BenchmarkProblem,
    method: str,
    config: RunConfig,
    seed: int,
) -> MethodRunResult:
    cfg = config.with_dimension_defaults(problem.dimension, latent_dim=config.latent_dim)
    n_total = int(cfg.n_total_factor * problem.dimension)
    n_init = int(cfg.n_init_factor * problem.dimension)
    if n_init >= n_total:
        raise ValueError("Initial DOE budget must be smaller than total NFE budget.")

    archive = EvaluationArchive(problem=problem, budget_total=n_total)
    _run_doe(archive=archive, n_init=n_init, doe_method=cfg.doe_method, seed=seed, method=method)

    if method == "m0_de_x":
        _run_de_xspace(archive=archive, cfg=cfg, seed=seed)
    elif method == "m0_cma_x":
        _run_cma_xspace(archive=archive, cfg=cfg, seed=seed)
    elif method == "m1_vae_x_cma_z":
        _run_latent_cma(archive=archive, cfg=cfg, seed=seed, supervised=False)
    elif method == "m2_vae_xy_cma_z":
        _run_latent_cma(archive=archive, cfg=cfg, seed=seed, supervised=True)
    elif method == "m3_vae_xy_surrogate_de_z":
        _run_latent_surrogate_de(archive=archive, cfg=cfg, seed=seed)
    else:
        raise ValueError(f"Unknown method: {method}")

    final_error = archive.best_y - problem.optimum
    success = final_error <= cfg.target_error
    summary = {
        "suite": problem.suite,
        "function_id": problem.function_id,
        "function_name": problem.name,
        "dimension": problem.dimension,
        "seed": seed,
        "method": method,
        "n_total_budget": n_total,
        "n_init": n_init,
        "nfe_used": archive.nfe,
        "best_f": archive.best_y,
        "optimum": problem.optimum,
        "final_error": final_error,
        "success": int(success),
    }
    return MethodRunResult(summary=summary, curve=archive.curve)


def _run_doe(
    archive: EvaluationArchive,
    n_init: int,
    doe_method: str,
    seed: int,
    method: str,
) -> None:
    samples = sample_doe(
        n_samples=n_init,
        lb=archive.problem.lb,
        ub=archive.problem.ub,
        seed=seed,
        method=doe_method,
    )
    for sample in samples:
        archive.evaluate(sample, phase="doe", method=method)


def _select_archive_seeds(
    archive: EvaluationArchive,
    top_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(archive.xs, dtype=float)
    y = np.asarray(archive.ys, dtype=float)
    n_top = max(1, int(len(y) * top_fraction))
    idx = np.argsort(y)[:n_top]
    return x[idx], y[idx]


def _run_cma_xspace(archive: EvaluationArchive, cfg: RunConfig, seed: int) -> None:
    top_x, _ = _select_archive_seeds(archive, top_fraction=0.2)
    init_mean = np.mean(top_x, axis=0)
    sigma0 = float(np.median(archive.problem.ub - archive.problem.lb) / 6.0)
    sigma0 = max(1e-3, sigma0)
    opt = CMAESOptimizer(
        dimension=archive.problem.dimension,
        lb=archive.problem.lb,
        ub=archive.problem.ub,
        seed=seed + 17,
        init_mean=init_mean,
        sigma0=sigma0,
        popsize=cfg.pop_size,
    )
    while archive.remaining > 0:
        xs = opt.ask()
        fit: list[float] = []
        for x in xs:
            if archive.remaining <= 0:
                break
            fit.append(archive.evaluate(x, phase="opt", method="m0_cma_x"))
        if len(fit) != len(xs):
            break
        opt.tell(xs=xs, fitness=np.asarray(fit, dtype=float))


def _run_de_xspace(archive: EvaluationArchive, cfg: RunConfig, seed: int) -> None:
    rng = np.random.default_rng(seed + 31)
    de = DifferentialEvolution(
        lb=archive.problem.lb,
        ub=archive.problem.ub,
        pop_size=cfg.pop_size,
        rng=rng,
    )
    de.initialize(seed_points=np.asarray(archive.xs), seed_fitness=np.asarray(archive.ys))
    for idx, fit in enumerate(de.fitness):
        if np.isfinite(fit):
            continue
        if archive.remaining <= 0:
            return
        de.fitness[idx] = archive.evaluate(de.pop[idx], phase="opt", method="m0_de_x")

    while archive.remaining > 0:
        xs, parent = de.ask()
        xs_eval: list[np.ndarray] = []
        fit_eval: list[float] = []
        p_eval: list[int] = []
        for i in range(xs.shape[0]):
            if archive.remaining <= 0:
                break
            y = archive.evaluate(xs[i], phase="opt", method="m0_de_x")
            xs_eval.append(xs[i].copy())
            fit_eval.append(y)
            p_eval.append(int(parent[i]))
        if not xs_eval:
            break
        de.tell(np.asarray(xs_eval), np.asarray(fit_eval), np.asarray(p_eval))
        if len(xs_eval) < xs.shape[0]:
            break


def _latent_apply_ood(z: np.ndarray, cfg: RunConfig) -> np.ndarray:
    if cfg.ood_mode == "clamp":
        return np.clip(z, -3.0, 3.0)
    return z


def _latent_penalty(z: np.ndarray, cfg: RunConfig) -> float:
    if cfg.ood_mode == "l2_penalty":
        return float(cfg.ood_penalty_alpha * np.sum(z * z))
    return 0.0


def _train_model_from_archive(
    archive: EvaluationArchive,
    cfg: RunConfig,
    seed: int,
    supervised: bool,
    init_model: Optional[TrainedVAE] = None,
    max_epochs_override: Optional[int] = None,
) -> TrainedVAE:
    x = np.asarray(archive.xs, dtype=float)
    y = np.asarray(archive.ys, dtype=float)
    return train_vae(
        x=x,
        y=y,
        lb=archive.problem.lb,
        ub=archive.problem.ub,
        config=cfg.vae,
        seed=seed,
        supervised_head=supervised,
        init_model=init_model,
        max_epochs_override=max_epochs_override,
    )


def _init_latent_cma(
    model: TrainedVAE,
    archive: EvaluationArchive,
    cfg: RunConfig,
    seed: int,
) -> CMAESOptimizer:
    top_x, _ = _select_archive_seeds(archive, top_fraction=0.2)
    top_z = model.encode(top_x)
    init_mean = np.mean(top_z, axis=0)
    z_lb = np.full(cfg.latent_dim, -3.0, dtype=float)
    z_ub = np.full(cfg.latent_dim, 3.0, dtype=float)
    return CMAESOptimizer(
        dimension=cfg.latent_dim,
        lb=z_lb,
        ub=z_ub,
        seed=seed,
        init_mean=init_mean,
        sigma0=1.0,
        popsize=cfg.pop_size,
    )


def _run_latent_cma(archive: EvaluationArchive, cfg: RunConfig, seed: int, supervised: bool) -> None:
    model = _train_model_from_archive(
        archive=archive,
        cfg=cfg,
        seed=seed + 101,
        supervised=supervised,
    )
    optimizer = _init_latent_cma(model=model, archive=archive, cfg=cfg, seed=seed + 113)
    evals_since_retrain = 0
    retrain_round = 0
    method_name = "m2_vae_xy_cma_z" if supervised else "m1_vae_x_cma_z"

    while archive.remaining > 0:
        zs = optimizer.ask()
        true_fit: list[float] = []
        augmented_fit: list[float] = []
        for z in zs:
            if archive.remaining <= 0:
                break
            z_use = _latent_apply_ood(z, cfg)
            x = model.decode(z_use)[0]
            y = archive.evaluate(x, phase="opt", method=method_name)
            true_fit.append(y)
            augmented_fit.append(y + _latent_penalty(z_use, cfg))
            evals_since_retrain += 1
        if len(augmented_fit) != len(zs):
            break
        optimizer.tell(zs, np.asarray(augmented_fit, dtype=float))

        if archive.remaining <= 0:
            break
        if cfg.retrain_every > 0 and evals_since_retrain >= cfg.retrain_every:
            retrain_round += 1
            model = _train_model_from_archive(
                archive=archive,
                cfg=cfg,
                seed=seed + 101 + retrain_round,
                supervised=supervised,
                init_model=model,
                max_epochs_override=cfg.retrain_epochs,
            )
            optimizer = _init_latent_cma(model=model, archive=archive, cfg=cfg, seed=seed + 113 + retrain_round)
            evals_since_retrain = 0


def _run_latent_surrogate_de(archive: EvaluationArchive, cfg: RunConfig, seed: int) -> None:
    rng = np.random.default_rng(seed + 207)
    model = _train_model_from_archive(
        archive=archive,
        cfg=cfg,
        seed=seed + 211,
        supervised=True,
    )
    top_x, top_y = _select_archive_seeds(archive, top_fraction=0.8)
    top_z = model.encode(top_x)

    z_lb = np.full(cfg.latent_dim, -3.0, dtype=float)
    z_ub = np.full(cfg.latent_dim, 3.0, dtype=float)
    de = DifferentialEvolution(lb=z_lb, ub=z_ub, pop_size=cfg.pop_size, rng=rng)
    de.initialize(seed_points=top_z, seed_fitness=top_y[: top_z.shape[0]])
    evals_since_retrain = 0
    retrain_round = 0

    while archive.remaining > 0:
        n_cands = max(cfg.pop_size, cfg.m3_oversample_factor * cfg.pop_size)
        zs, parent_idx = de.ask(n_candidates=n_cands)
        zs_use = _latent_apply_ood(zs, cfg)
        x_cands = model.decode(zs_use)
        pred = model.predict_transformed_y(zs_use)
        pred_std = None
        acquisition = pred
        if cfg.m3_use_uncertainty:
            pred, pred_std = model.predict_with_uncertainty(
                zs_use,
                num_samples=cfg.m3_uncertainty_samples,
            )
            # Lower confidence bound for minimization.
            acquisition = pred - (cfg.m3_uncertainty_beta * pred_std)

        n_top = max(1, int(cfg.pop_size * cfg.m3_topk_frac))
        n_explore = max(1, int(cfg.pop_size * cfg.m3_explore_frac))
        order = np.argsort(acquisition)
        picked = list(order[:n_top])
        remainder = np.setdiff1d(np.arange(n_cands), np.asarray(picked), assume_unique=False)
        if remainder.size > 0:
            if cfg.m3_use_uncertainty and pred_std is not None:
                ranked = remainder[np.argsort(pred_std[remainder])[::-1]]
                extra = ranked[: min(n_explore, ranked.size)]
            else:
                extra = rng.choice(remainder, size=min(n_explore, remainder.size), replace=False)
            picked.extend(extra.tolist())
        picked_idx = np.asarray(sorted(set(picked)))

        fit_eval: list[float] = []
        z_eval: list[np.ndarray] = []
        p_eval: list[int] = []
        for idx in picked_idx:
            if archive.remaining <= 0:
                break
            y = archive.evaluate(x_cands[idx], phase="opt", method="m3_vae_xy_surrogate_de_z")
            fit_eval.append(y + _latent_penalty(zs_use[idx], cfg))
            z_eval.append(zs_use[idx].copy())
            p_eval.append(int(parent_idx[idx]))
            evals_since_retrain += 1

        if z_eval:
            de.tell(np.asarray(z_eval), np.asarray(fit_eval), np.asarray(p_eval))
        if archive.remaining <= 0:
            break

        if cfg.retrain_every > 0 and evals_since_retrain >= cfg.retrain_every:
            retrain_round += 1
            model = _train_model_from_archive(
                archive=archive,
                cfg=cfg,
                seed=seed + 211 + retrain_round,
                supervised=True,
                init_model=model,
                max_epochs_override=cfg.retrain_epochs,
            )
            evals_since_retrain = 0
