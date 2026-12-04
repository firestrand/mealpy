from __future__ import annotations

import importlib

import numpy as np
import pytest

from experiments.latent_space_benchmark.benchmarks import BenchmarkProblem
from experiments.latent_space_benchmark.models import VAETrainingConfig
from experiments.latent_space_benchmark.runner import RunConfig, run_single_method


def _sphere_problem(dimension: int) -> BenchmarkProblem:
    lb = np.full(dimension, -5.0, dtype=float)
    ub = np.full(dimension, 5.0, dtype=float)

    def _evaluate(x: np.ndarray) -> float:
        return float(np.sum(np.square(x)))

    return BenchmarkProblem(
        suite="synthetic",
        function_id="sphere",
        name="Sphere",
        dimension=dimension,
        lb=lb,
        ub=ub,
        optimum=0.0,
        evaluate=_evaluate,
    )


@pytest.mark.parametrize("method", ["m0_de_x", "m1_vae_x_cma_z"])
def test_runner_respects_budget_and_logs_curve(method: str):
    if method.startswith("m1_"):
        for mod in ("torch", "cma"):
            if importlib.util.find_spec(mod) is None:
                pytest.skip(f"{mod} is required for latent/CMA smoke test.")

    dim = 6
    cfg = RunConfig(
        n_total_factor=10,
        n_init_factor=3,
        pop_size=10,
        latent_dim=3,
        doe_method="lhs",
        retrain_every=50,
        retrain_epochs=2,
        vae=VAETrainingConfig(
            latent_dim=3,
            hidden_dim=64,
            max_epochs=8,
            patience=4,
            batch_size=16,
            val_fraction=0.2,
        ),
    )
    result = run_single_method(
        problem=_sphere_problem(dimension=dim),
        method=method,
        config=cfg,
        seed=123,
    )

    assert result.summary["nfe_used"] <= result.summary["n_total_budget"]
    assert result.summary["nfe_used"] == len(result.curve)
    assert result.curve[-1]["best_so_far"] == pytest.approx(result.summary["best_f"])


def test_m3_rank_targets_with_uncertainty_runs():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is required for surrogate latent smoke test.")

    dim = 6
    cfg = RunConfig(
        n_total_factor=10,
        n_init_factor=3,
        pop_size=10,
        latent_dim=3,
        doe_method="lhs",
        retrain_every=24,
        retrain_epochs=2,
        m3_use_uncertainty=True,
        m3_uncertainty_samples=4,
        m3_uncertainty_beta=1.5,
        vae=VAETrainingConfig(
            latent_dim=3,
            hidden_dim=64,
            max_epochs=8,
            patience=4,
            batch_size=16,
            val_fraction=0.2,
            y_transform="rank",
            predictor_dropout=0.2,
        ),
    )
    result = run_single_method(
        problem=_sphere_problem(dimension=dim),
        method="m3_vae_xy_surrogate_de_z",
        config=cfg,
        seed=321,
    )

    assert result.summary["nfe_used"] <= result.summary["n_total_budget"]
    assert result.summary["nfe_used"] == len(result.curve)
