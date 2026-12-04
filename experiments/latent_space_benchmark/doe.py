from __future__ import annotations

import numpy as np
from scipy.stats import qmc


def sample_doe(
    n_samples: int,
    lb: np.ndarray,
    ub: np.ndarray,
    seed: int,
    method: str = "sobol",
) -> np.ndarray:
    dim = lb.shape[0]
    method_norm = method.lower()
    if method_norm == "sobol":
        sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
        unit = sampler.random(n=n_samples)
    elif method_norm in {"lhs", "latin_hypercube", "latin-hypercube"}:
        sampler = qmc.LatinHypercube(d=dim, seed=seed)
        unit = sampler.random(n=n_samples)
    else:
        raise ValueError(f"Unsupported DOE method: {method}")
    return qmc.scale(unit, lb, ub).astype(float)


def scale_x_to_unit(x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    return (2.0 * (x - lb) / (ub - lb)) - 1.0


def unscale_x_from_unit(x_scaled: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    x = lb + 0.5 * (x_scaled + 1.0) * (ub - lb)
    return np.clip(x, lb, ub)
