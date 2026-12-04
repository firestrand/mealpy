from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .doe import scale_x_to_unit, unscale_x_from_unit


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:
        raise ImportError(
            "This experiment requires PyTorch. Install `torch` to run latent methods."
        ) from exc
    return torch, nn


@dataclass
class VAETrainingConfig:
    latent_dim: int
    hidden_dim: int = 512
    beta: float = 1e-3
    lambda_x: float = 1.0
    lambda_y: float = 1.0
    learning_rate: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 200
    patience: int = 20
    val_fraction: float = 0.15
    y_transform: str = "log1p"  # log1p | rank
    predictor_dropout: float = 0.1


def _build_mlp_vae(
    input_dim: int,
    latent_dim: int,
    hidden_dim: int,
    supervised_head: bool,
    predictor_dropout: float,
):
    _, nn = _require_torch()

    class MLPVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.fc_mu = nn.Linear(hidden_dim, latent_dim)
            self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, input_dim),
                nn.Tanh(),
            )
            self.supervised_head = supervised_head
            if supervised_head:
                self.predictor = nn.Sequential(
                    nn.Linear(latent_dim, hidden_dim // 4),
                    nn.ReLU(),
                    nn.Dropout(predictor_dropout),
                    nn.Linear(hidden_dim // 4, 1),
                )
            else:
                self.predictor = None

        def encode(self, x):
            h = self.encoder(x)
            return self.fc_mu(h), self.fc_logvar(h)

        @staticmethod
        def reparameterize(mu, logvar):
            std = (0.5 * logvar).exp()
            eps = std.new_empty(std.shape).normal_()
            return mu + eps * std

        def decode(self, z):
            return self.decoder(z)

        def forward(self, x):
            mu, logvar = self.encode(x)
            z = self.reparameterize(mu, logvar)
            recon = self.decode(z)
            pred = self.predictor(z).squeeze(-1) if self.predictor is not None else None
            return recon, mu, logvar, z, pred

    return MLPVAE()


@dataclass
class TrainedVAE:
    model: object
    device: str
    lb: np.ndarray
    ub: np.ndarray
    supervised_head: bool
    y_shift: float
    y_mean: float
    y_std: float
    y_transform: str
    y_reference_sorted: Optional[np.ndarray] = None

    def encode(self, x: np.ndarray) -> np.ndarray:
        torch, _ = _require_torch()
        x_arr = np.atleast_2d(x)
        x_scaled = scale_x_to_unit(x_arr, self.lb, self.ub)
        xt = torch.as_tensor(x_scaled, dtype=torch.float32, device=self.device)
        self.model.eval()
        with torch.no_grad():
            mu, _ = self.model.encode(xt)
        return mu.detach().cpu().numpy()

    def decode(self, z: np.ndarray) -> np.ndarray:
        torch, _ = _require_torch()
        z_arr = np.atleast_2d(z)
        zt = torch.as_tensor(z_arr, dtype=torch.float32, device=self.device)
        self.model.eval()
        with torch.no_grad():
            x_scaled = self.model.decode(zt)
        x_scaled_np = x_scaled.detach().cpu().numpy()
        return unscale_x_from_unit(x_scaled_np, self.lb, self.ub)

    def predict_transformed_y(self, z: np.ndarray) -> np.ndarray:
        if not self.supervised_head:
            raise RuntimeError("Objective head is unavailable for this model.")
        torch, _ = _require_torch()
        z_arr = np.atleast_2d(z)
        zt = torch.as_tensor(z_arr, dtype=torch.float32, device=self.device)
        self.model.eval()
        with torch.no_grad():
            preds = self.model.predictor(zt).squeeze(-1)
        return preds.detach().cpu().numpy()

    def predict_with_uncertainty(self, z: np.ndarray, num_samples: int = 8) -> tuple[np.ndarray, np.ndarray]:
        if not self.supervised_head:
            raise RuntimeError("Objective head is unavailable for this model.")
        torch, nn = _require_torch()
        z_arr = np.atleast_2d(z)
        zt = torch.as_tensor(z_arr, dtype=torch.float32, device=self.device)
        self.model.eval()
        # Enable dropout layers in the predictor only for MC-dropout uncertainty.
        for module in self.model.predictor.modules():
            if isinstance(module, nn.Dropout):
                module.train()

        preds: list[np.ndarray] = []
        with torch.no_grad():
            for _ in range(max(2, int(num_samples))):
                p = self.model.predictor(zt).squeeze(-1)
                preds.append(p.detach().cpu().numpy())

        stacked = np.stack(preds, axis=0)
        return np.mean(stacked, axis=0), np.std(stacked, axis=0)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y, dtype=float)
        if self.y_transform == "rank":
            if self.y_reference_sorted is None or self.y_reference_sorted.size == 0:
                transformed = np.zeros_like(y_arr, dtype=float)
            else:
                idx = np.searchsorted(self.y_reference_sorted, y_arr, side="left")
                transformed = (idx + 0.5) / (self.y_reference_sorted.size + 1.0)
        else:
            y_shifted = np.maximum(y_arr - self.y_shift, 0.0)
            transformed = np.log1p(y_shifted)
        return (transformed - self.y_mean) / self.y_std


def _transform_targets(y: np.ndarray, mode: str) -> tuple[np.ndarray, float, np.ndarray]:
    y_arr = np.asarray(y, dtype=float)
    if mode == "rank":
        order = np.argsort(y_arr, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(y_arr.size, dtype=float)
        if y_arr.size > 1:
            y_t = ranks / (y_arr.size - 1.0)
        else:
            y_t = np.zeros_like(ranks, dtype=float)
        return y_t.astype(np.float32), 0.0, np.sort(y_arr)

    y_shift = float(np.min(y_arr))
    y_t = np.log1p(np.maximum(y_arr - y_shift, 0.0)).astype(np.float32)
    return y_t, y_shift, np.sort(y_arr)


def train_vae(
    x: np.ndarray,
    y: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    config: VAETrainingConfig,
    seed: int,
    supervised_head: bool,
    init_model: Optional[TrainedVAE] = None,
    max_epochs_override: Optional[int] = None,
) -> TrainedVAE:
    torch, _ = _require_torch()
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    x_scaled = scale_x_to_unit(x, lb, ub).astype(np.float32)
    if config.y_transform not in {"log1p", "rank"}:
        raise ValueError(f"Unsupported y_transform: {config.y_transform}")
    y_t, y_shift, y_reference_sorted = _transform_targets(y=y, mode=config.y_transform)
    y_mean = float(np.mean(y_t))
    y_std = float(np.std(y_t) + 1e-8)
    y_t = (y_t - y_mean) / y_std

    n_samples = x_scaled.shape[0]
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    n_val = max(1, int(config.val_fraction * n_samples))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:] if n_samples - n_val > 0 else indices

    x_train = torch.as_tensor(x_scaled[train_idx], dtype=torch.float32, device=device)
    y_train = torch.as_tensor(y_t[train_idx], dtype=torch.float32, device=device)
    x_val = torch.as_tensor(x_scaled[val_idx], dtype=torch.float32, device=device)
    y_val = torch.as_tensor(y_t[val_idx], dtype=torch.float32, device=device)

    if init_model is None:
        model = _build_mlp_vae(
            input_dim=x.shape[1],
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
            supervised_head=supervised_head,
            predictor_dropout=config.predictor_dropout,
        )
        model.to(device)
    else:
        model = init_model.model
        model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    max_epochs = max_epochs_override if max_epochs_override is not None else config.max_epochs

    best_state = None
    best_val = float("inf")
    stale_epochs = 0

    for _ in range(max_epochs):
        model.train()
        perm = rng.permutation(len(train_idx))
        batch_size = max(8, min(config.batch_size, len(train_idx)))
        for start in range(0, len(train_idx), batch_size):
            sel = perm[start : start + batch_size]
            xb = x_train[sel]
            yb = y_train[sel]
            recon, mu, logvar, _, pred = model(xb)
            recon_loss = ((recon - xb) ** 2).mean()
            kl_loss = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean()
            pred_loss = ((pred - yb) ** 2).mean() if supervised_head else torch.zeros((), device=device)
            loss = (config.lambda_x * recon_loss) + (config.beta * kl_loss) + (config.lambda_y * pred_loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            recon_v, mu_v, logvar_v, _, pred_v = model(x_val)
            recon_val = ((recon_v - x_val) ** 2).mean()
            kl_val = -0.5 * (1.0 + logvar_v - mu_v.pow(2) - logvar_v.exp()).mean()
            pred_val = ((pred_v - y_val) ** 2).mean() if supervised_head else torch.zeros((), device=device)
            total_val = (
                (config.lambda_x * recon_val)
                + (config.beta * kl_val)
                + (config.lambda_y * pred_val)
            ).item()

        if total_val < best_val:
            best_val = total_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return TrainedVAE(
        model=model,
        device=device,
        lb=lb.copy(),
        ub=ub.copy(),
        supervised_head=supervised_head,
        y_shift=y_shift,
        y_mean=y_mean,
        y_std=y_std,
        y_transform=config.y_transform,
        y_reference_sorted=y_reference_sorted,
    )
