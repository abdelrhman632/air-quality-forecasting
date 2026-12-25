"""Model definitions and training helpers.

Tabular models: linear regression, random forest, XGBoost.
Sequence models: LSTM and a compact generic N-BEATS, both in PyTorch.
Baselines (persistence, historical average) live in the training script.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .features import SequenceData

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Tabular models
# ---------------------------------------------------------------------------
def fit_linear(X: pd.DataFrame, y: np.ndarray, feature_cols: list[str]):
    num_cols = [c for c in feature_cols if c != "station_idx"]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("station", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["station_idx"]),
        ]
    )
    model = Pipeline([("pre", pre), ("lr", LinearRegression())])
    return model.fit(X[feature_cols], y)


def fit_rf(X: pd.DataFrame, y: np.ndarray, feature_cols: list[str], **overrides):
    params = dict(
        n_estimators=50,
        max_depth=12,
        min_samples_leaf=10,
        max_features=0.4,
        max_samples=0.5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    params.update(overrides)
    model = RandomForestRegressor(**params)
    return model.fit(X[feature_cols].to_numpy(dtype=np.float32), y)


def fit_xgb(X: pd.DataFrame, y: np.ndarray, feature_cols: list[str], **overrides):
    params = dict(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        objective="reg:squarederror",
    )
    params.update(overrides)
    model = XGBRegressor(**params)
    return model.fit(X[feature_cols], y)


# ---------------------------------------------------------------------------
# Sequence models (PyTorch)
# ---------------------------------------------------------------------------
class LSTMForecaster(nn.Module):
    """24-hour look-back LSTM -> 12 hourly AQI values."""

    def __init__(
        self,
        input_size: int,
        n_stations: int,
        n_horizons: int = 12,
        hidden: int = 48,
        emb_dim: int = 4,
        use_weather: bool = True,
    ) -> None:
        super().__init__()
        self.use_weather = use_weather
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden, batch_first=True)
        self.station_emb = nn.Embedding(n_stations, emb_dim)
        self.fut_proj = nn.Linear(n_horizons * 6, 16) if use_weather else None
        head_in = hidden + emb_dim + (16 if use_weather else 0)
        self.head = nn.Sequential(nn.Linear(head_in, 64), nn.ReLU(), nn.Linear(64, n_horizons))

    def forward(self, past: torch.Tensor, fut: torch.Tensor, station: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(past)
        parts = [out[:, -1, :], self.station_emb(station)]
        if self.use_weather:
            parts.append(torch.relu(self.fut_proj(fut.reshape(fut.shape[0], -1))))
        return self.head(torch.cat(parts, dim=1))


class NBeatsBlock(nn.Module):
    def __init__(self, input_dim: int, hidden: int, backcast_dim: int, forecast_dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.theta_b = nn.Linear(hidden, backcast_dim)
        self.theta_f = nn.Linear(hidden, forecast_dim)

    def forward(self, x: torch.Tensor):
        h = self.fc(x)
        return self.theta_b(h), self.theta_f(h)


class NBeatsForecaster(nn.Module):
    """Compact generic N-BEATS with exogenous covariates.

    Each block takes the current backcast residual of the 24-hour AQI window
    together with covariates (station embedding, origin calendar, future
    weather).  Forecasts from the blocks are summed; backcasts are subtracted.
    Uses the identity basis for both backcast and forecast (generic N-BEATS).
    """

    def __init__(
        self,
        lookback: int,
        n_stations: int,
        n_horizons: int = 12,
        hidden: int = 128,
        n_blocks: int = 3,
        emb_dim: int = 4,
        use_weather: bool = True,
    ) -> None:
        super().__init__()
        self.use_weather = use_weather
        self.n_horizons = n_horizons
        self.station_emb = nn.Embedding(n_stations, emb_dim)
        self.fut_proj = nn.Linear(n_horizons * 6, 16) if use_weather else None
        cov_dim = emb_dim + 4 + (16 if use_weather else 0)  # station + calendar (hour/doy sin/cos) + weather
        input_dim = lookback + cov_dim
        self.blocks = nn.ModuleList(
            [NBeatsBlock(input_dim, hidden, lookback, n_horizons) for _ in range(n_blocks)]
        )

    def forward(self, past: torch.Tensor, fut: torch.Tensor, station: torch.Tensor) -> torch.Tensor:
        residual = past[:, :, 0]  # normalised AQI, oldest -> newest
        origin = past[:, -1, 1:5]  # hour_sin, hour_cos, doy_sin, doy_cos
        cov = [self.station_emb(station), origin]
        if self.use_weather:
            cov.append(torch.relu(self.fut_proj(fut.reshape(fut.shape[0], -1))))
        covariates = torch.cat(cov, dim=1)
        forecast = torch.zeros(past.shape[0], self.n_horizons, device=past.device)
        for block in self.blocks:
            backcast, block_forecast = block(torch.cat([residual, covariates], dim=1))
            residual = residual - backcast
            forecast = forecast + block_forecast
        return forecast


# ---------------------------------------------------------------------------
# Torch training / prediction
# ---------------------------------------------------------------------------
def masked_mse(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (((pred - y) * mask) ** 2).sum() / mask.sum().clamp_min(1.0)


@torch.no_grad()
def _loss_over(model: nn.Module, seq: SequenceData, indices: np.ndarray, batch_size: int = 4096) -> float:
    model.eval()
    total, count = 0.0, 0.0
    for i in range(0, len(indices), batch_size):
        past, fut, s, y, m = seq.batch_arrays(indices[i : i + batch_size])
        pred = model(torch.from_numpy(past), torch.from_numpy(fut), torch.from_numpy(s))
        y_t, m_t = torch.from_numpy(y), torch.from_numpy(m)
        total += float((((pred - y_t) * m_t) ** 2).sum())
        count += float(m_t.sum())
    return total / max(count, 1.0)


def train_torch_model(
    model: nn.Module,
    seq: SequenceData,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 1e-3,
    patience: int = 3,
    seed: int = RANDOM_STATE,
    label: str = "",
) -> tuple[nn.Module, list[dict]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.float()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(train_idx)
        total, count = 0.0, 0.0
        for i in range(0, len(perm), batch_size):
            past, fut, s, y, m = seq.batch_arrays(perm[i : i + batch_size])
            pred = model(torch.from_numpy(past), torch.from_numpy(fut), torch.from_numpy(s))
            loss = masked_mse(pred, torch.from_numpy(y), torch.from_numpy(m))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(past)
            count += len(past)
        train_loss = total / max(count, 1)
        val_loss = _loss_over(model, seq, val_idx)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        improved = val_loss < best_val - 1e-4
        if improved:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        print(
            f"    {label} epoch {epoch:2d}: train {train_loss:.4f} val {val_loss:.4f} ({time.time() - t0:.0f}s)",
            flush=True,
        )
        if bad_epochs >= patience:
            break
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_torch(
    model: nn.Module, seq: SequenceData, indices: np.ndarray, batch_size: int = 4096
) -> np.ndarray:
    """Raw-scale AQI predictions (N, 12) for global window indices."""
    model.eval()
    preds = []
    for i in range(0, len(indices), batch_size):
        past, fut, s, y, m = seq.batch_arrays(indices[i : i + batch_size])
        p = model(torch.from_numpy(past), torch.from_numpy(fut), torch.from_numpy(s)).numpy()
        preds.append(p)
    if not preds:
        return np.zeros((0, seq.n_horizons), dtype=np.float32)
    return np.concatenate(preds, axis=0) * seq.aqi_std + seq.aqi_mean
