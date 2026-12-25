"""Conditional denoising diffusion model (DDPM) for spatial ozone fields.

Region : South Coast Air Basin ozone monitoring network (24 stations).
Grid   : 32 x 32 regular lat/lon grid over DIFFUSION_BBOX.
Target : hourly ozone AQI field obtained by IDW interpolation of all reporting
         stations on the grid.
Conditioning channels (9): sparse station ozone values, availability mask, the
         IDW field of the available station values (the station forecast placed
         on the grid), IDW weather grids (temperature, humidity, wind u, wind v)
         and local hour sine / cosine.  A small U-Net predicts the diffusion
         noise; DDIM sampling generates fields (multiple samples give spatial
         uncertainty).  Giving the model the IDW prior lets it learn a spatial
         refinement instead of having to learn interpolation from scratch.

Residual parameterisation: diffusion is run on the residual ``x0 - IDW(kept
stations)`` and the IDW prior is added back during sampling.  The model
therefore learns weather-/context-driven corrections on top of the station
interpolation instead of re-learning spatial interpolation from scratch.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DATA_PROCESSED, DIFFUSION_BBOX, DIFFUSION_GRID

G = DIFFUSION_GRID
WX_VARS = ["temperature", "humidity", "wind_u", "wind_v"]
N_WX = len(WX_VARS)
N_COND = 2 + 1 + N_WX + 2  # station value, mask, IDW prior, 4 weather channels, hour sin/cos -> 9
HOLDOUT_STATIONS = ["06-037-0113", "06-037-2005", "06-071-2002", "06-065-0016"]


# ---------------------------------------------------------------------------
# Region data
# ---------------------------------------------------------------------------
@dataclass
class RegionData:
    station_ids: list[str]
    G: int
    T: int
    bbox: dict
    station_lat: np.ndarray
    station_lon: np.ndarray
    row: np.ndarray
    col: np.ndarray
    pixel_idx: np.ndarray
    pixel_row: np.ndarray
    pixel_col: np.ndarray
    W: np.ndarray                 # (G*G, n_s) IDW weights
    lat_centers: np.ndarray
    lon_centers: np.ndarray
    ozone_raw: np.ndarray         # (n_s, T) float32, NaN where missing
    ozone_norm: np.ndarray        # (n_s, T) float32, 0 where missing
    ozone_mask: np.ndarray        # (n_s, T) float32
    wx_norm: np.ndarray           # (T, n_s, N_WX) float32
    hour_sin: np.ndarray
    hour_cos: np.ndarray
    hour: np.ndarray              # local hour of day (T,)
    year: np.ndarray              # (T,)
    timestamps: np.ndarray        # datetime64 (T,)
    ozone_mean: float
    ozone_std: float
    wx_mean: np.ndarray
    wx_std: np.ndarray


def _idw_weights(rd_lat, rd_lon, station_lat, station_lon, bbox):
    lat0 = 0.5 * (bbox["lat_min"] + bbox["lat_max"])
    lon0 = 0.5 * (bbox["lon_min"] + bbox["lon_max"])
    kx = 111.32 * math.cos(math.radians(lat0))
    ky = 110.57
    sx = (station_lon - lon0) * kx
    sy = (station_lat - lat0) * ky
    gx = (rd_lon - lon0) * kx
    gy = (rd_lat - lat0) * ky
    # flattened grid cell centres (row = lat index, col = lon index)
    dx = gx.reshape(-1, 1) - sx[None, :]
    dy = gy.reshape(-1, 1) - sy[None, :]
    d2 = dx**2 + dy**2
    w = 1.0 / (d2 + 1e-6)
    return (w / w.sum(axis=1, keepdims=True)).astype(np.float32)


def build_region_data(panel: pd.DataFrame | None = None) -> RegionData:
    """Assemble arrays for the 24 South Coast ozone stations from the hourly panel."""
    if panel is None:
        panel = pd.read_parquet(DATA_PROCESSED / "hourly_panel.parquet")
        panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"])
    stations = pd.read_csv(DATA_PROCESSED / "stations.csv")
    region = stations[stations["role"].isin(["diffusion", "both"])].sort_values("station_id").reset_index(drop=True)
    station_ids = region["station_id"].tolist()
    sub = panel[panel["station_id"].isin(station_ids)].copy()
    times = np.sort(sub["timestamp_utc"].unique())
    T = len(times)
    t_index = pd.DatetimeIndex(times)

    def _wide(col: str) -> np.ndarray:
        w = sub.pivot(index="timestamp_utc", columns="station_id", values=col)
        return w.reindex(index=t_index, columns=station_ids).to_numpy(dtype=np.float32)

    ozone_raw = _wide("ozone_aqi")                                # (T, n_s)
    ozone_raw = ozone_raw.T.copy()                                # (n_s, T)
    wx = np.stack([_wide(v) for v in WX_VARS], axis=-1)          # (T, n_s, 4)

    meta_t = sub.drop_duplicates("timestamp_utc").set_index("timestamp_utc").reindex(t_index)
    year = meta_t["year"].to_numpy(dtype=np.int16)
    hour = meta_t["hour"].to_numpy(dtype=np.int16)
    doy = meta_t["doy"].to_numpy(dtype=np.float32)

    train_years = np.isin(year, [2022, 2023])
    ozone_mean = float(np.nanmean(ozone_raw[:, train_years]))
    ozone_std = float(np.nanstd(ozone_raw[:, train_years]))
    wx_train = wx[train_years].reshape(-1, N_WX)
    wx_mean = np.nanmean(wx_train, axis=0).astype(np.float32)
    wx_std = np.nanstd(wx_train, axis=0).astype(np.float32)
    wx_std[wx_std == 0] = 1.0

    ozone_mask = (~np.isnan(ozone_raw)).astype(np.float32)
    ozone_norm = np.where(np.isnan(ozone_raw), 0.0, (ozone_raw - ozone_mean) / ozone_std).astype(np.float32)
    wx_norm = np.nan_to_num((wx - wx_mean) / wx_std, nan=0.0).astype(np.float32)

    bbox = dict(DIFFUSION_BBOX)
    lat_centers = np.linspace(bbox["lat_min"], bbox["lat_max"], G, dtype=np.float32)
    lon_centers = np.linspace(bbox["lon_min"], bbox["lon_max"], G, dtype=np.float32)
    pixel_row, pixel_col = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    pixel_row = pixel_row.reshape(-1)
    pixel_col = pixel_col.reshape(-1)
    lat_grid = lat_centers[pixel_row]
    lon_grid = lon_centers[pixel_col]

    s_lat = region["lat"].to_numpy(dtype=np.float32)
    s_lon = region["lon"].to_numpy(dtype=np.float32)
    row = np.rint((s_lat - bbox["lat_min"]) / (bbox["lat_max"] - bbox["lat_min"]) * (G - 1)).astype(int)
    col = np.rint((s_lon - bbox["lon_min"]) / (bbox["lon_max"] - bbox["lon_min"]) * (G - 1)).astype(int)
    pixel_idx = row * G + col
    if len(set(pixel_idx.tolist())) != len(pixel_idx):
        raise ValueError("Two stations map to the same grid pixel; adjust grid or bbox")
    W = _idw_weights(lat_grid, lon_grid, s_lat, s_lon, bbox)

    rd = RegionData(
        station_ids=station_ids, G=G, T=T, bbox=bbox,
        station_lat=s_lat, station_lon=s_lon, row=row, col=col,
        pixel_idx=pixel_idx.astype(np.int64), pixel_row=pixel_row, pixel_col=pixel_col,
        W=W, lat_centers=lat_centers, lon_centers=lon_centers,
        ozone_raw=ozone_raw, ozone_norm=ozone_norm, ozone_mask=ozone_mask, wx_norm=wx_norm,
        hour_sin=np.sin(2 * math.pi * hour / 24.0).astype(np.float32),
        hour_cos=np.cos(2 * math.pi * hour / 24.0).astype(np.float32),
        hour=hour.astype(np.int16), year=year, timestamps=times,
        ozone_mean=ozone_mean, ozone_std=ozone_std, wx_mean=wx_mean, wx_std=wx_std,
    )
    # Torch views (shared memory) for fast batch construction.
    rd.W_t = torch.from_numpy(rd.W)
    rd.pixel_t = torch.from_numpy(rd.pixel_idx)
    rd.ozone_norm_t = torch.from_numpy(rd.ozone_norm)
    rd.ozone_mask_t = torch.from_numpy(rd.ozone_mask)
    rd.wx_norm_t = torch.from_numpy(rd.wx_norm)
    rd.hour_sin_t = torch.from_numpy(rd.hour_sin)
    rd.hour_cos_t = torch.from_numpy(rd.hour_cos)
    return rd


# ---------------------------------------------------------------------------
# Batch construction
# ---------------------------------------------------------------------------
def idw_target_field(rd: RegionData, vals_norm, obs_mask) -> torch.Tensor:
    """IDW field of normalised station values from observed stations -> (B, 1, G, G)."""
    num = torch.einsum("gn,bn->bg", rd.W_t, vals_norm * obs_mask)
    den = torch.einsum("gn,bn->bg", rd.W_t, obs_mask).clamp_min(1e-6)
    return (num / den).reshape(-1, 1, rd.G, rd.G)


def condition_tensors(rd: RegionData, vals_norm, keep, wx_norm, h_sin, h_cos) -> torch.Tensor:
    """Assemble the 9 conditioning channels -> (B, 9, G, G)."""
    B = keep.shape[0]
    val_grid = torch.zeros(B, rd.G * rd.G)
    val_grid.scatter_add_(1, rd.pixel_t.unsqueeze(0).expand(B, -1), vals_norm * keep)
    mask_grid = torch.zeros(B, rd.G * rd.G)
    mask_grid.scatter_add_(1, rd.pixel_t.unsqueeze(0).expand(B, -1), keep)
    prior_grid = idw_target_field(rd, vals_norm, keep).reshape(B, rd.G * rd.G)
    wx_grid = torch.einsum("gn,bnc->bcg", rd.W_t, wx_norm)       # (B, 4, G*G)
    hs = h_sin.view(B, 1, 1).expand(B, 1, rd.G * rd.G)
    hc = h_cos.view(B, 1, 1).expand(B, 1, rd.G * rd.G)
    cond = torch.cat(
        [val_grid.unsqueeze(1), mask_grid.unsqueeze(1), prior_grid.unsqueeze(1), wx_grid, hs, hc], dim=1
    )
    return cond.reshape(B, N_COND, rd.G, rd.G)


def training_batch(rd: RegionData, t_idx, rng: np.random.Generator, drop_prob: float = 0.25):
    """Training (cond, residual x0) pair with a random subset of stations hidden.

    The diffusion target is the residual between the full-station IDW field and
    the IDW prior computed from the kept (visible) stations.
    """
    t = torch.as_tensor(np.asarray(t_idx), dtype=torch.long)
    obs = rd.ozone_mask_t[:, t].T.contiguous()      # (B, n_s)
    vals = rd.ozone_norm_t[:, t].T.contiguous()
    keep = obs * torch.as_tensor((rng.random(tuple(obs.shape)) >= drop_prob), dtype=torch.float32)
    low = keep.sum(dim=1) < 8
    if bool(low.any()):
        keep[low] = obs[low]
    cond = condition_tensors(rd, vals, keep, rd.wx_norm_t[t], rd.hour_sin_t[t], rd.hour_cos_t[t])
    x0 = idw_target_field(rd, vals, obs)
    prior = idw_target_field(rd, vals, keep)
    return cond, x0 - prior


def eval_batch(rd: RegionData, t_idx, holdout_idx: np.ndarray):
    """Conditioning with fixed stations hidden + raw truth for them + IDW baseline."""
    t = torch.as_tensor(np.asarray(t_idx), dtype=torch.long)
    obs = rd.ozone_mask_t[:, t].T.contiguous()
    vals = rd.ozone_norm_t[:, t].T.contiguous()
    keep = obs.clone()
    keep[:, holdout_idx] = 0.0
    cond = condition_tensors(rd, vals, keep, rd.wx_norm_t[t], rd.hour_sin_t[t], rd.hour_cos_t[t])
    truth = rd.ozone_raw[np.ix_(holdout_idx, np.asarray(t_idx))].T.astype(np.float32)  # (B, n_hold)
    pix = rd.pixel_idx[holdout_idx]
    raw_vals = torch.nan_to_num(
        torch.from_numpy(np.ascontiguousarray(rd.ozone_raw[:, np.asarray(t_idx)].T, dtype=np.float32)), nan=0.0
    )
    num = torch.einsum("gn,bn->bg", rd.W_t, raw_vals * keep)
    den = torch.einsum("gn,bn->bg", rd.W_t, keep).clamp_min(1e-6)
    idw_at_hold = (num / den)[:, pix]                               # (B, n_hold)
    return cond, truth, idw_at_hold.numpy(), obs.numpy()


def demo_batch(rd: RegionData, station_values, station_mask, wx_values, hours):
    """Conditioning for arbitrary station values / weather (used for forecasts).

    station_values: (B, n_s) raw ozone AQI (NaN where unavailable)
    station_mask  : (B, n_s) 0/1
    wx_values     : (B, n_s, 4) raw weather
    hours         : (B,) local hour of day (0..23)
    """
    vals = np.nan_to_num(np.asarray(station_values, dtype=np.float32))
    vals_norm = (vals - rd.ozone_mean) / rd.ozone_std
    keep = np.asarray(station_mask, dtype=np.float32)
    wx_norm = ((np.asarray(wx_values, dtype=np.float32) - rd.wx_mean) / rd.wx_std).astype(np.float32)
    hours = np.asarray(hours, dtype=np.float32)
    vals_t = torch.from_numpy(vals_norm * keep)
    keep_t = torch.from_numpy(keep)
    wx_t = torch.from_numpy(wx_norm)
    hs = torch.from_numpy(np.sin(2 * math.pi * hours / 24.0).astype(np.float32))
    hc = torch.from_numpy(np.cos(2 * math.pi * hours / 24.0).astype(np.float32))
    return condition_tensors(rd, vals_t, keep_t, wx_t, hs, hc)


# ---------------------------------------------------------------------------
# Diffusion schedule, U-Net and sampling
# ---------------------------------------------------------------------------
class Diffusion:
    """Linear-variance DDPM schedule with an x0/eps DDIM sampler."""

    def __init__(self, timesteps: int = 200) -> None:
        self.T = timesteps
        betas = torch.linspace(1e-4, 0.02, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        self.betas = betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ac = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        return torch.sqrt(ac) * x0 + torch.sqrt(1.0 - ac) * noise

    def loss(self, model: nn.Module, x0: torch.Tensor, cond: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        B = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.T, (B,))
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        return F.mse_loss(model(x_t, t, cond), noise)

    @torch.no_grad()
    def ddim_sample(
        self, model: nn.Module, cond: torch.Tensor, n_samples: int = 1, steps: int = 25,
        generator: torch.Generator | None = None, clip: tuple[float, float] = (-3.0, 3.0),
    ) -> torch.Tensor:
        """Generate fields for each conditioning row -> (B_cond, n_samples, G, G) normalised.

        Diffusion runs on the residual field; the IDW prior (conditioning channel 2)
        is added back to the sampled residual.
        """
        model.eval()
        Bc, _, g, _ = cond.shape
        B = Bc * n_samples
        cond_rep = cond.repeat_interleave(n_samples, dim=0)
        x = torch.randn((B, 1, g, g), generator=generator)
        ts = torch.linspace(self.T - 1, 0, steps).round().long().unique_consecutive()
        for i, t_val in enumerate(ts):
            t_batch = torch.full((B,), int(t_val), dtype=torch.long)
            eps = model(x, t_batch, cond_rep)
            ac_t = self.alphas_cumprod[int(t_val)]
            x0 = (x - torch.sqrt(1.0 - ac_t) * eps) / torch.sqrt(ac_t)
            x0 = x0.clamp(clip[0], clip[1])
            if i == len(ts) - 1:
                x = x0
                break
            ac_next = self.alphas_cumprod[int(ts[i + 1])]
            x = torch.sqrt(ac_next) * x0 + torch.sqrt(1.0 - ac_next) * eps
        prior = cond_rep[:, 2:3, :, :]
        return (x + prior).view(Bc, n_samples, g, g)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Small U-Net denoiser for 32x32 fields conditioned on the N_COND channels."""

    def __init__(self, in_ch: int = N_COND, base: int = 32, time_dim: int = 64) -> None:
        super().__init__()
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(time_dim), nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim)
        )
        self.conv_in = nn.Conv2d(in_ch + 1, base, 3, padding=1)
        self.down1 = ResBlock(base, base, time_dim)
        self.pool1 = nn.Conv2d(base, base, 3, stride=2, padding=1)
        self.down2 = ResBlock(base, base * 2, time_dim)
        self.pool2 = nn.Conv2d(base * 2, base * 2, 3, stride=2, padding=1)
        self.mid1 = ResBlock(base * 2, base * 2, time_dim)
        self.mid2 = ResBlock(base * 2, base * 2, time_dim)
        self.up2 = nn.ConvTranspose2d(base * 2, base * 2, 2, stride=2)
        self.dec2 = ResBlock(base * 4, base * 2, time_dim)
        self.up1 = nn.ConvTranspose2d(base * 2, base * 2, 2, stride=2)
        self.dec1 = ResBlock(base * 3, base, time_dim)
        self.norm_out = nn.GroupNorm(8, base)
        self.conv_out = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(t)
        h0 = self.conv_in(torch.cat([x, cond], dim=1))
        d1 = self.down1(h0, te)
        d2 = self.down2(self.pool1(d1), te)
        m = self.mid2(self.mid1(self.pool2(d2), te), te)
        u2 = self.dec2(torch.cat([self.up2(m), d2], dim=1), te)
        u1 = self.dec1(torch.cat([self.up1(u2), d1], dim=1), te)
        return self.conv_out(F.silu(self.norm_out(u1)))


# ---------------------------------------------------------------------------
# Training / inference helpers
# ---------------------------------------------------------------------------
def train_ddpm(
    rd: RegionData,
    steps: int = 2400,
    batch_size: int = 32,
    lr: float = 2e-4,
    timesteps: int = 200,
    base: int = 32,
    seed: int = 42,
    log_every: int = 100,
    val_every: int = 400,
) -> tuple[UNet, Diffusion, list[dict]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = UNet(in_ch=N_COND, base=base)
    diff = Diffusion(timesteps=timesteps)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_hours = np.flatnonzero(np.isin(rd.year, [2022, 2023, 2024]))
    val_rng = np.random.default_rng(123)
    val_hours = val_rng.choice(np.flatnonzero(rd.year == 2025), size=256, replace=False)
    val_cond, val_x0 = training_batch(rd, val_hours, np.random.default_rng(7), drop_prob=0.25)
    val_t_fixed = torch.randint(0, timesteps, (256,), generator=torch.Generator().manual_seed(11))
    val_noise = torch.randn(val_x0.shape, generator=torch.Generator().manual_seed(12))

    history: list[dict] = []
    running = 0.0
    t0 = time.time()
    for step in range(1, steps + 1):
        t_idx = rng.choice(train_hours, size=batch_size, replace=False)
        cond, x0 = training_batch(rd, t_idx, rng, drop_prob=0.25)
        t = torch.randint(0, timesteps, (batch_size,))
        noise = torch.randn_like(x0)
        x_t = diff.q_sample(x0, t, noise)
        eps = model(x_t, t, cond)
        loss = F.mse_loss(eps, noise)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += float(loss.item())
        if step % log_every == 0:
            avg = running / log_every
            running = 0.0
            print(
                f"  ddpm step {step:5d}/{steps} loss {avg:.4f} ({time.time() - t0:.0f}s, {step / (time.time() - t0):.1f} step/s)",
                flush=True,
            )
        if step % val_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                x_tv = diff.q_sample(val_x0, val_t_fixed, val_noise)
                val_loss = float(F.mse_loss(model(x_tv, val_t_fixed, val_cond), val_noise).item())
            history.append({"step": step, "val_loss": val_loss})
            print(f"    val loss {val_loss:.4f}", flush=True)
    return model, diff, history


def save_diffusion(model: UNet, rd: RegionData, path: Path, timesteps: int, base: int, ddim_steps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_ch": N_COND,
            "base": base,
            "timesteps": timesteps,
            "ddim_steps": ddim_steps,
        },
        path,
    )
    meta = {
        "station_ids": rd.station_ids,
        "grid": rd.G,
        "bbox": {k: float(v) for k, v in rd.bbox.items()},
        "pixel_idx": rd.pixel_idx.tolist(),
        "row": rd.row.tolist(),
        "col": rd.col.tolist(),
        "holdout_stations": HOLDOUT_STATIONS,
        "ozone_mean": rd.ozone_mean,
        "ozone_std": rd.ozone_std,
        "wx_vars": WX_VARS,
        "wx_mean": rd.wx_mean.tolist(),
        "wx_std": rd.wx_std.tolist(),
        "lat_centers": rd.lat_centers.tolist(),
        "lon_centers": rd.lon_centers.tolist(),
        "timesteps": timesteps,
        "base": base,
        "ddim_steps": ddim_steps,
        "n_cond": N_COND,
    }
    with open(path.with_name("diffusion_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)


def load_diffusion(path: Path) -> tuple[UNet, Diffusion, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = UNet(in_ch=payload["in_ch"], base=payload["base"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    diff = Diffusion(timesteps=payload["timesteps"])
    meta = json.loads(path.with_name("diffusion_meta.json").read_text())
    return model, diff, meta


@torch.no_grad()
def generate_heatmaps(
    model: UNet,
    diff: Diffusion,
    rd: RegionData,
    station_values: np.ndarray,
    station_mask: np.ndarray,
    wx_values: np.ndarray,
    hours: np.ndarray,
    n_samples: int = 6,
    ddim_steps: int = 25,
    seed: int = 123,
    batch_size: int = 12,
) -> np.ndarray:
    """Generate fields for forecast hours.

    Returns array (n_hours, n_samples, G, G) in raw ozone AQI units.
    """
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    outs = []
    n = station_values.shape[0]
    for i in range(0, n, batch_size):
        cond = demo_batch(
            rd, station_values[i : i + batch_size], station_mask[i : i + batch_size],
            wx_values[i : i + batch_size], hours[i : i + batch_size],
        )
        samples_norm = diff.ddim_sample(model, cond, n_samples=n_samples, steps=ddim_steps, generator=gen)
        outs.append(samples_norm.numpy() * rd.ozone_std + rd.ozone_mean)
    return np.concatenate(outs, axis=0)
