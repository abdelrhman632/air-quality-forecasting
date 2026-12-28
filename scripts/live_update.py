"""Build the LIVE dashboard dataset (docs/data/live*.json + live heat-map PNGs).

Data sources (both free, no API key):
  * Open-Meteo Air Quality API  — hourly PM2.5 (µg/m³), ozone (µg/m³) and the
    provider's US AQI for the last two days and near-term forecast hours.
  * Open-Meteo Weather Forecast API — hourly temperature, humidity, wind speed /
    direction and precipitation (past 2 days + forecast).

Models (committed under live_models/, copied from the trained artifacts):
  * N-BEATS (PM2.5 and ozone AQI, with-weather) from step 05
  * unhealthy-air alert XGBoost classifier from step 06
  * auxiliary region ozone XGBoost models (12 horizons) + conditional DDPM from step 08
  * split-conformal quantiles (artifacts/metrics/overall_conformal_quantiles.csv)

Run locally or by the GitHub Actions workflow .github/workflows/live-update.yml.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import torch
from matplotlib import colormaps
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.alert import ALERT_FEATURES  # noqa: E402
from aqf.aqi import aqi_category, aqi_category_array, ozone_aqi, pm25_aqi  # noqa: E402
from aqf.diffusion import Diffusion, UNet, _idw_weights, generate_heatmaps  # noqa: E402
from aqf.features import WEATHER_FEATURES, feature_columns  # noqa: E402
from aqf.models import NBeatsForecaster  # noqa: E402

LIVE_DIR = ROOT / "live_models"
DOCS_DATA = ROOT / "docs" / "data"
ARTIFACTS = ROOT / "artifacts"
METRICS = ARTIFACTS / "metrics"
LOCAL_TZ = "America/Los_Angeles"
HORIZONS = list(range(1, 13))
OZONE_UGM3_TO_PPB = 24.45 / 48.0  # at 25 C, 1 atm
WX_COLS = ["temperature", "humidity", "wind_speed", "wind_u", "wind_v", "precip"]
DDPM_WX = ["temperature", "humidity", "wind_u", "wind_v"]
CITY_OVERRIDES = {"06-087-0007": "Santa Cruz"}  # kept for display consistency with stations.csv

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://api.open-meteo.com/v1/forecast"


# ---------------------------------------------------------------------------
# Open-Meteo fetching
# ---------------------------------------------------------------------------
def _coords_param(values, fmt="{:.4f}"):
    return ",".join(fmt.format(v) for v in values)


def fetch_air_quality(lats, lons, retries: int = 3) -> list[pd.DataFrame]:
    params = {
        "latitude": _coords_param(lats), "longitude": _coords_param(lons),
        "hourly": "pm2_5,ozone,us_aqi", "past_days": 2, "forecast_days": 2, "timezone": "UTC",
    }
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(AQ_URL, params=params, timeout=90)
            r.raise_for_status()
            data = r.json()
            if isinstance(data, dict):
                data = [data]
            if len(data) != len(lats):
                raise RuntimeError(f"expected {len(lats)} locations, got {len(data)}")
            frames = []
            for item in data:
                df = pd.DataFrame(item["hourly"])
                df["time"] = pd.to_datetime(df["time"])
                frames.append(df.set_index("time").sort_index())
            return frames
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo air quality request failed: {last}")


def fetch_weather(lats, lons, retries: int = 3) -> list[pd.DataFrame]:
    params = {
        "latitude": _coords_param(lats), "longitude": _coords_param(lons),
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation",
        "past_days": 2, "forecast_days": 2, "wind_speed_unit": "ms", "timezone": "UTC",
    }
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(WX_URL, params=params, timeout=90)
            r.raise_for_status()
            data = r.json()
            if isinstance(data, dict):
                data = [data]
            if len(data) != len(lats):
                raise RuntimeError(f"expected {len(lats)} locations, got {len(data)}")
            frames = []
            for item in data:
                h = pd.DataFrame(item["hourly"])
                h["time"] = pd.to_datetime(h["time"])
                ws = h["wind_speed_10m"].astype(float)
                rad = np.deg2rad(h["wind_direction_10m"].astype(float))
                out = pd.DataFrame(
                    {
                        "temperature": h["temperature_2m"].astype(float),
                        "humidity": h["relative_humidity_2m"].astype(float),
                        "wind_speed": ws,
                        "wind_u": -ws * np.sin(rad),
                        "wind_v": -ws * np.cos(rad),
                        "precip": h["precipitation"].astype(float),
                    }
                )
                out.index = h["time"].to_numpy()
                frames.append(out)
            return frames
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo weather request failed: {last}")


def _reindex_fill(df: pd.DataFrame, times: pd.DatetimeIndex) -> pd.DataFrame:
    out = df.reindex(times)
    out = out.apply(pd.to_numeric, errors="coerce")
    return out.interpolate(limit=3, limit_area="inside").ffill().bfill()


def build_station_frames(stations: pd.DataFrame, air_list, wx_list, times: pd.DatetimeIndex) -> list[pd.DataFrame]:
    frames = []
    for i in range(len(stations)):
        a = _reindex_fill(air_list[i], times)
        w = _reindex_fill(wx_list[i], times)
        df = pd.DataFrame(index=times)
        df["pm25"] = a["pm2_5"].astype(float)
        df["ozone_ppb"] = a["ozone"].astype(float) * OZONE_UGM3_TO_PPB
        df["us_aqi_provider"] = a["us_aqi"].astype(float)
        df["pm25_aqi"] = pm25_aqi(df["pm25"].to_numpy())
        df["ozone_aqi"] = ozone_aqi(df["ozone_ppb"].to_numpy())
        df["aqi"] = df[["pm25_aqi", "ozone_aqi"]].max(axis=1, skipna=True)
        for c in WX_COLS:
            df[c] = w[c].astype(float)
        frames.append(df)
    return frames


# ---------------------------------------------------------------------------
# Model inference
# ---------------------------------------------------------------------------
def predict_nbeats(pollutant: str, frames: list[pd.DataFrame], times: pd.DatetimeIndex, local: pd.DatetimeIndex) -> np.ndarray:
    """12-hour AQI sub-index predictions (n_stations, 12) from the trained N-BEATS model."""
    meta = json.loads((LIVE_DIR / f"sequence_meta_{pollutant}_with_weather.json").read_text())
    model = NBeatsForecaster(
        lookback=int(meta["lookback"]), n_stations=len(frames), n_horizons=int(meta["n_horizons"]),
        hidden=128, n_blocks=3, use_weather=True,
    )
    state = torch.load(LIVE_DIR / f"nbeats_{pollutant}_with_weather.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    aqi_mean, aqi_std = float(meta["aqi_mean"]), float(meta["aqi_std"])
    wx_mean = np.asarray(meta["wx_mean"], dtype=np.float32)
    wx_std = np.asarray(meta["wx_std"], dtype=np.float32)
    assert list(meta["weather_features"]) == WEATHER_FEATURES

    n = len(frames)
    past = np.zeros((n, 24, 11), dtype=np.float32)
    fut = np.zeros((n, 12, 6), dtype=np.float32)
    h_local = local[23].hour
    doy_local = local[23].dayofyear
    for i, fr in enumerate(frames):
        aqi = fr[f"{pollutant}_aqi"].to_numpy(dtype=np.float32)
        hist = aqi[:24]  # origin-23 .. origin
        base = aqi_mean + 0.0  # noqa: F841 (kept for readability)
        past[i, :, 0] = (hist - aqi_mean) / aqi_std
        for j in range(24):
            t = local[j]
            past[i, j, 1] = math.sin(2 * math.pi * t.hour / 24.0)
            past[i, j, 2] = math.cos(2 * math.pi * t.hour / 24.0)
            past[i, j, 3] = math.sin(2 * math.pi * t.dayofyear / 365.25)
            past[i, j, 4] = math.cos(2 * math.pi * t.dayofyear / 365.25)
        wx_hist = fr[WEATHER_FEATURES].to_numpy(dtype=np.float32)[:24]
        past[i, :, 5:] = (wx_hist - wx_mean) / wx_std
        wx_fut = fr[WEATHER_FEATURES].to_numpy(dtype=np.float32)[24:36]
        fut[i] = (wx_fut - wx_mean) / wx_std
    with torch.no_grad():
        out = model(torch.from_numpy(past), torch.from_numpy(fut), torch.arange(n, dtype=torch.long)).numpy()
    raw = out * aqi_std + aqi_mean
    return np.clip(raw, 0.0, 500.0)


def predict_alerts(frames: list[pd.DataFrame], local: pd.DatetimeIndex, model, threshold: float) -> np.ndarray:
    """Unhealthy-air alert probabilities (n_stations, 12)."""
    rows = []
    lt = local[23]
    hour, dow, month, doy = lt.hour, lt.weekday(), lt.month, lt.dayofyear
    cal = {
        "hour": hour, "dow": dow, "month": month,
        "hour_sin": math.sin(2 * math.pi * hour / 24.0), "hour_cos": math.cos(2 * math.pi * hour / 24.0),
        "doy_sin": math.sin(2 * math.pi * doy / 365.25), "doy_cos": math.cos(2 * math.pi * doy / 365.25),
    }
    for i, fr in enumerate(frames):
        pm = fr["pm25_aqi"].to_numpy(dtype=float)
        oz = fr["ozone_aqi"].to_numpy(dtype=float)
        for hi, h in enumerate(HORIZONS):
            row = {}
            for k in range(7):
                row[f"pm25_lag_{k}"] = pm[23 - k]
                row[f"ozone_lag_{k}"] = oz[23 - k]
            row["pm25_roll_mean_24"] = float(np.mean(pm[:24]))
            row["pm25_roll_std_24"] = float(np.std(pm[:24], ddof=1))
            row["ozone_roll_mean_24"] = float(np.mean(oz[:24]))
            row["ozone_roll_std_24"] = float(np.std(oz[:24], ddof=1))
            row.update(cal)
            row["station_idx"] = i
            wt = fr.iloc[24 + hi]
            row["wx_temperature"] = float(wt["temperature"])
            row["wx_humidity"] = float(wt["humidity"])
            row["wx_wind_speed"] = float(wt["wind_speed"])
            row["wx_wind_u"] = float(wt["wind_u"])
            row["wx_wind_v"] = float(wt["wind_v"])
            row["wx_precip"] = float(wt["precip"])
            row["horizon"] = h
            rows.append(row)
    X = pd.DataFrame(rows)[ALERT_FEATURES]
    probs = model.predict_proba(X.to_numpy(dtype=np.float32))[:, 1]
    return probs.reshape(len(frames), len(HORIZONS))


def predict_region_ozone(frames: list[pd.DataFrame], local: pd.DatetimeIndex, region: pd.DataFrame) -> np.ndarray:
    """Auxiliary XGBoost ozone forecasts for the 24 South Coast stations -> (12, 24)."""
    lt = local[23]
    hour, dow, month, doy = lt.hour, lt.weekday(), lt.month, lt.dayofyear
    cal = {
        "hour": hour, "dow": dow, "month": month,
        "hour_sin": math.sin(2 * math.pi * hour / 24.0), "hour_cos": math.cos(2 * math.pi * hour / 24.0),
        "doy_sin": math.sin(2 * math.pi * doy / 365.25), "doy_cos": math.cos(2 * math.pi * doy / 365.25),
    }
    feats = feature_columns(True)
    n = len(frames)
    out = np.zeros((len(HORIZONS), n), dtype=float)
    base_rows = []
    for i, fr in enumerate(frames):
        oz = fr["ozone_aqi"].to_numpy(dtype=float)
        row = {}
        for k in range(7):
            row[f"lag_{k}"] = oz[23 - k]
        row["roll_mean_24"] = float(np.mean(oz[:24]))
        row["roll_std_24"] = float(np.std(oz[:24], ddof=1))
        row.update(cal)
        row["station_idx"] = i
        base_rows.append(row)
    base = pd.DataFrame(base_rows)
    for hi, h in enumerate(HORIZONS):
        X = base.copy()
        for c in WEATHER_FEATURES:
            X[f"wx_{c}"] = [float(fr.iloc[24 + hi][c]) for fr in frames]
        model = joblib.load(LIVE_DIR / "region" / f"region_ozone_xgb_h{h}.joblib")
        out[hi] = np.clip(model.predict(X[feats]), 0.0, 500.0)
    return out


class _RegionAdapter:
    """Minimal object exposing what ``generate_heatmaps`` needs from RegionData."""


def build_ddpm_heatmaps(region: pd.DataFrame, region_preds: np.ndarray, region_frames: list[pd.DataFrame], future_local: pd.DatetimeIndex, n_samples: int = 6):
    meta = json.loads((LIVE_DIR / "diffusion_meta.json").read_text())
    assert region["station_id"].tolist() == meta["station_ids"], "region station order mismatch"
    G = int(meta["grid"])
    bbox = meta["bbox"]
    lat_centers = np.asarray(meta["lat_centers"], dtype=np.float32)
    lon_centers = np.asarray(meta["lon_centers"], dtype=np.float32)
    pr, pc = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    lat_grid = lat_centers[pr.reshape(-1)]
    lon_grid = lon_centers[pc.reshape(-1)]
    W = _idw_weights(lat_grid, lon_grid, region["lat"].to_numpy(np.float32), region["lon"].to_numpy(np.float32), bbox)

    rd = _RegionAdapter()
    rd.G = G
    rd.W_t = torch.from_numpy(W.astype(np.float32))
    rd.pixel_t = torch.from_numpy(np.asarray(meta["pixel_idx"], dtype=np.int64))
    rd.ozone_mean = float(meta["ozone_mean"])
    rd.ozone_std = float(meta["ozone_std"])
    rd.wx_mean = np.asarray(meta["wx_mean"], dtype=np.float32)
    rd.wx_std = np.asarray(meta["wx_std"], dtype=np.float32)

    payload = torch.load(LIVE_DIR / "diffusion_ddpm.pt", map_location="cpu", weights_only=True)
    model = UNet(in_ch=int(payload["in_ch"]), base=int(payload["base"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    diff = Diffusion(timesteps=int(payload["timesteps"]))

    wx_values = np.stack(
        [[[float(fr.iloc[24 + hi][c]) for c in DDPM_WX] for fr in region_frames] for hi in range(len(HORIZONS))],
        axis=0,
    ).astype(np.float32)  # (12, 24, 4)
    hours = np.array([t.hour for t in future_local], dtype=np.float32)
    samples = generate_heatmaps(
        model, diff, rd,
        station_values=np.clip(region_preds, 0, None), station_mask=np.ones_like(region_preds),
        wx_values=wx_values, hours=hours, n_samples=n_samples,
        ddim_steps=int(meta.get("ddim_steps", 25)), seed=123,
    )
    mean = np.clip(samples.mean(axis=1), 0.0, None).astype(np.float32)
    std = samples.std(axis=1).astype(np.float32)
    return mean, std


def rgba_layer(field: np.ndarray, vmax: float, cmap_name: str, alpha: float = 0.72, upscale: int = 8, feather: float = 3.0) -> Image.Image:
    """Colour-map a south-to-north grid with soft (feathered) edges so the overlay reads as a field, not a box."""
    cmap = colormaps[cmap_name]
    norm = np.clip(field / max(vmax, 1e-6), 0.0, 1.0)
    rgba = (cmap(norm) * 255).astype(np.uint8)
    g = field.shape[0]
    rr, cc = np.mgrid[0:g, 0:g]
    edge = np.minimum.reduce([rr, cc, g - 1 - rr, g - 1 - cc]).astype(np.float32)
    edge_alpha = np.clip(edge / max(feather, 1e-6), 0.0, 1.0)
    edge_alpha = edge_alpha * edge_alpha * (3.0 - 2.0 * edge_alpha)  # smoothstep
    rgba[..., 3] = (alpha * edge_alpha * 255).astype(np.uint8)
    img = Image.fromarray(rgba, mode="RGBA").transpose(Image.FLIP_TOP_BOTTOM)
    if upscale > 1:
        img = img.resize((img.width * upscale, img.height * upscale), Image.BICUBIC)
    return img


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    stations = pd.read_csv(LIVE_DIR / "stations.csv")
    stations["city"] = stations["city"].fillna("").str.strip()
    stations.loc[stations["city"] == "", "city"] = stations.loc[stations["city"] == "", "site_name"]
    for sid, city in CITY_OVERRIDES.items():
        stations.loc[stations["station_id"] == sid, "city"] = city
    all_st = stations.sort_values("station_id").reset_index(drop=True)
    ts = stations[stations["role"].isin(["timeseries", "both"])].reset_index(drop=True)
    region = stations[stations["role"].isin(["diffusion", "both"])].sort_values("station_id").reset_index(drop=True)

    print(f"Fetching Open-Meteo data for {len(all_st)} stations ...", flush=True)
    air_list = fetch_air_quality(all_st["lat"].tolist(), all_st["lon"].tolist())
    wx_list = fetch_weather(all_st["lat"].tolist(), all_st["lon"].tolist())

    now_utc = pd.Timestamp.now(tz="UTC").floor("h").tz_localize(None)
    frames_all = None
    origin = None
    for back in range(0, 8):
        cand = now_utc - pd.Timedelta(hours=back)
        times = pd.date_range(cand - pd.Timedelta(hours=23), cand + pd.Timedelta(hours=12), freq="h")
        cand_frames = build_station_frames(all_st, air_list, wx_list, times)
        ok = all(np.isfinite(fr["aqi"].to_numpy()).all() and np.isfinite(fr[WX_COLS].to_numpy()).all() for fr in cand_frames)
        if ok:
            frames_all, origin = cand_frames, cand
            break
        print(f"  data incomplete at {cand}; trying an earlier hour", flush=True)
    if frames_all is None:
        raise SystemExit("Could not find a complete data hour in the Open-Meteo series")
    times = pd.date_range(origin - pd.Timedelta(hours=23), origin + pd.Timedelta(hours=12), freq="h")
    local = times.tz_localize("UTC").tz_convert(LOCAL_TZ)
    future_local = local[24:]
    future_utc = times[24:]
    print(f"Forecast origin: {origin:%Y-%m-%d %H:%M} UTC  ({local[23]:%Y-%m-%d %H:%M %Z}); fetching finished at {datetime.now(timezone.utc):%H:%M} UTC", flush=True)

    idx_of = {sid: i for i, sid in enumerate(all_st["station_id"])}
    ts_frames = [frames_all[idx_of[sid]] for sid in ts["station_id"]]
    region_frames = [frames_all[idx_of[sid]] for sid in region["station_id"]]

    # ---- time-series models (N-BEATS with weather) ----------------------------
    preds = {
        "pm25": predict_nbeats("pm25", ts_frames, times, local),
        "ozone": predict_nbeats("ozone", ts_frames, times, local),
    }
    print("N-BEATS forecasts done:", {k: (round(float(v.min()), 1), round(float(v.max()), 1)) for k, v in preds.items()}, flush=True)

    # ---- alert classifier ------------------------------------------------------
    alert_metrics = json.loads((METRICS / "alert_metrics.json").read_text())
    alert_threshold = float(alert_metrics["threshold"])
    alert_model = joblib.load(LIVE_DIR / "alert_xgb.joblib")
    alert_probs = predict_alerts(ts_frames, local, alert_model, alert_threshold)
    print(f"Alert probabilities done (max {alert_probs.max():.3f})", flush=True)

    # ---- conformal quantiles & historical metadata ----------------------------
    quant_df = pd.read_csv(METRICS / "overall_conformal_quantiles.csv")
    quant_df = quant_df[quant_df["model"] == "nbeats:with_weather"]
    quant = {(int(r.horizon), float(r.level)): (float(r.q_low), float(r.q_high)) for r in quant_df.itertuples()}
    hist = json.loads((ARTIFACTS / "forecasts.json").read_text())

    # ---- station entries -------------------------------------------------------
    hours_utc = [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in future_utc]
    hours_local = [t.isoformat() for t in future_local]
    hour_labels = [f"{(t.hour % 12) or 12} {t.strftime('%p')}" for t in future_local]
    origin_local = local[23].isoformat()

    entries = []
    for i, row in ts.reset_index(drop=True).iterrows():
        fr = ts_frames[i]
        pm, oz = preds["pm25"][i], preds["ozone"][i]
        overall = np.maximum(pm, oz)
        main = np.where(pm >= oz, "pm25", "ozone")
        probs = alert_probs[i]
        intervals = {}
        for level in (0.5, 0.8, 0.9):
            lo, hi = [], []
            for hi_idx, h in enumerate(HORIZONS):
                ql, qh = quant[(h, level)]
                lo.append(round(max(0.0, float(overall[hi_idx] + ql)), 1))
                hi.append(round(min(500.0, float(overall[hi_idx] + qh)), 1))
            intervals[str(level)] = {"low": lo, "high": hi}
        best_start = int(np.argmin([overall[j : j + 3].mean() for j in range(10)]))
        peak_idx = int(np.argmax(overall))
        obs_pm = float(fr["pm25"].iloc[23])
        obs_oz = float(fr["ozone_ppb"].iloc[23])
        obs_pm_aqi = float(fr["pm25_aqi"].iloc[23])
        obs_oz_aqi = float(fr["ozone_aqi"].iloc[23])
        proxy_aqi = max(obs_pm_aqi, obs_oz_aqi)
        provider_aqi = float(fr["us_aqi_provider"].iloc[23])
        obs_aqi = provider_aqi if math.isfinite(provider_aqi) else proxy_aqi
        obs_main = "pm25" if obs_pm_aqi >= obs_oz_aqi else "ozone"
        entries.append(
            {
                "station_id": row["station_id"],
                "site_name": row["site_name"],
                "city": row["city"],
                "county": row["county"],
                "display_name": row.get("display_name", row["site_name"]),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "observed": {
                    "pm25": round(obs_pm, 2),
                    "ozone": round(obs_oz, 1),
                    "pm25_aqi": round(obs_pm_aqi, 1),
                    "ozone_aqi": round(obs_oz_aqi, 1),
                    "aqi": round(obs_aqi, 1),
                    "main_pollutant": obs_main,
                    "category": aqi_category(obs_aqi),
                },
                "forecast": {
                    "pm25_aqi": [round(float(v), 1) for v in pm],
                    "ozone_aqi": [round(float(v), 1) for v in oz],
                    "aqi": [round(float(v), 1) for v in overall],
                    "aqi_category": [str(c) for c in aqi_category_array(overall)],
                    "main_pollutant": [str(m) for m in main],
                    "intervals": intervals,
                    "alert_probability": [round(float(p), 4) for p in probs],
                    "alert_any": bool(np.max(probs) >= alert_threshold),
                    "alert_max_prob": round(float(np.max(probs)), 4),
                    "alert_hours": [hour_labels[j] for j in range(len(HORIZONS)) if probs[j] >= alert_threshold],
                    "peak": {
                        "index": peak_idx, "hour_label": hour_labels[peak_idx], "hour_utc": hours_utc[peak_idx],
                        "aqi": round(float(overall[peak_idx]), 1), "category": aqi_category(float(overall[peak_idx])),
                    },
                    "cleanest_window": {
                        "start_index": best_start, "end_index": best_start + 2,
                        "start_utc": hours_utc[best_start], "end_utc": hours_utc[best_start + 2],
                        "start_label": hour_labels[best_start], "end_label": hour_labels[best_start + 2],
                        "mean_aqi": round(float(overall[best_start : best_start + 3].mean()), 1),
                        "category": aqi_category(float(overall[best_start : best_start + 3].mean())),
                    },
                },
            }
        )

    # ---- region ozone predictions + DDPM heat maps ----------------------------
    print("Region ozone + DDPM live heat maps ...", flush=True)
    region_preds = predict_region_ozone(region_frames, local, region)
    mean, std = build_ddpm_heatmaps(region, region_preds, region_frames, future_local, n_samples=6)
    vmax_mean = 90.0
    vmax_std = max(6.0, float(std.max()))
    for h_idx in range(12):
        rgba_layer(mean[h_idx], vmax_mean, "turbo").save(DOCS_DATA / f"live_heatmap_mean_h{h_idx + 1:02d}.png")
        rgba_layer(std[h_idx], vmax_std, "magma").save(DOCS_DATA / f"live_heatmap_std_h{h_idx + 1:02d}.png")

    # ---- write JSON ------------------------------------------------------------
    live_meta = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "origin_utc": origin.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "origin_local": origin_local,
        "horizons": HORIZONS,
        "hours_utc": hours_utc,
        "hours_local": hours_local,
        "hour_labels": hour_labels,
        "is_live": True,
        "selected_model": {
            "model": "nbeats", "weather": "with_weather", "rank_sum": 2, "mae_mean_across_pollutants": 7.884,
            "ranking": hist["selected_model"].get("ranking", []),
        },
        "alert": {
            "definition": f"P(overall AQI > 100 at hour t+h) >= threshold",
            "threshold": alert_threshold, "model": alert_metrics["model"],
        },
        "cleanest_window_definition": "3 consecutive forecast hours with the lowest mean predicted overall AQI",
        "interval_definition": "split-conformal intervals calibrated on 2024 residuals, evaluated on 2025",
        "overall_test_metrics": hist["overall_test_metrics"],
        "pollutants": hist["pollutants"],
        "live": {
            "provider": "Open-Meteo (Air Quality API / CAMS + Weather Forecast API)",
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "observed_source": "Open-Meteo Air Quality hourly US AQI (PM2.5 + ozone + other pollutants); refreshed in your browser on page load",
            "note": "Live conditions are from Open-Meteo's CAMS-based air-quality model; the 12-hour forecast is generated by the project's own N-BEATS model from those live inputs and Open-Meteo weather forecasts. Values can differ from IQAir / official EPA NowCast because of different providers, monitors and AQI averaging definitions.",
        },
        "data_note": "LIVE forecast updated by GitHub Actions (hourly). Live observations/weather: Open-Meteo. Model: N-BEATS (with weather) trained on 2022-2023 EPA AirData + NASA POWER data.",
        "diffusion": {
            "region": "South Coast Air Basin (Los Angeles / Orange / Riverside / San Bernardino urban box)",
            "pollutant": "ozone", "grid": [int(mean.shape[1]), int(mean.shape[2])],
            "bbox": {"lat_min": 33.55, "lat_max": 34.45, "lon_min": -118.75, "lon_max": -116.75},
            "n_samples": 6, "file": "live_heatmaps.json", "image_prefix": "live_heatmap",
        },
        "stations": entries,
    }
    (DOCS_DATA / "live.json").write_text(json.dumps(live_meta, indent=1))

    hm_meta = {
        "bbox": [33.55, 34.45, -118.75, -116.75],
        "hours_utc": hours_utc,
        "hour_labels": hour_labels,
        "station_lat": [float(v) for v in region["lat"]],
        "station_lon": [float(v) for v in region["lon"]],
        "station_names": [str(v) for v in region["site_name"]],
        "station_forecasts": region_preds.T.round(1).tolist(),  # (24 stations, 12 hours)
        "mean_vmax": vmax_mean,
        "std_vmax": round(vmax_std, 2),
        "image_prefix": "live_heatmap",
    }
    (DOCS_DATA / "live_heatmaps.json").write_text(json.dumps(hm_meta))

    n_alert = sum(1 for e in entries if e["forecast"]["alert_any"])
    print(f"Wrote live.json ({len(entries)} stations, {n_alert} stations with alert) + live_heatmaps.json + 24 PNG layers.")
    print("Live forecast sample:", [(e["city"], round(e["forecast"]["aqi"][0], 1), round(e["forecast"]["peak"]["aqi"], 1)) for e in entries[:5]])


if __name__ == "__main__":
    main()
