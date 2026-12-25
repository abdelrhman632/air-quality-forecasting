"""Forecast assembly for the demo interface.

Uses the selected time-series model (from step 05), the alert classifier
(step 06) and the conditional DDPM (step 08) to produce:
  * 12-hour forecasts for PM2.5 and ozone at the 15 time-series stations
  * split-conformal intervals for the overall AQI (calibrated on 2024 residuals)
  * alert probabilities per hour, main pollutant, cleanest 3-hour window
  * DDPM heat maps of South Coast ozone for the next 12 hours
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .alert import ALERT_FEATURES, alert_origin_base
from .aqi import aqi_category, aqi_category_array
from .config import (
    ALERT_AQI,
    ARTIFACTS,
    CALIB_YEARS,
    CONFORMAL_LEVELS,
    DATA_PROCESSED,
    HORIZONS,
    LOCAL_TZ,
    MODELS_DIR,
    POLLUTANTS,
    TEST_YEARS,
    WEATHER_FEATURES,
)
from .diffusion import WX_VARS, build_region_data, generate_heatmaps, load_diffusion
from .features import (
    add_split,
    build_origin_base,
    build_sequence_data,
    feature_columns,
    model_frame,
    sequence_indices,
    station_index_map,
)
from .models import LSTMForecaster, NBeatsForecaster, fit_xgb, predict_torch

TABULAR_MODELS = ["linear_regression", "random_forest", "xgboost"]
NEURAL_MODELS = ["lstm", "nbeats"]
WEATHER_COLS = [f"wx_{c}" for c in WEATHER_FEATURES]
METRICS_DIR = ARTIFACTS / "metrics"
FIG_DIR = ARTIFACTS / "figures"


# ---------------------------------------------------------------------------
# Model selection / loading
# ---------------------------------------------------------------------------
def select_best_model() -> dict:
    """Pick the learned model (+weather setting) with the best average rank on test MAE."""
    summ = pd.read_csv(METRICS_DIR / "model_summary.csv")
    learned = summ[summ["weather"].isin(["with_weather", "without_weather"])].copy()
    learned["rank"] = learned.groupby("pollutant")["mae_mean"].rank(method="min")
    agg = (
        learned.groupby(["model", "weather"], as_index=False)
        .agg(rank_sum=("rank", "sum"), mae_mean_across_pollutants=("mae_mean", "mean"))
        .sort_values(["rank_sum", "mae_mean_across_pollutants"])
        .reset_index(drop=True)
    )
    best = agg.iloc[0]
    ranking = []
    for rec in agg.round(3).to_dict(orient="records"):
        ranking.append(
            {
                "model": str(rec["model"]),
                "weather": str(rec["weather"]),
                "rank_sum": int(rec["rank_sum"]),
                "mae_mean_across_pollutants": float(rec["mae_mean_across_pollutants"]),
            }
        )
    return {
        "model": str(best["model"]),
        "weather": str(best["weather"]),
        "rank_sum": int(best["rank_sum"]),
        "mae_mean_across_pollutants": float(round(best["mae_mean_across_pollutants"], 3)),
        "ranking": ranking,
    }


def _tabular_path(model: str, pollutant: str, weather: str, horizon: int) -> Path:
    return MODELS_DIR / "tabular" / f"{model}_{pollutant}_{weather}_h{horizon}.joblib"


def load_neural_model(model_name: str, seq, pollutant: str, weather: str):
    if model_name == "lstm":
        model = LSTMForecaster(
            input_size=seq.past.shape[2], n_stations=seq.n_s, n_horizons=seq.n_horizons,
            hidden=48, use_weather=seq.include_weather,
        )
    elif model_name == "nbeats":
        model = NBeatsForecaster(
            lookback=seq.lookback, n_stations=seq.n_s, n_horizons=seq.n_horizons,
            hidden=128, n_blocks=3, use_weather=seq.include_weather,
        )
    else:
        raise ValueError(model_name)
    state = torch.load(
        MODELS_DIR / "sequence" / f"{model_name}_{pollutant}_{weather}.pt",
        map_location="cpu", weights_only=True,
    )
    model.load_state_dict(state)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Future weather helper
# ---------------------------------------------------------------------------
def future_weather(station_ids, origin_ts, horizons=HORIZONS) -> dict[int, pd.DataFrame]:
    """Hourly weather at origin + h for each horizon -> {h: DataFrame(index=station_id)}."""
    weather = pd.read_parquet(DATA_PROCESSED / "weather_hourly.parquet")
    weather["timestamp_utc"] = pd.to_datetime(weather["timestamp_utc"])
    origin_ts = pd.Timestamp(origin_ts)
    times = [origin_ts + pd.Timedelta(hours=h) for h in horizons]
    sub = weather[weather["station_id"].isin(station_ids) & weather["timestamp_utc"].isin(times)]
    out = {}
    for h, ts in zip(horizons, times):
        part = sub[sub["timestamp_utc"] == ts].set_index("station_id")
        out[h] = part.reindex(station_ids)[WEATHER_FEATURES]
    return out


# ---------------------------------------------------------------------------
# Predictions for calibration/test splits (for overall-AQI intervals)
# ---------------------------------------------------------------------------
def _observed_overall(panel: pd.DataFrame) -> pd.DataFrame:
    aq = panel[["station_id", "timestamp_utc", "aqi"]].copy()
    parts = []
    for h in HORIZONS:
        sub = aq.copy()
        sub["y_overall"] = sub.groupby("station_id")["aqi"].shift(-h)
        sub["horizon"] = h
        parts.append(sub[["station_id", "timestamp_utc", "horizon", "y_overall"]])
    return pd.concat(parts, ignore_index=True)


def _overall_frame(pred_pm: pd.DataFrame, pred_oz: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    df = pred_pm.rename(columns={"pred": "pred_pm25"}).merge(
        pred_oz.rename(columns={"pred": "pred_ozone"}),
        on=["station_id", "timestamp_utc", "horizon"], how="inner",
    )
    obs = _observed_overall(panel)
    df = df.merge(obs, on=["station_id", "timestamp_utc", "horizon"], how="left").dropna(subset=["y_overall"])
    df["pred_overall"] = df[["pred_pm25", "pred_ozone"]].max(axis=1)
    return df.reset_index(drop=True)


def tabular_predictions_for_split(model_name, weather, pollutant, panel, stations, split, base=None):
    include_weather = weather == "with_weather"
    station_ids = stations["station_id"].tolist()
    if base is None:
        base = build_origin_base(panel, pollutant, station_ids, station_index_map(stations))
    feats = feature_columns(include_weather)
    frames = []
    for h in HORIZONS:
        frame = add_split(model_frame(panel, base, pollutant, h, include_weather))
        sub = frame[frame["split"] == split]
        model = joblib.load(_tabular_path(model_name, pollutant, weather, h))
        pred = model.predict(sub[feats])
        frames.append(
            pd.DataFrame(
                {
                    "station_id": sub["station_id"].to_numpy(),
                    "timestamp_utc": sub["timestamp_utc"].to_numpy(),
                    "horizon": h,
                    "pred": np.asarray(pred, dtype=np.float64),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def neural_predictions_for_split(model_name, weather, pollutant, seq, split):
    years = CALIB_YEARS if split == "calib" else TEST_YEARS
    idx = sequence_indices(seq, years, min_targets=1, stride=1)
    model = load_neural_model(model_name, seq, pollutant, weather)
    pred = predict_torch(model, seq, idx)
    s = idx // seq.T
    t = idx % seq.T
    ids = np.asarray(seq.station_ids, dtype=object)[s]
    ts = seq.timestamps[t]
    frames = [
        pd.DataFrame(
            {
                "station_id": ids,
                "timestamp_utc": ts,
                "horizon": h,
                "pred": pred[:, hi].astype(np.float64),
            }
        )
        for hi, h in enumerate(HORIZONS)
    ]
    return pd.concat(frames, ignore_index=True)


def conformal_overall(cal_df: pd.DataFrame, test_df: pd.DataFrame, model_label: str):
    """Conformal quantiles from 2024 overall-AQI residuals and 2025 coverage/width."""
    quant = {}
    rows = []
    metric_rows = []
    for h in HORIZONS:
        c = cal_df[cal_df["horizon"] == h]
        t = test_df[test_df["horizon"] == h]
        r_cal = (c["y_overall"] - c["pred_overall"]).to_numpy()
        r_test = (t["y_overall"] - t["pred_overall"]).to_numpy()
        err = t["pred_overall"].to_numpy() - t["y_overall"].to_numpy()
        metric_rows.append(
            {
                "horizon": h,
                "n_test": int(len(err)),
                "mae": round(float(np.mean(np.abs(err))), 4),
                "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
            }
        )
        for level in CONFORMAL_LEVELS:
            alpha = 1.0 - level
            q_lo = float(np.quantile(r_cal, alpha / 2.0))
            q_hi = float(np.quantile(r_cal, 1.0 - alpha / 2.0))
            coverage = float(np.mean((r_test >= q_lo) & (r_test <= q_hi)))
            quant[(h, level)] = (q_lo, q_hi)
            rows.append(
                {
                    "model": model_label,
                    "horizon": h,
                    "level": level,
                    "q_low": round(q_lo, 4),
                    "q_high": round(q_hi, 4),
                    "coverage": round(coverage, 4),
                    "mean_width": round(q_hi - q_lo, 4),
                    "n_test": int(len(r_test)),
                }
            )
    return quant, rows, metric_rows


# ---------------------------------------------------------------------------
# Origin-time forecasts
# ---------------------------------------------------------------------------
def tabular_origin_features(base, stations, include_weather, origin_ts, future_wx):
    rows = base[base["timestamp_utc"] == pd.Timestamp(origin_ts)].set_index("station_id")
    rows = rows.reindex(stations["station_id"])
    feats = feature_columns(include_weather)
    out = {}
    for h in HORIZONS:
        X = rows.copy()
        if include_weather:
            w = future_wx[h].reindex(stations["station_id"])
            for c in WEATHER_FEATURES:
                X[f"wx_{c}"] = w[c].to_numpy()
        out[h] = X[feats]
    return out


def pollute_predictions_at_origin(model_name, weather, pollutant, panel, stations, origin_ts, future_wx, base=None):
    """12-hour pollutant AQI sub-index predictions at origin -> (n_stations, 12)."""
    station_ids = stations["station_id"].tolist()
    n = len(station_ids)
    include_weather = weather == "with_weather"
    preds = np.zeros((n, len(HORIZONS)), dtype=np.float64)
    if model_name in TABULAR_MODELS:
        if base is None:
            base = build_origin_base(panel, pollutant, station_ids, station_index_map(stations))
        Xs = tabular_origin_features(base, stations, include_weather, origin_ts, future_wx)
        for hi, h in enumerate(HORIZONS):
            model = joblib.load(_tabular_path(model_name, pollutant, weather, h))
            preds[:, hi] = model.predict(Xs[h])
        return preds

    # Sequence models: slice the last 24h window ending at the final grid hour.
    seq = build_sequence_data(panel, pollutant, station_ids, include_weather=include_weather)
    model = load_neural_model(model_name, seq, pollutant, weather)
    T, L = seq.T, seq.lookback
    past = seq.past[:, T - L : T, :].astype(np.float32)
    if include_weather:
        fut_raw = np.stack(
            [future_wx[h].reindex(station_ids)[WEATHER_FEATURES].to_numpy(dtype=np.float32) for h in HORIZONS],
            axis=1,
        )  # (n, 12, 6)
        fut = ((fut_raw - seq.wx_mean) / seq.wx_std).astype(np.float32)
    else:
        fut = np.zeros((n, len(HORIZONS), 0), dtype=np.float32)
    with torch.no_grad():
        out = model(
            torch.from_numpy(past), torch.from_numpy(fut), torch.arange(n, dtype=torch.long)
        ).numpy()
    return (out * seq.aqi_std + seq.aqi_mean).astype(np.float64)


def alert_probabilities_at_origin(panel, stations, origin_ts, future_wx, alert_model, base_alert=None):
    station_ids = stations["station_id"].tolist()
    if base_alert is None:
        base_alert = alert_origin_base(panel, stations)
    rows = base_alert[base_alert["timestamp_utc"] == pd.Timestamp(origin_ts)].set_index("station_id")
    rows = rows.reindex(station_ids)
    base_cols = [c for c in ALERT_FEATURES if c not in WEATHER_COLS and c != "horizon"]
    probs = np.zeros((len(station_ids), len(HORIZONS)), dtype=np.float64)
    for hi, h in enumerate(HORIZONS):
        X = rows[base_cols].copy()
        w = future_wx[h].reindex(station_ids)
        for c in WEATHER_FEATURES:
            X[f"wx_{c}"] = w[c].to_numpy()
        X["horizon"] = h
        probs[:, hi] = alert_model.predict_proba(X[ALERT_FEATURES])[:, 1]
    return probs


def _best_window(values: np.ndarray, length: int = 3) -> int:
    means = [float(np.mean(values[i : i + length])) for i in range(len(values) - length + 1)]
    return int(np.argmin(means))


def _hour_label(ts_utc: pd.Timestamp) -> str:
    """'3 PM' style label in local time (portable across platforms)."""
    local = ts_utc.tz_localize("UTC").tz_convert(LOCAL_TZ)
    return f"{(local.hour % 12) or 12} {local.strftime('%p')}"


def build_station_entries(
    panel, stations, preds, alert_probs, origin_ts, quant, alert_threshold
) -> list[dict]:
    station_ids = stations["station_id"].tolist()
    obs = panel[panel["timestamp_utc"] == pd.Timestamp(origin_ts)].set_index("station_id").reindex(station_ids)
    future_ts = [pd.Timestamp(origin_ts) + pd.Timedelta(hours=h) for h in HORIZONS]
    hours_utc = [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in future_ts]
    hours_local = [t.tz_localize("UTC").tz_convert(LOCAL_TZ).isoformat() for t in future_ts]
    hour_labels = [_hour_label(t) for t in future_ts]

    entries = []
    for i, row in stations.reset_index(drop=True).iterrows():
        sid = row["station_id"]
        pm = preds["pm25"][i]
        oz = preds["ozone"][i]
        overall = np.maximum(pm, oz)
        main = np.where(pm >= oz, "pm25", "ozone")
        probs = alert_probs[i]
        start = _best_window(overall, 3)
        intervals = {}
        for level in CONFORMAL_LEVELS:
            lo, hi = [], []
            for hi_idx, h in enumerate(HORIZONS):
                ql, qh = quant[(h, level)]
                lo.append(round(max(0.0, float(overall[hi_idx] + ql)), 1))
                hi.append(round(min(500.0, float(overall[hi_idx] + qh)), 1))
            intervals[str(level)] = {"low": lo, "high": hi}
        peak_idx = int(np.argmax(overall))
        entry = {
            "station_id": sid,
            "site_name": row["site_name"],
            "city": row["city"],
            "county": row["county"],
            "display_name": row["display_name"],
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "observed": {
                "pm25": None if pd.isna(obs.loc[sid, "pm25"]) else round(float(obs.loc[sid, "pm25"]), 2),
                "ozone": None if pd.isna(obs.loc[sid, "ozone"]) else round(float(obs.loc[sid, "ozone"]), 1),
                "pm25_aqi": None if pd.isna(obs.loc[sid, "pm25_aqi"]) else round(float(obs.loc[sid, "pm25_aqi"]), 1),
                "ozone_aqi": None if pd.isna(obs.loc[sid, "ozone_aqi"]) else round(float(obs.loc[sid, "ozone_aqi"]), 1),
                "aqi": None if pd.isna(obs.loc[sid, "aqi"]) else round(float(obs.loc[sid, "aqi"]), 1),
                "main_pollutant": None if pd.isna(obs.loc[sid, "main_pollutant"]) else str(obs.loc[sid, "main_pollutant"]),
                "category": aqi_category(None if pd.isna(obs.loc[sid, "aqi"]) else float(obs.loc[sid, "aqi"])),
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
                    "index": peak_idx,
                    "hour_label": hour_labels[peak_idx],
                    "hour_utc": hours_utc[peak_idx],
                    "aqi": round(float(overall[peak_idx]), 1),
                    "category": aqi_category(float(overall[peak_idx])),
                },
                "cleanest_window": {
                    "start_index": start,
                    "end_index": start + 2,
                    "start_utc": hours_utc[start],
                    "end_utc": hours_utc[start + 2],
                    "start_label": hour_labels[start],
                    "end_label": hour_labels[start + 2],
                    "mean_aqi": round(float(np.mean(overall[start : start + 3])), 1),
                    "category": aqi_category(float(np.mean(overall[start : start + 3]))),
                },
            },
        }
        entries.append(entry)
    return entries, hours_utc, hours_local, hour_labels


# ---------------------------------------------------------------------------
# Region ozone forecasts + diffusion heat maps
# ---------------------------------------------------------------------------
def train_region_ozone_models(panel: pd.DataFrame, region_stations: pd.DataFrame):
    """Auxiliary XGBoost per horizon for the 24 diffusion-region ozone stations."""
    out_dir = MODELS_DIR / "region"
    out_dir.mkdir(parents=True, exist_ok=True)
    region = region_stations.sort_values("station_id").reset_index(drop=True)
    ids = region["station_id"].tolist()
    rmap = {sid: i for i, sid in enumerate(ids)}
    base = build_origin_base(panel, "ozone", ids, rmap)
    feats = feature_columns(True)
    for h in HORIZONS:
        t0 = time.time()
        frame = add_split(model_frame(panel, base, "ozone", h, True))
        tr = frame[frame["split"] == "train"]
        model = fit_xgb(tr, tr["target"].to_numpy(dtype=np.float64), feats)
        joblib.dump(model, out_dir / f"region_ozone_xgb_h{h}.joblib")
        print(f"  region ozone xgb h={h} trained ({time.time() - t0:.1f}s)", flush=True)
    return base, region


def build_region_heatmaps(panel, stations, origin_ts, n_samples: int = 6, seed: int = 123) -> dict:
    """Predict region-station ozone and generate DDPM fields for the 12 forecast hours."""
    region = stations[stations["role"].isin(["diffusion", "both"])].sort_values("station_id").reset_index(drop=True)
    ids = region["station_id"].tolist()
    base, region = train_region_ozone_models(panel, region)
    fut_wx = future_weather(ids, origin_ts)

    # Station-level ozone forecasts from the auxiliary region models.
    Xs = tabular_origin_features(base, region, True, origin_ts, fut_wx)
    station_forecasts = np.zeros((len(HORIZONS), len(ids)), dtype=np.float64)
    for hi, h in enumerate(HORIZONS):
        model = joblib.load(MODELS_DIR / "region" / f"region_ozone_xgb_h{h}.joblib")
        station_forecasts[hi] = np.clip(model.predict(Xs[h]), 0.0, 500.0)

    # Raw weather for the diffusion conditioning grids.
    wx_values = np.stack(
        [fut_wx[h].reindex(ids)[WX_VARS].to_numpy(dtype=np.float32) for h in HORIZONS], axis=0
    )  # (12, 24, 4)
    future_ts = [pd.Timestamp(origin_ts) + pd.Timedelta(hours=h) for h in HORIZONS]
    local_hours = np.array(
        [t.tz_localize("UTC").tz_convert(LOCAL_TZ).hour for t in future_ts], dtype=np.float32
    )

    rd = build_region_data(panel)
    assert rd.station_ids == ids, "region station order mismatch"
    model, diff, meta = load_diffusion(MODELS_DIR / "diffusion_ddpm.pt")
    ddim_steps = int(meta.get("ddim_steps", 25))
    print("  sampling DDPM heat maps ...", flush=True)
    samples = generate_heatmaps(
        model, diff, rd,
        station_values=station_forecasts,
        station_mask=np.ones_like(station_forecasts),
        wx_values=wx_values,
        hours=local_hours,
        n_samples=n_samples,
        ddim_steps=ddim_steps,
        seed=seed,
    )  # (12, n_samples, G, G) raw AQI
    mean = np.clip(samples.mean(axis=1), 0.0, None).astype(np.float32)
    std = samples.std(axis=1).astype(np.float32)

    obs = panel[(panel["timestamp_utc"] == pd.Timestamp(origin_ts)) & (panel["station_id"].isin(ids))]
    obs = obs.set_index("station_id").reindex(ids)
    hours_utc = [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in future_ts]
    return {
        "mean": mean,
        "std": std,
        "hours_utc": np.array(hours_utc),
        "station_ids": np.array(ids),
        "station_forecasts": station_forecasts.astype(np.float32),
        "station_obs_origin": obs["ozone_aqi"].to_numpy(dtype=np.float32),
        "station_lat": region["lat"].to_numpy(dtype=np.float32),
        "station_lon": region["lon"].to_numpy(dtype=np.float32),
        "station_names": np.array(region["site_name"].tolist()),
        "lat_centers": rd.lat_centers.astype(np.float32),
        "lon_centers": rd.lon_centers.astype(np.float32),
        "bbox": np.array(
            [rd.bbox["lat_min"], rd.bbox["lat_max"], rd.bbox["lon_min"], rd.bbox["lon_max"]], dtype=np.float32
        ),
        "samples": samples.astype(np.float32),
        "local_hours": local_hours,
    }
