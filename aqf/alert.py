"""Unhealthy-air alert classifier.

Predicts whether the overall AQI at a future hour (t + h, h = 1..12) will
exceed the unhealthy-for-sensitive-groups threshold (AQI > 100).  Inputs are
the combined PM2.5 + ozone history, calendar terms, station and weather at
the target hour plus the horizon.  One pooled XGBoost classifier is trained
on 2022-2023, its probability threshold is tuned on 2024 and evaluated on 2025.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ALERT_AQI, HORIZONS, WEATHER_FEATURES
from .features import (
    CALENDAR_COLS,
    LAG_COLS,
    ROLL_COLS,
    WX_COLS,
    build_origin_base,
    station_index_map,
)

ALERT_FEATURES = (
    [f"pm25_{c}" for c in LAG_COLS + ROLL_COLS]
    + [f"ozone_{c}" for c in LAG_COLS + ROLL_COLS]
    + CALENDAR_COLS
    + ["station_idx"]
    + WX_COLS
    + ["horizon"]
)


def alert_origin_base(panel: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Per station-origin frame with both pollutants' lag/rolling features."""
    station_ids = stations["station_id"].tolist()
    smap = station_index_map(stations)
    b_pm = build_origin_base(panel, "pm25", station_ids, smap)
    b_oz = build_origin_base(panel, "ozone", station_ids, smap)
    colls = LAG_COLS + ROLL_COLS
    out = b_pm[["station_id", "timestamp_utc"] + CALENDAR_COLS + ["station_idx", "year"]].copy()
    for c in colls:
        out[f"pm25_{c}"] = b_pm[c].to_numpy()
        out[f"ozone_{c}"] = b_oz[c].to_numpy()
    return out


def alert_horizon_frame(panel: pd.DataFrame, base: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Attach overall AQI target and weather at t + horizon for one horizon."""
    cols = ["station_id", "timestamp_utc"]
    tgt = panel[cols + ["aqi"]].copy()
    tgt["target_aqi"] = tgt.groupby("station_id")["aqi"].shift(-horizon)
    wx = panel[cols + WEATHER_FEATURES].copy()
    for c in WEATHER_FEATURES:
        wx[f"wx_{c}"] = wx.groupby("station_id")[c].shift(-horizon)
    out = base.merge(tgt[cols + ["target_aqi"]], on=cols, how="left").merge(
        wx[cols + WX_COLS], on=cols, how="left"
    )
    out["horizon"] = np.int8(horizon)
    out["alert"] = (out["target_aqi"] > ALERT_AQI).astype(np.float32)
    return out


def build_alert_split(
    panel: pd.DataFrame,
    base: pd.DataFrame,
    years: list[int],
    horizons=HORIZONS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack all horizons for the given origin years.

    Returns X (float32), y (0/1 float32), origin_key (int64) where origin_key
    identifies station + origin timestamp (for event-level aggregation).
    """
    xs, ys, keys = [], [], []
    for horizon in horizons:
        fr = alert_horizon_frame(panel, base, horizon)
        ok = fr[ALERT_FEATURES + ["target_aqi"]].notna().all(axis=1) & fr["year"].isin(years)
        sub = fr.loc[ok]
        if len(sub) == 0:
            continue
        xs.append(sub[ALERT_FEATURES].to_numpy(dtype=np.float32))
        ys.append(sub["alert"].to_numpy(dtype=np.float32))
        # unique origin key = station_idx * 100000 + hour-slot index within 4y grid
        t_index = sub["timestamp_utc"].astype("int64").to_numpy() // 3_600_000_000_000
        keys.append((sub["station_idx"].to_numpy(dtype=np.int64) * 10_000_000 + t_index).astype(np.int64))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(keys)


ALERT_BASE_FEATURES = [c for c in ALERT_FEATURES if c not in WX_COLS and c != "horizon"]


def alert_origin_rows(
    panel: pd.DataFrame, origin_row: pd.Series, future_wx: dict[int, pd.DataFrame]
) -> pd.DataFrame:
    """Feature rows across all 12 horizons for one station-origin (inference helper).

    ``origin_row`` is a row from ``alert_origin_base`` (single station + timestamp);
    ``future_wx`` maps horizon -> weather DataFrame (index=station_id, columns=WEATHER_FEATURES).
    """
    sid = origin_row["station_id"]
    rows = []
    for horizon in HORIZONS:
        row = origin_row[ALERT_BASE_FEATURES].to_dict()
        w = future_wx[horizon].loc[sid]
        for c in WEATHER_FEATURES:
            row[f"wx_{c}"] = float(w[c])
        row["horizon"] = horizon
        rows.append(row)
    return pd.DataFrame(rows)[ALERT_FEATURES]
