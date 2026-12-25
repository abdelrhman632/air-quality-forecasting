"""Feature engineering for hourly AQI forecasting.

Two views of the same hourly panel are produced:

* Tabular (direct multi-horizon) frames: one row per station-origin, features
  from the last 7 hours, 24-hour rolling statistics, calendar fields, station
  index and (optionally) weather at the target hour ``t + h``.
* Sequence windows for the neural models: 24-hour look-back of normalised AQI,
  calendar terms and weather (optionally) plus the next 12 hours of weather.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    ALERT_AQI,
    DATA_PROCESSED,
    HORIZONS,
    LOCAL_TZ,
    WEATHER_FEATURES,
)

LAGS = 7
ROLL_WINDOW = 24
LOOKBACK = 24
N_HORIZONS = len(HORIZONS)  # 12
INTERP_LIMIT = 6

LAG_COLS = [f"lag_{i}" for i in range(LAGS)]
ROLL_COLS = ["roll_mean_24", "roll_std_24"]
CALENDAR_COLS = ["hour", "dow", "month", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
WX_COLS = [f"wx_{c}" for c in WEATHER_FEATURES]
FEATURES_NO_WX = LAG_COLS + ROLL_COLS + CALENDAR_COLS + ["station_idx"]
FEATURES_WX = FEATURES_NO_WX + WX_COLS


def feature_columns(include_weather: bool) -> list[str]:
    return list(FEATURES_WX if include_weather else FEATURES_NO_WX)


def load_panel() -> pd.DataFrame:
    panel = pd.read_parquet(DATA_PROCESSED / "hourly_panel.parquet")
    panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"])
    return panel


def load_stations() -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / "stations.csv")


def timeseries_stations() -> pd.DataFrame:
    st = load_stations()
    return st[st["role"].isin(["timeseries", "both"])].reset_index(drop=True)


def station_index_map(stations: pd.DataFrame) -> dict[str, int]:
    return {sid: i for i, sid in enumerate(stations["station_id"])}


# ---------------------------------------------------------------------------
# Tabular (direct per-horizon) features
# ---------------------------------------------------------------------------
def build_origin_base(
    panel: pd.DataFrame,
    pollutant: str,
    station_ids: list[str],
    station_idx: dict[str, int],
) -> pd.DataFrame:
    """Origin-time features for every hour of every time-series station."""
    target = f"{pollutant}_aqi"
    frames = []
    for sid in station_ids:
        g = panel[panel["station_id"] == sid].sort_values("timestamp_utc").reset_index(drop=True)
        y = g[target].astype(float)
        s = y.interpolate(limit=INTERP_LIMIT, limit_area="inside")
        f = pd.DataFrame({"station_id": sid, "timestamp_utc": g["timestamp_utc"], "y_origin": y})
        for i, col in enumerate(LAG_COLS):
            f[col] = s.shift(i)
        f["roll_mean_24"] = s.rolling(ROLL_WINDOW, min_periods=18).mean()
        f["roll_std_24"] = s.rolling(ROLL_WINDOW, min_periods=18).std()
        f["hour"] = g["hour"].to_numpy()
        f["dow"] = g["dow"].to_numpy()
        f["month"] = g["month"].to_numpy()
        f["hour_sin"] = np.sin(2 * np.pi * g["hour"].to_numpy() / 24.0)
        f["hour_cos"] = np.cos(2 * np.pi * g["hour"].to_numpy() / 24.0)
        f["doy_sin"] = np.sin(2 * np.pi * g["doy"].to_numpy() / 365.25)
        f["doy_cos"] = np.cos(2 * np.pi * g["doy"].to_numpy() / 365.25)
        f["station_idx"] = station_idx[sid]
        f["year"] = g["year"].to_numpy()
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def build_horizon_frame(
    panel: pd.DataFrame,
    base: pd.DataFrame,
    pollutant: str,
    horizon: int,
) -> pd.DataFrame:
    """Attach the target AQI at ``t + horizon`` and weather at ``t + horizon``."""
    target = f"{pollutant}_aqi"
    cols = ["station_id", "timestamp_utc"]
    sh = panel[cols + [target] + WEATHER_FEATURES].copy()
    shifted = sh.groupby("station_id", sort=False)[[target] + WEATHER_FEATURES].shift(-horizon)
    shifted.columns = ["target"] + WX_COLS
    sh = pd.concat([sh[cols], shifted], axis=1)
    out = base.merge(sh, on=cols, how="left", validate="one_to_one")
    out["horizon"] = horizon
    return out


def model_frame(
    panel: pd.DataFrame,
    base: pd.DataFrame,
    pollutant: str,
    horizon: int,
    include_weather: bool,
) -> pd.DataFrame:
    """Complete (NaN-free) supervised rows for one horizon."""
    cols = feature_columns(include_weather)
    df = build_horizon_frame(panel, base, pollutant, horizon)
    keep = list(dict.fromkeys(cols + ["target", "hour", "year", "horizon", "station_id", "timestamp_utc", "y_origin"]))
    df = df[keep].dropna(subset=cols + ["target"]).reset_index(drop=True)
    return df


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """Split label from the local calendar year of the forecast origin."""
    from .config import CALIB_YEARS, TEST_YEARS, TRAIN_YEARS

    split = np.full(len(df), "other", dtype=object)
    split[np.isin(df["year"].to_numpy(), TRAIN_YEARS)] = "train"
    split[np.isin(df["year"].to_numpy(), CALIB_YEARS)] = "calib"
    split[np.isin(df["year"].to_numpy(), TEST_YEARS)] = "test"
    df = df.copy()
    df["split"] = split
    return df


# ---------------------------------------------------------------------------
# Sequence windows for LSTM / N-BEATS
# ---------------------------------------------------------------------------
@dataclass
class SequenceData:
    station_ids: list[str]
    T: int
    n_s: int
    lookback: int
    n_horizons: int
    include_weather: bool
    past: np.ndarray        # (n_s, T, C) float32, normalised; AQI NaN -> 0
    fut_wx: np.ndarray | None  # (n_s, T, 6) float32 normalised weather
    y_raw: np.ndarray       # (n_s, T) float32 raw target AQI (NaN where missing)
    y_norm: np.ndarray      # (n_s, T) float32 normalised target (0 where missing)
    y_mask: np.ndarray      # (n_s, T) float32 1 where target observed
    valid: np.ndarray       # (n_s, T) bool, complete 24h history + 12h future inside range
    year: np.ndarray        # (T,) int16 local year of origin
    month: np.ndarray       # (T,) int8 local month of origin
    timestamps: np.ndarray  # (T,) datetime64[ns] UTC origin timestamps
    aqi_mean: float
    aqi_std: float
    wx_mean: np.ndarray
    wx_std: np.ndarray
    weather_features: list[str]

    def __post_init__(self) -> None:
        self._offsets = np.arange(-self.lookback + 1, 1)
        self._horizon_offsets = np.arange(1, self.n_horizons + 1)

    def batch_arrays(self, indices):
        """Return numpy arrays for a batch of global indices (s * T + t)."""
        idx = np.asarray(indices, dtype=np.int64)
        s = idx // self.T
        t = idx % self.T
        past = self.past[s[:, None], t[:, None] + self._offsets[None, :]]          # (B, L, C)
        y = self.y_norm[s[:, None], t[:, None] + self._horizon_offsets[None, :]]   # (B, H)
        mask = self.y_mask[s[:, None], t[:, None] + self._horizon_offsets[None, :]]
        if self.fut_wx is not None:
            fut = self.fut_wx[s[:, None], t[:, None] + self._horizon_offsets[None, :]]
        else:
            fut = np.zeros((len(idx), self.n_horizons, 0), dtype=np.float32)
        return past.astype(np.float32), fut.astype(np.float32), s.astype(np.int64), y.astype(np.float32), mask.astype(np.float32)


def _pivot(panel: pd.DataFrame, station_ids: list[str], column: str) -> np.ndarray:
    wide = panel.pivot(index="station_id", columns="timestamp_utc", values=column)
    return wide.reindex(station_ids).to_numpy(dtype=np.float32)


def build_sequence_data(
    panel: pd.DataFrame,
    pollutant: str,
    station_ids: list[str],
    include_weather: bool = True,
) -> SequenceData:
    """Build compact full-grid arrays from which neural windows are sliced."""
    from .config import TRAIN_YEARS

    sub = panel[panel["station_id"].isin(station_ids)]
    target = f"{pollutant}_aqi"
    y_raw = _pivot(sub, station_ids, target)                      # (n_s, T)
    years = sub.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")["year"].to_numpy()
    months = sub.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")["month"].to_numpy()
    hours = sub.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")["hour"].to_numpy()
    doys = sub.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")["doy"].to_numpy()
    n_s, T = y_raw.shape

    # Target normalisation statistics from training years only.
    train_mask = np.isin(years, TRAIN_YEARS)
    train_vals = y_raw[:, train_mask]
    aqi_mean = float(np.nanmean(train_vals))
    aqi_std = float(np.nanstd(train_vals))

    # Interpolate tiny AQI gaps for the model input channel.
    s_df = pd.DataFrame(y_raw).interpolate(limit=INTERP_LIMIT, limit_area="inside", axis=1)
    s = s_df.to_numpy(dtype=np.float32)

    # Weather channels.
    wx_raw = np.stack([_pivot(sub, station_ids, c) for c in WEATHER_FEATURES], axis=-1)  # (n_s, T, 6)
    wx_train = wx_raw[:, train_mask, :].reshape(-1, len(WEATHER_FEATURES))
    wx_mean = np.nanmean(wx_train, axis=0).astype(np.float32)
    wx_std = np.nanstd(wx_train, axis=0).astype(np.float32)
    wx_std[wx_std == 0] = 1.0
    wx_norm = ((wx_raw - wx_mean) / wx_std).astype(np.float32)
    wx_norm = np.nan_to_num(wx_norm, nan=0.0)

    # Past channels: AQI, calendar, optional past weather.
    aqi_channel = np.where(np.isnan(s), 0.0, (s - aqi_mean) / aqi_std).astype(np.float32)
    hour_sin = np.sin(2 * np.pi * hours / 24.0).astype(np.float32)
    hour_cos = np.cos(2 * np.pi * hours / 24.0).astype(np.float32)
    doy_sin = np.sin(2 * np.pi * doys / 365.25).astype(np.float32)
    doy_cos = np.cos(2 * np.pi * doys / 365.25).astype(np.float32)
    cal = np.stack([np.broadcast_to(c, (n_s, T)) for c in (hour_sin, hour_cos, doy_sin, doy_cos)], axis=-1)
    channels = [aqi_channel[..., None], cal]
    if include_weather:
        channels.append(wx_norm)
    past = np.concatenate(channels, axis=-1).astype(np.float32)

    # Valid origin: complete 24h history (interpolated series) and 12h future in range.
    win = np.lib.stride_tricks.sliding_window_view(s, LOOKBACK, axis=1)  # (n_s, T-L+1, L)
    hist_ok = np.all(~np.isnan(win), axis=-1)                             # (n_s, T-L+1)
    valid = np.zeros((n_s, T), dtype=bool)
    t_start = LOOKBACK - 1
    t_end = T - N_HORIZONS  # origins with t + 12 <= T - 1
    valid[:, t_start:t_end] = hist_ok[:, : t_end - t_start]

    y_mask = (~np.isnan(y_raw)).astype(np.float32)
    y_norm = np.where(np.isnan(y_raw), 0.0, (y_raw - aqi_mean) / aqi_std).astype(np.float32)

    grid_times = np.sort(sub["timestamp_utc"].unique())

    return SequenceData(
        station_ids=list(station_ids),
        T=T,
        n_s=n_s,
        lookback=LOOKBACK,
        n_horizons=N_HORIZONS,
        include_weather=include_weather,
        past=past,
        fut_wx=wx_norm if include_weather else None,
        y_raw=y_raw,
        y_norm=y_norm,
        y_mask=y_mask,
        valid=valid,
        year=years.astype(np.int16),
        month=months.astype(np.int8),
        timestamps=grid_times,
        aqi_mean=aqi_mean,
        aqi_std=aqi_std,
        wx_mean=wx_mean,
        wx_std=wx_std,
        weather_features=list(WEATHER_FEATURES),
    )


def sequence_indices(
    seq: SequenceData,
    years: list[int],
    min_targets: int = 1,
    stride: int = 1,
    months: list[int] | None = None,
    exclude_months: list[int] | None = None,
) -> np.ndarray:
    """Global indices (s * T + t) of valid origins for the selected years."""
    t_ok = np.isin(seq.year, years)
    if months is not None:
        t_ok &= np.isin(seq.month, months)
    if exclude_months is not None:
        t_ok &= ~np.isin(seq.month, exclude_months)
    t_idx = np.flatnonzero(t_ok & seq.valid.any(axis=0))
    if len(t_idx) == 0:
        return np.array([], dtype=np.int64)
    # target observation count over t+1..t+H
    csum = np.concatenate(
        [np.zeros((seq.n_s, 1), dtype=np.float64), np.cumsum(seq.y_mask, axis=1, dtype=np.float64)], axis=1
    )  # (n_s, T+1)
    h = seq.n_horizons
    # y_mask index t+h sits at cumsum position (t+h)+1 -> sum_{h=1..H} = csum[t+H+1] - csum[t+1]
    obs = csum[:, t_idx + h + 1] - csum[:, t_idx + 1]  # (n_s, n_t)
    s_idx, tt_pos = np.nonzero(seq.valid[:, t_idx] & (obs >= min_targets))
    selected_t = t_idx[tt_pos]
    keep = (selected_t % stride) == 0
    return (s_idx[keep] * seq.T + selected_t[keep]).astype(np.int64)
