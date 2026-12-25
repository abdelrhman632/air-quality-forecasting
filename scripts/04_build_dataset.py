"""Merge hourly observations with weather and compute AQI targets.

Output: data/processed/hourly_panel.parquet
Columns: timestamp_utc, station_id, pm25, ozone, pm25_aqi, ozone_aqi, aqi,
         main_pollutant, temperature..precip, hour, dow, month, doy, year
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.aqi import ozone_aqi, pm25_aqi  # noqa: E402
from aqf.config import DATA_PROCESSED, LOCAL_TZ, WEATHER_FEATURES  # noqa: E402


def main() -> None:
    hourly = pd.read_parquet(DATA_PROCESSED / "hourly_selected.parquet")
    weather = pd.read_parquet(DATA_PROCESSED / "weather_hourly.parquet")
    stations = pd.read_csv(DATA_PROCESSED / "stations.csv")

    hourly["timestamp_utc"] = pd.to_datetime(hourly["timestamp_utc"])
    weather["timestamp_utc"] = pd.to_datetime(weather["timestamp_utc"])

    panel = hourly.merge(weather, on=["timestamp_utc", "station_id"], how="left")
    panel = panel.sort_values(["station_id", "timestamp_utc"]).reset_index(drop=True)

    # Fill tiny weather gaps (<= 2 h) within each station so sequences stay intact.
    for col in WEATHER_FEATURES:
        panel[col] = (
            panel.groupby("station_id", group_keys=False)[col]
            .apply(lambda s: s.interpolate(limit=2, limit_area="inside").ffill(limit=2).bfill(limit=2))
        )

    # Local calendar fields (Pacific time) from the UTC timestamp.
    local = panel["timestamp_utc"].dt.tz_localize("UTC").dt.tz_convert(LOCAL_TZ)
    panel["hour"] = local.dt.hour.astype("int8")
    panel["dow"] = local.dt.dayofweek.astype("int8")
    panel["month"] = local.dt.month.astype("int8")
    panel["doy"] = local.dt.dayofyear.astype("int16")
    panel["year"] = local.dt.year.astype("int16")

    # AQI sub-indices and overall AQI.
    panel["pm25_aqi"] = pm25_aqi(panel["pm25"].to_numpy())
    panel["ozone_aqi"] = ozone_aqi(panel["ozone"].to_numpy())
    panel["aqi"] = panel[["pm25_aqi", "ozone_aqi"]].max(axis=1, skipna=True)
    pm = panel["pm25_aqi"]
    oz = panel["ozone_aqi"]
    panel["main_pollutant"] = np.where(
        pm.isna() & oz.isna(), None,
        np.where(oz.isna(), "pm25", np.where(pm.isna(), "ozone", np.where(pm >= oz, "pm25", "ozone"))),
    )

    out = DATA_PROCESSED / "hourly_panel.parquet"
    panel.to_parquet(out, index=False)
    print(f"Wrote {out.name}: {panel.shape[0]:,} rows x {panel.shape[1]} columns, {panel['station_id'].nunique()} stations")
    print("Missing fraction (selected columns):")
    print(panel[["pm25", "ozone", "pm25_aqi", "ozone_aqi", "aqi"] + WEATHER_FEATURES].isna().mean().round(4).to_string())

    ts_stations = set(stations.loc[stations["role"].isin(["timeseries", "both"]), "station_id"])
    ts = panel[panel["station_id"].isin(ts_stations)]
    print(f"\nTime-series stations: {len(ts_stations)} | rows: {len(ts):,}")
    print("AQI quantiles:", ts["aqi"].quantile([0.5, 0.9, 0.95, 0.99]).round(1).to_dict())
    print("Share of hours AQI > 100 (any pollutant):", round((ts["aqi"] > 100).mean(), 4))
    print("Share of PM2.5 AQI > 100:", round((ts["pm25_aqi"] > 100).mean(), 4))
    print("Share of ozone AQI > 100:", round((ts["ozone_aqi"] > 100).mean(), 4))
    print("\nBy year (local):")
    for year, g in ts.groupby("year"):
        print(f"  {year}: n={len(g):,}  AQI>100 share={((g['aqi'] > 100).mean()):.4f}  mean AQI={g['aqi'].mean():.1f}")


if __name__ == "__main__":
    main()
