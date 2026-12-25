"""Download hourly NASA POWER weather for every selected station (2022-2025)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.config import DATA_PROCESSED  # noqa: E402
from aqf.data import download_weather_for_stations  # noqa: E402


def main() -> None:
    stations = pd.read_csv(DATA_PROCESSED / "stations.csv").set_index("station_id")
    print(f"Fetching NASA POWER hourly weather for {len(stations)} stations ...", flush=True)
    weather = download_weather_for_stations(
        stations, out_path=DATA_PROCESSED / "weather_hourly.parquet"
    )
    print(f"Wrote weather_hourly.parquet: {len(weather):,} rows, {weather['station_id'].nunique()} stations")
    print(weather["timestamp_utc"].min(), "->", weather["timestamp_utc"].max())
    print("Missing values per column:")
    print(weather.drop(columns=["timestamp_utc", "station_id"]).isna().mean().round(4).to_string())


if __name__ == "__main__":
    main()
