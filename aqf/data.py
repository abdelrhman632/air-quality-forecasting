"""Data preparation helpers: EPA AirData hourly observations + NASA POWER weather.

Pipeline
--------
1. ``load_ca_hourly`` streams the national EPA hourly zips, keeps California
   rows for PM2.5 (88101) and ozone (44201), converts ozone ppm -> ppb, clips
   negative instrument noise at zero and averages multiple POCs per site-hour.
2. ``select_stations`` picks well-covered monitoring stations for the
   time-series models and the South Coast (Los Angeles area) diffusion grid.
3. ``download_weather_for_stations`` fetches hourly NASA POWER reanalysis data
   for every selected station.
"""
from __future__ import annotations

import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import (
    DATA_PROCESSED,
    EPA_RAW_DIR,
    POLLUTANTS,
    WEATHER_FEATURES,
    WEATHER_PARAMS,
    WEATHER_RAW_DIR,
    YEARS,
)

STATE_CODE = "06"  # California
HOURS_PER_YEAR = 8760
TOTAL_HOURS = len(YEARS) * HOURS_PER_YEAR  # 2022-2025 includes one leap year -> exact count below

EPA_HOURLY_COLUMNS = [
    "State Code", "County Code", "Site Num", "Parameter Code", "POC",
    "Latitude", "Longitude", "Date GMT", "Time GMT", "Sample Measurement",
    "Units of Measure", "Qualifier", "State Name", "County Name",
]
METADATA_COLUMNS = [
    "State Code", "County Code", "Site Num", "Latitude", "Longitude",
    "Local Site Name", "Address", "State Name", "County Name", "City Name",
    "CBSA Name",
]

POWER_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
WEATHER_START = f"{YEARS[0]}0101"
# One extra UTC day so the last local evening hours of 2025-12-31 are covered.
WEATHER_END = f"{YEARS[-1] + 1}0101"


# ---------------------------------------------------------------------------
# Station metadata
# ---------------------------------------------------------------------------
def load_station_metadata(raw_dir: Path = EPA_RAW_DIR, years=YEARS) -> pd.DataFrame:
    """Site names / cities / coordinates from the annual monitor summary files."""
    frames = []
    for year in years:
        path = Path(raw_dir) / f"annual_conc_by_monitor_{year}.zip"
        if not path.exists():
            continue
        with zipfile.ZipFile(path) as zf:
            df = pd.read_csv(
                zf.open(zf.namelist()[0]),
                usecols=METADATA_COLUMNS,
                dtype={"State Code": str, "County Code": str, "Site Num": str},
                low_memory=False,
            )
        df = df[df["State Code"] == STATE_CODE].copy()
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No annual_conc_by_monitor_*.zip files found; run 01_download_epa.py")
    meta = pd.concat(frames, ignore_index=True)
    meta["station_id"] = meta["State Code"] + "-" + meta["County Code"] + "-" + meta["Site Num"]
    meta = (
        meta.sort_values("Site Num")
        .drop_duplicates("station_id", keep="first")
        .rename(
            columns={
                "Latitude": "lat",
                "Longitude": "lon",
                "Local Site Name": "site_name",
                "Address": "address",
                "County Name": "county",
                "City Name": "city",
                "CBSA Name": "cbsa",
            }
        )
    )
    meta["city"] = meta["city"].fillna("").str.strip()
    meta["site_name"] = meta["site_name"].fillna("").str.strip()
    cols = ["station_id", "site_name", "address", "city", "county", "cbsa", "lat", "lon"]
    return meta[cols].set_index("station_id").sort_index()


# ---------------------------------------------------------------------------
# EPA hourly observations
# ---------------------------------------------------------------------------
def _read_ca_year_zip(path: Path, pollutant: str) -> pd.DataFrame:
    """Read one national hourly zip and return California rows (long format)."""
    frames = []
    with zipfile.ZipFile(path) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            for chunk in pd.read_csv(
                fh,
                usecols=EPA_HOURLY_COLUMNS,
                dtype={"State Code": str, "County Code": str, "Site Num": str, "Parameter Code": str},
                chunksize=1_000_000,
                low_memory=False,
            ):
                ca = chunk[chunk["State Code"] == STATE_CODE]
                if len(ca):
                    frames.append(ca)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["station_id"] = df["State Code"] + "-" + df["County Code"] + "-" + df["Site Num"]
    df["timestamp_utc"] = pd.to_datetime(
        df["Date GMT"].astype(str) + " " + df["Time GMT"].astype(str), format="%Y-%m-%d %H:%M"
    )

    units = df["Units of Measure"].fillna("")
    value = pd.to_numeric(df["Sample Measurement"], errors="coerce")
    if pollutant == "ozone":
        # AQS reports hourly ozone in ppm; convert to ppb.
        is_ppm = units.str.contains("million", case=False)
        value = np.where(is_ppm, value * 1000.0, value)
    # Small negative values are instrument noise around zero -> clip to zero.
    value = np.clip(np.asarray(value, dtype=float), 0.0, None)

    out = pd.DataFrame(
        {
            "station_id": df["station_id"].to_numpy(),
            "timestamp_utc": df["timestamp_utc"].to_numpy(),
            "value": value,
        }
    )
    out = out.dropna(subset=["value"])
    # Multiple POCs / methods at the same site-hour -> average them.
    out = (
        out.groupby(["timestamp_utc", "station_id"], as_index=False)["value"]
        .mean()
        .rename(columns={"value": pollutant})
    )
    return out


def _load_ca_pollutant(
    pollutant: str, raw_dir: Path = EPA_RAW_DIR, cache_dir: Path = DATA_PROCESSED
) -> pd.DataFrame:
    """Load (and cache) all California hourly observations for one pollutant."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"ca_{pollutant}_hourly.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    param_code = POLLUTANTS[pollutant]["code"]
    parts = []
    for year in YEARS:
        zpath = Path(raw_dir) / f"hourly_{param_code}_{year}.zip"
        t0 = time.time()
        part = _read_ca_year_zip(zpath, pollutant)
        print(f"  {pollutant} {year}: {len(part):,} site-hours ({time.time() - t0:.0f}s)", flush=True)
        parts.append(part)
    out = pd.concat(parts, ignore_index=True).drop_duplicates(["timestamp_utc", "station_id"])
    out.to_parquet(cache_path, index=False)
    return out


def load_ca_hourly(
    raw_dir: Path = EPA_RAW_DIR, cache_dir: Path = DATA_PROCESSED
) -> pd.DataFrame:
    """Wide California hourly table: timestamp_utc, station_id, pm25, ozone."""
    pm = _load_ca_pollutant("pm25", raw_dir, cache_dir)
    oz = _load_ca_pollutant("ozone", raw_dir, cache_dir)
    wide = pm.merge(oz, on=["timestamp_utc", "station_id"], how="outer")
    return wide.sort_values(["station_id", "timestamp_utc"]).reset_index(drop=True)


def station_coverage(hourly: pd.DataFrame, years=YEARS) -> pd.DataFrame:
    """Fraction of all hours in the study period with a valid observation."""
    expected = len(pd.date_range(f"{years[0]}-01-01", f"{years[-1] + 1}-01-01", freq="h", inclusive="left"))
    cov = (
        hourly.groupby("station_id")[["pm25", "ozone"]]
        .agg(lambda s: s.notna().sum() / expected)
        .rename(columns={"pm25": "pm25_coverage", "ozone": "ozone_coverage"})
    )
    counts = hourly.groupby("station_id")[["pm25", "ozone"]].count()
    cov["pm25_hours"] = counts["pm25"]
    cov["ozone_hours"] = counts["ozone"]
    return cov


# ---------------------------------------------------------------------------
# NASA POWER weather
# ---------------------------------------------------------------------------
def fetch_power_weather(
    lat: float,
    lon: float,
    start: str = WEATHER_START,
    end: str = WEATHER_END,
    retries: int = 4,
) -> pd.DataFrame:
    """Fetch hourly NASA POWER meteorology for one point (UTC)."""
    params = {
        "parameters": ",".join(WEATHER_PARAMS),
        "community": "RE",
        "longitude": round(float(lon), 4),
        "latitude": round(float(lat), 4),
        "start": start,
        "end": end,
        "format": "JSON",
        "time-standard": "UTC",
    }
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(POWER_URL, params=params, timeout=180)
            r.raise_for_status()
            data = r.json()["properties"]["parameter"]
            idx = pd.to_datetime(list(data["T2M"].keys()), format="%Y%m%d%H")
            df = pd.DataFrame({k: pd.to_numeric(pd.Series(v), errors="coerce") for k, v in data.items()})
            df.index = idx
            df.index.name = "timestamp_utc"
            df = df.apply(pd.to_numeric, errors="coerce")
            df = df.mask(df <= -900)  # NASA POWER fill values (-999)
            out = pd.DataFrame(index=df.index)
            out["temperature"] = df["T2M"]                     # deg C
            out["humidity"] = df["RH2M"]                       # %
            out["wind_speed"] = df["WS10M"]                    # m/s
            rad = np.deg2rad(df["WD10M"])
            out["wind_u"] = -df["WS10M"] * np.sin(rad)         # east-west component
            out["wind_v"] = -df["WS10M"] * np.cos(rad)         # north-south component
            out["precip"] = df["PRECTOTCORR"]                  # mm/hour
            return out[WEATHER_FEATURES].interpolate(limit=3, limit_area="inside").round(3)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(2 * attempt)
    raise RuntimeError(f"NASA POWER request failed for ({lat}, {lon}): {last_err}")


def download_weather_for_stations(
    stations: pd.DataFrame,
    raw_dir: Path = WEATHER_RAW_DIR,
    out_path: Path | None = None,
    max_workers: int = 4,
) -> pd.DataFrame:
    """Download (with per-station cache) and merge hourly weather for stations."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    def _one(station_id: str, lat: float, lon: float):
        cache = raw_dir / f"{station_id}.csv"
        if cache.exists() and cache.stat().st_size > 10_000:
            w = pd.read_csv(cache, parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
        else:
            w = fetch_power_weather(lat, lon)
            w.to_csv(cache, index_label="timestamp_utc")
        w = w.reset_index()
        w.insert(1, "station_id", station_id)
        return w

    frames = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_one, sid, row.lat, row.lon): sid
            for sid, row in stations.iterrows()
        }
        for fut in as_completed(futures):
            sid = futures[fut]
            try:
                frames.append(fut.result())
                print(f"  weather ok {sid}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  weather FAILED {sid}: {exc}", flush=True)

    weather = pd.concat(frames, ignore_index=True).sort_values(["station_id", "timestamp_utc"])
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        weather.to_parquet(out_path, index=False)
    return weather
