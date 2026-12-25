"""Select monitoring stations and build the hourly panel for selected sites.

Outputs
-------
data/processed/stations.csv          station metadata + role + coverage
data/processed/hourly_selected.parquet  hourly PM2.5 / ozone for selected sites
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.config import (  # noqa: E402
    DATA_PROCESSED,
    DIFFUSION_BBOX,
    DIFFUSION_COUNTIES,
    DIFFUSION_MIN_COVERAGE,
    DIFFUSION_POLLUTANT,
    STUDY_END_UTC,
    STUDY_START_UTC,
    TIMESERIES_STATIONS,
)
from aqf.data import load_ca_hourly, load_station_metadata, station_coverage  # noqa: E402


def main() -> None:
    print("Loading cached California hourly observations ...")
    hourly = load_ca_hourly()
    meta = load_station_metadata()
    cov = station_coverage(hourly)

    # ---- time-series stations -------------------------------------------------
    ts_ids = list(TIMESERIES_STATIONS)
    missing = [s for s in ts_ids if s not in cov.index]
    if missing:
        raise SystemExit(f"Time-series stations not found in data: {missing}")
    for sid in ts_ids:
        row = cov.loc[sid]
        if row.pm25_coverage < 0.80 or row.ozone_coverage < 0.80:
            raise SystemExit(f"Station {sid} below 80% coverage: {row.to_dict()}")

    # ---- diffusion region stations (ozone, South Coast urban box) -------------
    region = cov.join(meta[["city", "county", "lat", "lon"]])
    mask = (
        (region[DIFFUSION_POLLUTANT + "_coverage"] >= DIFFUSION_MIN_COVERAGE)
        & region["county"].isin(DIFFUSION_COUNTIES)
        & region["lat"].between(DIFFUSION_BBOX["lat_min"], DIFFUSION_BBOX["lat_max"])
        & region["lon"].between(DIFFUSION_BBOX["lon_min"], DIFFUSION_BBOX["lon_max"])
    )
    diff_ids = sorted(region.index[mask].tolist())
    print(f"Time-series stations: {len(ts_ids)} | Diffusion region stations: {len(diff_ids)}")

    ids = sorted(set(ts_ids) | set(diff_ids))
    stations = meta.loc[ids].copy()
    stations["in_timeseries"] = stations.index.isin(ts_ids)
    stations["in_diffusion"] = stations.index.isin(diff_ids)
    stations["role"] = "both"
    stations.loc[stations["in_timeseries"] & ~stations["in_diffusion"], "role"] = "timeseries"
    stations.loc[~stations["in_timeseries"] & stations["in_diffusion"], "role"] = "diffusion"
    stations["pm25_coverage"] = cov.loc[ids, "pm25_coverage"].round(4)
    stations["ozone_coverage"] = cov.loc[ids, "ozone_coverage"].round(4)
    stations["city"] = stations["city"].fillna("").str.strip()
    empty_city = stations["city"] == ""
    stations.loc[empty_city, "city"] = stations.loc[empty_city, "site_name"]
    # Use the commonly known city name for the Santa Cruz monitor (metadata lists Live Oak, CA).
    stations.loc[stations.index == "06-087-0007", "city"] = "Santa Cruz"
    stations["display_name"] = stations.apply(
        lambda r: f"{r['site_name']} ({r['city']})" if r["city"] and r["city"].lower() not in r["site_name"].lower() else r["site_name"],
        axis=1,
    )
    stations.index.name = "station_id"
    stations = stations.reset_index()
    stations.to_csv(DATA_PROCESSED / "stations.csv", index=False)
    print(f"Wrote stations.csv ({len(stations)} stations)")

    # ---- hourly panel on the complete study grid ------------------------------
    grid = pd.date_range(STUDY_START_UTC, STUDY_END_UTC, freq="h")
    assert len(grid) == 35064, len(grid)
    sub = hourly[hourly["station_id"].isin(ids)]
    pieces = []
    for sid, grp in sub.groupby("station_id"):
        g = grp.set_index("timestamp_utc").reindex(grid)
        g["station_id"] = sid
        g.index.name = "timestamp_utc"
        pieces.append(g.reset_index())
    panel = pd.concat(pieces, ignore_index=True)[["timestamp_utc", "station_id", "pm25", "ozone"]]
    panel = panel.sort_values(["station_id", "timestamp_utc"]).reset_index(drop=True)
    panel.to_parquet(DATA_PROCESSED / "hourly_selected.parquet", index=False)
    print(f"Wrote hourly_selected.parquet: {len(panel):,} rows, {panel['station_id'].nunique()} stations")

    counts = stations["role"].value_counts().to_dict()
    print("Roles:", counts)


if __name__ == "__main__":
    main()
