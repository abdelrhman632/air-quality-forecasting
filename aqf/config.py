"""Project-wide constants and paths."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"

EPA_RAW_DIR = DATA_RAW / "epa"
WEATHER_RAW_DIR = DATA_RAW / "weather"

# Study period: four full local calendar years (Pacific time) of hourly data.
YEARS = [2022, 2023, 2024, 2025]
TRAIN_YEARS = [2022, 2023]
CALIB_YEARS = [2024]
TEST_YEARS = [2025]
# 2022-01-01 00:00 PST .. 2025-12-31 23:00 PST in UTC (35,064 hours).
STUDY_START_UTC = "2022-01-01 08:00:00"
STUDY_END_UTC = "2026-01-01 07:00:00"

HORIZONS = list(range(1, 13))  # 12-hour+ forecast: hours 1..12 after the origin
HISTORY_HOURS = 24             # look-back window used by sequence models
LOCAL_TZ = "America/Los_Angeles"

POLLUTANTS = {
    "pm25": {
        "code": "88101",
        "label": "PM2.5",
        "unit": "µg/m³",
    },
    "ozone": {
        "code": "44201",
        "label": "Ozone",
        "unit": "ppb",
    },
}

WEATHER_PARAMS = ["T2M", "RH2M", "WS10M", "WD10M", "PRECTOTCORR"]
WEATHER_FEATURES = ["temperature", "humidity", "wind_speed", "wind_u", "wind_v", "precip"]

# Unhealthy-air alert threshold: USG or worse (AQI > 100).
ALERT_AQI = 100

# Historical case-study forecast origin used by the demo (UTC).  2025-05-10
# 15:00 UTC = 08:00 PDT, the morning of a California episode in which the alert
# classifier flags unhealthy-air risk at several stations for the afternoon.
DEMO_ORIGIN_UTC = "2025-05-10 15:00:00"

# Nominal coverage levels for split-conformal prediction intervals.
CONFORMAL_LEVELS = [0.5, 0.8, 0.9]

# Time-series modelling stations (both pollutants have >= 80% hourly coverage
# over 2022-2025) covering California's major air basins.
TIMESERIES_STATIONS = [
    "06-037-1103",  # Los Angeles - North Main Street
    "06-059-0007",  # Anaheim
    "06-065-8005",  # Mira Loma (Van Buren)
    "06-065-8001",  # Rubidoux
    "06-071-0306",  # Victorville - Park Avenue
    "06-111-0007",  # Thousand Oaks
    "06-083-0011",  # Santa Barbara
    "06-019-0011",  # Fresno - Garland
    "06-107-2003",  # Visalia - W. Ashland Avenue
    "06-067-0010",  # Sacramento - 1309 T Street
    "06-077-1003",  # Stockton - University Park
    "06-099-0005",  # Modesto - 14th Street
    "06-053-1003",  # Salinas 3
    "06-087-0007",  # Santa Cruz
    "06-073-1026",  # San Diego - Sherman Elementary School
]

# South Coast Air Basin ozone network used for the spatial diffusion model.
DIFFUSION_COUNTIES = ["Los Angeles", "Orange", "Riverside", "San Bernardino"]
DIFFUSION_BBOX = {"lat_min": 33.55, "lat_max": 34.45, "lon_min": -118.75, "lon_max": -116.75}
DIFFUSION_MIN_COVERAGE = 0.85
DIFFUSION_POLLUTANT = "ozone"  # ozone network is much denser than PM2.5 in this region
DIFFUSION_GRID = 32
