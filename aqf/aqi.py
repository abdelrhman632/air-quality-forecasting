"""US EPA Air Quality Index (AQI) helper functions.

The official daily AQI applies the 24-hour PM2.5 table to a 24-hour average and
the 8-hour ozone table to an 8-hour average.  For this hourly forecasting MVP we
apply the same concentration breakpoints (2024 PM2.5 revision) directly to the
hourly concentration ("hourly AQI proxy").  This is a documented simplification.

EPA truncates the concentration to the table precision before interpolating
(one decimal for PM2.5, whole ppb for ozone); we reproduce that here so every
concentration falls into exactly one breakpoint bin.
"""
from __future__ import annotations

import numpy as np

# (concentration low, concentration high, AQI low, AQI high)
PM25_BREAKPOINTS = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]
OZONE_BREAKPOINTS = [
    (0.0, 54.0, 0, 50),
    (55.0, 70.0, 51, 100),
    (71.0, 85.0, 101, 150),
    (86.0, 105.0, 151, 200),
    (106.0, 200.0, 201, 300),
]

AQI_CATEGORIES = [
    (50, "Good"),
    (100, "Moderate"),
    (150, "Unhealthy for Sensitive Groups"),
    (200, "Unhealthy"),
    (300, "Very Unhealthy"),
    (500, "Hazardous"),
]

POLLUTANT_LABELS = {"pm25": "PM2.5", "ozone": "Ozone"}


def _truncate(values: np.ndarray, decimals: int) -> np.ndarray:
    factor = 10.0**decimals
    return np.floor(np.asarray(values, dtype=float) * factor + 1e-9) / factor


def _sub_index(conc, breakpoints, decimals: int) -> np.ndarray:
    """Piecewise-linear EPA sub-index; NaN in -> NaN out; clamped to 500."""
    conc = np.asarray(conc, dtype=float)
    out = np.full(conc.shape, np.nan, dtype=float)
    valid = ~np.isnan(conc)
    if not valid.any():
        return out

    c = _truncate(conc[valid], decimals)
    aqi = np.full(c.shape, 500.0)  # above the highest breakpoint -> capped at 500
    aqi = np.where(c <= 0.0, 0.0, aqi)
    for c_lo, c_hi, a_lo, a_hi in breakpoints:
        in_bin = (c >= c_lo) & (c <= c_hi)
        interp = (a_hi - a_lo) / (c_hi - c_lo) * (c - c_lo) + a_lo
        aqi = np.where(in_bin, interp, aqi)

    out[valid] = np.round(aqi).clip(0, 500).astype(float)
    return out


def pm25_aqi(pm25_ug_m3) -> np.ndarray:
    """Hourly PM2.5 (µg/m³) -> AQI sub-index."""
    return _sub_index(pm25_ug_m3, PM25_BREAKPOINTS, decimals=1)


def ozone_aqi(ozone_ppb) -> np.ndarray:
    """Hourly ozone (ppb) -> AQI sub-index."""
    return _sub_index(ozone_ppb, OZONE_BREAKPOINTS, decimals=0)


def aqi_category(aqi) -> str:
    """Return the EPA category label for a single AQI value."""
    if aqi is None or (isinstance(aqi, float) and np.isnan(aqi)):
        return "Unknown"
    for upper, name in AQI_CATEGORIES:
        if aqi <= upper:
            return name
    return "Hazardous"


def aqi_category_array(aqi) -> np.ndarray:
    """Vectorised category labels for an array of AQI values."""
    aqi = np.asarray(aqi, dtype=float)
    out = np.full(aqi.shape, "Unknown", dtype=object)
    prev = -np.inf
    for upper, name in AQI_CATEGORIES:
        out[(aqi > prev) & (aqi <= upper)] = name
        prev = upper
    return out
