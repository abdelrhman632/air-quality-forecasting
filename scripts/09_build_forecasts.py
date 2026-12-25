"""Assemble demo forecasts, prediction intervals, alert probabilities and DDPM heat maps.

Outputs:
  artifacts/forecasts.json
  artifacts/heatmaps.npz
  artifacts/metrics/overall_conformal_coverage.csv
  artifacts/metrics/overall_conformal_quantiles.csv
  artifacts/metrics/overall_metrics.csv
  artifacts/figures/heatmap_forecast_example.png
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.config import (  # noqa: E402
    ALERT_AQI,
    ARTIFACTS,
    CONFORMAL_LEVELS,
    DATA_PROCESSED,
    DEMO_ORIGIN_UTC,
    DIFFUSION_POLLUTANT,
    HORIZONS,
    LOCAL_TZ,
    MODELS_DIR,
    POLLUTANTS,
)
from aqf.features import (  # noqa: E402
    build_origin_base,
    build_sequence_data,
    load_panel,
    station_index_map,
    timeseries_stations,
)
from aqf.forecast import (  # noqa: E402
    TABULAR_MODELS,
    _overall_frame,
    alert_probabilities_at_origin,
    build_region_heatmaps,
    build_station_entries,
    conformal_overall,
    future_weather,
    neural_predictions_for_split,
    pollute_predictions_at_origin,
    select_best_model,
    tabular_predictions_for_split,
)

METRICS_DIR = ARTIFACTS / "metrics"
FIG_DIR = ARTIFACTS / "figures"


def plot_heatmap_forecast(hm: dict, out_path: Path) -> None:
    bbox = hm["bbox"]
    extent = [float(bbox[2]), float(bbox[3]), float(bbox[0]), float(bbox[1])]
    hours = [str(s) for s in hm["hours_utc"]]
    times = pd.to_datetime(pd.Series(hours), utc=True).dt.tz_convert(LOCAL_TZ)
    labels = [f"{(t.hour % 12) or 12} {t.strftime('%p')}" for t in times]
    mean, std = hm["mean"], hm["std"]
    st_lat, st_lon = hm["station_lat"], hm["station_lon"]
    picks = [2, 5, 8]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4), constrained_layout=True)
    vmin, vmax = 0.0, float(np.percentile(mean, 99.5))
    for ax, idx in zip(axes[:3], picks):
        im = ax.imshow(mean[idx], origin="lower", extent=extent, cmap="YlOrRd", vmin=vmin, vmax=vmax, aspect="auto")
        ax.scatter(st_lon, st_lat, s=14, c="black", marker="o")
        ax.set_title(f"Forecast ozone AQI  |  +{HORIZONS[idx]}h ({labels[idx]})", fontsize=10)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Ozone AQI")
    ax = axes[3]
    idx = picks[1]
    im = ax.imshow(std[idx], origin="lower", extent=extent, cmap="magma", aspect="auto")
    ax.scatter(st_lon, st_lat, s=14, c="cyan", marker="o", edgecolor="black", linewidth=0.4)
    ax.set_title(f"DDPM uncertainty (std over 6 samples)\n+{HORIZONS[idx]}h ({labels[idx]})", fontsize=10)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Std of ozone AQI")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    panel = load_panel()
    all_stations = pd.read_csv(DATA_PROCESSED / "stations.csv")
    stations = timeseries_stations()
    station_ids = stations["station_id"].tolist()
    origin_ts = pd.Timestamp(DEMO_ORIGIN_UTC)
    if origin_ts not in set(panel["timestamp_utc"]):
        raise SystemExit(f"DEMO_ORIGIN_UTC {origin_ts} is not in the hourly panel")
    print(f"Forecast origin (UTC): {origin_ts}  -> local {origin_ts.tz_localize('UTC').tz_convert(LOCAL_TZ):%Y-%m-%d %H:%M %Z}")

    selected = select_best_model()
    model_name, weather = selected["model"], selected["weather"]
    include_weather = weather == "with_weather"
    print(f"Selected model: {model_name} ({weather}) | ranking:")
    for r in selected["ranking"]:
        print("   ", r)

    # ---- overall-AQI conformal calibration on 2024, evaluation on 2025 -------
    print("\n[1/4] Overall-AQI conformal intervals ...", flush=True)
    cal_pred, test_pred = {}, {}
    for pollutant in ["pm25", "ozone"]:
        if model_name in TABULAR_MODELS:
            base = build_origin_base(panel, pollutant, station_ids, station_index_map(stations))
            cal_pred[pollutant] = tabular_predictions_for_split(
                model_name, weather, pollutant, panel, stations, "calib", base=base
            )
            test_pred[pollutant] = tabular_predictions_for_split(
                model_name, weather, pollutant, panel, stations, "test", base=base
            )
            del base
        else:
            seq = build_sequence_data(panel, pollutant, station_ids, include_weather=include_weather)
            cal_pred[pollutant] = neural_predictions_for_split(model_name, weather, pollutant, seq, "calib")
            test_pred[pollutant] = neural_predictions_for_split(model_name, weather, pollutant, seq, "test")
            del seq
    cal_df = _overall_frame(cal_pred["pm25"], cal_pred["ozone"], panel)
    test_df = _overall_frame(test_pred["pm25"], test_pred["ozone"], panel)
    quant, cov_rows, overall_metric_rows = conformal_overall(cal_df, test_df, f"{model_name}:{weather}")
    pd.DataFrame(cov_rows).to_csv(METRICS_DIR / "overall_conformal_coverage.csv", index=False)
    pd.DataFrame(
        [{"model": f"{model_name}:{weather}", "horizon": h, "level": lv, "q_low": ql, "q_high": qh}
         for (h, lv), (ql, qh) in sorted(quant.items())]
    ).to_csv(METRICS_DIR / "overall_conformal_quantiles.csv", index=False)
    pd.DataFrame(overall_metric_rows).to_csv(METRICS_DIR / "overall_metrics.csv", index=False)
    cov_summary = {
        str(k): float(v)
        for k, v in pd.DataFrame(cov_rows).groupby("level")["coverage"].mean().round(4).to_dict().items()
    }
    overall_mae_mean = float(np.mean([r["mae"] for r in overall_metric_rows]))
    overall_rmse_mean = float(np.mean([r["rmse"] for r in overall_metric_rows]))
    print(f"  Overall AQI test MAE (mean over horizons): {overall_mae_mean:.2f} | mean coverage by level: {cov_summary}")

    # ---- forecasts at the last available origin -------------------------------
    print("\n[2/4] Station forecasts at origin ...", flush=True)
    future_wx = future_weather(station_ids, origin_ts)
    preds = {}
    for pollutant in ["pm25", "ozone"]:
        preds[pollutant] = pollute_predictions_at_origin(
            model_name, weather, pollutant, panel, stations, origin_ts, future_wx
        )
    alert_metrics = json.loads((METRICS_DIR / "alert_metrics.json").read_text())
    alert_threshold = float(alert_metrics["threshold"])
    alert_model = joblib.load(MODELS_DIR / "alert_xgb.joblib")
    alert_probs = alert_probabilities_at_origin(panel, stations, origin_ts, future_wx, alert_model)
    entries, hours_utc, hours_local, hour_labels = build_station_entries(
        panel, stations, preds, alert_probs, origin_ts, quant, alert_threshold
    )
    for e in entries:
        f = e["forecast"]
        print(
            f"  {e['city']:<14} {e['site_name']:<38} AQI {f['aqi'][0]:5.1f} -> {f['aqi'][6]:5.1f} -> {f['aqi'][11]:5.1f}"
            f" | peak {f['peak']['aqi']:5.1f} @ {f['peak']['hour_label']:<6} | alert={f['alert_any']} (max p={f['alert_max_prob']:.2f})"
            f" | cleanest {f['cleanest_window']['start_label']}-{f['cleanest_window']['end_label']} (AQI {f['cleanest_window']['mean_aqi']})"
        )

    # ---- DDPM spatial heat maps -------------------------------------------------
    print("\n[3/4] Region ozone forecasts + DDPM heat maps ...", flush=True)
    hm = build_region_heatmaps(panel, all_stations, origin_ts, n_samples=6, seed=123)
    np.savez_compressed(ARTIFACTS / "heatmaps.npz", **hm)
    plot_heatmap_forecast(hm, FIG_DIR / "heatmap_forecast_example.png")
    print(f"  heat map mean range: {hm['mean'].min():.1f} .. {hm['mean'].max():.1f} ozone AQI")

    # ---- save JSON -------------------------------------------------------------
    print("\n[4/4] Writing forecasts.json ...", flush=True)
    meta = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "origin_utc": origin_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "origin_local": origin_ts.tz_localize("UTC").tz_convert(LOCAL_TZ).isoformat(),
        "horizons": HORIZONS,
        "hours_utc": hours_utc,
        "hours_local": hours_local,
        "hour_labels": hour_labels,
        "selected_model": selected,
        "alert": {
            "definition": f"P(overall AQI > {ALERT_AQI} at hour t+h) >= threshold",
            "threshold": alert_threshold,
            "model": alert_metrics["model"],
        },
        "cleanest_window_definition": "3 consecutive forecast hours with the lowest mean predicted overall AQI",
        "interval_definition": "split-conformal intervals calibrated on 2024 residuals, evaluated on 2025",
        "overall_test_metrics": {
            "mae_mean_over_horizons": round(overall_mae_mean, 3),
            "rmse_mean_over_horizons": round(overall_rmse_mean, 3),
            "mean_coverage_by_level": cov_summary,
            "per_horizon": overall_metric_rows,
        },
        "pollutants": POLLUTANTS,
        "data_note": (
            "Historical study period 2022-2025 (US EPA AirData hourly observations + NASA POWER hourly meteorology). "
            "The demo uses a historical case-study forecast origin (2025-05-10 08:00 PDT, the morning of a California "
            "pollution episode); it is not a live feed. Weather inputs at future hours come from NASA POWER reanalysis "
            "(oracle assumption; see README)."
        ),
        "diffusion": {
            "region": "South Coast Air Basin (Los Angeles / Orange / Riverside / San Bernardino urban box)",
            "pollutant": DIFFUSION_POLLUTANT,
            "grid": [int(hm["mean"].shape[1]), int(hm["mean"].shape[2])],
            "bbox": {"lat_min": float(hm["bbox"][0]), "lat_max": float(hm["bbox"][1]), "lon_min": float(hm["bbox"][2]), "lon_max": float(hm["bbox"][3])},
            "n_samples": 6,
            "file": "heatmaps.npz",
        },
        "stations": entries,
    }
    with open(ARTIFACTS / "forecasts.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"Wrote forecasts.json ({len(entries)} stations), heatmaps.npz; total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
