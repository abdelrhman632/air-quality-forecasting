"""Create static README figures from the saved metrics and forecasts.

Outputs:
  artifacts/figures/model_comparison.png
  artifacts/figures/forecast_example.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.config import ARTIFACTS  # noqa: E402

FIG = ARTIFACTS / "figures"
METRICS = ARTIFACTS / "metrics"
LABELS = {"pm25": "PM2.5 AQI", "ozone": "Ozone AQI"}


def model_comparison_figure() -> None:
    summ = pd.read_csv(METRICS / "model_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=False)
    for ax, pol in zip(axes, ["pm25", "ozone"]):
        sub = summ[(summ["pollutant"] == pol) & (summ["weather"] == "with_weather")].copy()
        base = summ[(summ["pollutant"] == pol) & (summ["weather"] == "none")].copy()
        parts = [
            sub.assign(kind="learned (with weather)"),
            base.assign(kind="baseline"),
        ]
        d = pd.concat(parts, ignore_index=True).sort_values("mae_mean")
        colors = ["#1f5f99" if k == "learned (with weather)" else "#9e9e9e" for k in d["kind"]]
        bars = ax.barh(d["model"], d["mae_mean"], color=colors)
        ax.invert_yaxis()
        ax.set_title(f"{LABELS[pol]}: mean MAE over horizons 1–12 (test 2025)", fontsize=10)
        ax.set_xlabel("MAE (AQI points)")
        for b, v in zip(bars, d["mae_mean"]):
            ax.text(v + 0.08, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=8)
        ax.set_xlim(0, d["mae_mean"].max() * 1.15)
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=160)
    plt.close(fig)


def forecast_example_figure() -> None:
    fc = json.loads((ARTIFACTS / "forecasts.json").read_text())
    labels = fc["hour_labels"]
    x = np.arange(1, 13)
    # pick one station with an alert (if any) and one without an alert
    alert_st = next((s for s in fc["stations"] if s["forecast"]["alert_any"]), fc["stations"][0])
    calm_st = next((s for s in fc["stations"] if not s["forecast"]["alert_any"]), fc["stations"][-1])
    picks = [alert_st, calm_st] if alert_st["station_id"] != calm_st["station_id"] else [calm_st]
    fig, axes = plt.subplots(1, len(picks), figsize=(7 * len(picks), 4.4), squeeze=False)
    for ax, st in zip(axes[0], picks):
        f = st["forecast"]
        aqi = np.array(f["aqi"])
        for lvl, color, label in [("0.9", "#c6dbef", "90% interval"), ("0.8", "#9ecae1", "80% interval"), ("0.5", "#6baed6", "50% interval")]:
            lo, hi = np.array(f["intervals"][lvl]["low"]), np.array(f["intervals"][lvl]["high"])
            ax.fill_between(x, lo, hi, color=color, alpha=0.65, label=label, linewidth=0)
        ax.plot(x, aqi, color="#12355b", lw=2.4, label="Overall AQI forecast")
        ax.plot(x, f["pm25_aqi"], ls=":", lw=1.5, color="#8c564b", label="PM2.5 AQI")
        ax.plot(x, f["ozone_aqi"], ls=":", lw=1.5, color="#9467bd", label="Ozone AQI")
        obs = st["observed"].get("aqi")
        if obs is not None:
            ax.scatter([0], [obs], marker="D", s=55, color="#333333", zorder=5, label="Now (observed)")
        ax.axhline(100, color="#d62728", ls="--", lw=1.2)
        ax.text(12.35, 101.5, "Unhealthy for sensitive groups (100)", fontsize=7.5, color="#d62728", ha="right")
        ax.set_ylim(0, max(112.0, float(np.max(f["intervals"]["0.9"]["high"])) * 1.05))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, rotation=45)
        ax.set_ylabel("AQI")
        title = f"{st['city']} — {st['site_name']}"
        if f["alert_any"]:
            title += f"\nAlert possible: {', '.join(f['alert_hours'])} (max P {f['alert_max_prob'] * 100:.0f}%)"
        else:
            title += "\nNo unhealthy-air alert expected"
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_xlim(-0.5, 12.5)
        ax.legend(fontsize=7, loc="upper left", ncol=2, framealpha=0.9)
    origin_txt = fc["origin_local"][:16].replace("T", " ")
    fig.suptitle(f"12-hour forecasts at the demo origin ({origin_txt} Pacific · historical case study)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "forecast_example.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    model_comparison_figure()
    forecast_example_figure()
    print("Saved model_comparison.png and forecast_example.png")
