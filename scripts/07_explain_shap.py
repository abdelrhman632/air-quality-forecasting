"""Explain the weather-enabled XGBoost models with TreeSHAP values.

XGBoost computes exact TreeSHAP contributions via ``pred_contribs=True``;
the ``shap`` package is used to draw the summary plots.

Outputs:
  artifacts/metrics/shap_importance.csv
  artifacts/figures/shap_summary_{pm25,ozone}.png  (horizon +6h)
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.config import ARTIFACTS, MODELS_DIR, POLLUTANTS  # noqa: E402
from aqf.features import (  # noqa: E402
    add_split,
    build_origin_base,
    feature_columns,
    load_panel,
    model_frame,
    station_index_map,
    timeseries_stations,
)

METRICS_DIR = ARTIFACTS / "metrics"
FIG_DIR = ARTIFACTS / "figures"
N_SAMPLE = 2000


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    stations = timeseries_stations()
    station_ids = stations["station_id"].tolist()
    smap = station_index_map(stations)
    feats = feature_columns(True)

    importance_rows = []
    for pollutant in POLLUTANTS:
        base = build_origin_base(panel, pollutant, station_ids, smap)
        for horizon in (1, 6):
            frame = add_split(model_frame(panel, base, pollutant, horizon, True))
            test = frame[frame["split"] == "test"]
            X = test[feats].sample(n=min(N_SAMPLE, len(test)), random_state=42)
            model = joblib.load(MODELS_DIR / "tabular" / f"xgboost_{pollutant}_with_weather_h{horizon}.joblib")
            booster = model.get_booster()
            contribs = booster.predict(xgb.DMatrix(X[feats]), pred_contribs=True)
            sv = contribs[:, :-1]
            imp = pd.DataFrame(
                {
                    "pollutant": pollutant,
                    "horizon": horizon,
                    "feature": feats,
                    "mean_abs_shap": np.abs(sv).mean(axis=0),
                }
            ).sort_values("mean_abs_shap", ascending=False)
            importance_rows.append(imp)
            print(f"\n{pollutant} h={horizon} top features (mean |SHAP|):")
            print(imp.head(8).to_string(index=False))
            if horizon == 6:
                plt.figure(figsize=(8, 5.2))
                shap.summary_plot(sv, X[feats], show=False, max_display=14, plot_size=None)
                plt.title(f"SHAP summary — {POLLUTANTS[pollutant]['label']} AQI, horizon +6h (XGBoost, with weather)", fontsize=10)
                plt.tight_layout()
                out = FIG_DIR / f"shap_summary_{pollutant}.png"
                plt.savefig(out, dpi=160, bbox_inches="tight")
                plt.close()
                print("saved", out.name)

    pd.concat(importance_rows, ignore_index=True).to_csv(METRICS_DIR / "shap_importance.csv", index=False)


if __name__ == "__main__":
    main()
