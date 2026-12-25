"""Train and evaluate the unhealthy-air alert classifier (AQI > 100).

One pooled XGBoost classifier over horizons 1..12.  Threshold tuned on the
2024 calibration year, evaluated on the 2025 test year.
Outputs:
  artifacts/models/alert_xgb.joblib
  artifacts/metrics/alert_metrics.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.alert import ALERT_FEATURES, alert_origin_base, build_alert_split  # noqa: E402
from aqf.config import ALERT_AQI, ARTIFACTS, MODELS_DIR  # noqa: E402
from aqf.features import load_panel, timeseries_stations  # noqa: E402

METRICS_DIR = ARTIFACTS / "metrics"


def tune_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    best_th, best_f1 = 0.5, -1.0
    for th in np.round(np.arange(0.05, 0.91, 0.01), 2):
        f1 = f1_score(y_true, (probs >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_th, best_f1 = float(th), float(f1)
    return best_th, best_f1


def binary_metrics(y_true, probs, threshold) -> dict:
    pred = (probs >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "predicted_positive_rate": round(float(pred.mean()), 4),
    }


def event_metrics(keys, y_true, probs, threshold) -> dict:
    """Aggregate to forecast-origin level (any unhealthy hour in next 12h)."""
    df = pd.DataFrame({"key": keys, "y": y_true, "p": probs})
    ev = df.groupby("key").agg(y=("y", "max"), p=("p", "max"))
    y_ev = ev["y"].to_numpy().astype(int)
    p_ev = ev["p"].to_numpy()
    out = {
        "n_origins": int(len(ev)),
        "positive_rate": round(float(y_ev.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_ev, p_ev)), 4),
        "pr_auc": round(float(average_precision_score(y_ev, p_ev)), 4),
        "at_row_threshold": binary_metrics(y_ev, p_ev, threshold),
    }
    best_th, best_f1 = tune_threshold(y_ev, p_ev)
    out["tuned_threshold"] = round(best_th, 3)
    out["at_tuned_threshold"] = binary_metrics(y_ev, p_ev, best_th)
    return out


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    stations = timeseries_stations()
    t0 = time.time()
    print("Building alert feature frames ...", flush=True)
    base = alert_origin_base(panel, stations)
    X_tr, y_tr, _ = build_alert_split(panel, base, [2022, 2023])
    X_ca, y_ca, k_ca = build_alert_split(panel, base, [2024])
    X_te, y_te, k_te = build_alert_split(panel, base, [2025])
    print(
        f"Rows: train={len(X_tr):,} (pos {y_tr.mean():.4f}) | calib={len(X_ca):,} (pos {y_ca.mean():.4f}) | "
        f"test={len(X_te):,} (pos {y_te.mean():.4f})  [{time.time() - t0:.0f}s]",
        flush=True,
    )

    clf = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        eval_metric="aucpr",
    )
    t0 = time.time()
    clf.fit(X_tr, y_tr)
    print(f"XGBClassifier fit in {time.time() - t0:.0f}s", flush=True)
    joblib.dump(clf, MODELS_DIR / "alert_xgb.joblib")

    p_ca = clf.predict_proba(X_ca)[:, 1]
    p_te = clf.predict_proba(X_te)[:, 1]
    th, calib_f1 = tune_threshold(y_ca, p_ca)
    print(f"Tuned threshold on 2024 calibration: {th:.2f} (calib F1={calib_f1:.4f})", flush=True)

    metrics = {
        "target": f"overall AQI > {ALERT_AQI} at hour t+h (h=1..12)",
        "features": ALERT_FEATURES,
        "model": "XGBClassifier(n_estimators=400, max_depth=6, lr=0.05)",
        "threshold": th,
        "rows": {"train": int(len(X_tr)), "calib": int(len(X_ca)), "test": int(len(X_te))},
        "positive_rate": {
            "train": round(float(y_tr.mean()), 4),
            "calib": round(float(y_ca.mean()), 4),
            "test": round(float(y_te.mean()), 4),
        },
        "calibration_2024": {
            "roc_auc": round(float(roc_auc_score(y_ca, p_ca)), 4),
            "pr_auc": round(float(average_precision_score(y_ca, p_ca)), 4),
            "brier": round(float(brier_score_loss(y_ca, p_ca)), 4),
            "f1_at_tuned_threshold": round(float(calib_f1), 4),
        },
        "test_2025": {
            "roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
            "pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
            "brier": round(float(brier_score_loss(y_te, p_te)), 4),
            "at_tuned_threshold": binary_metrics(y_te, p_te, th),
            "at_0.5": binary_metrics(y_te, p_te, 0.5),
        },
        "test_2025_events": event_metrics(k_te, y_te, p_te, th),
        "calibration_2024_events": {
            "roc_auc": round(float(roc_auc_score(
                pd.DataFrame({"k": k_ca, "y": y_ca}).groupby("k")["y"].max(),
                pd.DataFrame({"k": k_ca, "p": p_ca}).groupby("k")["p"].max(),
            )), 4),
        },
    }
    with open(METRICS_DIR / "alert_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics["test_2025"], indent=2))
    print("Events:", json.dumps(metrics["test_2025_events"], indent=2))


if __name__ == "__main__":
    main()
