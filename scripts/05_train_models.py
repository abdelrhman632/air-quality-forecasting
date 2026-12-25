"""Train and evaluate all seven forecasting approaches.

Models: persistence, historical average, linear regression, random forest,
XGBoost, LSTM and N-BEATS.  Learned models are trained with and without
weather features (weather ablation).  Protocol:

* train   : forecast origins in 2022-2023 (local calendar years)
* calib   : origins in 2024 (used only for conformal residual quantiles)
* test    : origins in 2025 (held-out evaluation, never used for fitting)

Outputs (under artifacts/):
  metrics/model_metrics.csv        test MAE/RMSE per model, pollutant, weather, horizon
  metrics/model_summary.csv        mean/median metrics and ranks
  metrics/conformal_coverage.csv   test coverage & width for 50/80/90% intervals
  metrics/conformal_quantiles.csv  calibration residual quantiles
  metrics/neural_history.json      neural training curves
  models/...                       fitted models (tabular + sequence state dicts)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.config import (  # noqa: E402
    ARTIFACTS,
    CONFORMAL_LEVELS,
    HORIZONS,
    MODELS_DIR,
    POLLUTANTS,
)
from aqf.features import (  # noqa: E402
    add_split,
    build_origin_base,
    build_sequence_data,
    feature_columns,
    load_panel,
    model_frame,
    sequence_indices,
    timeseries_stations,
    station_index_map,
)
from aqf.models import (  # noqa: E402
    LSTMForecaster,
    NBeatsForecaster,
    fit_linear,
    fit_rf,
    fit_xgb,
    predict_torch,
    train_torch_model,
)

warnings.filterwarnings("ignore", category=FutureWarning)

METRICS_DIR = ARTIFACTS / "metrics"
TABULAR_DIR = MODELS_DIR / "tabular"
SEQ_DIR = MODELS_DIR / "sequence"
LEVELS = CONFORMAL_LEVELS

metric_rows: list[dict] = []
conf_rows: list[dict] = []
quant_rows: list[dict] = []
neural_history: dict = {}


def save_partial() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(METRICS_DIR / "model_metrics.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(METRICS_DIR / "conformal_coverage.csv", index=False)
    pd.DataFrame(quant_rows).to_csv(METRICS_DIR / "conformal_quantiles.csv", index=False)
    if neural_history:
        with open(METRICS_DIR / "neural_history.json", "w") as fh:
            json.dump(neural_history, fh, indent=2)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))


def conformal_stats(y_cal, p_cal, y_test, p_test, levels=LEVELS):
    r_cal = np.asarray(y_cal, dtype=np.float64) - np.asarray(p_cal, dtype=np.float64)
    r_test = np.asarray(y_test, dtype=np.float64) - np.asarray(p_test, dtype=np.float64)
    out = []
    for level in levels:
        alpha = 1.0 - level
        q_lo = float(np.quantile(r_cal, alpha / 2.0))
        q_hi = float(np.quantile(r_cal, 1.0 - alpha / 2.0))
        coverage = float(np.mean((r_test >= q_lo) & (r_test <= q_hi)))
        out.append((level, q_lo, q_hi, coverage, q_hi - q_lo))
    return out


def record(
    model: str,
    weather: str,
    pollutant: str,
    horizon: int,
    y_cal,
    p_cal,
    y_test,
    p_test,
    extra: str = "",
) -> dict:
    mae, rmse = metrics(y_test, p_test)
    metric_rows.append(
        {
            "model": model,
            "weather": weather,
            "pollutant": pollutant,
            "horizon": horizon,
            "split": "test",
            "n_train": None,
            "n_calib": len(y_cal),
            "n_test": len(y_test),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
        }
    )
    for level, q_lo, q_hi, coverage, width in conformal_stats(y_cal, p_cal, y_test, p_test):
        conf_rows.append(
            {
                "model": model,
                "weather": weather,
                "pollutant": pollutant,
                "horizon": horizon,
                "level": level,
                "coverage": round(coverage, 4),
                "mean_width": round(width, 4),
                "n_test": len(y_test),
            }
        )
        quant_rows.append(
            {
                "model": model,
                "weather": weather,
                "pollutant": pollutant,
                "horizon": horizon,
                "level": level,
                "q_low": round(q_lo, 4),
                "q_high": round(q_hi, 4),
            }
        )
    print(
        f"  [{pollutant}][h={horizon:2d}][{weather:>15}] {model:<18} "
        f"MAE {mae:5.2f} RMSE {rmse:5.2f} n={len(y_test):,} {extra}",
        flush=True,
    )
    return {"mae": mae, "rmse": rmse}


def train_tabular(pollutant: str, panel, base, skip_tabular: bool = False) -> None:
    for horizon in HORIZONS:
        for include_weather in (False, True):
            wx_tag = "with_weather" if include_weather else "without_weather"
            frame = add_split(model_frame(panel, base, pollutant, horizon, include_weather))
            feats = feature_columns(include_weather)
            tr = frame[frame["split"] == "train"]
            ca = frame[frame["split"] == "calib"]
            te = frame[frame["split"] == "test"]
            ytr = tr["target"].to_numpy(dtype=np.float64)
            yca = ca["target"].to_numpy(dtype=np.float64)
            yte = te["target"].to_numpy(dtype=np.float64)
            Xtr, Xca, Xte = tr[feats], ca[feats], te[feats]

            if not include_weather:
                # ---- baselines (do not use weather; evaluated once) -----------
                p_ca = ca["lag_0"].to_numpy(dtype=np.float64)
                p_te = te["lag_0"].to_numpy(dtype=np.float64)
                record("persistence", "none", pollutant, horizon, yca, p_ca, yte, p_te)

                clim = tr.groupby(["station_idx", "hour"])["y_origin"].mean()
                overall = tr.groupby("station_idx")["y_origin"].mean()

                def _hist_pred(part: pd.DataFrame) -> np.ndarray:
                    keys = pd.MultiIndex.from_arrays(
                        [part["station_idx"].to_numpy(), ((part["hour"] + horizon) % 24).to_numpy()]
                    )
                    p = clim.reindex(keys).to_numpy(dtype=np.float64)
                    fallback = part["station_idx"].map(overall).to_numpy(dtype=np.float64)
                    return np.where(np.isnan(p), fallback, p)

                record(
                    "historical_average", "none", pollutant, horizon,
                    yca, _hist_pred(ca), yte, _hist_pred(te),
                )

            if skip_tabular:
                continue

            # ---- linear regression --------------------------------------------
            t0 = time.time()
            lr = fit_linear(Xtr, ytr, feats)
            p_ca = lr.predict(Xca[feats])
            p_te = lr.predict(Xte[feats])
            joblib.dump(lr, TABULAR_DIR / f"linear_regression_{pollutant}_{wx_tag}_h{horizon}.joblib")
            record("linear_regression", wx_tag, pollutant, horizon, yca, p_ca, yte, p_te, f"({time.time() - t0:.1f}s)")

            # ---- random forest -------------------------------------------------
            t0 = time.time()
            rf = fit_rf(Xtr, ytr, feats)
            p_ca = rf.predict(Xca[feats].to_numpy(dtype=np.float32))
            p_te = rf.predict(Xte[feats].to_numpy(dtype=np.float32))
            joblib.dump(rf, TABULAR_DIR / f"random_forest_{pollutant}_{wx_tag}_h{horizon}.joblib")
            record("random_forest", wx_tag, pollutant, horizon, yca, p_ca, yte, p_te, f"({time.time() - t0:.1f}s)")

            # ---- xgboost --------------------------------------------------------
            t0 = time.time()
            xgb = fit_xgb(Xtr, ytr, feats)
            p_ca = xgb.predict(Xca[feats])
            p_te = xgb.predict(Xte[feats])
            joblib.dump(xgb, TABULAR_DIR / f"xgboost_{pollutant}_{wx_tag}_h{horizon}.joblib")
            record("xgboost", wx_tag, pollutant, horizon, yca, p_ca, yte, p_te, f"({time.time() - t0:.1f}s)")

            del lr, rf, xgb

            save_partial()
        print(f"--- finished {pollutant} horizon {horizon} tabular ---", flush=True)


def train_neural(pollutant: str, panel, station_ids: list[str], include_weather: bool) -> None:
    wx_tag = "with_weather" if include_weather else "without_weather"
    seq = build_sequence_data(panel, pollutant, station_ids, include_weather=include_weather)
    T = seq.T
    meta = {
        "station_ids": station_ids,
        "lookback": seq.lookback,
        "n_horizons": seq.n_horizons,
        "include_weather": include_weather,
        "aqi_mean": seq.aqi_mean,
        "aqi_std": seq.aqi_std,
        "wx_mean": seq.wx_mean.tolist(),
        "wx_std": seq.wx_std.tolist(),
        "weather_features": seq.weather_features,
        "T": seq.T,
    }
    with open(MODELS_DIR / f"sequence_meta_{pollutant}_{wx_tag}.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    train_idx = sequence_indices(seq, [2022, 2023], min_targets=6, stride=2, exclude_months=[12])
    val_idx = sequence_indices(seq, [2023], min_targets=6, stride=1, months=[12])
    calib_idx = sequence_indices(seq, [2024], min_targets=1, stride=1)
    test_idx = sequence_indices(seq, [2025], min_targets=1, stride=1)
    print(
        f"\n=== Neural {pollutant} [{wx_tag}] train={len(train_idx):,} val={len(val_idx):,} "
        f"calib={len(calib_idx):,} test={len(test_idx):,} ===",
        flush=True,
    )

    s_cal, t_cal = calib_idx // T, calib_idx % T
    s_tst, t_tst = test_idx // T, test_idx % T

    builders = {
        "lstm": lambda: LSTMForecaster(
            input_size=seq.past.shape[2],
            n_stations=len(station_ids),
            n_horizons=seq.n_horizons,
            hidden=48,
            use_weather=include_weather,
        ),
        "nbeats": lambda: NBeatsForecaster(
            lookback=seq.lookback,
            n_stations=len(station_ids),
            n_horizons=seq.n_horizons,
            hidden=128,
            n_blocks=3,
            use_weather=include_weather,
        ),
    }

    for name, builder in builders.items():
        t0 = time.time()
        torch.manual_seed(42)
        model = builder()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"--- {name} ({pollutant}, {wx_tag}) params={n_params:,} ---", flush=True)
        model, history = train_torch_model(
            model, seq, train_idx, val_idx, epochs=12, batch_size=512, lr=1e-3, patience=3,
            label=name,
        )
        neural_history[f"{name}_{pollutant}_{wx_tag}"] = history
        torch.save(model.state_dict(), SEQ_DIR / f"{name}_{pollutant}_{wx_tag}.pt")

        pred_cal = predict_torch(model, seq, calib_idx)
        pred_tst = predict_torch(model, seq, test_idx)
        for hi, horizon in enumerate(HORIZONS):
            y_c = seq.y_raw[s_cal, t_cal + horizon]
            ok_c = ~np.isnan(y_c)
            y_t = seq.y_raw[s_tst, t_tst + horizon]
            ok_t = ~np.isnan(y_t)
            record(
                name, wx_tag, pollutant, horizon,
                y_c[ok_c].astype(np.float64), pred_cal[ok_c, hi].astype(np.float64),
                y_t[ok_t].astype(np.float64), pred_tst[ok_t, hi].astype(np.float64),
                f"(total {time.time() - t0:.0f}s)",
            )
        save_partial()
        del model, pred_cal, pred_tst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pollutants", nargs="+", default=list(POLLUTANTS))
    parser.add_argument("--skip-tabular", action="store_true")
    parser.add_argument("--skip-neural", action="store_true")
    args = parser.parse_args()

    for d in (METRICS_DIR, TABULAR_DIR, SEQ_DIR):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    panel = load_panel()
    stations = timeseries_stations()
    station_ids = stations["station_id"].tolist()
    smap = station_index_map(stations)

    for pollutant in args.pollutants:
        print(f"\n########## Pollutant: {pollutant} ##########", flush=True)
        if not args.skip_tabular:
            base = build_origin_base(panel, pollutant, station_ids, smap)
            train_tabular(pollutant, panel, base)
            del base
        if not args.skip_neural:
            for include_weather in (False, True):
                train_neural(pollutant, panel, station_ids, include_weather)
        save_partial()

    # ---------------- summary table -------------------------------------------
    mt = pd.DataFrame(metric_rows)
    if len(mt):
        mt.to_csv(METRICS_DIR / "model_metrics.csv", index=False)
        key = ["pollutant", "model", "weather"]
        summ = (
            mt.groupby(key, as_index=False)
            .agg(mae_mean=("mae", "mean"), rmse_mean=("rmse", "mean"), n_test_mean=("n_test", "mean"))
        )
        piv = mt.pivot_table(index=key, columns="horizon", values="mae")
        for h in (1, 6, 12):
            summ[f"mae_h{h}"] = summ.set_index(key).index.map(piv[h]).astype(float)
        summ["rank_pollutant"] = summ.groupby("pollutant")["mae_mean"].rank(method="min").astype(int)
        for col in ("mae_mean", "rmse_mean", "mae_h1", "mae_h6", "mae_h12", "n_test_mean"):
            summ[col] = summ[col].round(3)
        summ = summ.sort_values(["pollutant", "mae_mean"]).reset_index(drop=True)
        summ.to_csv(METRICS_DIR / "model_summary.csv", index=False)
        print("\n===== SUMMARY (mean over 12 horizons) =====")
        print(summ.to_string(index=False))
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
