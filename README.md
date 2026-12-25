# 12-Hour+ Air Quality Forecasting (California)

An end-to-end AI system that forecasts hourly air quality for the next **12 hours** at California monitoring stations and explains the forecast in plain language. It compares seven forecasting approaches, adds calibrated uncertainty ranges, predicts unhealthy-air alerts, generates a spatial ozone heat map with a conditional diffusion model, and answers questions with a **local** LLM (no API key).

**Live dashboard:** [https://abdelrhman632.github.io/air-quality-forecasting/](https://abdelrhman632.github.io/air-quality-forecasting/) — interactive static export (map, forecast chart, heat-map overlay, pre-generated local-LLM Q&A, evaluation tables). The full Streamlit app with live chat is in this repository (`app.py`) and runs with `streamlit run app.py` or the included Dockerfile.

> Predictive Analytics course project — team: Youssef Hany (221005893) · Abdelrhman Yasser (221004349).

![Static dashboard screenshot](artifacts/figures/static_site_screenshot.png)

## What is in this repository

| Component | What it does |
|---|---|
| **Forecasting models** | Persistence, historical average, linear regression, random forest, XGBoost, LSTM and N-BEATS. Learned models are trained with and without weather features (weather ablation). |
| **Dataset** | 4 years (2022–2025) of hourly US EPA AirData observations (PM2.5 + ozone) and NASA POWER hourly meteorology for 15 California stations, plus a 24-station South Coast ozone network. |
| **Uncertainty** | Split-conformal prediction intervals (50% / 80% / 90%) for overall AQI, calibrated on 2024, evaluated on the held-out test year 2025. |
| **Alerts** | A separate XGBoost classifier estimates the probability that overall AQI exceeds 100 (unhealthy for sensitive groups) at every future hour. |
| **Explainability** | TreeSHAP feature attributions for the weather-enabled XGBoost models. |
| **Heat map** | A conditional DDPM (small U-Net on a 32×32 grid) generates South Coast ozone fields conditioned on station forecasts, weather, an availability mask and an IDW prior; multiple samples show spatial uncertainty. |
| **NLP assistant** | Local Ollama model `qwen3:4b-instruct` extracts intent/location and answers questions grounded on the forecast JSON; deterministic fallbacks keep it working without Ollama. |
| **Interactive apps** | `app.py` (Streamlit: clickable map, forecast chart, heat-map overlay, chat, evaluation dashboard) and `docs/` (static GitHub Pages export of the dashboard). |
| **Deployment** | GitHub Pages (static dashboard, live) + `Dockerfile` for the full Streamlit app. |

## Results at a glance

All numbers are on the held-out **2025** test year (train = 2022–2023, calibration = 2024, test = 2025); errors are in AQI points.

### Point forecasts — mean over horizons 1–12 (lower is better)

| Model | PM2.5 MAE | PM2.5 RMSE | Ozone MAE | Ozone RMSE |
|---|---:|---:|---:|---:|
| **N-BEATS (with weather)** ★ | **10.31** | **13.87** | **5.46** | **8.51** |
| XGBoost (with weather) | 10.35 | 13.86 | 5.62 | 8.65 |
| LSTM (with weather) | 10.41 | 13.97 | 5.66 | 8.59 |
| Random forest (with weather) | 10.62 | 14.20 | 5.84 | 9.02 |
| Linear regression (with weather) | 11.23 | 14.96 | 7.50 | 10.97 |
| Persistence (no weather) | 13.48 | 18.39 | 14.99 | 22.96 |
| Historical average (no weather) | 16.45 | 21.08 | 10.95 | 16.03 |

★ **Selected approach: N-BEATS with weather** — best average rank across both pollutants (rank 1 for PM2.5 and ozone). Combining its PM2.5 and ozone sub-indices into an overall AQI forecast gives a mean test MAE of **9.14** (6.18 at +1h → 10.09 at +12h) and mean RMSE of 13.35.

![Model comparison](artifacts/figures/model_comparison.png)

### Weather ablation — mean test MAE (with weather → without weather)

| Model | PM2.5 | Ozone |
|---|---|---|
| Linear regression | 11.24 → 11.39 | 7.50 → 7.65 |
| Random forest | 10.62 → 10.98 | 5.84 → 6.20 |
| XGBoost | 10.35 → 10.91 | 5.62 → 6.06 |
| LSTM | 10.41 → 10.89 | 5.66 → 6.39 |
| N-BEATS | 10.31 → 10.82 | 5.46 → 6.03 |

Weather features improve **every** learned model on both pollutants (largest gain: LSTM on ozone, −0.73 MAE).

![Forecast example](artifacts/figures/forecast_example.png)

### Prediction intervals — split conformal, overall AQI (selected N-BEATS)

| Nominal level | Mean test coverage | Range across horizons | Mean width (AQI points) |
|---|---:|---:|---:|
| 50% | 51.4% | 51.1–51.6% | 13.3 |
| 80% | 81.6% | 81.4–81.7% | 29.6 |
| 90% | 91.2% | 91.0–91.4% | 41.9 |

Residual quantiles from 2024 are applied unchanged to 2025; coverage is close to nominal at every horizon.

### Unhealthy-air alert classifier (overall AQI > 100 at hour t + h)

One pooled XGBoost classifier over horizons 1–12; probability threshold **0.25** tuned on 2024 and applied unchanged to 2025 (test positive rate 2.57%).

| Metric | Value |
|---|---:|
| ROC-AUC (per hour) | 0.965 |
| PR-AUC (per hour) | 0.551 |
| Brier score | 0.016 |
| Precision / recall / F1 @ 0.25 | 0.500 / 0.563 / 0.529 |
| Event-level ROC-AUC (any unhealthy hour in next 12h) | 0.950 |
| Event-level PR-AUC | 0.740 |
| Event-level precision / recall / F1 @ 0.25 | 0.734 / 0.588 / 0.653 |

### Conditional DDPM ozone heat map — held-out stations (South Coast, test 2025)

The DDPM is a residual refinement on top of an IDW prior (it learns weather/context-driven corrections to the interpolation). Evaluated on **160 test hours**, **4 samples** per field, with 4 stations held out of the conditioning mask (West Los Angeles, Pasadena, Fontana, Temecula; 640 held-out observations).

| | DDPM mean field | IDW baseline |
|---|---:|---:|
| MAE (AQI) | **8.69** | 9.06 |
| RMSE (AQI) | **13.11** | 14.33 |
| Bias (AQI) | 0.17 | 1.74 |

DDPM beats IDW at 3 of 4 held-out stations (West Los Angeles 7.91 vs 8.22, Fontana 9.02 vs 9.40, Temecula 11.50 vs 12.71; Pasadena 6.35 vs 5.92). Mean sample std is 4.61 AQI and correlates 0.30 with absolute error, giving a useful spatial uncertainty map.

![Diffusion example](artifacts/figures/diffusion_example.png)

![DDPM forecast heat maps](artifacts/figures/heatmap_forecast_example.png)

### SHAP — top features of the weather-enabled XGBoost models at horizon +6h (mean |SHAP|, AQI points)

- **PM2.5:** 24h rolling mean (7.25), current AQI lag (4.63), local hour (2.26), wind speed (1.61), precipitation (1.32), station (1.23).
- **Ozone:** hour-of-day sine (3.92), temperature (3.90), 24h rolling mean (3.16), current AQI lag (2.74), hour-of-day cosine (2.65), zonal wind (1.93).

### NLP assistant — 21 labelled test questions

| Mode | Intent accuracy | Location / status accuracy | Grounded answer checks | All checks |
|---|---:|---:|---:|---:|
| Local LLM pipeline (`qwen3:4b-instruct` + rules) | 100% | 100% | 100% | 21/21 |
| Template-only fallback (no LLM) | 100% | 100% | 100% | 21/21 |

In the LLM mode, 17 answers were generated by the local model and 4 by the template path (unavailable places and “ask for location” cases). The test set covers all intents, 13 known locations, 3 out-of-coverage places, and default-station behaviour; it is small and purpose-built for this project.

## Interactive apps

### Static dashboard (live on GitHub Pages)

[docs/](docs/) is a self-contained static export served at **https://abdelrhman632.github.io/air-quality-forecasting/** via GitHub Pages (branch `main`, `/docs`). It includes:
- Leaflet station map coloured by predicted AQI category for a selectable forecast hour; clicking a station switches the panel.
- Forecast chart (Plotly) with 50/80/90% intervals, PM2.5 / ozone sub-indices and the unhealthy threshold; hourly table.
- DDPM ozone heat-map overlay (mean or uncertainty) for the South Coast region.
- Reference answers from the local-LLM assistant (pre-generated) and the full evaluation tables/figures.

Rebuild it from the artifacts with `python scripts/12_build_static_site.py`.

### Streamlit app (full interactive app, live local LLM chat)

```bash
pip install -r requirements.txt        # lightweight runtime dependencies only
streamlit run app.py
```

![Streamlit app screenshot](artifacts/figures/streamlit_app_screenshot.png)

Tabs: **Forecast map & station** (map + chart + cards + table), **Ask about the forecast** (live local-LLM chat grounded on the selected station's forecast), **Model evaluation**, **About & data**. The app reads only committed artifacts (`artifacts/forecasts.json`, `artifacts/heatmaps.npz`, `artifacts/metrics/`, `artifacts/figures/`), so it starts instantly and does not need training data or fitted models.

The chat uses a local Ollama server (`http://localhost:11434`, model `qwen3:4b-instruct`; override with `OLLAMA_HOST` / `OLLAMA_MODEL`). If Ollama is not available the chat automatically falls back to deterministic grounded template answers.

**Deploying the full Streamlit app** (GitHub Pages cannot run Python servers):
- **Docker** (any container host — Cloud Run, Render, Railway, Fly.io, VPS):
  ```bash
  docker build -t aqf-demo .
  docker run -p 8080:8080 aqf-demo      # http://localhost:8080
  ```
- **Streamlit Community Cloud / Hugging Face Spaces:** point the service at this repository (main file `app.py`); `requirements.txt` contains only the lightweight runtime dependencies. On hosts without a local Ollama server the chat uses the template fallback (or set `OLLAMA_HOST` to a reachable Ollama endpoint).

### Forecast origin of the demo

The demo shows a historical case-study origin: **2025-05-10 08:00 PDT** (`2025-05-10 15:00 UTC`), the morning of a California pollution episode in which the alert classifier flags elevated unhealthy-air risk for the afternoon at 7 of 15 stations (Rubidoux p = 0.96, Mira Loma 0.95, Visalia 0.74, Victorville 0.63, Los Angeles 0.55, Fresno 0.42, Modesto 0.28). It is not a live feed.

## Data

Sources:
- **Pollution:** US EPA AirData hourly files (`hourly_88101_*.zip` for PM2.5, `hourly_44201_*.zip` for ozone; 2022–2025) and annual monitor metadata (`annual_conc_by_monitor_*.zip`) — <https://aqs.epa.gov/aqsweb/airdata/download_files.html>.
- **Weather:** NASA POWER hourly point API (`T2M`, `RH2M`, `WS10M`, `WD10M`, `PRECTOTCORR`), 2022-01-01 → 2026-01-01 UTC — <https://power.larc.nasa.gov/>.

Preparation (`scripts/01`–`04`):
- Keep California rows (`State Code = 06`), convert ozone ppm → ppb, clip small negative instrument noise at zero and average multiple POCs per site-hour.
- **Time-series stations (15):** selected to have ≥ 80% hourly completeness for *both* pollutants over 2022–2025 and cover California's major air basins: Los Angeles, Anaheim, Mira Loma, Rubidoux, Victorville, Thousand Oaks, Santa Barbara, Fresno, Visalia, Sacramento, Stockton, Modesto, Salinas, Santa Cruz, San Diego.
- **Diffusion region (24 ozone stations):** South Coast Air Basin urban box (lat 33.55–34.45, lon −118.75 to −116.75; Los Angeles, Orange, Riverside and San Bernardino counties) with ≥ 85% ozone completeness. Ozone was chosen because its monitoring network is much denser than PM2.5 in this region.
- Weather and pollution are aligned by station and UTC hour on the full 35,064-hour grid (4 local Pacific calendar years including the 2024 leap year). The union of both sets is 35 stations; all have NASA POWER hourly weather.

**AQI target.** Hourly pollutant sub-indices are computed with the official EPA breakpoint tables (2024 PM2.5 revision) applied directly to hourly concentrations — PM2.5 in µg/m³ and ozone in ppb — and overall AQI is the maximum sub-index; the main pollutant is the argmax. *Simplification:* the official daily AQI uses 24-hour PM2.5 and 8-hour ozone averages; the hourly breakpoint application is an "hourly AQI proxy" used throughout this MVP.

**Splits (by local calendar year of the forecast origin):**

| Split | Years | Use |
|---|---|---|
| Train | 2022–2023 | model fitting (sequence models hold out Dec 2023 for early stopping) |
| Calibration | 2024 | conformal residual quantiles & alert threshold tuning only |
| Test | 2025 | held-out evaluation |

**Future weather caveat.** Models use weather at the target hour `t+h`; for historical data these are NASA POWER reanalysis values, i.e. an *oracle-weather* assumption. In a production system these inputs would be replaced by weather forecasts available at prediction time.

## Models

Features (`aqf/features.py`):
- **Tabular (direct per-horizon, h = 1..12):** 7 AQI lags (`t..t-6`, small gaps interpolated up to 6 h), 24-hour rolling mean and standard deviation, calendar fields (hour, day of week, month, sin/cos hour and day-of-year), station index; weather-enabled variants add 6 weather features at the target hour (temperature, humidity, wind speed, wind u/v components, precipitation).
- **Sequence (LSTM, N-BEATS):** 24-hour look-back window of normalised AQI, calendar sin/cos terms and (in the weather variant) past weather; weather variants also receive the next 12 hours of weather. Targets are the next 12 hourly AQI values (masked MSE for occasional missing observations).

| Model | Implementation / settings |
|---|---|
| Persistence | Last observed AQI carried forward (no weather) |
| Historical average | Training-period mean AQI by station × local hour-of-day for the target hour (no weather) |
| Linear regression | Standardised numeric features + one-hot station |
| Random forest | 50 trees, max depth 12, `max_features=0.4`, `max_samples=0.5`, `min_samples_leaf=10` |
| XGBoost | 300 trees, depth 6, learning rate 0.05, subsample/colsample 0.8, `hist` |
| LSTM | 1-layer LSTM, hidden 48, station embedding, future-weather MLP, 12 outputs; Adam 1e-3, batch 512, ≤ 12 epochs, early stopping |
| N-BEATS | Compact generic N-BEATS: 3 blocks, hidden 128, 24-hour AQI backcast, 12-hour forecast, exogenous station/calendar/future-weather covariates |

Tabular models use 12 separate direct models per (model, pollutant, weather) combination — one per horizon; sequence models are single 12-output models. Fitted model binaries (`artifacts/models/`) are git-ignored (~0.8 GB); rerun `scripts/05_train_models.py` to recreate them. The demo apps only need the committed artifacts.

**Conditional DDPM (`aqf/diffusion.py`).** 32×32 grid, linear-variance DDPM with T = 200 and a 9-channel-conditioned U-Net (base 24 channels, ~496k parameters; sparse station values, availability mask, IDW prior field, 4 IDW weather grids, local hour sin/cos). Targets are hourly ozone-AQI fields (IDW of all reporting stations); diffusion runs on the residual above the IDW prior of the visible stations, and the prior is added back during DDIM sampling (25 steps). Trained 2,000 steps, batch 32 (≈11 min on CPU). During training, each station is randomly hidden from the conditioning with probability 0.25 so the model learns to fill missing stations. Auxiliary XGBoost ozone forecasts for the 24 region stations condition the demo heat maps (the time-series models cover the 15 main stations only).

## Evaluation

- **Point forecasts:** MAE and RMSE per horizon, averaged over horizons 1–12. Baselines do not use weather.
- **Uncertainty:** split-conformal intervals. Residual quantiles are computed on the 2024 calibration year per horizon and applied to 2025; empirical coverage and mean interval width are reported (per-pollutant models in `artifacts/metrics/conformal_coverage.csv`, overall-AQI combination of the selected model in `artifacts/metrics/overall_conformal_coverage.csv`).
- **Alerts:** one pooled XGBoost classifier over (station, origin, horizon) rows for `overall AQI > 100` (3.0M training rows, 1.5M test rows). Threshold tuned on 2024 to maximise F1, then applied unchanged to 2025. Reported: ROC-AUC, PR-AUC, Brier, precision/recall/F1, confusion counts and an event-level view (any unhealthy hour in the next 12 hours).
- **SHAP:** exact TreeSHAP contributions (`pred_contribs=True`) for weather-enabled XGBoost models at horizons +1h and +6h on 2,000 sampled test rows.
- **Diffusion:** four held-out stations are excluded from the conditioning mask; generated fields (mean of 4 samples) and IDW from the remaining stations are compared with the held-out station observations on 160 test hours in 2025.
- **NLP:** 21 labelled questions covering intents, known locations, unknown locations, default-station behaviour and answer-pattern checks; evaluated for the local-LLM pipeline and the template fallback (`scripts/10_eval_nlp.py`).

## Project structure

```
air-quality-forecasting/
├── app.py                        Streamlit app (map, chart, chat, evaluation)
├── Dockerfile                    container image for the Streamlit app
├── requirements.txt              lightweight runtime dependencies (app / Docker / Streamlit Cloud)
├── requirements-full.txt         full pipeline dependencies (data prep, training, analysis)
├── docs/                         static dashboard deployed on GitHub Pages
│   ├── index.html, style.css, app.js
│   ├── data/                     forecasts, heat-map layers, evaluation tables, QA examples
│   └── figures/
├── aqf/
│   ├── config.py                 paths, years, stations, demo origin, diffusion settings
│   ├── aqi.py                    EPA AQI breakpoints and categories
│   ├── data.py                   EPA AirData + NASA POWER loading/downloading
│   ├── features.py               tabular & sequence feature builders
│   ├── models.py                 linear / RF / XGBoost, LSTM, N-BEATS, training helpers
│   ├── alert.py                  alert classifier features
│   ├── diffusion.py              conditional DDPM (U-Net, DDIM sampler, region data)
│   ├── forecast.py               forecast assembly, conformal intervals, region models
│   └── nlp.py                    local-LLM Q&A, intent/location parsing, fallbacks
├── scripts/
│   ├── 01_download_epa.py        download EPA hourly + monitor metadata zips (~530 MB)
│   ├── 02_prepare_stations.py    filter California, select stations, hourly panel
│   ├── 03_download_weather.py    NASA POWER weather for 35 stations
│   ├── 04_build_dataset.py       merge, AQI targets, calendar fields
│   ├── 05_train_models.py        train/evaluate all 7 approaches + weather ablation
│   ├── 06_train_alert.py         train/evaluate unhealthy-air alert classifier
│   ├── 07_explain_shap.py        TreeSHAP explanations & summary plots
│   ├── 08_train_diffusion.py     train conditional DDPM and evaluate held-out stations
│   ├── 09_build_forecasts.py     demo forecasts, intervals, alert probs, heat maps
│   ├── 10_eval_nlp.py            NLP test-set evaluation (LLM and template modes)
│   ├── 11_make_figures.py        static README figures
│   └── 12_build_static_site.py   export artifacts into the static GitHub Pages dashboard
├── artifacts/                    committed results: forecasts.json, heatmaps.npz, metrics/, figures/
├── tests/test_core.py            offline unit tests (AQI breakpoints, NLP rules)
├── data/                         raw + processed data (git-ignored, rebuilt by scripts 01–04)
└── LICENSE
```

## Reproducing from scratch

Tested with Python 3.10 on Windows (CPU only; the downloads, processed data and fitted models take ~1.5 GB of disk). Approximate runtime on a 16-thread desktop CPU: data download/prep ~10 min, model training ~21 min, DDPM ~12 min, remaining scripts ~5 min.

```bash
python -m pip install -r requirements-full.txt
python scripts/01_download_epa.py
python scripts/02_prepare_stations.py
python scripts/03_download_weather.py
python scripts/04_build_dataset.py
python scripts/05_train_models.py
python scripts/06_train_alert.py
python scripts/07_explain_shap.py
python scripts/08_train_diffusion.py
python scripts/09_build_forecasts.py
python scripts/10_eval_nlp.py
python scripts/11_make_figures.py
python scripts/12_build_static_site.py
python -m unittest tests.test_core -v
streamlit run app.py
```

Notes:
- `scripts/10_eval_nlp.py` and `12_build_static_site.py` use the local Ollama server with `qwen3:4b-instruct` for the LLM mode; without Ollama they still run and use the template fallback. Set `OLLAMA_MODEL` / `OLLAMA_HOST` environment variables to use a different model or host.
- Raw data (~530 MB zips + processed parquet files) and fitted model binaries are excluded from git by `.gitignore`; the committed `artifacts/` contain the forecasts, heat maps, metrics and figures used by the apps.

## Limitations & notes

- **Hourly AQI proxy** — official AQI averaging windows (24 h PM2.5, 8 h ozone) are not applied; breakpoints are applied to hourly values.
- **Oracle weather** — future-hour weather features come from NASA POWER reanalysis for both training and evaluation; real deployments need forecast weather at prediction time.
- **Demo origin** — forecasts shown in the apps start at a historical case-study hour (2025-05-10 08:00 PDT); this is a replay, not a live feed.
- **Extreme episodes** — AQI regressors smooth extremes (e.g., holiday fireworks or wildfire smoke spikes are under-predicted); the separate alert classifier can flag elevated unhealthy-air probability even when the smoothed AQI forecast peaks below 100.
- **Coverage** — only 15 California stations with ≥ 80% completeness for both pollutants were modelled; other locations return "unavailable".
- **Diffusion heat map** — coarse 32×32 grid over the South Coast ozone network, trained on IDW-derived fields, evaluated at four held-out stations; an MVP spatial model, not an operational dispersion model. The demo heat maps are conditioned on auxiliary XGBoost ozone forecasts for the 24 region stations.
- **Local LLM** — `qwen3:4b-instruct` runs on localhost through Ollama; answers are grounded on the retrieved forecast JSON, and deterministic templates answer when Ollama is unavailable. On cloud hosts without Ollama the chat uses the template fallback.

## Team

- Youssef Hany (221005893)
- Abdelrhman Yasser (221004349)

Data sources: [US EPA AirData](https://www.epa.gov/aqs) · [NASA POWER](https://power.larc.nasa.gov/). Code released under the [MIT License](LICENSE).
