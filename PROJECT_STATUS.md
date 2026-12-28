# Project Status & File Completion Checklist

**Project:** 12-Hour+ Air Quality Forecasting (California) — Predictive Analytics course project  
**Team:** Youssef Hany (221005893) · Abdelrhman Yasser (221004349)  
**Last verified:** 28 December 2026  
**Repository:** https://github.com/abdelrhman632/air-quality-forecasting  
**Live dashboard:** https://abdelrhman632.github.io/air-quality-forecasting/

This file records, file by file, what has been completed and where its outputs live. Status legend: ✅ complete · 🔁 regenerated automatically (hourly live workflow) · ⚪ git-ignored / reproducible data (recreated by scripts).

---

## 1. Completion by project requirement (from the proposal)

| Requirement | Status | Where to verify |
|---|---|---|
| 12-hour+ hourly AQI forecasts for California stations | ✅ Complete | `docs/` dashboard (live + historical modes), Streamlit app, `artifacts/forecasts.json` |
| ~4 years of historical US pollution + weather data | ✅ Complete (2022–2025, 35,064 hours; 15 time-series stations + 24 South Coast ozone stations) | `scripts/01–04`, `aqf/data.py` |
| Compare statistical, ML and deep learning models | ✅ Complete — persistence, historical average, linear regression, random forest, XGBoost, LSTM, N-BEATS | `scripts/05_train_models.py`, `artifacts/metrics/model_summary.csv` |
| Tune/compare models with MAE & RMSE; weather ablation | ✅ Complete | `artifacts/metrics/model_metrics.csv`, `model_summary.csv`, `artifacts/figures/model_comparison.png` |
| Main pollutant, cleanest window, unhealthy alert, uncertainty range | ✅ Complete | `artifacts/forecasts.json`, `docs/data/live.json`, both apps |
| Prediction ranges evaluated against actual observations | ✅ Complete — split conformal 50/80/90%, calibrated 2024, tested 2025 | `artifacts/metrics/overall_conformal_coverage.csv`, `conformal_coverage.csv` |
| Separate unhealthy-air alert classification model | ✅ Complete — pooled XGBoost classifier, threshold tuned on 2024 | `scripts/06_train_alert.py`, `artifacts/metrics/alert_metrics.json` |
| SHAP feature importance | ✅ Complete — TreeSHAP for XGBoost at +1h and +6h | `scripts/07_explain_shap.py`, `artifacts/metrics/shap_importance.csv`, `artifacts/figures/shap_summary_*.png` |
| Conditional DDPM (U-Net) spatial heat map, IDW comparison at held-out stations | ✅ Complete — South Coast ozone, 32×32 grid, 4 held-out stations | `scripts/08_train_diffusion.py`, `aqf/diffusion.py`, `artifacts/metrics/diffusion_metrics.json`, `artifacts/figures/diffusion_example.png` |
| NLP assistant: intent + location, retrieval, grounded answer, unavailable handling | ✅ Complete — static chatbox (JS) + Streamlit local Ollama `qwen3:4b-instruct` | `aqf/nlp.py`, `docs/chat.js`, `scripts/10_eval_nlp.py`, `artifacts/metrics/nlp_eval.json` |
| Interactive map dashboard | ✅ Complete — Leaflet map, forecast chart, heat-map overlay, table; live + historical modes | https://abdelrhman632.github.io/air-quality-forecasting/ |
| Live current conditions from an external API | ✅ Complete — Open-Meteo Air Quality API refreshed in browser on page load; hourly GitHub Actions live forecast | `scripts/live_update.py`, `.github/workflows/live-update.yml` |
| Deployment to a public domain | ✅ Complete — GitHub Pages static dashboard (+ Dockerfile / instructions for Streamlit app) | https://abdelrhman632.github.io/air-quality-forecasting/ |
| Report with work division | ✅ Complete — 12-page PDF report & HTML source | `reports/Air_Quality_Forecasting_Report_and_Work_Division.pdf` |
| Tests | ✅ Complete — 5 unit tests passing | `python -m unittest tests.test_core -v` |

---

## 2. File-by-file status

### 2.1 Root & configuration

| File | Purpose | Status |
|---|---|---|
| `README.md` | Project overview, results, live mode, apps, structure, reproduction, limitations | ✅ Complete |
| `PROJECT_STATUS.md` | This completion checklist | ✅ Complete |
| `app.py` | Streamlit app (map, forecast chart, local-LLM chat, evaluation dashboard; historical case study) | ✅ Complete |
| `Dockerfile` | Container image for the Streamlit demo (slim runtime dependencies) | ✅ Complete |
| `requirements.txt` | Lightweight runtime dependencies for the Streamlit demo only | ✅ Complete |
| `requirements-full.txt` | Full pipeline dependencies (data prep, training, evaluation) | ✅ Complete |
| `requirements-live.txt` | Dependencies of the hourly live-update workflow (CPU torch installed separately) | ✅ Complete |
| `LICENSE` | MIT License | ✅ Complete |
| `.gitignore`, `.dockerignore`, `.gcloudignore` | Ignore rules for data, model binaries, logs, Docker/Cloud source upload | ✅ Complete |

### 2.2 `aqf/` — Python package

| File | Purpose | Status |
|---|---|---|
| `aqf/__init__.py` | Package marker | ✅ Complete |
| `aqf/config.py` | Paths, years, splits, stations, demo origin, diffusion settings | ✅ Complete |
| `aqf/aqi.py` | EPA AQI breakpoints (2024 PM2.5 revision), categories, sub-index helpers | ✅ Complete |
| `aqf/data.py` | EPA AirData hourly ingestion & metadata, NASA POWER weather download, station metadata | ✅ Complete |
| `aqf/features.py` | Tabular features (lags, rolling, calendar, weather), sequence windows (LSTM/N-BEATS), alert features | ✅ Complete |
| `aqf/models.py` | Linear regression, random forest, XGBoost, LSTM, N-BEATS, training/prediction helpers | ✅ Complete |
| `aqf/alert.py` | Alert classifier feature construction | ✅ Complete |
| `aqf/diffusion.py` | Conditional DDPM: RegionData, IDW prior, 9-channel U-Net, DDIM sampler, heat-map generation | ✅ Complete |
| `aqf/forecast.py` | Model selection, conformal intervals, origin predictions, alert probabilities, region ozone + heat maps | ✅ Complete |
| `aqf/nlp.py` | Python NLP assistant: intent/location parsing, grounded templates, Ollama client, fallback | ✅ Complete |

### 2.3 `scripts/` — pipeline and tools

| Script | Purpose | Status | Outputs |
|---|---|---|---|
| `01_download_epa.py` | Download EPA hourly PM2.5/ozone 2022–2025 + annual monitor metadata zips | ✅ Complete | `data/raw/epa/` ⚪ |
| `02_prepare_stations.py` | Filter California, select 15 time-series + 24 South Coast stations, build hourly panel | ✅ Complete | `data/processed/stations.csv`, `hourly_selected.parquet` ⚪ |
| `03_download_weather.py` | NASA POWER hourly weather for 35 stations | ✅ Complete | `data/processed/weather_hourly.parquet` ⚪ |
| `04_build_dataset.py` | Merge observations + weather, local calendar fields, AQI targets | ✅ Complete | `data/processed/hourly_panel.parquet` ⚪ |
| `05_train_models.py` | Train/evaluate 7 approaches with weather ablation; conformal calibration per pollutant | ✅ Complete | `artifacts/metrics/model_*.csv`, `conformal_*.csv`, `artifacts/models/` ⚪ |
| `06_train_alert.py` | Train/evaluate unhealthy-air alert XGBoost, threshold tuning on 2024 | ✅ Complete | `artifacts/metrics/alert_metrics.json`, `artifacts/models/alert_xgb.joblib` ⚪ |
| `07_explain_shap.py` | TreeSHAP attributions & summary plots for XGBoost | ✅ Complete | `artifacts/metrics/shap_importance.csv`, `artifacts/figures/shap_summary_*.png` |
| `08_train_diffusion.py` | Train conditional DDPM, evaluate held-out stations, example figure | ✅ Complete | `artifacts/metrics/diffusion_metrics.json`, `artifacts/figures/diffusion_example.png` |
| `09_build_forecasts.py` | Historical case-study forecasts, overall conformal intervals, alert probs, region heat maps | ✅ Complete | `artifacts/forecasts.json`, `artifacts/heatmaps.npz`, `artifacts/metrics/overall_*` |
| `10_eval_nlp.py` | Evaluate NLP assistant on 21 labelled questions (LLM + template modes) | ✅ Complete | `artifacts/metrics/nlp_eval.json` |
| `11_make_figures.py` | Static README figures (model comparison, forecast example) | ✅ Complete | `artifacts/figures/model_comparison.png`, `forecast_example.png` |
| `12_build_static_site.py` | Export forecasts, heat-map PNG layers, evaluation JSON, figures into `docs/` | ✅ Complete | `docs/data/forecasts.json`, `heatmaps.json`, `evaluation.json`, layers, `docs/figures/` |
| `live_update.py` | Live dataset builder: Open-Meteo data → trained models → `docs/data/live*` (used locally and by the hourly Action) | ✅ Complete | `docs/data/live.json`, `live_heatmaps.json`, `live_heatmap_*.png` 🔁 |

### 2.4 `docs/` — public GitHub Pages dashboard

| File / group | Purpose | Status |
|---|---|---|
| `docs/index.html` | Dark-theme dashboard: top bar, hero, live/historical mode switch, map/controls, chatbox, evaluation, about | ✅ Complete (redesigned Dec 2026) |
| `docs/style.css` | Dark UI theme (navy + mint/cyan accents), responsive layout, chat animations, dark Plotly/table styling | ✅ Complete |
| `docs/app.js` | Data loading (historical + live), mode switching, Leaflet map, Plotly chart, table, browser live refresh, evaluation tables | ✅ Complete |
| `docs/chat.js` | In-browser chatbox: intent/location parsing, grounded templates, visible multi-step “thinking” trace + typewriter answer; no predefined Q&A | ✅ Complete |
| `docs/data/forecasts.json` | Historical case-study forecasts + metadata | ✅ Complete |
| `docs/data/heatmaps.json` + `heatmap_mean_h01..12.png`, `heatmap_std_h01..12.png` | Historical case-study DDPM heat-map layers | ✅ Complete |
| `docs/data/live.json` | Live forecast dataset (forecast origin, 15 stations, intervals, alerts, observed) | 🔁 Regenerated hourly by Action |
| `docs/data/live_heatmaps.json` + `live_heatmap_mean_h01..12.png`, `live_heatmap_std_h01..12.png` | Live DDPM heat-map layers | 🔁 Regenerated hourly by Action |
| `docs/data/evaluation.json` | Model summary, conformal coverage, alert & diffusion metrics, NLP summary for the evaluation section | ✅ Complete |
| `docs/figures/*.png` | Model comparison, forecast example, SHAP summaries, diffusion example, heat-map forecast example | ✅ Complete |

### 2.5 Live pipeline & models

| File / group | Purpose | Status |
|---|---|---|
| `.github/workflows/live-update.yml` | Hourly GitHub Action (cron `17 * * * *`, workflow_dispatch): Open-Meteo → models → commit `docs/data/live*` | ✅ Complete & verified (runs every hour; e.g., commits `f2de895` 2026-12-28 09:49 UTC) |
| `live_models/nbeats_pm25_with_weather.pt`, `live_models/nbeats_ozone_with_weather.pt` + `sequence_meta_*.json` | Selected N-BEATS weights + normalisation metadata for live inference | ✅ Complete |
| `live_models/alert_xgb.joblib` | Alert classifier for live inference | ✅ Complete |
| `live_models/region/region_ozone_xgb_h1..12.joblib` | Auxiliary region ozone XGBoost models (12 horizons) | ✅ Complete |
| `live_models/diffusion_ddpm.pt`, `diffusion_meta.json` | Conditional DDPM weights + grid/scaler metadata | ✅ Complete |
| `live_models/stations.csv` | Station metadata needed by the Action | ✅ Complete |

### 2.6 `artifacts/` — committed results (historical study)

| File / group | Content | Status |
|---|---|---|
| `artifacts/forecasts.json` | Historical case-study forecasts (15 stations, 12 horizons, intervals, alerts) | ✅ Complete |
| `artifacts/heatmaps.npz` | DDPM heat-map arrays for the case-study origin | ✅ Complete |
| `artifacts/metrics/model_summary.csv`, `model_metrics.csv` | Test MAE/RMSE per model, pollutant, weather, horizon | ✅ Complete |
| `artifacts/metrics/conformal_coverage.csv`, `conformal_quantiles.csv` | Per-pollutant conformal coverage/width and calibration quantiles | ✅ Complete |
| `artifacts/metrics/overall_conformal_coverage.csv`, `overall_conformal_quantiles.csv`, `overall_metrics.csv` | Overall-AQI conformal evaluation and test metrics for selected N-BEATS | ✅ Complete |
| `artifacts/metrics/alert_metrics.json` | Alert classifier metrics (calibration 2024, test 2025, events) | ✅ Complete |
| `artifacts/metrics/diffusion_metrics.json`, `diffusion_history.json` | Held-out station evaluation and training curve | ✅ Complete |
| `artifacts/metrics/shap_importance.csv` | Mean |SHAP| per feature (PM2.5/ozone, h+1/h+6) | ✅ Complete |
| `artifacts/metrics/nlp_eval.json` | NLP evaluation (LLM mode 21/21, template mode 21/21) | ✅ Complete |
| `artifacts/metrics/neural_history.json` | LSTM / N-BEATS training histories | ✅ Complete |
| `artifacts/figures/*.png` | Report/README figures + dashboard screenshots (static live, static chat, Streamlit) | ✅ Complete |

### 2.7 Reports, tests, data

| File / group | Purpose | Status |
|---|---|---|
| `reports/Air_Quality_Forecasting_Report_and_Work_Division.pdf` | 12-page PDF report (project details, results, work division; percentage shares removed from Section 2 per request) — copy also in Downloads | ✅ Complete (updated 28 Dec 2026) |
| `reports/Air_Quality_Forecasting_Presentation.pptx` (+ `.pdf` export) | 18-slide project presentation (dark theme matching the dashboard): overview, data, features, models, results, intervals, alerts, DDPM, SHAP, chatbox, live dashboard, work division, limitations & conclusion — copy also in Downloads | ✅ Complete (28 Dec 2026) |
| `reports/make_ppt.py` | python-pptx script that rebuilds the presentation | ✅ Complete |
| `reports/work_division_report.html` | Editable HTML source of the PDF | ✅ Complete |
| `reports/render_pdf.py` | Headless Chromium (Playwright) script that renders the HTML to PDF | ✅ Complete |
| `tests/test_core.py` | Unit tests for AQI breakpoints, categories, NLP intents/rules/location handling | ✅ Complete (5/5 pass) |
| `data/raw/`, `data/processed/` | Downloaded EPA/NASA Power data + processed parquet files (~0.7 GB) | ⚪ Git-ignored; reproduced by scripts 01–04 |
| `artifacts/models/` | Full trained model zoo (~0.8 GB, includes all ablation models) | ⚪ Git-ignored; reproduced by scripts 05–08 |

---

## 3. Verification log

| Check | Result | Date |
|---|---|---|
| Unit tests (`python -m unittest tests.test_core -v`) | 5/5 passed | 28 Dec 2026 |
| Streamlit app smoke test (`AppTest`) | 0 exceptions | 28 Dec 2026 |
| GitHub Pages site | HTTP 200; live mode, historical mode, map, chart, chatbox verified | 28 Dec 2026 |
| Hourly live GitHub Action | Succeeded on dispatch and continues on schedule (multiple commits: `f2de895` 2026-12-28 09:49 UTC, `e8863ab` 02:10 UTC, `0bfcce0` 27 Dec 21:28 UTC, …) | 28 Dec 2026 |
| Live Open-Meteo refresh in browser | 200 response; observed now values update on page load | 28 Dec 2026 |
| Chatbox behaviour | Thinking trace appears in steps (~1.5 s) then answer types out (~1 s); dynamic answers for live and historical modes; out-of-coverage places handled in any casing (e.g., “caitro”, “cairo”, “cairo egypt”, bare “cairo” → “I don't have a forecast for …”) | 28 Dec 2026 |
| Heat-map overlay behaviour | Auto mode: off for stations outside the South Coast box (e.g., Fresno, Salinas), on for South Coast stations (e.g., Los Angeles); legend/colormap (turbo mean / magma uncertainty) and labels update with the forecast hour and mode; Always-show options force it on with an explicit note | 28 Dec 2026 |
| Historical results | N-BEATS with weather selected: PM2.5 MAE 10.31, Ozone MAE 5.46; overall MAE 9.14; coverage 51.4/81.6/91.2%; alert ROC-AUC 0.965; DDPM held-out MAE 8.69 vs IDW 9.06; NLP 21/21 | 28 Dec 2026 |

---

## 4. Known notes / limitations

- Live conditions come from Open-Meteo (CAMS-based US AQI), refreshed client-side; they are not IQAir values and not a specific EPA monitor. Live forecasts use Open-Meteo hourly PM2.5/ozone + weather forecasts as inputs to the EPA-trained N-BEATS models, so they are shifted relative to the historical training distribution.
- Historical case-study/report numbers use EPA AirData + NASA POWER (oracle target-hour weather) and the hourly AQI proxy (EPA breakpoints applied to hourly concentrations).
- Static-site chatbox is deterministic and grounded on the active forecast values (no hosted LLM); the Streamlit app optionally uses local Ollama `qwen3:4b-instruct` for free-form phrasing with template fallback.
- The diffusion heat map is an MVP spatial model on a coarse 32×32 grid (South Coast ozone network), not an operational dispersion model.
