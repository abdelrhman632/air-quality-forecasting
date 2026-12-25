"""Build the static GitHub Pages dashboard (docs/) from the committed artifacts.

docs/index.html, docs/style.css and docs/app.js are hand-written; this script
populates docs/data, docs/figures (forecasts, heat-map image layers, evaluation
tables and pre-generated local-LLM Q&A examples).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.config import ARTIFACTS  # noqa: E402
from aqf.nlp import OllamaClient, answer_question, load_forecasts  # noqa: E402

DOCS = ROOT / "docs"
DATA_DIR = DOCS / "data"
FIG_DIR = DOCS / "figures"
METRICS = ARTIFACTS / "metrics"

FIGURES_TO_COPY = [
    "forecast_example.png",
    "model_comparison.png",
    "shap_summary_pm25.png",
    "shap_summary_ozone.png",
    "diffusion_example.png",
    "heatmap_forecast_example.png",
]

QA_QUESTIONS = [
    ("What will the air quality be like in Los Angeles over the next 12 hours?", None),
    ("When is the best time to go outside in Fresno?", None),
    ("Will the air become unhealthy later in Rubidoux?", None),
    ("Which pollutant is driving the air quality in Mira Loma?", None),
    ("When will the AQI peak in San Diego?", None),
    ("How uncertain is the forecast for Sacramento?", None),
    ("What is the air quality like right now in Salinas?", None),
    ("When is the best time to go outside in Anaheim?", None),
    ("When is the best time to go outside?", "06-019-0011"),
    ("What is the air quality like in the next 12 hours?", "06-019-0011"),
    ("What is the air quality in New York right now?", None),
    ("Is the air healthy in Paris tomorrow?", None),
]


def rgba_layer(field: np.ndarray, vmax: float, cmap_name: str, alpha: float = 0.62, upscale: int = 8) -> Image.Image:
    cmap = colormaps[cmap_name]
    norm = np.clip(field / max(vmax, 1e-6), 0.0, 1.0)
    rgba = (cmap(norm) * 255).astype(np.uint8)
    rgba[..., 3] = int(alpha * 255)
    img = Image.fromarray(rgba, mode="RGBA").transpose(Image.FLIP_TOP_BOTTOM)  # top row = north
    if upscale > 1:
        img = img.resize((img.width * upscale, img.height * upscale), Image.BICUBIC)
    return img


def build_heatmaps(forecasts: dict) -> dict:
    hm = np.load(ARTIFACTS / "heatmaps.npz", allow_pickle=False)
    mean, std = hm["mean"], hm["std"]
    vmax_mean = 90.0
    vmax_std = max(6.0, float(std.max()))
    for h in range(mean.shape[0]):
        rgba_layer(mean[h], vmax_mean, "YlOrRd").save(DATA_DIR / f"heatmap_mean_h{h + 1:02d}.png")
        rgba_layer(std[h], vmax_std, "magma").save(DATA_DIR / f"heatmap_std_h{h + 1:02d}.png")
    meta = {
        "bbox": [float(v) for v in hm["bbox"]],  # lat_min, lat_max, lon_min, lon_max
        "hours_utc": [str(s) for s in hm["hours_utc"]],
        "hour_labels": forecasts["hour_labels"],
        "station_lat": [float(v) for v in hm["station_lat"]],
        "station_lon": [float(v) for v in hm["station_lon"]],
        "station_names": [str(s) for s in hm["station_names"]],
        "station_forecasts": np.asarray(hm["station_forecasts"]).T.round(1).tolist(),  # (24 stations, 12 hours)
        "mean_vmax": vmax_mean,
        "std_vmax": round(vmax_std, 2),
    }
    (DATA_DIR / "heatmaps.json").write_text(json.dumps(meta))
    return meta


def build_evaluation() -> dict:
    summ = pd.read_csv(METRICS / "model_summary.csv")
    cols = ["pollutant", "model", "weather", "mae_mean", "rmse_mean", "mae_h1", "mae_h6", "mae_h12", "rank_pollutant"]
    model_summary = json.loads(summ[cols].to_json(orient="records"))
    cov = pd.read_csv(METRICS / "overall_conformal_coverage.csv")
    cov_cols = ["model", "horizon", "level", "q_low", "q_high", "coverage", "mean_width", "n_test"]
    overall_coverage = json.loads(cov[cov_cols].to_json(orient="records"))
    alert = json.loads((METRICS / "alert_metrics.json").read_text())
    diffusion = json.loads((METRICS / "diffusion_metrics.json").read_text())
    nlp = json.loads((METRICS / "nlp_eval.json").read_text())
    nlp_slim = {
        "llm_available": nlp.get("llm_available"),
        "llm": {"summary": nlp["llm"]["summary"]} if "llm" in nlp else None,
        "template_fallback": {"summary": nlp["template_fallback"]["summary"]},
    }
    return {
        "model_summary": model_summary,
        "overall_coverage": overall_coverage,
        "alert": {
            "target": alert["target"],
            "threshold": alert["threshold"],
            "positive_rate": alert["positive_rate"],
            "test_2025": alert["test_2025"],
            "test_2025_events": alert["test_2025_events"],
        },
        "diffusion": diffusion,
        "nlp": nlp_slim,
    }


def build_qa_examples(forecasts: dict) -> list[dict]:
    client = OllamaClient()
    llm_up = client.available()
    items = []
    for question, default_station in QA_QUESTIONS:
        res = answer_question(
            question, forecasts=forecasts, default_station_id=default_station,
            use_llm=llm_up, client=client if llm_up else None,
        )
        items.append(
            {
                "question": question,
                "answer": res["answer"],
                "intent": res["intent"],
                "city": res.get("city"),
                "status": res["status"],
                "method": res["method"],
            }
        )
        print(f"  QA [{res['method']:<8}] {question[:70]}")
    return items


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    forecasts = load_forecasts()
    shutil.copyfile(ARTIFACTS / "forecasts.json", DATA_DIR / "forecasts.json")
    hm_meta = build_heatmaps(forecasts)
    print(f"Heat-map layers written ({hm_meta['mean_vmax']=} AQI, {hm_meta['std_vmax']=} AQI)")

    evaluation = build_evaluation()
    (DATA_DIR / "evaluation.json").write_text(json.dumps(evaluation))
    print("evaluation.json written")

    qa = build_qa_examples(forecasts)
    (DATA_DIR / "qa_examples.json").write_text(json.dumps(qa, indent=2))
    print(f"qa_examples.json written ({len(qa)} items)")

    for name in FIGURES_TO_COPY:
        src = ARTIFACTS / "figures" / name
        if src.exists():
            shutil.copyfile(src, FIG_DIR / name)
        else:
            print("  missing figure:", name)
    print("Static site built under docs/")


if __name__ == "__main__":
    main()
