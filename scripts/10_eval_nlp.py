"""Evaluate the natural-language forecast assistant on a small labelled test set.

Checks, per question:
  * intent classification
  * location resolution (known station, unavailable place, or ask-for-location)
  * answer behaviour checks (grounded terms/patterns expected in the reply)

Runs in two modes when Ollama is available: full pipeline (local LLM + rules)
and template-only fallback (no LLM).  Outputs artifacts/metrics/nlp_eval.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aqf.config import ARTIFACTS  # noqa: E402
from aqf.nlp import OllamaClient, answer_question, load_forecasts  # noqa: E402

METRICS_DIR = ARTIFACTS / "metrics"

# station ids used as the "selected station" default in the app
LA = "06-037-1103"
FRESNO = "06-019-0011"

# Each case: question, expected intent, expected city (None if unavailable/ask), expected status,
# optional default station, regex patterns the answer must satisfy.
CASES = [
    {"q": "What will the air quality be like in Los Angeles over the next 12 hours?", "intent": "overall", "city": "Los Angeles",
     "status": "ok", "patterns": [r"(?i)los angeles", r"(?i)aqi"]},
    {"q": "When is the best time to go outside in Fresno?", "intent": "best_time", "city": "Fresno",
     "status": "ok", "patterns": [r"(?i)fresno", r"(?i)(am|pm|window|cleanest|best)"]},
    {"q": "Will the air become unhealthy later in San Diego?", "intent": "unhealthy_alert", "city": "San Diego",
     "status": "ok", "patterns": [r"(?i)san diego", r"(?i)(unhealthy|alert)"]},
    {"q": "When will the AQI peak in Santa Barbara?", "intent": "peak", "city": "Santa Barbara",
     "status": "ok", "patterns": [r"(?i)santa barbara", r"(?i)(peak|highest|max)"]},
    {"q": "Which pollutant is driving the air quality in Sacramento?", "intent": "main_pollutant", "city": "Sacramento",
     "status": "ok", "patterns": [r"(?i)(pm2\.5|ozone)"]},
    {"q": "What is the air quality like right now in Modesto?", "intent": "current", "city": "Modesto",
     "status": "ok", "patterns": [r"(?i)modesto", r"(?i)aqi"]},
    {"q": "How uncertain is the forecast for Salinas?", "intent": "uncertainty", "city": "Salinas",
     "status": "ok", "patterns": [r"(?i)salinas", r"(?i)(80%|interval|range|uncertain)"]},
    {"q": "Will the air be unhealthy in Mira Loma tomorrow?", "intent": "unhealthy_alert", "city": "Mira Loma",
     "status": "ok", "patterns": [r"(?i)(unhealthy|alert)"]},
    {"q": "Best time for a run in Stockton?", "intent": "best_time", "city": "Stockton",
     "status": "ok", "patterns": [r"(?i)stockton", r"(?i)(am|pm|window|cleanest|best)"]},
    {"q": "Tell me about the air quality in Visalia in the next 12 hours", "intent": "overall", "city": "Visalia",
     "status": "ok", "patterns": [r"(?i)visalia", r"(?i)aqi"]},
    {"q": "What's the AQI in Rubidoux right now?", "intent": "current", "city": "Rubidoux",
     "status": "ok", "patterns": [r"(?i)rubidoux", r"(?i)aqi"]},
    {"q": "What is the main pollutant in Thousand Oaks?", "intent": "main_pollutant", "city": "Thousand Oaks",
     "status": "ok", "patterns": [r"(?i)(pm2\.5|ozone)"]},
    {"q": "Will there be an unhealthy-air alert in Victorville?", "intent": "unhealthy_alert", "city": "Victorville",
     "status": "ok", "patterns": [r"(?i)(unhealthy|alert)"]},
    {"q": "When is the cleanest time to go outside in Anaheim?", "intent": "best_time", "city": "Anaheim",
     "status": "ok", "patterns": [r"(?i)anaheim", r"(?i)(am|pm|window|cleanest|best)"]},
    {"q": "How many hours ahead does the forecast for Santa Cruz cover?", "intent": "overall", "city": "Santa Cruz",
     "status": "ok", "patterns": [r"(?i)santa cruz"]},
    {"q": "What is the air quality in New York right now?", "intent": "current", "city": None,
     "status": "unavailable_location", "patterns": [r"(?i)new york", r"(?i)(don'?t have|no forecast|not available|unavailable)"]},
    {"q": "Will the air be unhealthy in Seattle tomorrow?", "intent": "unhealthy_alert", "city": None,
     "status": "unavailable_location", "patterns": [r"(?i)seattle", r"(?i)(don'?t have|no forecast|not available|unavailable)"]},
    {"q": "How is the air in Paris?", "intent": "overall", "city": None,
     "status": "unavailable_location", "patterns": [r"(?i)paris", r"(?i)(don'?t have|no forecast|not available|unavailable)"]},
    {"q": "What's the air quality like in the next 12 hours?", "intent": "overall", "city": None,
     "status": "ask_location", "patterns": [r"(?i)(which location|available|forecast for)"]},
    {"q": "What's the air quality like in the next 12 hours?", "intent": "overall", "city": "Los Angeles",
     "status": "ok", "default": LA, "patterns": [r"(?i)los angeles", r"(?i)aqi"]},
    {"q": "When is the best time to go outside?", "intent": "best_time", "city": "Fresno",
     "status": "ok", "default": FRESNO, "patterns": [r"(?i)fresno", r"(?i)(am|pm|window|cleanest|best)"]},
]


def run_mode(forecasts: dict, use_llm: bool, client: OllamaClient | None, label: str) -> dict:
    results = []
    t0 = time.time()
    for idx, case in enumerate(CASES):
        res = answer_question(
            case["q"], forecasts=forecasts, default_station_id=case.get("default"),
            use_llm=use_llm, client=client,
        )
        import re

        intent_ok = res["intent"] == case["intent"]
        city_ok = (res.get("city") == case["city"]) and (res["status"] == case["status"])
        checks = [bool(re.search(p, res["answer"])) for p in case["patterns"]]
        answer_ok = all(checks)
        results.append(
            {
                "question": case["q"],
                "expected_intent": case["intent"], "got_intent": res["intent"], "intent_ok": intent_ok,
                "expected_city": case["city"], "got_city": res.get("city"), "expected_status": case["status"],
                "got_status": res["status"], "location_ok": city_ok,
                "answer_check_ok": answer_ok, "failed_patterns": [p for p, ok in zip(case["patterns"], checks) if not ok],
                "method": res["method"], "answer": res["answer"],
            }
        )
        flag = "OK " if (intent_ok and city_ok and answer_ok) else "ERR"
        print(f"[{label}] {flag} #{idx + 1:02d} intent={res['intent']:<15} city={str(res.get('city')):<13} method={res['method']:<8} | {case['q']}", flush=True)
    n = len(results)
    summary = {
        "mode": label,
        "n_cases": n,
        "intent_accuracy": round(sum(r["intent_ok"] for r in results) / n, 4),
        "location_accuracy": round(sum(r["location_ok"] for r in results) / n, 4),
        "answer_checks_pass_rate": round(sum(r["answer_check_ok"] for r in results) / n, 4),
        "all_checks_pass_rate": round(sum(r["intent_ok"] and r["location_ok"] and r["answer_check_ok"] for r in results) / n, 4),
        "methods": {m: sum(1 for r in results if r["method"] == m) for m in sorted({r["method"] for r in results})},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return {"summary": summary, "cases": results}


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    forecasts = load_forecasts()
    client = OllamaClient()
    llm_up = client.available()
    print(f"Ollama available: {llm_up}")

    report = {"llm_available": llm_up}
    template = run_mode(forecasts, use_llm=False, client=None, label="template_fallback")
    report["template_fallback"] = template
    if llm_up:
        report["llm"] = run_mode(forecasts, use_llm=True, client=client, label="local_llm")
        report["primary"] = "llm"
    else:
        report["primary"] = "template_fallback"

    with open(METRICS_DIR / "nlp_eval.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print("\n===== NLP evaluation summary =====")
    for key in ("llm", "template_fallback"):
        if key in report:
            print(key, json.dumps(report[key]["summary"]))


if __name__ == "__main__":
    main()
