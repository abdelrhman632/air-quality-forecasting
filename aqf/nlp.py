"""Natural-language question answering over the precomputed 12-hour forecast.

Pipeline
--------
1. Extract intent + location from the question.  A fast rule-based parser is
   always used; the local Ollama model (qwen3:4b-instruct) is also asked for
   structured JSON extraction and its location is used as a fallback when the
   rules find no known place (this is how out-of-coverage places are caught).
2. Retrieve the forecast for the matched station from artifacts/forecasts.json.
3. Generate a short answer grounded in the retrieved forecast.  The local LLM
   receives the forecast as JSON context; if Ollama is not running a
   deterministic template answer is returned instead.

No external API or API key is used: everything runs against Ollama on
localhost (http://localhost:11434).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests

from .config import ARTIFACTS, ALERT_AQI, LOCAL_TZ

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b-instruct")

INTENTS = ["overall", "best_time", "unhealthy_alert", "main_pollutant", "peak", "current", "uncertainty", "other"]

# Extra aliases (besides city / site names taken from the forecast file).
EXTRA_ALIASES = {
    "Los Angeles": ["la", "l.a.", "downtown la", "downtown los angeles", "north main", "north main street"],
    "Anaheim": ["orange county"],
    "Mira Loma": ["van buren"],
    "Rubidoux": ["riverside"],
    "Fresno": ["garland"],
    "Sacramento": ["t street", "sacramento 1309 t street"],
    "San Diego": ["sherman elementary"],
}

# Words that can follow a preposition but are not place names.
_NON_PLACE_WORDS = {
    "today", "tonight", "tomorrow", "now", "the", "this", "that", "it", "my", "me", "a", "an",
    "morning", "afternoon", "evening", "night", "next", "coming", "later", "noon", "midnight",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "pacific", "pst", "pdt", "california", "ca", "usa",
    "outdoor", "outside", "exercise", "running", "work", "school", "home", "here", "there",
}


def _norm(text: str) -> str:
    """Lowercase and strip punctuation (keeps spaces) for alias matching."""
    return re.sub(r"[^a-z0-9\s]", "", str(text).lower())


# ---------------------------------------------------------------------------
# Forecast context helpers
# ---------------------------------------------------------------------------
def load_forecasts(path: Path | None = None) -> dict:
    path = Path(path) if path else ARTIFACTS / "forecasts.json"
    with open(path) as fh:
        return json.load(fh)


def station_lookup(forecasts: dict) -> dict[str, dict]:
    return {s["station_id"]: s for s in forecasts["stations"]}


def build_aliases(forecasts: dict) -> list[tuple[str, str]]:
    """Return [(normalised alias, station_id)] sorted by alias length (longest first)."""
    aliases: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for st in forecasts["stations"]:
        sid = st["station_id"]
        names = [st.get("city", ""), st.get("site_name", ""), st.get("display_name", "")]
        names += EXTRA_ALIASES.get(st.get("city", ""), [])
        for name in names:
            alias = _norm(name).strip()
            if alias and len(alias) >= 2 and (alias, sid) not in seen:
                aliases.append((alias, sid))
                seen.add((alias, sid))
    aliases.sort(key=lambda pair: -len(pair[0]))
    return aliases


def match_alias(text: str, aliases: list[tuple[str, str]]) -> str | None:
    """Return the station id of the earliest (then longest) alias appearing in text."""
    norm = " " + _norm(text) + " "
    best: tuple[int, int, str] | None = None
    for alias, sid in aliases:
        m = re.search(r"\b" + re.escape(alias) + r"\b", norm)
        if m is None:
            continue
        cand = (m.start(), -len(alias), sid)
        if best is None or cand < best:
            best = cand
    return None if best is None else best[2]


def detect_unknown_place(text: str, aliases: list[tuple[str, str]]) -> str | None:
    """Heuristic: a capitalised place-like phrase after a preposition that is not a known alias."""
    pattern = re.compile(
        r"\b(?:in|at|near|around|for|from|about)\s+([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)*)"
    )
    known_cities = {alias for alias, _ in aliases}
    for m in pattern.finditer(text):
        phrase = m.group(1).strip()
        norm = _norm(phrase).strip()
        first = norm.split()[0] if norm else ""
        if not norm or first in _NON_PLACE_WORDS:
            continue
        if any(re.search(r"\b" + re.escape(a) + r"\b", norm) for a in known_cities):
            continue
        return phrase
    return None


def forecast_cities(forecasts: dict) -> list[str]:
    names = []
    for st in forecasts["stations"]:
        name = st.get("city") or st.get("site_name") or st["station_id"]
        if name not in names:
            names.append(name)
    return names


# ---------------------------------------------------------------------------
# Rule-based intent parsing
# ---------------------------------------------------------------------------
_INTENT_RULES: list[tuple[str, list[str]]] = [
    ("best_time", [
        "best time", "good time", "cleanest", "when should i", "when to go", "when can i", "go outside",
        "outdoor", "outside", "go for a run", "jog", "hike", "walk", "exercise", "safest time",
        "best window", "cleanest window", "when is it best", "when is the best",
    ]),
    ("unhealthy_alert", [
        "unhealthy", "alert", "warning", "bad air", "hazard", "should i worry", "should i be worried",
        "danger", "sensitive group", "exceed", "spike", "polluted", "worse than", "is it safe",
        "will it be bad", "become bad",
    ]),
    ("main_pollutant", [
        "main pollutant", "which pollutant", "what pollutant", "what is the pollutant", "pm2.5 or ozone",
        "pollutant is driving", "which pollution", "what pollution",
    ]),
    ("peak", [
        "peak", "worst", "highest", "maximum", "max aqi", "when will it be worst", "when is the worst",
        "when will it peak", "dirtiest",
    ]),
    ("uncertainty", [
        "uncertain", "uncertainty", "confidence", "confident", "how sure", "accurate", "accuracy",
        "range", "interval", "margin", "error", "reliable", "trust",
    ]),
    ("current", [
        "right now", "currently", "right this moment", "at the moment", "latest reading", "observed",
        "current aqi", "current air", "right now", "how is the air now", "what is the aqi now",
    ]),
]


# Phrasings that clearly ask for the overall 12-hour picture even if no specific
# intent keyword matched; prevents the LLM extractor from overriding "overall".
_OVERALL_HORIZON_CUES = (
    "next 12 hours", "next twelve hours", "12 hours", "12-hour", "12 hour",
    "hours ahead", "how many hours", "forecast cover",
)


def classify_intent_rules(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(now|currently|presently)\b", q) and not re.search(r"\b(next|tomorrow|later|hours?)\b", q):
        return "current"
    for intent, keywords in _INTENT_RULES:
        if any(k in q for k in keywords):
            return intent
    return "overall"


# ---------------------------------------------------------------------------
# Ollama client (local model, no API key)
# ---------------------------------------------------------------------------
class OllamaClient:
    def __init__(self, host: str = DEFAULT_OLLAMA_HOST, model: str = DEFAULT_OLLAMA_MODEL, timeout: int = 90):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout

    def available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def chat(
        self,
        system: str,
        user: str,
        json_format: bool = False,
        temperature: float = 0.1,
        num_predict: int = 220,
        timeout: int | None = None,
    ) -> str | None:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": temperature, "top_p": 0.9, "num_predict": num_predict},
        }
        if json_format:
            payload["format"] = "json"
        try:
            r = requests.post(f"{self.host}/api/chat", json=payload, timeout=timeout or self.timeout)
            r.raise_for_status()
            content = r.json().get("message", {}).get("content", "")
        except Exception:  # noqa: BLE001 - any network/model failure -> caller uses fallback
            return None
        # strip reasoning blocks some Qwen models emit
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return content or None


def _parse_json_object(text: str) -> dict | None:
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:  # noqa: BLE001
            return None
    return None


# ---------------------------------------------------------------------------
# Extraction: intent + location
# ---------------------------------------------------------------------------
def extract_intent_location(
    question: str,
    forecasts: dict,
    client: OllamaClient | None = None,
    default_station_id: str | None = None,
) -> dict:
    """Resolve intent, station (or unavailable/ask location) for a question."""
    aliases = build_aliases(forecasts)
    stations = station_lookup(forecasts)
    rule_intent = classify_intent_rules(question)
    rule_station = match_alias(question, aliases)

    llm_intent, llm_location = None, None
    if client is not None and client.available():
        cities = ", ".join(forecast_cities(forecasts))
        system = (
            "You convert a user's question about an air-quality forecast into JSON only. "
            "Return an object with keys 'intent' and 'location'. "
            f"'intent' must be one of: {', '.join(INTENTS)}. "
            "Use 'overall' for general forecast questions, 'best_time' for the cleanest time to go outside, "
            "'unhealthy_alert' for unhealthy-air warnings, 'main_pollutant' for the driving pollutant, "
            "'peak' for the highest AQI time, 'current' for present conditions, 'uncertainty' for forecast "
            "confidence/ranges, 'other' for anything else. "
            f"'location' is the place name mentioned in the question (empty string if none). "
            f"Forecast locations available: {cities}."
        )
        raw = client.chat(system, question, json_format=True, temperature=0.0, num_predict=80, timeout=30)
        obj = _parse_json_object(raw or "")
        if obj:
            cand_intent = str(obj.get("intent", "")).strip().lower()
            llm_intent = cand_intent if cand_intent in INTENTS else None
            loc = obj.get("location")
            if isinstance(loc, str) and loc.strip() and loc.strip().lower() not in {"none", "null", "n/a", "unknown"}:
                llm_location = loc.strip()

    # Use the LLM intent only when the rule-based parser fell back to "overall"
    # and the question does not explicitly ask about the forecast horizon/overall picture.
    q_lower = question.lower()
    horizon_cue = any(k in q_lower for k in _OVERALL_HORIZON_CUES)

    def _merge_intent() -> str:
        if rule_intent != "overall":
            return rule_intent
        if horizon_cue:
            return "overall"
        if llm_intent and llm_intent != "other":
            return llm_intent
        return "overall"

    # --- location resolution ---------------------------------------------------
    if rule_station is not None:
        return {"intent": _merge_intent(), "station_id": rule_station, "status": "ok",
                "llm_intent": llm_intent, "llm_location": llm_location, "location_text": stations[rule_station]["city"]}

    if llm_location:
        matched = match_alias(llm_location, aliases)
        if matched is not None:
            return {"intent": _merge_intent(), "station_id": matched, "status": "ok",
                    "llm_intent": llm_intent, "llm_location": llm_location, "location_text": stations[matched]["city"]}
        # An explicit place that is not in our forecast coverage.
        return {"intent": rule_intent, "station_id": None, "status": "unavailable_location",
                "location_text": llm_location, "llm_intent": llm_intent, "llm_location": llm_location}

    unknown = detect_unknown_place(question, aliases)
    if unknown is not None:
        return {"intent": rule_intent, "station_id": None, "status": "unavailable_location",
                "location_text": unknown, "llm_intent": llm_intent, "llm_location": llm_location}

    if default_station_id and default_station_id in stations:
        return {"intent": rule_intent, "station_id": default_station_id, "status": "ok",
                "llm_intent": llm_intent, "llm_location": llm_location, "location_text": stations[default_station_id]["city"]}

    return {"intent": rule_intent, "station_id": None, "status": "ask_location",
            "location_text": None, "llm_intent": llm_intent, "llm_location": llm_location}


# ---------------------------------------------------------------------------
# Grounded answer generation
# ---------------------------------------------------------------------------
def _pct(p: float) -> str:
    return f"{round(float(p) * 100):d}%"


def template_answer(intent: str, st: dict, forecasts: dict) -> str:
    """Deterministic grounded answer built only from the station forecast entry."""
    city = st["city"]
    f = st["forecast"]
    obs = st["observed"]
    labels = forecasts["hour_labels"]
    aqi = f["aqi"]
    cat = f["aqi_category"]
    peak = f["peak"]
    cw = f["cleanest_window"]
    interval80 = f["intervals"]["0.8"]
    low80, high80 = interval80["low"], interval80["high"]
    alert_hours = f["alert_hours"]
    alert_max_pct = _pct(f["alert_max_prob"])

    if intent == "best_time":
        text = (
            f"In {city}, the cleanest 3-hour window is {cw['start_label']}–{cw['end_label']} "
            f"(average AQI {cw['mean_aqi']:.0f}, {cw['category']})."
        )
        if f["alert_any"]:
            text += f" Unhealthy air is possible around {', '.join(alert_hours)} (alert probability up to {alert_max_pct})."
        else:
            text += " No unhealthy air (AQI above 100) is expected in the next 12 hours."
        return text
    if intent == "unhealthy_alert":
        if f["alert_any"]:
            return (
                f"Yes — an unhealthy-air alert is possible in {city} around {', '.join(alert_hours)}; "
                f"the alert probability peaks at {alert_max_pct}, and the highest predicted AQI is {peak['aqi']:.0f} "
                f"({peak['category']}) around {peak['hour_label']}."
            )
        return (
            f"No unhealthy air (AQI above {ALERT_AQI}) is expected in {city} over the next 12 hours: "
            f"the highest alert probability is {alert_max_pct} and the peak predicted AQI is {peak['aqi']:.0f} "
            f"({peak['category']}) around {peak['hour_label']}."
        )
    if intent == "main_pollutant":
        pm, oz = f["pm25_aqi"], f["ozone_aqi"]
        main_hours = sum(1 for m in f["main_pollutant"] if m == "pm25")
        driver = "PM2.5" if pm[peak["index"]] >= oz[peak["index"]] else "ozone"
        return (
            f"In {city}, {driver} is the main pollutant at the forecast peak ({peak['hour_label']}, AQI {peak['aqi']:.0f}); "
            f"PM2.5 drives the AQI in {main_hours} of the next 12 hours and ozone in {12 - main_hours}. "
            f"At the peak hour, PM2.5 AQI is {pm[peak['index']]:.0f} and ozone AQI is {oz[peak['index']]:.0f}."
        )
    if intent == "peak":
        return (
            f"In {city}, the highest predicted AQI over the next 12 hours is {peak['aqi']:.0f} ({peak['category']}) "
            f"around {peak['hour_label']}. The cleanest 3-hour window is {cw['start_label']}–{cw['end_label']} "
            f"(average AQI {cw['mean_aqi']:.0f})."
        )
    if intent == "current":
        cur = f"Latest observation in {city}: AQI {obs['aqi']:.0f} ({obs['category']})" if obs.get("aqi") is not None else f"Latest observation in {city} is unavailable"
        if obs.get("aqi") is not None and obs.get("main_pollutant"):
            cur += f", driven by {'PM2.5' if obs['main_pollutant'] == 'pm25' else 'ozone'}"
        return (
            cur + f". For the next hours the AQI is forecast around {aqi[0]:.0f} ({labels[0]}) to "
            f"{aqi[5]:.0f} ({labels[5]}), peaking at {peak['aqi']:.0f} around {peak['hour_label']}."
        )
    if intent == "uncertainty":
        cov = forecasts.get("overall_test_metrics", {}).get("mean_coverage_by_level", {})
        cov80 = cov.get("0.8", cov.get(0.8))
        widths = [hi - lo for lo, hi in zip(low80, high80)]
        avg_w = sum(widths) / len(widths)
        cov_text = f" (calibrated coverage {cov80 * 100:.0f}% on held-out 2025 data)" if cov80 is not None else ""
        return (
            f"In {city}, the 80% prediction interval spans about ±{avg_w / 2:.0f} AQI points on average over the next 12 hours: "
            f"the range is {low80[0]:.0f}–{high80[0]:.0f} at {labels[0]} and {low80[-1]:.0f}–{high80[-1]:.0f} at {labels[-1]}{cov_text}. "
            f"Alert probability peaks at {alert_max_pct}."
        )
    if intent == "other":
        return (
            "I can answer questions about the 12-hour air quality forecast for: "
            + ", ".join(forecast_cities(forecasts))
            + ". Ask about the overall forecast, the best time to go outside, or whether the air will become unhealthy."
        )
    # overall (default)
    text = (
        f"In {city}, the AQI is forecast to be {aqi[0]:.0f} ({cat[0]}) at {labels[0]} and {aqi[5]:.0f} ({cat[5]}) at {labels[5]}, "
        f"peaking at {peak['aqi']:.0f} ({peak['category']}) around {peak['hour_label']}. "
        f"The cleanest 3-hour window is {cw['start_label']}–{cw['end_label']} (average AQI {cw['mean_aqi']:.0f}). "
        f"The 80% range at the peak is {low80[peak['index']]:.0f}–{high80[peak['index']]:.0f}."
    )
    if f["alert_any"]:
        text += f" Unhealthy air is possible around {', '.join(alert_hours)} (alert probability up to {alert_max_pct})."
    else:
        text += " No unhealthy air alert is expected."
    return text


def compact_context(st: dict, forecasts: dict) -> dict:
    """Small JSON context passed to the local LLM."""
    return {
        "location": st["city"],
        "station": st["site_name"],
        "county": st["county"],
        "forecast_origin_local": forecasts["origin_local"],
        "timezone": "America/Los_Angeles",
        "hour_labels": forecasts["hour_labels"],
        "observed_now": st["observed"],
        "forecast_pm25_aqi": st["forecast"]["pm25_aqi"],
        "forecast_ozone_aqi": st["forecast"]["ozone_aqi"],
        "forecast_overall_aqi": st["forecast"]["aqi"],
        "forecast_category": st["forecast"]["aqi_category"],
        "main_pollutant_by_hour": st["forecast"]["main_pollutant"],
        "interval_80pct_low": st["forecast"]["intervals"]["0.8"]["low"],
        "interval_80pct_high": st["forecast"]["intervals"]["0.8"]["high"],
        "alert_probability_by_hour": st["forecast"]["alert_probability"],
        "any_unhealthy_alert": st["forecast"]["alert_any"],
        "alert_hours": st["forecast"]["alert_hours"],
        "peak": st["forecast"]["peak"],
        "cleanest_window": st["forecast"]["cleanest_window"],
        "calibration_coverage": forecasts.get("overall_test_metrics", {}).get("mean_coverage_by_level", {}),
    }


def llm_answer(question: str, st: dict, forecasts: dict, client: OllamaClient) -> str | None:
    ctx = compact_context(st, forecasts)
    system = (
        "You are an air quality forecasting assistant for California. Answer the user's question using ONLY "
        "the forecast JSON context provided. Be concise: 1 to 3 short sentences. Always name the location (city) "
        "in your answer. Use the exact numbers from the context (AQI values, hours, probabilities). If the context "
        "does not contain the requested information, say so. Mention forecast uncertainty when relevant. "
        "Do not add health advice beyond what the data shows.\n\n"
        f"FORECAST CONTEXT:\n{json.dumps(ctx, separators=(',', ':'))}"
    )
    content = client.chat(system, question, temperature=0.1, num_predict=200, timeout=90)
    if content is None:
        return None
    content = re.sub(r"\s+", " ", content).strip()
    return content or None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def answer_question(
    question: str,
    forecasts: dict | None = None,
    default_station_id: str | None = None,
    use_llm: bool = True,
    client: OllamaClient | None = None,
) -> dict:
    """Answer a natural-language forecast question with grounded context.

    Returns a dict with keys: answer, intent, station_id, city, status, method.
    """
    question = (question or "").strip()
    forecasts = forecasts or load_forecasts()
    stations = station_lookup(forecasts)
    if use_llm:
        client = client or OllamaClient()
    else:
        client = None

    if not question:
        return {
            "answer": f"Please ask a question about the air quality forecast for {', '.join(forecast_cities(forecasts))}.",
            "intent": "other", "station_id": None, "city": None, "status": "empty", "method": "template",
        }

    parsed = extract_intent_location(question, forecasts, client=client, default_station_id=default_station_id)
    intent = parsed["intent"]
    status = parsed["status"]

    if status == "unavailable_location":
        place = parsed.get("location_text") or "that location"
        return {
            "answer": (
                f"I don't have a forecast for {place}. Forecasts are available for: "
                f"{', '.join(forecast_cities(forecasts))}. If a forecast or weather input is unavailable, I can't answer for that place."
            ),
            "intent": intent, "station_id": None, "city": None, "status": status, "method": "template",
        }
    if status == "ask_location":
        return {
            "answer": f"Which location do you mean? I have forecasts for: {', '.join(forecast_cities(forecasts))}.",
            "intent": intent, "station_id": None, "city": None, "status": status, "method": "template",
        }

    st = stations[parsed["station_id"]]
    fallback = template_answer(intent, st, forecasts)
    answer, method = fallback, "template"
    if intent != "other" and client is not None:
        llm_text = llm_answer(question, st, forecasts, client)
        if llm_text:
            answer, method = llm_text, "llm"
    return {
        "answer": answer,
        "intent": intent,
        "station_id": st["station_id"],
        "city": st["city"],
        "status": "ok",
        "method": method,
    }
