"""Small offline sanity tests (no data files or Ollama required).

Run with:  python -m unittest tests.test_core -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aqf.aqi import aqi_category, aqi_category_array, ozone_aqi, pm25_aqi  # noqa: E402
from aqf.nlp import answer_question, classify_intent_rules  # noqa: E402


def _dummy_forecasts() -> dict:
    labels = [f"{h} PM" for h in range(12)]
    n = 12
    def _station(sid, city, site, alert):
        return {
            "station_id": sid, "site_name": site, "city": city, "county": "Somewhere",
            "display_name": f"{site} ({city})", "lat": 35.0, "lon": -119.0,
            "observed": {"aqi": 55.0, "category": "Moderate", "main_pollutant": "pm25", "pm25": 15.0, "ozone": 30.0, "pm25_aqi": 56.0, "ozone_aqi": 28.0},
            "forecast": {
                "pm25_aqi": [50.0 + i for i in range(n)],
                "ozone_aqi": [30.0 + i for i in range(n)],
                "aqi": [60.0 + i for i in range(n)],
                "aqi_category": ["Moderate"] * n,
                "main_pollutant": ["pm25"] * n,
                "intervals": {lv: {"low": [40.0 + i for i in range(n)], "high": [80.0 + i for i in range(n)]} for lv in ("0.5", "0.8", "0.9")},
                "alert_probability": [0.8 if alert else 0.05] * n,
                "alert_any": alert, "alert_max_prob": 0.8 if alert else 0.05,
                "alert_hours": ["3 PM"] if alert else [],
                "peak": {"index": 11, "hour_label": "11 PM", "hour_utc": "x", "aqi": 71.0, "category": "Moderate"},
                "cleanest_window": {"start_index": 0, "end_index": 2, "start_label": "0 PM", "end_label": "2 PM", "mean_aqi": 61.0, "category": "Moderate", "start_utc": "x", "end_utc": "y"},
            },
        }
    return {
        "origin_local": "2025-12-31T23:00:00-08:00",
        "hour_labels": labels,
        "overall_test_metrics": {"mean_coverage_by_level": {"0.8": 0.8}},
        "stations": [_station("A", "Los Angeles", "Station A", False), _station("B", "Fresno", "Station B", True)],
    }


class TestAQI(unittest.TestCase):
    def test_pm25_breakpoints(self) -> None:
        values = [0.0, 9.0, 9.04, 9.1, 35.4, 35.5, 55.4, 55.5, 125.4, 225.4, 225.5, 325.4, 400.0, np.nan]
        got = pm25_aqi(values)
        expected = [0, 50, 50, 51, 100, 101, 150, 151, 200, 300, 301, 500, 500, np.nan]
        np.testing.assert_allclose(got, expected, equal_nan=True)

    def test_ozone_breakpoints(self) -> None:
        values = [0, 54, 54.9, 55, 70, 71, 85, 86, 105, 106, 200, 250, -3, np.nan]
        got = ozone_aqi(values)
        expected = [0, 50, 50, 51, 100, 101, 150, 151, 200, 201, 300, 500, 0, np.nan]
        np.testing.assert_allclose(got, expected, equal_nan=True)

    def test_categories(self) -> None:
        self.assertEqual(aqi_category(50), "Good")
        self.assertEqual(aqi_category(101), "Unhealthy for Sensitive Groups")
        self.assertEqual(aqi_category(None), "Unknown")
        cats = aqi_category_array(np.array([0, 50, 51, 150, 151, 500]))
        self.assertEqual(cats.tolist(), ["Good", "Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Hazardous"])


class TestNLP(unittest.TestCase):
    def test_intents(self) -> None:
        self.assertEqual(classify_intent_rules("When is the best time to go outside?"), "best_time")
        self.assertEqual(classify_intent_rules("Will the air become unhealthy later?"), "unhealthy_alert")
        self.assertEqual(classify_intent_rules("Which pollutant is driving the air quality?"), "main_pollutant")
        self.assertEqual(classify_intent_rules("When will the AQI peak?"), "peak")
        self.assertEqual(classify_intent_rules("How uncertain is the forecast?"), "uncertainty")
        self.assertEqual(classify_intent_rules("What is the AQI right now?"), "current")
        self.assertEqual(classify_intent_rules("Tell me about the air quality tomorrow"), "overall")

    def test_location_and_status_rules(self) -> None:
        fc = _dummy_forecasts()
        r = answer_question("When is the best time to go outside in Fresno?", forecasts=fc, use_llm=False)
        self.assertEqual((r["intent"], r["city"], r["status"]), ("best_time", "Fresno", "ok"))
        self.assertIn("cleanest", r["answer"].lower())

        r = answer_question("Will the air become unhealthy in Fresno?", forecasts=fc, use_llm=False)
        self.assertTrue(r["answer"].lower().startswith("yes"))

        r = answer_question("What is the air quality in New York right now?", forecasts=fc, default_station_id="A", use_llm=False)
        self.assertEqual(r["status"], "unavailable_location")
        self.assertIn("New York", r["answer"])

        r = answer_question("What is the forecast for the next 12 hours?", forecasts=fc, use_llm=False)
        self.assertEqual(r["status"], "ask_location")

        r = answer_question("What is the forecast for the next 12 hours?", forecasts=fc, default_station_id="B", use_llm=False)
        self.assertEqual((r["city"], r["status"]), ("Fresno", "ok"))

        r = answer_question("What's the AQI in LA right now?", forecasts=fc, use_llm=False)
        self.assertEqual((r["intent"], r["city"]), ("current", "Los Angeles"))


if __name__ == "__main__":
    unittest.main()
