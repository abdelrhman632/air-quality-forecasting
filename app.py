"""Streamlit demo: 12-Hour+ Air Quality Forecasting (California).

Run with:  streamlit run app.py
Reads the precomputed artifacts (forecasts.json, heatmaps.npz, metrics, figures).
Chat uses the local Ollama model (no API key); a template fallback keeps the
chat working even when Ollama is not running.
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import folium
import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from aqf import nlp  # noqa: E402
from aqf.config import ARTIFACTS  # noqa: E402

st.set_page_config(page_title="12-Hour+ Air Quality Forecasting", page_icon="🌤️", layout="wide")

CATEGORY_COLORS = {
    "Good": "#1f9d55",
    "Moderate": "#d4a017",
    "Unhealthy for Sensitive Groups": "#e67300",
    "Unhealthy": "#d62728",
    "Very Unhealthy": "#8e44ad",
    "Hazardous": "#7f1d1d",
    "Unknown": "#9aa0a6",
}
CATEGORY_ORDER = [
    "Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous",
]
METRICS = ARTIFACTS / "metrics"
FIGURES = ARTIFACTS / "figures"


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_forecasts() -> dict:
    return json.loads((ARTIFACTS / "forecasts.json").read_text())


@st.cache_data
def load_heatmaps() -> dict:
    z = np.load(ARTIFACTS / "heatmaps.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


@st.cache_data
def load_csv(path: str):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_json(path: str):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------------------
# Map helpers
# ---------------------------------------------------------------------------
def overlay_png(field: np.ndarray, vmax: float, cmap_name: str, alpha: float = 0.62) -> str:
    """Colormap a south-to-north grid into a base64 PNG data URI for folium.ImageOverlay."""
    cmap = matplotlib.colormaps[cmap_name]
    norm = np.clip(field / max(vmax, 1e-6), 0.0, 1.0)
    rgba = (cmap(norm) * 255).astype(np.uint8)
    rgba[..., 3] = int(alpha * 255)
    img = Image.fromarray(rgba, mode="RGBA").transpose(Image.FLIP_TOP_BOTTOM)  # top row = north
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def legend_html() -> str:
    items = "".join(
        f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:{CATEGORY_COLORS[c]};margin:0 4px 0 12px;"></span>{c}'
        for c in CATEGORY_ORDER
    )
    return f'<div style="font-size:12px;color:#333;">AQI category:{items}</div>'


def build_map(forecasts: dict, hm: dict | None, selected_idx: int, hour_idx: int, overlay_mode: str) -> folium.Map:
    stations = forecasts["stations"]
    hour_label = forecasts["hour_labels"][hour_idx]
    fmap = folium.Map(location=[36.2, -119.6], zoom_start=6, tiles="OpenStreetMap", control_scale=True)

    if hm is not None and overlay_mode != "Off":
        lat_min, lat_max, lon_min, lon_max = [float(v) for v in hm["bbox"]]
        if overlay_mode.startswith("Mean"):
            field = hm["mean"][hour_idx]
            png = overlay_png(field, 90.0, "YlOrRd", alpha=0.62)
            legend = f"Ozone AQI (DDPM mean) · {hour_label}"
        else:
            field = hm["std"][hour_idx]
            png = overlay_png(field, max(6.0, float(hm["std"].max())), "magma", alpha=0.62)
            legend = f"DDPM uncertainty (std) · {hour_label}"
        folium.raster_layers.ImageOverlay(
            image=png,
            bounds=[[lat_min, lon_min], [lat_max, lon_max]],
            opacity=0.85,
            interactive=False,
            zindex=1,
            alt=legend,
        ).add_to(fmap)
        folium.Rectangle(
            bounds=[[lat_min, lon_min], [lat_max, lon_max]], color="#444444", weight=1, fill=False, dash_array="4"
        ).add_to(fmap)
        # small markers for the 24 region stations (not selectable)
        for j in range(len(hm["station_lat"])):
            folium.CircleMarker(
                location=[float(hm["station_lat"][j]), float(hm["station_lon"][j])],
                radius=3.2, color="#222222", weight=0.6, fill=True, fill_color="#7b2cbf", fill_opacity=0.85,
                tooltip=f"{hm['station_names'][j]}: ozone forecast {hm['station_forecasts'][hour_idx, j]:.0f} AQI",
                zindex=2,
            ).add_to(fmap)

    for i, s in enumerate(stations):
        aqi_val = s["forecast"]["aqi"][hour_idx]
        cat = s["forecast"]["aqi_category"][hour_idx]
        color = CATEGORY_COLORS.get(cat, "#888888")
        selected = i == selected_idx
        popup_html = (
            f"<b>{s['site_name']}</b><br>{s['city']}, {s['county']} County<br>"
            f"+{hour_idx + 1}h ({hour_label}): <b>AQI {aqi_val:.0f}</b> — {cat}<br>"
            f"PM2.5 AQI {s['forecast']['pm25_aqi'][hour_idx]:.0f} | Ozone AQI {s['forecast']['ozone_aqi'][hour_idx]:.0f}<br>"
            f"Alert probability {s['forecast']['alert_probability'][hour_idx] * 100:.0f}%"
        )
        folium.CircleMarker(
            location=[s["lat"], s["lon"]],
            radius=11 if selected else 7,
            color="#111111" if selected else "#ffffff",
            weight=3 if selected else 1.5,
            fill=True,
            fill_color=color,
            fill_opacity=0.92,
            tooltip=f"{s['city']}: AQI {aqi_val:.0f} ({cat})",
            popup=folium.Popup(popup_html, max_width=300),
            zindex=5 if selected else 3,
        ).add_to(fmap)
        if selected:
            folium.Marker(
                location=[s["lat"], s["lon"] + 0.06],
                icon=folium.DivIcon(
                    html=f'<div style="font-size:12px;font-weight:700;color:#111;background:rgba(255,255,255,0.85);'
                         f'padding:1px 5px;border-radius:4px;white-space:nowrap;">{s["city"]}</div>',
                    icon_size=(10, 10), icon_anchor=(0, 0),
                ),
            ).add_to(fmap)
    return fmap


# ---------------------------------------------------------------------------
# Forecast chart
# ---------------------------------------------------------------------------
def forecast_chart(station: dict, forecasts: dict) -> go.Figure:
    f = station["forecast"]
    obs = station["observed"]
    labels = forecasts["hour_labels"]
    x = ["Origin"] + labels
    fig = go.Figure()

    bands = [
        ("0.9", "90% interval", "rgba(54,95,145,0.16)"),
        ("0.8", "80% interval", "rgba(54,95,145,0.24)"),
        ("0.5", "50% interval", "rgba(54,95,145,0.34)"),
    ]
    for level, name, color in bands:
        q = f["intervals"][level]
        fig.add_trace(go.Scatter(x=x, y=[None] + q["low"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(
            go.Scatter(
                x=x, y=[None] + q["high"], mode="lines", line=dict(width=0), fill="tonexty",
                fillcolor=color, name=name, hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=x, y=[None] + f["pm25_aqi"], mode="lines", name="PM2.5 AQI",
            line=dict(color="#8c564b", width=1.4, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=[None] + f["ozone_aqi"], mode="lines", name="Ozone AQI",
            line=dict(color="#9467bd", width=1.4, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=[None] + f["aqi"], mode="lines", name="Overall AQI (forecast)",
            line=dict(color="#12355b", width=2.6),
        )
    )
    marker_colors = [CATEGORY_COLORS.get(c, "#888888") for c in f["aqi_category"]]
    fig.add_trace(
        go.Scatter(
            x=labels, y=f["aqi"], mode="markers", marker=dict(size=9, color=marker_colors, line=dict(color="#222", width=0.8)),
            name="AQI category", customdata=f["aqi_category"],
            hovertemplate="%{x}: AQI %{y:.0f}<br>%{customdata}<extra></extra>",
        )
    )
    if obs.get("aqi") is not None:
        fig.add_trace(
            go.Scatter(
                x=["Origin"], y=[obs["aqi"]], mode="markers", name="At origin (observed)",
                marker=dict(size=11, color=CATEGORY_COLORS.get(obs["category"], "#888"), symbol="diamond", line=dict(color="#111", width=1.2)),
                hovertemplate="Origin: AQI %{y:.0f}<br>" + str(obs["category"]) + "<extra></extra>",
            )
        )
    fig.add_hline(
        y=100, line_dash="dash", line_color="#d62728", line_width=1.2,
        annotation_text="Unhealthy for sensitive groups (100)", annotation_position="top left",
        annotation_font_size=11,
    )
    fig.update_layout(
        height=430, margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Forecast hour (local Pacific time)",
        yaxis_title="AQI",
        yaxis=dict(rangemode="tozero"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# Load artifacts
# ---------------------------------------------------------------------------
forecasts = load_forecasts()
hm = load_heatmaps() if (ARTIFACTS / "heatmaps.npz").exists() else None
stations = forecasts["stations"]
station_labels = [f"{s['city']} — {s['site_name']}" for s in stations]

if "station_select" not in st.session_state:
    st.session_state["station_select"] = station_labels[0]

# ---------------------------------------------------------------------------
# Header + sidebar
# ---------------------------------------------------------------------------
st.title("🌤️ 12-Hour+ Air Quality Forecasting")
origin_local = pd.Timestamp(forecasts["origin_local"]).strftime("%b %d, %Y %I:%M %p")
sel_model = forecasts["selected_model"]
st.caption(
    f"California historical case study (not today's conditions) · forecast origin {origin_local} (Pacific) · selected model: "
    f"{sel_model['model']} ({sel_model['weather'].replace('_', ' ')}) · "
    f"{len(stations)} stations · forecast hours +1 to +12"
)

with st.sidebar:
    st.header("Controls")
    st.selectbox("Monitoring station", station_labels, key="station_select")
    hour_idx = st.slider("Forecast hour", min_value=1, max_value=12, value=1, step=1) - 1
    overlay_options = ["Mean ozone AQI (DDPM)", "Uncertainty (DDPM std)", "Off"] if hm is not None else ["Off"]
    overlay_mode = st.radio("Heat map overlay (South Coast ozone)", overlay_options, index=0)
    st.divider()
    st.markdown(
        "**How to read this**\n\n"
        "- The map shows the predicted AQI category at the selected forecast hour; click near a station to select it.\n"
        "- The chart shows the predicted overall AQI with 50/80/90% prediction intervals, plus the PM2.5 and ozone sub-indices.\n"
        "- The South Coast ozone heat map is generated by the conditional diffusion model (mean of 6 samples)."
    )
    st.caption(f"Alert threshold: probability of AQI > 100 at an hour ≥ {forecasts['alert']['threshold']:.2f}")

selected_label = st.session_state["station_select"]
selected_idx = station_labels.index(selected_label) if selected_label in station_labels else 0
selected = stations[selected_idx]
sf = selected["forecast"]
sobs = selected["observed"]
hour_label = forecasts["hour_labels"][hour_idx]

tab_map, tab_chat, tab_eval, tab_about = st.tabs(
    ["📍 Forecast map & station", "💬 Ask about the forecast", "📊 Model evaluation", "ℹ️ About & data"]
)

# ===========================================================================
# TAB 1: map + forecast
# ===========================================================================
with tab_map:
    st.subheader(f"{selected['city']} — {selected['site_name']}")
    c1, c2, c3, c4, c5 = st.columns(5)
    now_txt = f"{sobs['aqi']:.0f}" if sobs.get("aqi") is not None else "n/a"
    c1.metric("At origin (observed)", now_txt, f"{sobs['category']} · AQI", delta_color="off")
    c2.metric(f"+{hour_idx + 1}h forecast ({hour_label})", f"{sf['aqi'][hour_idx]:.0f}", sf["aqi_category"][hour_idx], delta_color="off")
    c3.metric("Peak in next 12h", f"{sf['peak']['aqi']:.0f}", f"{sf['peak']['hour_label']} · {sf['peak']['category']}", delta_color="off")
    cw = sf["cleanest_window"]
    c4.metric("Cleanest 3-hour window", f"{cw['start_label']}–{cw['end_label']}", f"avg AQI {cw['mean_aqi']:.0f} · {cw['category']}", delta_color="off")
    c5.metric("Unhealthy-air alert", "Possible" if sf["alert_any"] else "None expected", f"max prob {sf['alert_max_prob'] * 100:.0f}%", delta_color="off")

    if sf["alert_any"]:
        st.warning(
            f"⚠️ **Unhealthy-air alert possible** around {', '.join(sf['alert_hours'])} "
            f"(alert probability up to {sf['alert_max_prob'] * 100:.0f}%). "
            f"Peak predicted AQI: {sf['peak']['aqi']:.0f} ({sf['peak']['category']}) around {sf['peak']['hour_label']}."
        )
    else:
        st.success(
            f"✅ No unhealthy air (AQI > 100) is expected in the next 12 hours. "
            f"Peak predicted AQI: {sf['peak']['aqi']:.0f} ({sf['peak']['category']}) around {sf['peak']['hour_label']}."
        )

    left, right = st.columns([5, 6])
    with left:
        fmap = build_map(forecasts, hm, selected_idx, hour_idx, overlay_mode)
        map_data = st_folium(
            fmap, key="aq_map", height=500, use_container_width=True, returned_objects=["last_clicked"]
        )
        st.markdown(legend_html(), unsafe_allow_html=True)
        if overlay_mode != "Off" and hm is not None:
            st.caption(
                f"Heat map: {overlay_mode} for {hour_label} (local). Purple dots are the 24 South Coast ozone stations "
                "whose forecasts condition the diffusion model. Bounding box = South Coast Air Basin urban box."
            )
        clicked = getattr(map_data, "last_clicked", None)
        if clicked:
            lat, lon = clicked["lat"], clicked["lng"]
            dists = [(abs(s["lat"] - lat) + abs(s["lon"] - lon), i) for i, s in enumerate(stations)]
            d, nearest = min(dists)
            if d < 0.7 and nearest != selected_idx:
                st.session_state["station_select"] = station_labels[nearest]
                st.rerun()
        if selected["observed"].get("pm25") is not None:
            st.caption(
                f"Observation at forecast origin ({selected['city']}): PM2.5 {sobs['pm25']} µg/m³ (AQI {sobs['pm25_aqi']:.0f}), "
                f"ozone {sobs['ozone']} ppb (AQI {sobs['ozone_aqi']:.0f}), main pollutant: "
                f"{'PM2.5' if sobs['main_pollutant'] == 'pm25' else 'ozone'}."
            )
    with right:
        st.plotly_chart(forecast_chart(selected, forecasts), width="stretch", config={"displayModeBar": False})
        rows = []
        for j in range(12):
            rows.append(
                {
                    "Hour": forecasts["hour_labels"][j],
                    "PM2.5 AQI": sf["pm25_aqi"][j],
                    "Ozone AQI": sf["ozone_aqi"][j],
                    "Overall AQI": sf["aqi"][j],
                    "Category": sf["aqi_category"][j],
                    "Main pollutant": "PM2.5" if sf["main_pollutant"][j] == "pm25" else "Ozone",
                    "80% low": sf["intervals"]["0.8"]["low"][j],
                    "80% high": sf["intervals"]["0.8"]["high"][j],
                    "Alert prob.": f"{sf['alert_probability'][j] * 100:.0f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=300)

# ===========================================================================
# TAB 2: NLP chat
# ===========================================================================
with tab_chat:
    st.subheader("Ask about the 12-hour forecast")
    st.caption(
        "Powered by the local Ollama model (qwen3:4b-instruct) grounded on the forecast data — no external API. "
        "If a location or forecast is unavailable, the assistant says so."
    )
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    with st.expander("Example questions"):
        examples = [
            "What will the air quality be like in Los Angeles over the next 12 hours?",
            "When is the best time to go outside in Fresno?",
            "Will the air become unhealthy later in San Diego?",
            "Which pollutant is driving the air quality in Sacramento?",
            "When will the AQI peak in Santa Barbara?",
            "How uncertain is the forecast for Salinas?",
            "What is the air quality like in New York right now?",
        ]
        ex_cols = st.columns(2)
        pending_question = None
        for i, ex in enumerate(examples):
            if ex_cols[i % 2].button(ex, key=f"example_{i}", width="stretch"):
                pending_question = ex

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    typed = st.chat_input("Ask about the air quality forecast (e.g., 'When is the best time to go outside in Fresno?')")
    prompt = pending_question or typed
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving the forecast and asking the local model..."):
                result = nlp.answer_question(prompt, forecasts=forecasts, default_station_id=selected["station_id"], use_llm=True)
            st.markdown(result["answer"])
            meta = (
                f"intent: {result['intent']} · location: {result.get('city') or result['status']} · "
                f"method: {'local LLM' if result['method'] == 'llm' else 'template fallback'}"
            )
            st.caption(meta)
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        st.session_state["chat_history"].append({"role": "assistant", "content": result["answer"], "meta": meta})
        if pending_question:
            st.rerun()

# ===========================================================================
# TAB 3: model evaluation
# ===========================================================================
with tab_eval:
    st.subheader("Model comparison on the held-out test year (2025)")
    summary = load_csv(str(METRICS / "model_summary.csv"))
    per_h = load_csv(str(METRICS / "model_metrics.csv"))
    if summary is not None:
        show = summary.copy()
        show["weather"] = show["weather"].replace({"with_weather": "with weather", "without_weather": "without weather", "none": "n/a"})
        show = show.rename(
            columns={
                "pollutant": "Pollutant", "model": "Model", "weather": "Weather", "mae_mean": "MAE (mean h1-12)",
                "rmse_mean": "RMSE (mean h1-12)", "mae_h1": "MAE h=1", "mae_h6": "MAE h=6", "mae_h12": "MAE h=12",
                "rank_pollutant": "Rank (within pollutant)",
            }
        )
        show = show[["Pollutant", "Model", "Weather", "MAE (mean h1-12)", "RMSE (mean h1-12)", "MAE h=1", "MAE h=6", "MAE h=12", "Rank (within pollutant)"]]
        st.dataframe(show, hide_index=True)
        st.caption(
            "Protocol: train = forecast origins in 2022–2023, calibration = 2024, test = 2025. Baselines (persistence, historical average) do not use weather."
        )

    if per_h is not None:
        c1, c2 = st.columns(2)
        with c1:
            pollutant = st.selectbox("Pollutant for MAE-by-horizon chart", ["pm25", "ozone"], key="eval_pollutant")
            ph = per_h[per_h["pollutant"] == pollutant].copy()
            # show baselines once (weather=none) and learned models with weather ("with_weather")
            ph = ph[((ph["weather"] == "none") & (ph["model"].isin(["persistence", "historical_average"]))) | (ph["weather"] == "with_weather")]
            fig = go.Figure()
            for (model, wx), grp in ph.groupby(["model", "weather"]):
                grp = grp.sort_values("horizon")
                fig.add_trace(
                    go.Scatter(x=grp["horizon"], y=grp["mae"], mode="lines+markers", name=model,
                               line=dict(width=2.2 if model == "xgboost" else 1.6))
                )
            fig.update_layout(
                title=f"Test MAE by horizon — {pollutant} (weather-enabled models)",
                xaxis_title="Horizon (hours)", yaxis_title="MAE (AQI)", height=380,
                margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(font=dict(size=10)),
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with c2:
            st.markdown("**Weather ablation — mean test MAE (lower is better)**")
            abl = summary[summary["weather"].isin(["with_weather", "without_weather"])].copy()
            fig2 = go.Figure()
            for wx, color in [("with_weather", "#1f77b4"), ("without_weather", "#bbbbbb")]:
                sub = abl[abl["weather"] == wx]
                fig2.add_trace(
                    go.Bar(
                        x=[f"{r.model}<br>{r.pollutant}" for r in sub.itertuples()],
                        y=sub["mae_mean"],
                        name="with weather" if wx == "with_weather" else "without weather",
                        marker_color=color,
                    )
                )
            fig2.update_layout(
                barmode="group", height=380, margin=dict(l=10, r=10, t=20, b=10),
                yaxis_title="Mean MAE over 12 horizons (AQI)", xaxis_title=None,
                legend=dict(orientation="h", y=1.02, x=0),
            )
            st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

    st.divider()
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Prediction intervals for the selected approach (overall AQI)**")
        cov = load_csv(str(METRICS / "overall_conformal_coverage.csv"))
        if cov is not None:
            pivot = cov.pivot_table(index="level", columns="horizon", values="coverage")
            pivot.index = [f"{int(lv * 100)}%" for lv in pivot.index]
            pivot.columns = [f"+{int(c)}h" for c in pivot.columns]
            st.dataframe(pivot.style.format("{:.2f}").background_gradient(cmap="RdYlGn", vmin=0.3, vmax=1.0))
            st.caption(
                "Split-conformal intervals calibrated on 2024 residuals and evaluated on 2025. Values are empirical test coverage "
                "(nominal 50% / 80% / 90%). Mean width per level: "
                + ", ".join(f"{int(lv * 100)}%: {cov[cov['level'] == lv]['mean_width'].mean():.1f} AQI pts" for lv in sorted(cov["level"].unique()))
            )
        else:
            st.info("Run scripts/09_build_forecasts.py to generate interval coverage results.")
    with c4:
        st.markdown("**Unhealthy-air alert classifier (AQI > 100 at hour t+h)**")
        am = load_json(str(METRICS / "alert_metrics.json"))
        if am:
            t = am["test_2025"]
            e = am["test_2025_events"]
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Metric": "Test ROC-AUC (per hour)", "Value": f"{t['roc_auc']:.3f}"},
                        {"Metric": "Test PR-AUC (per hour)", "Value": f"{t['pr_auc']:.3f}"},
                        {"Metric": "Precision @ tuned threshold", "Value": f"{t['at_tuned_threshold']['precision']:.3f}"},
                        {"Metric": "Recall @ tuned threshold", "Value": f"{t['at_tuned_threshold']['recall']:.3f}"},
                        {"Metric": "F1 @ tuned threshold", "Value": f"{t['at_tuned_threshold']['f1']:.3f}"},
                        {"Metric": "Threshold (tuned on 2024)", "Value": f"{am['threshold']:.2f}"},
                        {"Metric": "Positive rate (test)", "Value": f"{am['positive_rate']['test'] * 100:.2f}%"},
                        {"Metric": "Event-level ROC-AUC (any alert in 12h)", "Value": f"{e['roc_auc']:.3f}"},
                        {"Metric": "Event-level recall @ row threshold", "Value": f"{e['at_row_threshold']['recall']:.3f}"},
                    ]
                ),
                hide_index=True,
            )
        else:
            st.info("Run scripts/06_train_alert.py to generate alert classifier metrics.")

    st.divider()
    c5, c6 = st.columns(2)
    with c5:
        st.markdown("**Diffusion model — held-out station evaluation (South Coast ozone)**")
        dm = load_json(str(METRICS / "diffusion_metrics.json"))
        if dm:
            rows = [
                {"Station": "Overall mean", "DDPM MAE": dm["overall"]["ddpm"]["mae"], "IDW MAE": dm["overall"]["idw"]["mae"],
                 "DDPM RMSE": dm["overall"]["ddpm"]["rmse"], "IDW RMSE": dm["overall"]["idw"]["rmse"]}
            ]
            for h in dm["heldout_stations"]:
                rows.append(
                    {"Station": h["site_name"] + f" ({h['city']})", "DDPM MAE": h["ddpm"]["mae"], "IDW MAE": h["idw"]["mae"],
                     "DDPM RMSE": h["ddpm"]["rmse"], "IDW RMSE": h["idw"]["rmse"]}
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption(
                f"Grid {dm['grid']}×{dm['grid']}, {dm['stations_in_region']} ozone stations, evaluated on {dm['overall']['n_hours']} held-out hours in 2025 "
                f"with {dm['overall']['n_samples']} DDPM samples per field. Mean sample std {dm['overall']['mean_sample_std']:.2f} AQI; "
                f"corr(sample std, |error|) = {dm['overall']['ddpm_sample_std_vs_abs_error_corr']:.2f}."
            )
        else:
            st.info("Run scripts/08_train_diffusion.py to generate diffusion metrics.")
        for img_name, caption in [
            ("diffusion_example.png", "Conditional DDPM field example at held-out stations (test year 2025)."),
        ]:
            p = FIGURES / img_name
            if p.exists():
                st.image(str(p), caption=caption, width="stretch")
    with c6:
        st.markdown("**SHAP feature importance (XGBoost)**")
        found = False
        for pol in ("pm25", "ozone"):
            p = FIGURES / f"shap_summary_{pol}.png"
            if p.exists():
                st.image(str(p), caption=f"SHAP summary — {pol} AQI forecast, horizon +6h (with weather)", width="stretch")
                found = True
        if not found:
            st.info("Run scripts/07_explain_shap.py to generate SHAP explanations.")
        p = FIGURES / "heatmap_forecast_example.png"
        if p.exists():
            st.image(str(p), caption="DDPM ozone forecast heat maps at the demo forecast origin (mean of 6 samples) and uncertainty.", width="stretch")

# ===========================================================================
# TAB 4: about
# ===========================================================================
with tab_about:
    st.subheader("About this demo")
    st.markdown(
        """
**12-Hour+ Air Quality Forecasting** — California case study with four full years (2022–2025) of hourly data.

- **Pollution observations:** US EPA AirData hourly files (PM2.5, parameter 88101; ozone, parameter 44201), 15 California monitoring stations with ≥ 80% completeness for both pollutants, plus a 24-station South Coast ozone network for the spatial model.
- **Weather:** NASA POWER hourly meteorology per station (temperature, humidity, wind speed/direction, precipitation).
- **Forecast models compared:** persistence, historical average, linear regression, random forest, XGBoost, LSTM and N-BEATS, each (for the learned models) trained with and without weather features.
- **Evaluation:** train on 2022–2023 origins, calibrate prediction intervals on 2024, test on 2025. Metrics are MAE / RMSE in AQI points.
- **Prediction intervals:** split-conformal intervals at 50% / 80% / 90% nominal coverage, evaluated on 2025.
- **Unhealthy-air alerts:** a separate XGBoost classifier estimates the probability that overall AQI exceeds 100 at each future hour; the threshold is tuned on 2024.
- **Spatial heat map:** a conditional DDPM (small U-Net, 32×32 grid) generates South Coast ozone fields conditioned on station forecasts, weather and an availability mask; multiple samples show uncertainty.
- **Natural-language interface:** local Ollama model (`qwen3:4b-instruct`) extracts intent/location and writes concise answers grounded in the forecast; a deterministic template fallback keeps it working without Ollama.

**Documented MVP simplifications:** AQI values are hourly proxies computed by applying the official EPA concentration breakpoints (2024 PM2.5 revision) directly to hourly concentrations (official AQI uses 24-hour PM2.5 and 8-hour ozone averages). Future-hour weather inputs come from NASA POWER reanalysis, i.e. an oracle-weather assumption. The demo forecast origin is the last hour of the dataset (2025-12-31 23:00 PST). See the project README for details.
        """
    )
    st.caption("Data sources: US EPA AirData (https://www.epa.gov/aqs) · NASA POWER (https://power.larc.nasa.gov)")
