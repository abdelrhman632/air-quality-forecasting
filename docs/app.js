/* Interactive dashboard for the 12-Hour+ Air Quality Forecasting project.
 *
 * Datasets (see scripts/09_build_forecasts.py and scripts/live_update.py):
 *   - live       : docs/data/live.json + live_heatmaps.json  (Open-Meteo live inputs -> our N-BEATS / alert / DDPM models)
 *   - historical : docs/data/forecasts.json + heatmaps.json  (10 May 2025 case study on EPA + NASA POWER data)
 * The "live now" observed values are additionally refreshed straight from the Open-Meteo Air Quality API in the browser.
 */

const CAT_COLORS = {
  "Good": "#1f9d55",
  "Moderate": "#c99700",
  "Unhealthy for Sensitive Groups": "#e67300",
  "Unhealthy": "#d62728",
  "Very Unhealthy": "#8e44ad",
  "Hazardous": "#7f1d1d",
  "Unknown": "#9aa0a6"
};
const CATEGORY_ORDER = ["Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous"];
const MODEL_NAMES = {
  nbeats: "N-BEATS", xgboost: "XGBoost", random_forest: "Random forest", linear_regression: "Linear regression",
  lstm: "LSTM", persistence: "Persistence", historical_average: "Historical average"
};
const modelName = (m) => MODEL_NAMES[m] || m;

/* US EPA hourly AQI sub-index helpers (same breakpoints as aqf/aqi.py) for live observed values. */
const PM25_BP = [[0.0, 9.0, 0, 50], [9.1, 35.4, 51, 100], [35.5, 55.4, 101, 150], [55.5, 125.4, 151, 200], [125.5, 225.4, 201, 300], [225.5, 325.4, 301, 500]];
const O3_BP = [[0.0, 54.0, 0, 50], [55.0, 70.0, 51, 100], [71.0, 85.0, 101, 150], [86.0, 105.0, 151, 200], [106.0, 200.0, 201, 300]];
const AQI_CATS = [[50, "Good"], [100, "Moderate"], [150, "Unhealthy for Sensitive Groups"], [200, "Unhealthy"], [300, "Very Unhealthy"], [500, "Hazardous"]];

function epaSubIndex(value, bp, decimals) {
  const v = Number(value);
  if (!Number.isFinite(v)) return null;
  const f = Math.pow(10, decimals);
  const c = Math.floor(v * f + 1e-9) / f;
  if (c <= 0) return 0;
  for (const [lo, hi, aLo, aHi] of bp) {
    if (c >= lo && c <= hi) return Math.round((aHi - aLo) / (hi - lo) * (c - lo) + aLo);
  }
  return 500;
}
function aqiCategory(aqi) {
  if (aqi === null || aqi === undefined || Number.isNaN(Number(aqi))) return "Unknown";
  for (const [upper, name] of AQI_CATS) if (aqi <= upper) return name;
  return "Hazardous";
}
const ozoneUgToPpb = (ug) => Number(ug) * 24.45 / 48.0;

const state = {
  datasets: { live: null, historical: null },
  mode: "historical",
  forecasts: null, hm: null, evalData: null, isLive: false,
  stationIdx: 0, hourIdx: 0, overlay: "auto",
  map: null, stationLayer: null, overlayLayers: [],
  liveFetchedAt: null, liveFetchError: null
};

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = (v, d = 0) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "n/a" : Number(v).toFixed(d);

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}
async function getOptionalJSON(url) {
  try { return await getJSON(url); } catch (err) { return null; }
}

document.addEventListener("DOMContentLoaded", init);

async function init() {
  try {
    const [forecasts, hm, evalData, liveForecasts, liveHm] = await Promise.all([
      getJSON("data/forecasts.json"),
      getJSON("data/heatmaps.json"),
      getJSON("data/evaluation.json"),
      getOptionalJSON("data/live.json"),
      getOptionalJSON("data/live_heatmaps.json")
    ]);
    state.evalData = evalData;
    state.datasets.historical = { forecasts, hm, isLive: false };
    if (liveForecasts && liveHm) {
      const ageMs = Date.now() - Date.parse(liveForecasts.generated_at || 0);
      // use live as default unless the live dataset is missing or very stale
      if (Number.isFinite(ageMs) && ageMs < 72 * 3600 * 1000) {
        state.datasets.live = { forecasts: liveForecasts, hm: liveHm, isLive: true };
      }
    }

    initHeader();
    initStationSelect();
    initLegend();
    initMap();
    bindControls();
    const initialMode = state.datasets.live ? "live" : "historical";
    setMode(initialMode);
    if (window.AQFChat) window.AQFChat.init({ getState: () => state });
    if (state.datasets.live) fetchLiveCurrent();  // refresh live observed values from Open-Meteo
  } catch (err) {
    console.error(err);
    $("stationTitle").textContent = "Could not load the forecast data — " + err.message;
  }
}

/* -------------------------------------------------------------- live observed */
async function fetchLiveCurrent() {
  try {
    const stations = state.datasets.live.forecasts.stations;
    const lats = stations.map((s) => Number(s.lat).toFixed(4)).join(",");
    const lons = stations.map((s) => Number(s.lon).toFixed(4)).join(",");
    const url = "https://air-quality-api.open-meteo.com/v1/air-quality?latitude=" + lats + "&longitude=" + lons +
      "&current=us_aqi,pm2_5,ozone&timezone=America%2FLos_Angeles";
    const r = await fetch(url);
    if (!r.ok) throw new Error("HTTP " + r.status);
    let data = await r.json();
    if (!Array.isArray(data)) data = [data];
    data.forEach((item, i) => {
      const st = stations[i];
      const cur = item && item.current;
      if (!st || !cur) return;
      const pm = Number(cur.pm2_5);
      const ozonePpb = ozoneUgToPpb(cur.ozone);
      const pmAqi = epaSubIndex(pm, PM25_BP, 1);
      const ozAqi = epaSubIndex(ozonePpb, O3_BP, 0);
      const aqi = Number(cur.us_aqi);
      st.observed = {
        pm25: Number.isFinite(pm) ? Math.round(pm * 100) / 100 : null,
        ozone: Number.isFinite(ozonePpb) ? Math.round(ozonePpb * 10) / 10 : null,
        pm25_aqi: pmAqi,
        ozone_aqi: ozAqi,
        aqi: Number.isFinite(aqi) ? aqi : (pmAqi !== null || ozAqi !== null ? Math.max(pmAqi || 0, ozAqi || 0) : null),
        main_pollutant: (pmAqi || 0) >= (ozAqi || 0) ? "pm25" : "ozone",
        category: aqiCategory(Number.isFinite(aqi) ? aqi : Math.max(pmAqi || 0, ozAqi || 0))
      };
    });
    state.liveFetchedAt = new Date();
    state.liveFetchError = null;
    if (state.mode === "live") { updateModeStatus(); updateAll(); }
  } catch (err) {
    console.warn("Open-Meteo live current fetch failed; using stored live values", err);
    state.liveFetchError = String(err.message || err);
    if (state.mode === "live") updateModeStatus();
  }
}

/* --------------------------------------------------------------- header / mode */
function fmtOrigin(fc) {
  return (fc.origin_local || "").slice(0, 16).replace("T", " ");
}

function initHeader() {
  // filled by updateModeStatus / setMode
}

function updateModeStatus() {
  const fc = state.forecasts;
  const liveUpdated = state.liveFetchedAt
    ? state.liveFetchedAt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : null;
  let originTxt, modelTxt, alertTxt;
  if (state.isLive && state.mode === "live") {
    const updated = (fc.generated_at || "").slice(11, 16);
    originTxt = `Live forecast · origin ${fmtOrigin(fc)} Pacific` + (liveUpdated ? ` · browser refresh ${liveUpdated}` : "");
    modelTxt = `Selected model: ${modelName(fc.selected_model.model)} (${fc.selected_model.weather.replace("_", " ")})`;
    alertTxt = `Alert threshold: P(AQI > 100) ≥ ${fc.alert.threshold}`;
    const ageNote = state.liveFetchedAt
      ? "Live “now” values were refreshed in your browser from Open-Meteo just now."
      : (state.liveFetchError
        ? "Live browser refresh failed — showing the values captured at the last update (" + state.liveFetchError + ")."
        : "Refreshing live “now” values from Open-Meteo …");
    $("modeStatus").textContent = `Updated ${updated} UTC · 12-hour forecast: our N-BEATS model · live now: Open-Meteo · ${ageNote}`;
    $("dashboardNote").innerHTML =
      `<b>Live mode</b> — forecast origin <b>${esc(fmtOrigin(fc))} Pacific</b> (dataset updated ${esc((fc.generated_at || "").slice(0, 16).replace("T", " "))} UTC). ` +
      `“Live now” conditions come from the free Open-Meteo Air Quality API (CAMS-based US AQI), refreshed each time this page loads. ` +
      `The 12-hour forecast, prediction intervals, alert probabilities and ozone heat map are produced by this project's own models (N-BEATS + alert classifier + conditional DDPM) from those live inputs and Open-Meteo weather forecasts, regenerated hourly by GitHub Actions. ` +
      `Other providers (IQAir, EPA NowCast/AirNow) use different monitors, models and averaging windows, so their numbers will not match exactly; this forecast is our model's forecast, not theirs.`;
  } else {
    originTxt = `Historical case study · origin ${fmtOrigin(fc)} Pacific`;
    modelTxt = `Selected model: ${modelName(fc.selected_model.model)} (${fc.selected_model.weather.replace("_", " ")})`;
    alertTxt = `Alert threshold: P(AQI > 100) ≥ ${fc.alert.threshold}`;
    $("modeStatus").textContent = "Historical replay · 10 May 2025 08:00 PDT case study (not today's conditions)";
    $("dashboardNote").innerHTML =
      `<b>Historical case study</b> — these observations were measured at <b>${esc(fmtOrigin(fc))} Pacific (10 May 2025)</b> and the 12-hour forecast is the model's replay for that historical hour; ` +
      `it is <b>not</b> today's air quality. Switch to <b>Live forecast</b> above for current conditions. ` +
      `Click a station on the map or use the selector; the chart shows predicted overall AQI with 50/80/90% conformal intervals and PM2.5 / ozone sub-indices; the heat map shows conditional-DDPM South Coast ozone fields (mean of 6 samples or their standard deviation).`;
  }
  $("heroOrigin").textContent = originTxt;
  $("heroModel").textContent = modelTxt;
  $("heroAlert").textContent = alertTxt;
}

function setMode(mode) {
  if (!state.datasets[mode]) mode = "historical";
  state.mode = mode;
  const ds = state.datasets[mode];
  state.forecasts = ds.forecasts;
  state.hm = ds.hm;
  state.isLive = ds.isLive;
  $("modeLive").classList.toggle("active", mode === "live");
  $("modeHistorical").classList.toggle("active", mode === "historical");
  $("modeLive").disabled = !state.datasets.live;
  updateModeStatus();
  updateAll();
  renderEvaluation();
}

function initStationSelect() {
  const sel = $("stationSelect");
  sel.innerHTML = "";
  state.datasets.historical.forecasts.stations.forEach((s, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `${s.city} — ${s.site_name}`;
    sel.appendChild(opt);
  });
}

function initLegend() {
  const dots = CATEGORY_ORDER.map((c) => `<span><span class="dot" style="background:${CAT_COLORS[c]}"></span>${c}</span>`).join("");
  $("legend").innerHTML = dots + `<span><span class="tri"></span>South Coast ozone stations (heat-map conditioning)</span>`;
}

/* --------------------------------------------------------------------- map */
function initMap() {
  state.map = L.map("map", { scrollWheelZoom: true }).setView([36.1, -119.5], 6);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
  }).addTo(state.map);
}

function bindControls() {
  $("modeLive").addEventListener("click", () => setMode("live"));
  $("modeHistorical").addEventListener("click", () => setMode("historical"));
  $("stationSelect").addEventListener("change", (e) => {
    state.stationIdx = Number(e.target.value);
    updateAll();
  });
  $("hourSlider").addEventListener("input", (e) => {
    state.hourIdx = Number(e.target.value) - 1;
    updateAll();
  });
  $("overlaySelect").addEventListener("change", (e) => {
    state.overlay = e.target.value;
    updateAll();
  });
}

function selectStation(i) {
  if (i === state.stationIdx) return;
  state.stationIdx = i;
  $("stationSelect").value = String(i);
  updateAll();
}

function renderMarkers() {
  if (state.stationLayer) state.stationLayer.remove();
  state.stationLayer = L.layerGroup().addTo(state.map);
  const h = state.hourIdx;
  state.forecasts.stations.forEach((s, i) => {
    const aqi = s.forecast.aqi[h];
    const cat = s.forecast.aqi_category[h];
    const color = CAT_COLORS[cat] || "#888888";
    const selected = i === state.stationIdx;
    const marker = L.circleMarker([s.lat, s.lon], {
      radius: selected ? 11 : 7, color: selected ? "#111111" : "#ffffff", weight: selected ? 3 : 1.5,
      fillColor: color, fillOpacity: 0.92, zIndexOffset: selected ? 1000 : 0
    }).addTo(state.stationLayer);
    marker.bindTooltip(`${s.city}: AQI ${num(aqi)} (${cat})`, { direction: "top" });
    marker.bindPopup(
      `<b>${esc(s.site_name)}</b><br>${esc(s.city)}, ${esc(s.county)} County<br>` +
      `+${h + 1}h (${state.forecasts.hour_labels[h]}): <b>AQI ${num(aqi)}</b> — ${cat}<br>` +
      `PM2.5 AQI ${num(s.forecast.pm25_aqi[h])} · Ozone AQI ${num(s.forecast.ozone_aqi[h])}<br>` +
      `Alert probability ${num(s.forecast.alert_probability[h] * 100)}%`
    );
    marker.on("click", () => selectStation(i));
  });
}

function stationInHeatRegion(st, hm) {
  if (!st || !hm) return false;
  const b = hm.bbox; // [lat_min, lat_max, lon_min, lon_max]
  return st.lat >= b[0] && st.lat <= b[1] && st.lon >= b[2] && st.lon <= b[3];
}

function overlayEffectiveMode() {
  const mode = state.overlay || "auto";
  if (mode !== "auto") return mode;
  return stationInHeatRegion(state.forecasts.stations[state.stationIdx], state.hm) ? "mean" : "off";
}

function renderOverlay() {
  state.overlayLayers.forEach((l) => state.map.removeLayer(l));
  state.overlayLayers = [];
  const hm = state.hm;
  const h = state.hourIdx;
  const st = state.forecasts.stations[state.stationIdx];
  const mode = overlayEffectiveMode();
  const hint = $("mapHint");
  const legendEl = $("heatLegend");
  if (!hm || mode === "off") {
    if (legendEl) legendEl.style.display = "none";
    if (state.overlay === "auto" && hm && !stationInHeatRegion(st, hm)) {
      hint.textContent = `Heat-map overlay is off automatically: ${st.city} is outside the South Coast ozone region (24 stations). Pick a South Coast station (e.g. Los Angeles, Anaheim, Rubidoux, Mira Loma) or choose an "Always show" option to display the South Coast map anyway.`;
    } else {
      hint.textContent = "Heat-map overlay is off. Stations are coloured by predicted AQI category at the selected forecast hour.";
    }
    return;
  }
  const b = hm.bbox; // [lat_min, lat_max, lon_min, lon_max]
  const prefix = hm.imagePrefix || "heatmap";
  const layer = L.imageOverlay(
    `data/${prefix}_${mode}_h${String(h + 1).padStart(2, "0")}.png`,
    [[b[0], b[2]], [b[1], b[3]]],
    { opacity: 0.95, interactive: false }
  ).addTo(state.map);
  state.overlayLayers.push(layer);
  const rect = L.rectangle([[b[0], b[2]], [b[1], b[3]]], {
    color: "#5eead4", weight: 1, dashArray: "3 6", fill: false, opacity: 0.55
  }).addTo(state.map);
  state.overlayLayers.push(rect);
  const label = L.marker([b[1], b[2]], {
    interactive: false,
    icon: L.divIcon({
      className: "region-label-wrap",
      html: `<div class="map-region-label">South Coast ozone heat map · +${h + 1}h</div>`,
      iconSize: [0, 0], iconAnchor: [0, 0]
    })
  }).addTo(state.map);
  state.overlayLayers.push(label);
  hm.station_lat.forEach((lat, j) => {
    const m = L.circleMarker([lat, hm.station_lon[j]], {
      radius: 3.4, color: "#0b1220", weight: 1, fillColor: "#ffffff", fillOpacity: 0.92
    }).bindTooltip(`${hm.station_names[j]}: ozone forecast ${num(hm.station_forecasts[j][h])} AQI (+${h + 1}h)`, { direction: "top" });
    m.addTo(state.map);
    state.overlayLayers.push(m);
  });
  const vmax = mode === "mean" ? (hm.mean_vmax || 90) : (hm.std_vmax || 20);
  const title = mode === "mean" ? "Ozone AQI · DDPM mean" : "DDPM uncertainty · std across 6 samples";
  if (legendEl) {
    legendEl.innerHTML =
      `<div class="heat-legend-head"><strong>${title}</strong><span>+${h + 1}h · ${esc(state.forecasts.hour_labels[h])} · South Coast Air Basin (24 stations only)</span></div>` +
      `<div class="heat-bar ${mode === "mean" ? "turbo" : "magma"}"></div>` +
      `<div class="heat-ticks"><span>0</span><span>${Math.round(vmax * 0.25)}</span><span>${Math.round(vmax * 0.5)}</span><span>${Math.round(vmax * 0.75)}</span><span>${Math.round(vmax)}</span></div>`;
    legendEl.style.display = "block";
  }
  const outside = !stationInHeatRegion(st, hm);
  const modeLabel = state.isLive ? "live" : "case-study";
  hint.textContent = `Heat map (${modeLabel}) changes with the forecast hour and overlay option; it covers only the South Coast Air Basin ozone network (white dots, hover for station values).` +
    (outside ? ` ${st.city} is outside that region — overlay is shown because an "Always show" option is selected.` : "");
}

/* ------------------------------------------------------------- station UI */
function updateAll() {
  const fc = state.forecasts;
  const h = state.hourIdx;
  const st = fc.stations[state.stationIdx];
  $("hourLabel").textContent = `+${h + 1}h · ${fc.hour_labels[h]}`;
  $("hourSlider").value = String(h + 1);
  renderMarkers();
  renderOverlay();
  renderStationHeader(st);
  renderMetrics(st, h);
  renderBanner(st);
  renderChart(st);
  renderTable(st, h);
  if (window.AQFChat) window.AQFChat.onStationChange(st);
}

function renderStationHeader(st) {
  const obs = st.observed || {};
  const fc = state.forecasts;
  const local = fmtOrigin(fc);
  $("stationTitle").textContent = `${st.city} — ${st.site_name}`;
  $("stationSub").textContent = state.isLive
    ? `${st.county} County, California · station ${st.station_id} · live forecast origin ${local} Pacific · updated ${(fc.generated_at || "").slice(0, 16).replace("T", " ")} UTC`
    : `${st.county} County, California · station ${st.station_id} · historical case study · forecast origin ${local} Pacific`;
  if (obs.aqi === null || obs.aqi === undefined) {
    $("obsBox").innerHTML = `<div class="big">n/a</div><div class="muted">no current observation</div>`;
    return;
  }
  const main = obs.main_pollutant === "pm25" ? "PM2.5" : "ozone";
  const pillInk = obs.category === "Moderate" ? "#231703" : "#ffffff";
  $("obsBox").innerHTML =
    `<div class="big">${num(obs.aqi)}</div>` +
    `<span class="pill" style="background:${CAT_COLORS[obs.category] || "#888"};color:${pillInk}">${esc(obs.category)}</span>` +
    `<div class="muted" style="font-size:12.5px;margin-top:5px">${state.isLive ? "live now · Open-Meteo" : "observed at origin"} · main: ${main}</div>`;
}

function renderMetrics(st, h) {
  const f = st.forecast;
  const cw = f.cleanest_window;
  const obs = st.observed || {};
  const cards = [
    [state.isLive ? "Live now (Open-Meteo)" : "At origin (observed)", obs.aqi == null ? "n/a" : num(obs.aqi), obs.category || ""],
    [`+${h + 1}h forecast (${state.forecasts.hour_labels[h]})`, num(f.aqi[h]), f.aqi_category[h]],
    ["Peak in next 12h", num(f.peak.aqi), `${f.peak.hour_label} · ${f.peak.category}`],
    ["Cleanest 3-hour window", `${cw.start_label}–${cw.end_label}`, `avg AQI ${num(cw.mean_aqi)} · ${cw.category}`],
    ["Unhealthy-air alert", f.alert_any ? "Possible" : "None expected", `max prob ${num(f.alert_max_prob * 100)}%`]
  ];
  $("metricGrid").innerHTML = cards.map(
    ([label, value, sub]) =>
      `<div class="metric"><div class="label" title="${esc(label)}">${esc(label)}</div><div class="value">${esc(value)}</div><div class="sub">${esc(sub)}</div></div>`
  ).join("");
}

function renderBanner(st) {
  const f = st.forecast;
  const el = $("alertBanner");
  if (f.alert_any) {
    el.className = "banner warn";
    el.innerHTML =
      `⚠️ <b>Unhealthy-air alert possible</b> around ${esc(f.alert_hours.join(", "))} ` +
      `(alert probability up to <b>${num(f.alert_max_prob * 100)}%</b>). ` +
      `Peak predicted AQI: <b>${num(f.peak.aqi)}</b> (${esc(f.peak.category)}) around ${esc(f.peak.hour_label)}. ` +
      `<span class="muted">Alert probability comes from the separate alert classifier; regression forecasts smooth extremes.</span>`;
  } else {
    el.className = "banner ok";
    el.innerHTML =
      `✅ No unhealthy air (AQI &gt; 100) is expected in the next 12 hours. ` +
      `Peak predicted AQI: <b>${num(f.peak.aqi)}</b> (${esc(f.peak.category)}) around ${esc(f.peak.hour_label)}.`;
  }
}

function renderChart(st) {
  const fc = state.forecasts;
  const f = st.forecast;
  const labels = fc.hour_labels;
  const firstLabel = state.isLive ? "Now" : "Origin";
  const x = [firstLabel, ...labels];
  const traces = [];
  const bands = [
    ["0.9", "90% interval", "rgba(56,189,248,0.10)"],
    ["0.8", "80% interval", "rgba(56,189,248,0.18)"],
    ["0.5", "50% interval", "rgba(56,189,248,0.28)"]
  ];
  bands.forEach(([lv, name, color]) => {
    const q = f.intervals[lv];
    traces.push({ x, y: [null, ...q.low], mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false });
    traces.push({ x, y: [null, ...q.high], mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: color, name, hoverinfo: "skip", showlegend: false });
  });
  traces.push({ x, y: [null, ...f.pm25_aqi], mode: "lines", name: "PM2.5 AQI", line: { color: "#fbbf24", width: 1.4, dash: "dot" } });
  traces.push({ x, y: [null, ...f.ozone_aqi], mode: "lines", name: "Ozone AQI", line: { color: "#c4b5fd", width: 1.4, dash: "dot" } });
  traces.push({ x, y: [null, ...f.aqi], mode: "lines", name: "Overall AQI (forecast)", line: { color: "#5eead4", width: 2.8 } });
  traces.push({
    x: labels, y: f.aqi, mode: "markers", name: "AQI category",
    marker: { size: 9, color: f.aqi_category.map((c) => CAT_COLORS[c] || "#888"), line: { color: "#071120", width: 1 } },
    customdata: f.aqi_category,
    hovertemplate: "%{x}: AQI %{y:.0f}<br>%{customdata}<extra></extra>"
  });
  const obs = st.observed || {};
  if (obs.aqi !== null && obs.aqi !== undefined) {
    traces.push({
      x: [firstLabel], y: [obs.aqi], mode: "markers", name: state.isLive ? "Now (live)" : "At origin (observed)",
      marker: { size: 12, color: CAT_COLORS[obs.category] || "#888", symbol: "diamond", line: { color: "#f1f5f9", width: 1.4 } },
      hovertemplate: `${firstLabel}: AQI %{y:.0f}<extra></extra>`
    });
  }
  const layout = {
    margin: { l: 48, r: 14, t: 64, b: 44 },
    font: { color: "#cbd5e1", family: "Inter, Segoe UI, system-ui, sans-serif" },
    xaxis: {
      title: { text: "Forecast hour (local Pacific time)", font: { size: 12, color: "#b6c7dd" } },
      tickfont: { color: "#8ea3bd" }, gridcolor: "rgba(148,163,184,0.12)", linecolor: "rgba(148,163,184,0.28)", zerolinecolor: "rgba(148,163,184,0.12)"
    },
    yaxis: {
      title: { text: "AQI", font: { size: 12, color: "#b6c7dd" } }, rangemode: "tozero",
      tickfont: { color: "#8ea3bd" }, gridcolor: "rgba(148,163,184,0.14)", linecolor: "rgba(148,163,184,0.28)", zerolinecolor: "rgba(148,163,184,0.12)"
    },
    legend: { orientation: "h", y: 1.17, x: 0, font: { size: 10.5, color: "#cbd5e1" } },
    hovermode: "x unified",
    hoverlabel: { bgcolor: "#0f1c30", bordercolor: "#334155", font: { color: "#e8f0fa", size: 12 } },
    shapes: [{ type: "line", x0: 0, x1: 1, xref: "paper", y0: 100, y1: 100, line: { color: "#fb7185", width: 1.2, dash: "dash" } }],
    annotations: [{ x: 0.995, xref: "paper", y: 100, yref: "y", text: "Unhealthy for sensitive groups (100)", showarrow: false, yshift: -9, xanchor: "right", yanchor: "top", font: { size: 10.5, color: "#fb7185" } }],
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)"
  };
  Plotly.react("forecastChart", traces, layout, { displayModeBar: false, responsive: true });
}

function renderTable(st, h) {
  const f = st.forecast;
  const labels = state.forecasts.hour_labels;
  let rows = "";
  for (let j = 0; j < 12; j++) {
    const cat = f.aqi_category[j];
    rows +=
      `<tr class="${j === h ? "selected" : ""}">` +
      `<td>+${j + 1}h · ${esc(labels[j])}</td>` +
      `<td>${num(f.pm25_aqi[j])}</td>` +
      `<td>${num(f.ozone_aqi[j])}</td>` +
      `<td><b>${num(f.aqi[j])}</b></td>` +
      `<td><span class="cat-chip" style="background:${CAT_COLORS[cat] || "#888"}">${esc(cat)}</span></td>` +
      `<td>${f.main_pollutant[j] === "pm25" ? "PM2.5" : "Ozone"}</td>` +
      `<td>${num(f.intervals["0.8"].low[j])}</td>` +
      `<td>${num(f.intervals["0.8"].high[j])}</td>` +
      `<td>${num(f.alert_probability[j] * 100)}%</td>` +
      `</tr>`;
  }
  $("hourTable").innerHTML =
    `<div class="table-wrap"><table class="data">` +
    `<thead><tr><th>Hour</th><th>PM2.5 AQI</th><th>Ozone AQI</th><th>Overall AQI</th><th>Category</th><th>Main pollutant</th><th>80% low</th><th>80% high</th><th>Alert prob.</th></tr></thead>` +
    `<tbody>${rows}</tbody></table></div>`;
}

/* ------------------------------------------------------------- evaluation */
function renderEvaluation() {
  const ev = state.evalData;
  const fc = state.forecasts;

  const rows = ev.model_summary.map((r) => {
    const isBest = r.model === fc.selected_model.model && r.weather === fc.selected_model.weather;
    const wx = r.weather === "with_weather" ? "with weather" : r.weather === "without_weather" ? "without weather" : "n/a";
    return (
      `<tr class="${isBest ? "best" : ""}">` +
      `<td>${r.pollutant === "pm25" ? "PM2.5" : "Ozone"}</td>` +
      `<td>${esc(modelName(r.model))}${isBest ? " ★" : ""}</td><td>${wx}</td>` +
      `<td><b>${num(r.mae_mean, 2)}</b></td><td>${num(r.rmse_mean, 2)}</td>` +
      `<td>${num(r.mae_h1, 2)}</td><td>${num(r.mae_h6, 2)}</td><td>${num(r.mae_h12, 2)}</td>` +
      `<td>${r.rank_pollutant}</td></tr>`
    );
  }).join("");
  $("modelTable").innerHTML =
    `<table class="data"><thead><tr><th>Pollutant</th><th>Model</th><th>Weather</th><th>MAE mean</th><th>RMSE mean</th><th>MAE h=1</th><th>MAE h=6</th><th>MAE h=12</th><th>Rank</th></tr></thead><tbody>${rows}</tbody></table>`;

  const otm = fc.overall_test_metrics;
  const covTxt = Object.entries(otm.mean_coverage_by_level).map(([lv, v]) => `${Math.round(Number(lv) * 100)}% → ${(v * 100).toFixed(1)}%`).join(" · ");
  $("coverageSummary").innerHTML =
    `Selected approach <b>${esc(modelName(fc.selected_model.model))} (${esc(fc.selected_model.weather.replace("_", " "))})</b> combined overall AQI: ` +
    `mean test MAE <b>${num(otm.mae_mean_over_horizons, 2)}</b>, mean RMSE <b>${num(otm.rmse_mean_over_horizons, 2)}</b>. ` +
    `Mean empirical coverage: ${covTxt}.`;
  const levels = [...new Set(ev.overall_coverage.map((r) => r.level))].sort((a, b) => a - b);
  const horizons = [...new Set(ev.overall_coverage.map((r) => r.horizon))].sort((a, b) => a - b);
  let covHtml = `<table class="data"><thead><tr><th>Nominal level</th>${horizons.map((h) => `<th>+${h}h</th>`).join("")}<th>Mean width</th></tr></thead><tbody>`;
  levels.forEach((lv) => {
    const cells = ev.overall_coverage.filter((r) => r.level === lv);
    const meanWidth = cells.reduce((a, c) => a + c.mean_width, 0) / cells.length;
    covHtml += `<tr><td>${Math.round(lv * 100)}%</td>`;
    horizons.forEach((h) => {
      const c = cells.find((r) => r.horizon === h);
      if (!c) { covHtml += `<td>–</td>`; return; }
      const dev = Math.min(1, Math.abs(c.coverage - lv) / 0.35);
      const hue = 120 * (1 - dev);
      covHtml += `<td title="mean width ${num(c.mean_width, 1)} AQI">` +
        `<span style="display:inline-block;min-width:48px;padding:3px 6px;border-radius:7px;font-weight:700;color:#0b1626;background:hsl(${hue},68%,80%)">${c.coverage.toFixed(2)}</span></td>`;
    });
    covHtml += `<td>${num(meanWidth, 1)}</td></tr>`;
  });
  covHtml += `</tbody></table>`;
  $("overallCoverageTable").innerHTML = covHtml;

  const al = ev.alert;
  const t = al.test_2025, e = al.test_2025_events;
  const alertRows = [
    ["Test ROC-AUC (per hour)", num(t.roc_auc, 3)],
    ["Test PR-AUC (per hour)", num(t.pr_auc, 3)],
    ["Brier score (per hour)", num(t.brier, 4)],
    [`Precision @ threshold ${al.threshold}`, num(t.at_tuned_threshold.precision, 3)],
    [`Recall @ threshold ${al.threshold}`, num(t.at_tuned_threshold.recall, 3)],
    [`F1 @ threshold ${al.threshold}`, num(t.at_tuned_threshold.f1, 3)],
    ["Positive rate (test, per hour)", `${(al.positive_rate.test * 100).toFixed(2)}%`],
    ["Event-level ROC-AUC (any alert in 12h)", num(e.roc_auc, 3)],
    ["Event-level PR-AUC", num(e.pr_auc, 3)],
    ["Event-level precision / recall @ row threshold", `${num(e.at_row_threshold.precision, 3)} / ${num(e.at_row_threshold.recall, 3)}`]
  ];
  $("alertMetrics").innerHTML =
    `<table class="data"><tbody>${alertRows.map(([k, v]) => `<tr><td>${esc(k)}</td><td><b>${esc(v)}</b></td></tr>`).join("")}</tbody></table>`;

  const dm = ev.diffusion;
  let dHtml = `<table class="data"><thead><tr><th>Held-out station</th><th>DDPM MAE</th><th>IDW MAE</th><th>DDPM RMSE</th><th>IDW RMSE</th><th>Mean sample std</th></tr></thead><tbody>`;
  dHtml += `<tr class="best"><td><b>Overall mean</b></td><td><b>${num(dm.overall.ddpm.mae, 2)}</b></td><td><b>${num(dm.overall.idw.mae, 2)}</b></td><td>${num(dm.overall.ddpm.rmse, 2)}</td><td>${num(dm.overall.idw.rmse, 2)}</td><td>${num(dm.overall.mean_sample_std, 2)}</td></tr>`;
  dm.heldout_stations.forEach((h) => {
    dHtml += `<tr><td>${esc(h.site_name)} (${esc(h.city)})</td><td>${num(h.ddpm.mae, 2)}</td><td>${num(h.idw.mae, 2)}</td><td>${num(h.ddpm.rmse, 2)}</td><td>${num(h.idw.rmse, 2)}</td><td>${num(h.mean_sample_std, 2)}</td></tr>`;
  });
  dHtml += `</tbody></table>`;
  $("diffusionMetrics").innerHTML = dHtml;
  $("diffusionNote").textContent =
    `Grid ${dm.grid}×${dm.grid}; ${dm.stations_in_region} ozone stations; ${dm.overall.n_hours} held-out test hours in 2025 with ${dm.overall.n_samples} DDPM samples per field. ` +
    `DDPM sample std vs absolute error correlation: ${num(dm.overall.ddpm_sample_std_vs_abs_error_corr, 2)}. ` +
    `The DDPM is a residual refinement on top of the IDW prior: it produces spatially coherent fields and sample-based uncertainty, while IDW interpolation remains more accurate at some held-out stations in this MVP.`;

  if (ev.nlp) {
    const parts = [];
    if (ev.nlp.template_fallback) {
      const s = ev.nlp.template_fallback.summary;
      parts.push(`rule-based + grounded template assistant (used by this page's chatbox): all checks ${(s.all_checks_pass_rate * 100).toFixed(0)}% on ${s.n_cases} labelled questions`);
    }
    if (ev.nlp.llm) {
      const s = ev.nlp.llm.summary;
      parts.push(`local LLM pipeline in the Streamlit app: intent ${(s.intent_accuracy * 100).toFixed(0)}%, location/status ${(s.location_accuracy * 100).toFixed(0)}%, grounded answer checks ${(s.answer_checks_pass_rate * 100).toFixed(0)}%`);
    }
    $("nlpSummary").textContent = "NLP evaluation — " + parts.join(" · ") + ".";
  }
}
