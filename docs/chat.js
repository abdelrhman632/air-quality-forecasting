/* Interactive chatbox for the static dashboard (runs entirely in the browser).
 *
 * The assistant works in visible steps: it parses intent + location, retrieves the
 * active forecast (live or historical), checks intervals/alerts, shows a short
 * "thinking" trace, and then types out an answer built from the forecast values.
 * No predefined Q&A list and no external API key: rule-based NLP + grounded templates
 * (JavaScript port of aqf/nlp.py) over the active dataset.
 */
(function () {
  "use strict";

  const ALERT_AQI = 100;
  const EXTRA_ALIASES = {
    "Los Angeles": ["la", "l.a.", "downtown la", "downtown los angeles", "north main", "north main street"],
    "Anaheim": ["orange county"],
    "Mira Loma": ["van buren"],
    "Rubidoux": ["riverside"],
    "Fresno": ["garland"],
    "Sacramento": ["t street", "sacramento 1309 t street"],
    "San Diego": ["sherman elementary"]
  };
  /* Words that are not place names: question/answer vocabulary, time words, generic locations. */
  const QUESTION_STOP = new Set([
    "a", "about", "after", "afternoon", "air", "airport", "alert", "alerts", "am", "an", "and", "any", "aqi", "are",
    "arena", "around", "as", "at", "be", "became", "become", "bed", "beach", "best", "between", "bike", "breathing",
    "bro", "building", "but", "by", "ca", "cafe", "california", "campus", "can", "car", "check", "city", "clean",
    "cleanest", "co", "coast", "come", "coming", "commute", "cool", "could", "countryside", "current", "currently",
    "danger", "day", "days", "did", "do", "does", "downtown", "driver", "driving", "dude", "during", "evening", "ever",
    "every", "exercise", "explain", "far", "field", "fields", "find", "fine", "for", "forecast", "from", "garden",
    "get", "give", "go", "going", "good", "great", "group", "groups", "gym", "hazard", "healthy", "help", "here", "hey",
    "hi", "high", "highest", "hike", "hiking", "home", "hospital", "hour", "hours", "house", "how", "howdy", "humidity",
    "i", "if", "im", "in", "index", "indoors", "inside", "into", "is", "it", "its", "jog", "jogging", "know", "lake",
    "last", "late", "later", "latest", "level", "library", "like", "lol", "low", "main", "mall", "man", "mask", "masks",
    "max", "maximum", "me", "midnight", "minimum", "minute", "minutes", "moderate", "monday", "month", "morning",
    "mountain", "mountains", "museum", "my", "nature", "near", "need", "never", "next", "nice", "night", "no",
    "no2", "noon", "not", "now", "o3", "observed", "ocean", "of", "office", "ok", "okay", "on", "onto", "or", "out",
    "outdoor", "outside", "over", "ozone", "park", "peak", "picnic", "ping", "please", "pm", "pm10", "pm25", "pollutant",
    "pollutants", "pollution", "pool", "poor", "quality", "question", "rain", "range", "reading", "reliable", "restaurant", "right",
    "risk", "road", "run", "running", "safe", "safety", "saturday", "say", "school", "sea", "see", "sensitive", "shop",
    "should", "show", "sleep", "so2", "some", "spike", "sport", "sports", "stadium", "station", "stay", "still", "store",
    "street", "sun", "sup", "tell", "temperature", "test", "testing", "than", "thank", "thanks", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "time", "to", "today", "tomorrow", "tonight", "town",
    "trail", "trails", "trust", "tuesday", "uncertain", "uncertainty", "under", "unhealthy", "up", "usa", "value", "very",
    "village", "walk", "walking", "want", "warning", "was", "way", "we", "wear", "weather", "wednesday", "week",
    "weekend", "well", "were", "what", "whats", "when", "where", "which", "who", "why", "will", "wind", "window", "with",
    "within", "won", "wont", "work", "worried", "worry", "worse", "worst", "would", "yo", "you", "your",
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
    "december", "friday", "pacific", "pst", "pdt"
  ]);
  const INTENT_RULES = [
    ["best_time", ["best time", "good time", "cleanest", "when should i", "when to go", "when can i", "go outside",
      "outdoor", "outside", "go for a run", "jog", "hike", "walk", "exercise", "safest time",
      "best window", "cleanest window", "when is it best", "when is the best"]],
    ["unhealthy_alert", ["unhealthy", "alert", "warning", "bad air", "hazard", "should i worry", "should i be worried",
      "danger", "sensitive group", "exceed", "spike", "polluted", "worse than", "is it safe",
      "will it be bad", "become bad"]],
    ["main_pollutant", ["main pollutant", "which pollutant", "what pollutant", "what is the pollutant", "pm2.5 or ozone",
      "pollutant is driving", "which pollution", "what pollution"]],
    ["peak", ["peak", "worst", "highest", "maximum", "max aqi", "when will it be worst", "when is the worst",
      "when will it peak", "dirtiest"]],
    ["uncertainty", ["uncertain", "uncertainty", "confidence", "confident", "how sure", "accurate", "accuracy",
      "range", "interval", "margin", "error", "reliable", "trust"]],
    ["current", ["right now", "currently", "right this moment", "at the moment", "latest reading", "observed",
      "current aqi", "current air", "how is the air now", "what is the aqi now"]]
  ];
  const INTENT_LABELS = {
    overall: "overall 12-hour outlook", best_time: "best time to go outside", unhealthy_alert: "unhealthy-air risk",
    main_pollutant: "main pollutant", peak: "peak AQI timing", current: "current conditions",
    uncertainty: "forecast confidence", other: "general question"
  };

  function norm(text) { return String(text).toLowerCase().replace(/[^a-z0-9\s]/g, ""); }
  function escapeRegExp(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }
  function pct(p) { return `${Math.round(Number(p) * 100)}%`; }
  function f0(v) { const n = Number(v); return Number.isFinite(n) ? n.toFixed(0) : "n/a"; }
  function cityOf(st) { return st.city || st.site_name || st.station_id; }
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  function classifyIntentRules(question) {
    const q = question.toLowerCase();
    if (/\b(now|currently|presently)\b/.test(q) && !/\b(next|tomorrow|later|hours?)\b/.test(q)) return "current";
    for (const [intent, keywords] of INTENT_RULES) {
      if (keywords.some((k) => q.includes(k))) return intent;
    }
    return "overall";
  }

  function buildAliases(forecasts) {
    const seen = new Set();
    const aliases = [];
    for (const st of forecasts.stations) {
      const names = [st.city || "", st.site_name || "", st.display_name || ""];
      const extra = EXTRA_ALIASES[st.city || ""] || [];
      for (const raw of names.concat(extra)) {
        const alias = norm(raw).trim();
        const key = alias + "|" + st.station_id;
        if (alias.length >= 2 && !seen.has(key)) { seen.add(key); aliases.push([alias, st.station_id]); }
      }
    }
    aliases.sort((a, b) => b[0].length - a[0].length);
    return aliases;
  }

  function matchAlias(text, aliases) {
    const padded = " " + norm(text) + " ";
    let best = null;
    for (const [alias, sid] of aliases) {
      const m = new RegExp("\\b" + escapeRegExp(alias) + "\\b").exec(padded);
      if (!m) continue;
      const cand = [m.index, -alias.length, sid];
      if (!best || cand[0] < best[0] || (cand[0] === best[0] && cand[1] < best[1])) best = cand;
    }
    return best ? best[2] : null;
  }

  function isKnownAlias(text, aliases) {
    const n = norm(text).trim();
    return aliases.some(([a]) => new RegExp("\\b" + escapeRegExp(a) + "\\b").test(n));
  }

  function titleCasePhrase(phrase) {
    return phrase.split(/\s+/).map((w) => (w ? w.charAt(0).toUpperCase() + w.slice(1) : w)).join(" ");
  }

  /* Extract an out-of-coverage place typed in any casing (e.g. "in cairo egypt", "caitro", bare "cairo"). */
  function extractPlaceCandidate(text, aliases) {
    // 1) place-like phrase after a preposition (case-insensitive)
    const prep = /\b(?:in|at|near|around|for|from|about|inside|within|to|into)\s+([A-Za-z][A-Za-z.'-]*(?:\s+[A-Za-z][A-Za-z.'-]*){0,4})/gi;
    let m;
    while ((m = prep.exec(text)) !== null) {
      const tokens = m[1].split(/\s+/).map((w) => w.replace(/[.'-]+$/, "").trim()).filter(Boolean);
      const phrase = [];
      for (const rawTok of tokens) {
        const low = rawTok.toLowerCase();
        if (/^\d/.test(low)) { if (phrase.length) break; else continue; }
        if (QUESTION_STOP.has(low)) { if (phrase.length) break; else continue; }
        if (isKnownAlias(rawTok, aliases)) { if (phrase.length) break; else continue; }
        phrase.push(rawTok);
        if (phrase.length >= 3) break;
      }
      if (phrase.length) return phrase.join(" ");
    }
    // 2) bare unknown place: content words left after removing question/stop words (e.g. just "cairo" or "cairo egypt")
    const tokens = norm(text).split(/\s+/).filter(Boolean);
    const remaining = tokens.filter((w) => !QUESTION_STOP.has(w) && !/^\d+$/.test(w) && !isKnownAlias(w, aliases));
    if (remaining.length) return remaining.slice(0, 3).join(" ");
    return null;
  }

  function detectUnknownPlace(text, aliases) {
    const raw = extractPlaceCandidate(text, aliases);
    return raw ? titleCasePhrase(raw) : null;
  }

  function extractIntentLocation(question, forecasts, defaultStationId) {
    const aliases = buildAliases(forecasts);
    const byId = Object.fromEntries(forecasts.stations.map((s) => [s.station_id, s]));
    const ruleIntent = classifyIntentRules(question);
    const ruleStation = matchAlias(question, aliases);
    if (ruleStation) {
      return { intent: ruleIntent, station_id: ruleStation, status: "ok", location_text: cityOf(byId[ruleStation]) };
    }
    const unknown = detectUnknownPlace(question, aliases);
    if (unknown) {
      return { intent: ruleIntent, station_id: null, status: "unavailable_location", location_text: unknown };
    }
    if (defaultStationId && byId[defaultStationId]) {
      return { intent: ruleIntent, station_id: defaultStationId, status: "ok", location_text: cityOf(byId[defaultStationId]) };
    }
    return { intent: ruleIntent, station_id: null, status: "ask_location", location_text: null };
  }

  function forecastCities(forecasts) {
    const names = [];
    for (const st of forecasts.stations) {
      const name = cityOf(st);
      if (!names.includes(name)) names.push(name);
    }
    return names;
  }

  function templateAnswer(intent, st, forecasts) {
    const city = cityOf(st);
    const f = st.forecast;
    const obs = st.observed || {};
    const labels = forecasts.hour_labels;
    const aqi = f.aqi;
    const cat = f.aqi_category;
    const peak = f.peak;
    const cw = f.cleanest_window;
    const q80 = f.intervals["0.8"];
    const low80 = q80.low;
    const high80 = q80.high;
    const alertHours = f.alert_hours || [];
    const alertMaxPct = pct(f.alert_max_prob);

    if (intent === "best_time") {
      let text = `In ${city}, the cleanest 3-hour window is ${cw.start_label}–${cw.end_label} (average AQI ${f0(cw.mean_aqi)}, ${cw.category}).`;
      text += f.alert_any
        ? ` Unhealthy air is possible around ${alertHours.join(", ")} (alert probability up to ${alertMaxPct}).`
        : " No unhealthy air (AQI above 100) is expected in the next 12 hours.";
      return text;
    }
    if (intent === "unhealthy_alert") {
      if (f.alert_any) {
        return `Yes — an unhealthy-air alert is possible in ${city} around ${alertHours.join(", ")}; the alert probability peaks at ${alertMaxPct}, and the highest predicted AQI is ${f0(peak.aqi)} (${peak.category}) around ${peak.hour_label}.`;
      }
      return `No unhealthy air (AQI above ${ALERT_AQI}) is expected in ${city} over the next 12 hours: the highest alert probability is ${alertMaxPct} and the peak predicted AQI is ${f0(peak.aqi)} (${peak.category}) around ${peak.hour_label}.`;
    }
    if (intent === "main_pollutant") {
      const pm = f.pm25_aqi, oz = f.ozone_aqi;
      const mainHours = f.main_pollutant.filter((m) => m === "pm25").length;
      const driver = pm[peak.index] >= oz[peak.index] ? "PM2.5" : "ozone";
      return `In ${city}, ${driver} is the main pollutant at the forecast peak (${peak.hour_label}, AQI ${f0(peak.aqi)}); PM2.5 drives the AQI in ${mainHours} of the next 12 hours and ozone in ${12 - mainHours}. At the peak hour, PM2.5 AQI is ${f0(pm[peak.index])} and ozone AQI is ${f0(oz[peak.index])}.`;
    }
    if (intent === "peak") {
      return `In ${city}, the highest predicted AQI over the next 12 hours is ${f0(peak.aqi)} (${peak.category}) around ${peak.hour_label}. The cleanest 3-hour window is ${cw.start_label}–${cw.end_label} (average AQI ${f0(cw.mean_aqi)}).`;
    }
    if (intent === "current") {
      let cur;
      if (obs.aqi === null || obs.aqi === undefined) {
        cur = `Latest observation in ${city} is unavailable`;
      } else {
        cur = `Latest observation in ${city}: AQI ${f0(obs.aqi)} (${obs.category})`;
        if (obs.main_pollutant) cur += `, driven by ${obs.main_pollutant === "pm25" ? "PM2.5" : "ozone"}`;
      }
      return `${cur}. For the next hours the AQI is forecast around ${f0(aqi[0])} (${labels[0]}) to ${f0(aqi[5])} (${labels[5]}), peaking at ${f0(peak.aqi)} around ${peak.hour_label}.`;
    }
    if (intent === "uncertainty") {
      const covMap = (forecasts.overall_test_metrics || {}).mean_coverage_by_level || {};
      const cov80 = covMap["0.8"];
      const widths = low80.map((lo, i) => high80[i] - lo);
      const avgW = widths.reduce((a, b) => a + b, 0) / widths.length;
      const covText = cov80 !== undefined ? ` (calibrated coverage ${f0(cov80 * 100)}% on held-out 2025 data)` : "";
      return `In ${city}, the 80% prediction interval spans about ±${f0(avgW / 2)} AQI points on average over the next 12 hours: the range is ${f0(low80[0])}–${f0(high80[0])} at ${labels[0]} and ${f0(low80[11])}–${f0(high80[11])} at ${labels[11]}${covText}. Alert probability peaks at ${alertMaxPct}.`;
    }
    if (intent === "other") {
      return "I can answer questions about the 12-hour air quality forecast for: " + forecastCities(forecasts).join(", ") +
        ". Ask about the overall forecast, the best time to go outside, or whether the air will become unhealthy.";
    }
    let text = `In ${city}, the AQI is forecast to be ${f0(aqi[0])} (${cat[0]}) at ${labels[0]} and ${f0(aqi[5])} (${cat[5]}) at ${labels[5]}, peaking at ${f0(peak.aqi)} (${peak.category}) around ${peak.hour_label}. ` +
      `The cleanest 3-hour window is ${cw.start_label}–${cw.end_label} (average AQI ${f0(cw.mean_aqi)}). ` +
      `The 80% range at the peak is ${f0(low80[peak.index])}–${f0(high80[peak.index])}.`;
    text += f.alert_any
      ? ` Unhealthy air is possible around ${alertHours.join(", ")} (alert probability up to ${alertMaxPct}).`
      : " No unhealthy air alert is expected.";
    return text;
  }

  function unavailableAnswer(status, locationText, forecasts) {
    if (status === "unavailable_location") {
      return `I don't have a forecast for ${locationText || "that location"}. This dashboard covers 15 California stations only: ${forecastCities(forecasts).join(", ")}.`;
    }
    return `Which location do you mean? I have forecasts for: ${forecastCities(forecasts).join(", ")}.`;
  }

  /* ================================================================ chat UI state */
  let ctx = null;
  let busy = false;

  function $id(id) { return document.getElementById(id); }
  function getForecasts() { return ctx.getState().forecasts; }
  function selectedStation() {
    const s = ctx.getState();
    return s.forecasts.stations[s.stationIdx];
  }

  function init(options) {
    ctx = options;
    const log = $id("chatLog");
    const form = $id("chatForm");
    const input = $id("chatInput");
    if (!log || !form || !input) return;

    form.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const q = input.value.trim();
      if (!q || busy) return;
      input.value = "";
      sendQuestion(q);
    });

    addMessage("assistant",
      `Hi! I'm the air quality forecast assistant. Ask me anything about the next 12 hours for any of the 15 stations — ` +
      `for example "When is the best time to go outside in Fresno?", "Will the air become unhealthy later in Rubidoux?" or ` +
      `"What is the air quality right now in Santa Barbara?". If you don't name a place I'll use the station selected on the map.`,
      "grounded assistant · ready", false);
    onStationChange();
  }

  function onStationChange() {
    const hint = $id("chatHint");
    if (!hint || !ctx) return;
    const s = ctx.getState();
    const st = s.forecasts.stations[s.stationIdx];
    const mode = s.isLive ? "live" : "historical";
    hint.textContent = `Active dataset: ${mode} forecast · no location in your question? I'll use the station selected on the map: ${cityOf(st)} — ${st.site_name}.`;
  }

  function scrollLog() { const log = $id("chatLog"); if (log) log.scrollTop = log.scrollHeight; }

  function addMessage(role, text, meta, animate) {
    const log = $id("chatLog");
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}`;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    wrap.appendChild(bubble);
    const metaEl = document.createElement("div");
    metaEl.className = "msg-meta";
    metaEl.textContent = meta || "";
    wrap.appendChild(metaEl);
    log.appendChild(wrap);
    scrollLog();
    return { wrap, bubble, metaEl, animate: !!animate };
  }

  function setBusy(value) {
    busy = value;
    const send = $id("chatSend");
    const input = $id("chatInput");
    if (send) { send.disabled = value; send.textContent = value ? "Thinking…" : "Send"; }
    if (input) input.disabled = value;
  }

  function nowLabel() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  async function showThinking(placeholder, steps) {
    placeholder.wrap.classList.add("thinking");
    placeholder.bubble.innerHTML = '<span class="dots"><i></i><i></i><i></i></span><span class="think-text"></span>';
    const el = placeholder.bubble.querySelector(".think-text");
    for (const [text, ms] of steps) {
      el.textContent = text;
      scrollLog();
      await sleep(ms);
    }
  }

  async function typeOut(el, text) {
    const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce || text.length < 12) { el.textContent = text; return; }
    const chunk = Math.max(1, Math.ceil(text.length / 46));
    let i = 0;
    el.textContent = "";
    while (i < text.length) {
      i = Math.min(text.length, i + chunk);
      el.textContent = text.slice(0, i);
      scrollLog();
      await sleep(18);
    }
    el.textContent = text;
  }

  async function sendQuestion(question) {
    const forecasts = getForecasts();
    const s = ctx.getState();
    if (!question || busy) return;
    setBusy(true);

    const time = nowLabel();
    const userMsg = addMessage("user", question, time, false);
    userMsg.metaEl.textContent = time;

    const selected = forecasts.stations[s.stationIdx];
    const selectedCity = cityOf(selected);
    const parsed = extractIntentLocation(question, forecasts, selected.station_id);
    let result;
    let steps;

    if (parsed.status === "ok") {
      const target = forecasts.stations.find((x) => x.station_id === parsed.station_id);
      const city = cityOf(target);
      const usingDefault = !buildAliases(forecasts).some(([a]) =>
        new RegExp("\\b" + escapeRegExp(a) + "\\b").test(" " + norm(question) + " "));
      result = { answer: templateAnswer(parsed.intent, target, forecasts), intent: parsed.intent, city, status: "ok" };
      steps = [
        ["Understanding your question…", 230],
        [`Reading intent: ${INTENT_LABELS[parsed.intent] || parsed.intent}`, 380],
        [usingDefault ? `No place named — using selected station: ${city}` : `Resolved location: ${city}`, 360],
        [`Retrieving the 12-hour forecast for ${city} and checking intervals, alerts and uncertainty…`, 520],
        ["Composing answer…", 240]
      ];
    } else if (parsed.status === "unavailable_location") {
      const place = parsed.location_text || "that place";
      result = { answer: unavailableAnswer(parsed.status, parsed.location_text, forecasts), intent: parsed.intent, city: null, status: parsed.status };
      steps = [
        ["Understanding your question…", 230],
        [`Looking for forecast coverage: ${place}`, 420],
        ["Checking available locations…", 380],
        [`No forecast data for ${place} — composing reply…`, 300]
      ];
    } else {
      result = { answer: unavailableAnswer(parsed.status, parsed.location_text, forecasts), intent: parsed.intent, city: null, status: parsed.status };
      steps = [
        ["Understanding your question…", 230],
        ["Looking for a named location…", 360],
        ["No place in the question or selected context — asking for clarification…", 360]
      ];
    }

    const placeholder = addMessage("assistant", "", "", false);
    await showThinking(placeholder, steps);
    placeholder.wrap.classList.remove("thinking");
    await typeOut(placeholder.bubble, result.answer);

    const updated = (forecasts.generated_at || "").slice(11, 16);
    const mode = s.isLive
      ? `live forecast (data updated ${updated} UTC; “now” refreshed from Open-Meteo in your browser)`
      : `historical case-study forecast (origin ${(forecasts.origin_local || "").slice(0, 16).replace("T", " ")} Pacific)`;
    placeholder.metaEl.textContent = `intent: ${result.intent} · location: ${result.city || result.status} · grounded template · ${mode} · ${nowLabel()}`;
    setBusy(false);
    scrollLog();
    const input = $id("chatInput");
    if (input) input.focus();
  }

  window.AQFChat = { init, onStationChange, sendQuestion, extractIntentLocation, templateAnswer };
})();
