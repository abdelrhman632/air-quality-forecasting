"""Build the project presentation (PowerPoint) with python-pptx.

Output: reports/Air_Quality_Forecasting_Presentation.pptx
Run:    python reports/make_ppt.py
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "artifacts" / "figures"
OUT = ROOT / "reports" / "Air_Quality_Forecasting_Presentation.pptx"
ANIM_MANIFEST = ROOT / "reports" / "ppt_anim_manifest.json"

# ---------------------------------------------------------------- palette & constants
BG = "F5F7FB"
CARD = "FFFFFF"
CARD2 = "F8FAFC"
BORDER = "D5DFEA"
INK = "0F1B2D"
MUTED = "5D6F86"
MINT = "0F766E"
CYAN = "0369A1"
AMBER = "B45309"
ROSE = "BE123C"
GREEN = "15803D"
PLATE = "FFFFFF"
DARK_INK = "0B1626"
FONT = "Segoe UI"
W, H = 13.333, 7.5
TOTAL = 18

# ---------------------------------------------------------------- animation registry
ANIM: list[list[dict]] = []          # one list of steps per slide
CUR_STEP = None


def step(effect="fade", dur=0.35):
    global CUR_STEP
    CUR_STEP = {"effect": effect, "dur": dur, "names": []}
    ANIM[-1].append(CUR_STEP)
    return CUR_STEP


def no_anim():
    global CUR_STEP
    CUR_STEP = None


def _reg(shape):
    if CUR_STEP is not None:
        idx = sum(len(st["names"]) for st in ANIM[-1])
        name = f"an{len(ANIM) - 1}_{idx}"
        shape.name = name
        CUR_STEP["names"].append(name)
    return shape


def rgb(hexstr: str) -> RGBColor:
    return RGBColor.from_string(hexstr)


def add_rect(slide, l, t, w, h, fill=None, line=None, lw=0.75, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    shp = slide.shapes.add_shape(shape, Inches(l), Inches(t), Inches(w), Inches(h))
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(lw)
    else:
        shp.line.fill.background()
    try:
        shp.shadow.inherit = False
    except Exception:
        pass
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE and radius is not None:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    return _reg(shp)


def tx(slide, l, t, w, h, text, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, spacing=1.05, after=3, font=FONT):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = text.split("\n") if isinstance(text, str) else list(text)
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(after)
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
        r.font.name = font
    return _reg(box)


def bullets(slide, l, t, w, h, items, size=12.5, color=INK, bullet_color=MINT, gap=5, spacing=1.06,
            lead_color=INK, sub_color=MUTED):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = spacing
        p.space_after = Pt(gap)
        rb = p.add_run()
        rb.text = "•  "
        rb.font.size = Pt(size)
        rb.font.bold = True
        rb.font.color.rgb = rgb(bullet_color)
        rb.font.name = FONT
        if isinstance(item, tuple):
            lead, rest = item
            r1 = p.add_run()
            r1.text = lead
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = rgb(lead_color)
            r1.font.name = FONT
            r2 = p.add_run()
            r2.text = rest
            r2.font.size = Pt(size)
            r2.font.color.rgb = rgb(sub_color)
            r2.font.name = FONT
        else:
            r = p.add_run()
            r.text = item
            r.font.size = Pt(size)
            r.font.color.rgb = rgb(color)
            r.font.name = FONT
    return _reg(box)


def card(slide, l, t, w, h, fill=CARD, line=BORDER, radius=0.055):
    return add_rect(slide, l, t, w, h, fill=fill, line=line, radius=radius)


def kpi(slide, l, t, w, h, value, label, accent=MINT, fill=CARD, value_size=23, label_size=9.5):
    step("zoom", 0.3)
    card(slide, l, t, w, h, fill=fill)
    add_rect(slide, l + 0.14, t + 0.13, 0.46, 0.045, fill=accent, radius=0.5)
    tx(slide, l + 0.14, t + 0.24, w - 0.26, 0.48, value, size=value_size, bold=True, color=INK, spacing=0.95)
    tx(slide, l + 0.14, t + 0.24 + value_size / 72 * 1.12, w - 0.26, h - (0.24 + value_size / 72 * 1.12) - 0.05,
       label, size=label_size, color=MUTED, spacing=1.0)


def picture_fit(slide, path, l, t, w, h, plate=PLATE, plate_line=BORDER, pad=0.08, radius=0.04, no_plate=False):
    step("fade", 0.4)
    if not no_plate:
        add_rect(slide, l, t, w, h, fill=plate, line=plate_line, radius=radius)
    iw, ih = Image.open(path).size
    ar = iw / ih
    aw, ah = w - 2 * pad, h - 2 * pad
    if aw / ah > ar:
        ph = ah
        pw = ph * ar
    else:
        pw = aw
        ph = pw / ar
    _reg(slide.shapes.add_picture(str(path), Inches(l + (w - pw) / 2), Inches(t + (h - ph) / 2), Inches(pw), Inches(ph)))


def add_table(slide, l, t, w, h, data, col_widths=None, font=10.0, header_font=10.0,
              header_fill="0E4F5C", header_color="FFFFFF", cell_color="1F2A3A",
              row_fills=("FFFFFF", "F1F5F9"), aligns=None, bold_rows=(), highlight_rows=None,
              highlight_fill="D9F2EC", highlight_color="0B4A44", row_h=None):
    step("fade", 0.35)
    rows, cols = len(data), len(data[0])
    gt = slide.shapes.add_table(rows, cols, Inches(l), Inches(t), Inches(w), Inches(h))
    table = gt.table
    table.first_row = True
    table.horz_banding = False
    table.first_col = False
    table.last_row = False
    table.last_col = False
    table.vert_banding = False
    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)
    if row_h:
        for i, rh in enumerate(row_h):
            table.rows[i].height = Inches(rh)
    highlight_rows = set(highlight_rows or [])
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.09)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.035)
            cell.margin_bottom = Inches(0.035)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = rgb(header_fill)
            elif r in highlight_rows:
                cell.fill.fore_color.rgb = rgb(highlight_fill)
            else:
                cell.fill.fore_color.rgb = rgb(row_fills[(r - 1) % 2])
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = aligns[c] if aligns else PP_ALIGN.LEFT
            p.space_after = Pt(0)
            p.line_spacing = 1.0
            run = p.add_run()
            run.text = str(data[r][c])
            run.font.name = FONT
            run.font.size = Pt(header_font if r == 0 else font)
            run.font.bold = (r == 0) or (r in bold_rows) or (r in highlight_rows)
            if r == 0:
                run.font.color.rgb = rgb(header_color)
            elif r in highlight_rows:
                run.font.color.rgb = rgb(highlight_color)
            else:
                run.font.color.rgb = rgb(cell_color)
    _reg(gt)
    return table


def base_slide(prs, num, kicker, title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    ANIM.append([])
    no_anim()
    add_rect(slide, 0, 0, W, H, fill=BG, shape=MSO_SHAPE.RECTANGLE, radius=None)
    # subtle decorative glow shapes (left/right edges)
    add_rect(slide, W - 2.6, -1.4, 4.2, 4.2, fill="EDF4F9", shape=MSO_SHAPE.OVAL, radius=None)
    add_rect(slide, -1.8, H - 2.2, 3.6, 3.6, fill="E9F3F0", shape=MSO_SHAPE.OVAL, radius=None)
    # header
    step("fade", 0.3)
    tx(slide, 0.65, 0.36, 8.0, 0.28, kicker.upper(), size=9.5, bold=True, color=MINT)
    tx(slide, 0.65, 0.62, 11.9, 0.62, title, size=26, bold=True, color=INK, spacing=0.98)
    add_rect(slide, 0.65, 1.3, 12.03, 0.018, fill=BORDER, shape=MSO_SHAPE.RECTANGLE, radius=None)
    add_rect(slide, 0.65, 1.3, 1.2, 0.035, fill=MINT, shape=MSO_SHAPE.RECTANGLE, radius=None)
    # footer
    no_anim()
    tx(slide, 0.65, 7.12, 8.5, 0.25, "12-Hour+ Air Quality Forecasting  ·  Youssef Hany & Abdelrhman Yasser", size=8.5, color=MUTED)
    tx(slide, 10.6, 7.12, 2.08, 0.25, f"{num:02d} / {TOTAL:02d}", size=8.5, color=MUTED, align=PP_ALIGN.RIGHT)
    return slide


def card_block(slide, l, t, w, h, title, items, title_color=INK, size=12.0, gap=5, bullet_color=MINT, title_size=14.5):
    step("fade", 0.35)
    card(slide, l, t, w, h)
    tx(slide, l + 0.2, t + 0.14, w - 0.4, 0.34, title, size=title_size, bold=True, color=title_color)
    bullets(slide, l + 0.2, t + 0.56, w - 0.4, h - 0.68, items, size=size, gap=gap, bullet_color=bullet_color)


# ================================================================== build
prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)

# ------------------------------------------------------------------ 01 COVER
s = prs.slides.add_slide(prs.slide_layouts[6])
ANIM.append([])
no_anim()
add_rect(s, 0, 0, W, H, fill=BG, shape=MSO_SHAPE.RECTANGLE, radius=None)
add_rect(s, 8.3, -2.2, 7.4, 7.4, fill="E2F1EE", shape=MSO_SHAPE.OVAL, radius=None)
add_rect(s, 10.1, 1.1, 4.8, 4.8, fill="E3EEFA", shape=MSO_SHAPE.OVAL, radius=None)
add_rect(s, 9.6, 0.9, 2.6, 2.6, fill=None, line="7CC9BF", lw=1.4, shape=MSO_SHAPE.OVAL, radius=None)
add_rect(s, 0, 0, W, 0.08, fill=MINT, shape=MSO_SHAPE.RECTANGLE, radius=None)
step("fade", 0.3)
tx(s, 0.8, 0.75, 8.5, 0.3, "PREDICTIVE ANALYTICS  ·  COURSE PROJECT PRESENTATION", size=10.5, bold=True, color=MINT)
step("fade", 0.45)
tx(s, 0.8, 1.3, 10.8, 1.9, "12-Hour+ Air Quality\nForecasting", size=46, bold=True, color=INK, spacing=0.98, after=0)
step("fade", 0.4)
tx(s, 0.8, 3.35, 10.4, 0.9,
   "California case study — seven forecasting models, calibrated uncertainty, unhealthy-air alerts, conditional diffusion heat maps, a grounded assistant and a live dashboard",
   size=15.5, color="3F536B", spacing=1.12)
# team cards
step("zoom", 0.35)
for i, (name, sid, role) in enumerate(
    [("Youssef Hany", "221005893", "Data · tabular models · alerts · SHAP · NLP"),
     ("Abdelrhman Yasser", "221004349", "Features · LSTM/N-BEATS · conformal · DDPM · live apps")]):
    l = 0.8 + i * 4.25
    card(s, l, 4.55, 4.0, 1.2, fill="FFFFFF", line=BORDER)
    tx(s, l + 0.2, 4.66, 3.6, 0.3, "TEAM MEMBER", size=8.5, bold=True, color=AMBER)
    tx(s, l + 0.2, 4.93, 3.6, 0.36, name, size=17, bold=True, color=INK)
    tx(s, l + 0.2, 5.29, 3.6, 0.2, f"ID {sid}", size=10.5, color=MINT)
    tx(s, l + 0.2, 5.47, 3.7, 0.2, role, size=8.5, color=MUTED)
# bottom links
step("fade", 0.3)
add_rect(s, 0.8, 6.15, 11.7, 0.018, fill=BORDER, shape=MSO_SHAPE.RECTANGLE, radius=None)
tx(s, 0.8, 6.3, 8.0, 0.28, "Live dashboard: abdelrhman632.github.io/air-quality-forecasting", size=10.5, color=MINT)
tx(s, 0.8, 6.62, 8.0, 0.28, "GitHub: github.com/abdelrhman632/air-quality-forecasting", size=10.5, color=MUTED)
tx(s, 8.7, 6.3, 3.8, 0.28, "Predictive Analytics · 25 December 2026", size=10.5, color=MUTED, align=PP_ALIGN.RIGHT)
tx(s, 8.7, 6.62, 3.8, 0.28, "California, USA · 2022–2025 hourly data", size=10.5, color=MUTED, align=PP_ALIGN.RIGHT)

# ------------------------------------------------------------------ 02 AT A GLANCE
s = base_slide(prs, 2, "Overview", "Project at a glance")
kpi(s, 0.65, 1.6, 2.87, 1.35, "7", "forecasting methods compared with weather ablation")
kpi(s, 3.68, 1.6, 2.87, 1.35, "10.31 / 5.46", "best PM2.5 / ozone MAE (N-BEATS, weather, test 2025)", accent=CYAN, value_size=21)
kpi(s, 6.71, 1.6, 2.87, 1.35, "81.6%", "empirical coverage of nominal 80% conformal intervals", accent=GREEN)
kpi(s, 9.74, 1.6, 2.94, 1.35, "0.965", "unhealthy-air alert classifier ROC-AUC (test 2025)", accent=AMBER)
card_block(s, 0.65, 3.2, 6.55, 3.65, "What we built", [
    ("End-to-end 12-hour+ hourly AQI forecasts", " for 15 California stations across major air basins."),
    ("4 years of data:", " EPA AirData PM2.5 & ozone + NASA POWER weather; 24-station South Coast ozone network for spatial modelling."),
    ("Seven models:", " persistence, historical average, linear regression, random forest, XGBoost, LSTM, N-BEATS — each learned model with / without weather."),
    ("Decision support:", " 50/80/90% split-conformal intervals, an unhealthy-air XGBoost alert classifier, TreeSHAP explanations."),
    ("Conditional DDPM", " generating 32×32 South Coast ozone heat maps with sample-based uncertainty."),
    ("Assistant:", " in-browser grounded chatbox with a visible reasoning trace; Streamlit app adds local Ollama qwen3:4b-instruct."),
    ("Deployed:", " GitHub Pages live + historical dashboard (Open-Meteo live inputs, hourly GitHub Actions) and a Streamlit app."),
], size=11.2, gap=4)
card_block(s, 7.42, 3.2, 5.26, 3.65, "Roadmap", [
    "01 · Problem, data & preparation",
    "02 · Features & the seven forecasting models",
    "03 · Results, weather ablation & uncertainty",
    "04 · Unhealthy-air alerts, SHAP & DDPM heat map",
    "05 · NLP assistant & chatbox",
    "06 · Live dashboard, deployment & work division",
], size=12.2, gap=7, bullet_color=CYAN)

# ------------------------------------------------------------------ 03 PROBLEM
s = base_slide(prs, 3, "Motivation", "Problem & objectives")
card_block(s, 0.65, 1.6, 5.85, 3.85, "The problem", [
    "Air pollution changes through the day — knowing when outdoor conditions are suitable requires short-range hourly forecasts.",
    "Monitoring stations provide point observations, not complete spatial fields or reliable uncertainty ranges.",
    "People need clear answers: what will the AQI be, when is it cleanest to go outside, and will the air become unhealthy?",
    "Existing dashboards show either raw observations or a single black-box prediction without calibrated uncertainty.",
], size=12.3, gap=8)
card_block(s, 6.72, 1.6, 5.96, 3.85, "Objectives (from the proposal)", [
    "Forecast hourly AQI for at least the next 12 hours for California stations.",
    "Compare statistical, machine-learning and deep-learning methods: persistence, historical average, linear regression, random forest, XGBoost, LSTM, N-BEATS.",
    "Test whether weather features improve forecasts (with / without ablation).",
    "Provide prediction ranges calibrated and evaluated against observations.",
    "Add an unhealthy-air alert model, SHAP explanations and a conditional diffusion heat map.",
    "Build an NLP assistant and an interactive map dashboard for users.",
], size=11.6, gap=5)
step("fade", 0.35)
card(s, 0.65, 5.68, 12.03, 1.15, fill="EAF2F7")
tx(s, 0.85, 5.79, 3.2, 0.3, "DELIVERED SYSTEM", size=9.5, bold=True, color=AMBER)
tx(s, 0.85, 6.08, 11.6, 0.62,
   "Live + historical GitHub Pages dashboard   ·   In-browser chatbox   ·   Streamlit app + Dockerfile   ·   Hourly live pipeline   ·   Reproducible pipeline (13 scripts, 10 modules)   ·   PDF report + work division",
   size=12.5, color=INK, spacing=1.15)

# ------------------------------------------------------------------ 04 DATA
s = base_slide(prs, 4, "Data", "Data & preparation")
add_table(s, 0.65, 1.55, 7.45, 3.0, [
    ["Source", "Content & use", "Details"],
    ["US EPA AirData", "Hourly PM2.5 (88101) & ozone (44201) 2022–2025 + monitor metadata", "California rows; ppm→ppb; noise clipped at 0; multiple POCs averaged"],
    ["NASA POWER", "Hourly weather: temperature, humidity, wind speed/direction, precipitation", "Point API per station, aligned on UTC grid; complete records"],
    ["EPA AQI breakpoints", "2024 PM2.5 revision + ozone tables → hourly AQI sub-indices", "Overall AQI = max(PM2.5, ozone); main pollutant = argmax"],
    ["Open-Meteo (live)", "Air Quality API + Weather Forecast API for live mode", "Free, no API key; not used for training / evaluation"],
], col_widths=[1.5, 3.05, 2.9], font=9.3, header_font=9.5, row_h=[0.34, 0.66, 0.66, 0.66, 0.58])
# right cards
kpi(s, 8.35, 1.55, 2.05, 1.28, "4 years", "2022–2025, hourly", value_size=20)
kpi(s, 10.55, 1.55, 2.13, 1.28, "35,064", "hourly time steps", accent=CYAN, value_size=20)
kpi(s, 8.35, 2.97, 2.05, 1.28, "15 + 24", "time-series + ozone stations", accent=GREEN, value_size=20)
kpi(s, 10.55, 2.97, 2.13, 1.28, "35", "unique stations with weather", accent=AMBER, value_size=20)
add_table(s, 8.35, 4.42, 4.33, 1.62, [
    ["Split", "Years", "Purpose"],
    ["Train", "2022–2023", "Model fitting"],
    ["Calibration", "2024", "Conformal quantiles + alert threshold"],
    ["Test", "2025", "Held-out evaluation"],
], col_widths=[1.18, 1.05, 2.1], font=9.2, header_font=9.2, row_h=[0.3, 0.3, 0.44, 0.3])
step("fade", 0.35)
card(s, 0.65, 4.78, 7.45, 2.05)
tx(s, 0.85, 4.9, 7.05, 0.3, "STATIONS & AQI TARGET", size=9.5, bold=True, color=MINT)
bullets(s, 0.85, 5.22, 7.05, 1.55, [
    ("Time-series stations (15):", " Los Angeles – N. Main, Anaheim, Mira Loma, Rubidoux, Victorville, Thousand Oaks, Santa Barbara, Fresno, Visalia, Sacramento, Stockton, Modesto, Salinas, Santa Cruz, San Diego — ≥ 80% completeness for both pollutants."),
    ("Diffusion region (24 ozone stations):", " South Coast Air Basin urban box (lat 33.55–34.45, lon −118.75…−116.75), ≥ 85% ozone completeness."),
    ("Hourly AQI proxy:", " official EPA breakpoints applied to hourly values (documented simplification vs 24h / 8h averaging)."),
], size=9.8, gap=4)

# ------------------------------------------------------------------ 05 FEATURES
s = base_slide(prs, 5, "Methodology", "Feature engineering & evaluation protocol")
card_block(s, 0.65, 1.6, 3.85, 4.05, "Tabular features", [
    ("Direct per-horizon:", " one model per h = 1…12."),
    ("7 AQI lags:", " t … t−6 (small gaps interpolated up to 6 h)."),
    ("Rolling statistics:", " 24-hour mean and standard deviation."),
    ("Calendar:", " hour, day of week, month, sin/cos hour & day-of-year."),
    ("Station index:", " captures site-specific behaviour."),
    ("Weather variant adds:", " temperature, humidity, wind speed, wind u/v, precipitation at target hour t+h."),
], size=11.2, gap=5)
card_block(s, 4.74, 1.6, 3.85, 4.05, "Sequence models", [
    ("Window:", " 24-hour look-back of normalised AQI + calendar sin/cos terms."),
    ("Weather variant:", " adds past weather in the look-back and the next 12 hours of weather."),
    ("Output:", " 12 hourly AQI values; masked MSE loss for missing observations."),
    ("LSTM:", " hidden 48, station embedding, future-weather MLP."),
    ("N-BEATS:", " 3 generic blocks, hidden 128, 24h backcast → 12h forecast with exogenous covariates."),
], size=11.2, gap=5, bullet_color=CYAN)
card_block(s, 8.83, 1.6, 3.85, 4.05, "Evaluation protocol", [
    ("Train:", " forecast origins in 2022–2023 (sequence models hold out Dec 2023 for early stopping)."),
    ("Calibration:", " 2024 only — conformal residual quantiles and alert probability threshold."),
    ("Test:", " 2025 held-out, never used for fitting or tuning."),
    ("Weather ablation:", " every learned model trained twice — with and without weather features."),
    ("Metrics:", " MAE / RMSE per horizon, averaged over horizons 1–12; AQI points."),
], size=11.2, gap=5, bullet_color=AMBER)
step("fade", 0.35)
card(s, 0.65, 5.85, 12.03, 0.98, fill="EAF2F7")
tx(s, 0.85, 5.97, 11.6, 0.3, "TARGET DEFINITION", size=9.5, bold=True, color=MINT)
tx(s, 0.85, 6.26, 11.6, 0.5,
   "PM2.5 AQI and ozone AQI sub-indices are computed with official EPA breakpoints (2024 revision); overall AQI = max(sub-indices); main pollutant = argmax. All errors in this deck are on the held-out 2025 test year.",
   size=11.6, color=INK, spacing=1.1)

# ------------------------------------------------------------------ 06 MODELS
s = base_slide(prs, 6, "Forecasting models", "Seven forecasting approaches")
add_table(s, 0.65, 1.55, 12.03, 4.75, [
    ["Model", "Family", "Configuration", "Weather variants"],
    ["Persistence", "Baseline", "Last observed AQI carried forward for every horizon", "None (baseline)"],
    ["Historical average", "Baseline", "Training-period mean AQI by station × local hour-of-day of the target hour", "None (baseline)"],
    ["Linear regression", "Linear model", "Standardised numeric features + one-hot station index", "With / without"],
    ["Random forest", "Tree ensemble", "50 trees, max depth 12, max_features 0.4, max_samples 0.5, min_samples_leaf 10", "With / without"],
    ["XGBoost", "Gradient boosting", "300 trees, depth 6, learning rate 0.05, subsample / colsample 0.8, histogram method", "With / without"],
    ["LSTM", "Recurrent network", "1 layer, hidden 48, station embedding, future-weather MLP → 12 outputs; Adam 1e-3, batch 512, early stopping", "With / without"],
    ["N-BEATS ★", "Residual MLP stack", "3 blocks, hidden 128, 24-hour AQI backcast, 12-hour forecast, exogenous station/calendar/weather covariates", "With / without"],
], col_widths=[1.85, 1.75, 6.28, 2.15], font=10.2, header_font=10.5, row_h=[0.4, 0.47, 0.6, 0.47, 0.6, 0.6, 0.6, 0.6], highlight_rows={7})
tx(s, 0.65, 6.48, 12.03, 0.42,
   "★ Selected approach: N-BEATS with weather — best average rank across both pollutants (rank 1 for PM2.5 and ozone). 12 direct models per tabular (model, pollutant, weather); sequence models are single 12-output models.",
   size=10.8, color=MINT)

# ------------------------------------------------------------------ 07 RESULTS
s = base_slide(prs, 7, "Results — test year 2025", "Forecast accuracy compared")
add_table(s, 0.65, 1.5, 7.55, 3.05, [
    ["Model (weather-enabled)", "PM2.5 MAE", "PM2.5 RMSE", "Ozone MAE", "Ozone RMSE"],
    ["N-BEATS ★", "10.31", "13.87", "5.46", "8.51"],
    ["XGBoost", "10.35", "13.86", "5.62", "8.65"],
    ["LSTM", "10.41", "13.97", "5.66", "8.59"],
    ["Random forest", "10.62", "14.20", "5.84", "9.02"],
    ["Linear regression", "11.23", "14.96", "7.50", "10.97"],
    ["Persistence (baseline)", "13.48", "18.39", "14.99", "22.96"],
    ["Historical average (baseline)", "16.45", "21.08", "10.95", "16.03"],
], col_widths=[2.55, 1.25, 1.25, 1.25, 1.25], font=10.0, header_font=9.8, aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 4, highlight_rows={1}, row_h=[0.36] + [0.34] * 7)
card_block(s, 8.42, 1.5, 4.26, 3.05, "Key takeaways", [
    "N-BEATS with weather is best on both pollutants: 10.31 (PM2.5) and 5.46 (ozone).",
    "XGBoost and LSTM are close behind; random forest and linear regression follow.",
    "Baselines are clearly worse — persistence 13.48 / 14.99, historical average 16.45 / 10.95.",
    "Combined overall-AQI forecast: mean MAE 9.14 (6.18 at +1h → 10.09 at +12h).",
], size=10.0, gap=4, title_size=13.5)
# chart centered at bottom
picture_fit(s, FIG / "model_comparison.png", 3.4, 4.66, 6.55, 2.33, pad=0.06)
tx(s, 10.05, 4.95, 2.65, 1.75,
   "Mean test MAE over horizons 1–12 (2025).\n\nBlue: learned models with weather.\nGrey: baselines.\n\nWeather features improve every learned model.",
   size=10.2, color=MUTED, spacing=1.12)

# ------------------------------------------------------------------ 08 ABLATION
s = base_slide(prs, 8, "Results — weather ablation", "Do weather features help? Yes — every model, both pollutants")
add_table(s, 0.65, 1.62, 8.05, 3.4, [
    ["Model", "PM2.5 MAE with", "PM2.5 MAE without", "Δ", "Ozone MAE with", "Ozone MAE without", "Δ"],
    ["Linear regression", "11.24", "11.39", "−0.15", "7.50", "7.65", "−0.16"],
    ["Random forest", "10.62", "10.98", "−0.35", "5.84", "6.20", "−0.36"],
    ["XGBoost", "10.35", "10.91", "−0.56", "5.62", "6.06", "−0.44"],
    ["LSTM", "10.41", "10.89", "−0.47", "5.66", "6.39", "−0.73"],
    ["N-BEATS", "10.31", "10.82", "−0.52", "5.46", "6.03", "−0.57"],
], col_widths=[1.85, 1.08, 1.2, 0.72, 1.08, 1.2, 0.72], font=10.3, header_font=9.6, aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 6, row_h=[0.52, 0.5, 0.5, 0.5, 0.5, 0.5])
step("fade", 0.3)
tx(s, 0.65, 5.18, 8.05, 1.55, [
    "The table shows mean test MAE with weather → without weather (2025 test year). Negative Δ means the weather-enabled model has lower error.",
    "Every learned model improves on both pollutants when weather is included.",
    "Largest gain: LSTM on ozone (−0.73 MAE); N-BEATS also gains 0.52 (PM2.5) and 0.57 (ozone).",
], size=10.8, color=MUTED, spacing=1.15, after=5)
card_block(s, 8.95, 1.62, 3.73, 3.9, "Why weather matters", [
    "Temperature, humidity, wind and precipitation drive pollutant dispersion and ozone formation.",
    "Wind speed/u-v components and temperature are among the top SHAP features at +6h.",
    "The ablation shows the gain is consistent across linear, tree and neural models.",
], size=11.2, gap=7, bullet_color=CYAN)

# ------------------------------------------------------------------ 09 SELECTED MODEL
s = base_slide(prs, 9, "Selected approach", "N-BEATS with weather — 12-hour forecast example")
kpi(s, 0.65, 1.55, 3.85, 1.35, "N-BEATS · weather", "selected model — rank 1 for both pollutants", value_size=20)
kpi(s, 4.74, 1.55, 3.85, 1.35, "9.14 MAE", "overall AQI forecast, mean over horizons 1–12", accent=CYAN, value_size=21)
kpi(s, 8.83, 1.55, 3.85, 1.35, "6.18 → 10.09", "MAE from +1h to +12h (overall AQI)", accent=GREEN, value_size=20)
picture_fit(s, FIG / "forecast_example.png", 0.65, 3.12, 12.03, 3.78, pad=0.07)
tx(s, 0.65, 6.93, 12.03, 0.25,
   "Example 12-hour forecasts at the 10 May 2025 08:00 PDT case-study origin with 50/80/90% conformal intervals, PM2.5 / ozone sub-indices and unhealthy threshold.",
   size=8.8, color=MUTED, align=PP_ALIGN.CENTER)

# ------------------------------------------------------------------ 10 CONFORMAL
s = base_slide(prs, 10, "Uncertainty", "Calibrated prediction intervals — split conformal")
add_table(s, 0.65, 1.65, 6.4, 2.0, [
    ["Nominal level", "Mean test coverage", "Across horizons", "Mean width (AQI)"],
    ["50%", "51.4%", "51.1–51.6%", "13.3"],
    ["80%", "81.6%", "81.4–81.7%", "29.6"],
    ["90%", "91.2%", "91.0–91.4%", "41.9"],
], col_widths=[1.45, 1.75, 1.6, 1.6], font=11.0, header_font=10.2, aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 3, row_h=[0.46, 0.45, 0.45, 0.45])
card_block(s, 0.65, 3.95, 6.4, 2.85, "How the intervals are built", [
    ("Split conformal:", " residuals y − ŷ on the 2024 calibration year give per-horizon quantiles."),
    ("Applied unchanged to 2025:", " empirical coverage is close to nominal at every horizon."),
    ("Calibrated for:", " PM2.5, ozone and the combined overall AQI of the selected model."),
    ("Width grows with lead time:", " 80% width 20.6 at +1h → 32.5 at +12h (forecast difficulty)."),
], size=11.4, gap=6)
card_block(s, 7.35, 1.65, 5.33, 5.15, "Why this matters", [
    ("Trustworthy ranges:", " a single point forecast hides uncertainty; intervals show how sure the model is."),
    ("Model-agnostic:", " works with any underlying forecasting model without retraining."),
    ("Integrated everywhere:", " shaded 50/80/90% bands in the dashboard chart, in the Streamlit app and in the report."),
    ("Evaluated honestly:", " calibrated on 2024, then tested on the untouched 2025 year."),
    ("Example:", " at Fresno's 10 May case-study peak the 80% range is 64–86 AQI around the 75 point forecast."),
], size=12.3, gap=12, bullet_color=GREEN, title_color=INK)

# ------------------------------------------------------------------ 11 ALERTS
s = base_slide(prs, 11, "Alerts", "Unhealthy-air alert classifier (overall AQI > 100)")
card_block(s, 0.65, 1.6, 5.65, 4.95, "How it works", [
    ("Target:", " probability that overall AQI exceeds 100 at hour t+h (unhealthy for sensitive groups)."),
    ("Model:", " one pooled XGBoost classifier over horizons 1–12."),
    ("Features:", " PM2.5 & ozone lags/rolling stats, calendar, station, target-hour weather and horizon."),
    ("Data:", " 2,985,155 train rows (2022–23), 1,519,514 calibration rows (2024), 1,504,936 test rows (2025)."),
    ("Threshold:", " tuned on 2024 to maximise F1 → 0.25, applied unchanged to 2025."),
    ("Two views:", " per-hour detection and event-level (any unhealthy hour in the next 12 hours)."),
], size=11.8, gap=8)
add_table(s, 6.6, 1.6, 6.08, 2.35, [
    ["Per-hour metric (test 2025)", "Value"],
    ["ROC-AUC", "0.965"],
    ["PR-AUC", "0.551"],
    ["Brier score", "0.016"],
    ["Precision / Recall / F1 @ 0.25", "0.500 / 0.563 / 0.529"],
    ["Test positive rate", "2.57%"],
], col_widths=[3.85, 2.23], font=11.0, header_font=10.2, aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT], row_h=[0.36, 0.34, 0.34, 0.34, 0.38, 0.34])
add_table(s, 6.6, 4.2, 6.08, 2.35, [
    ["Event-level metric (any alert in 12h)", "Value"],
    ["ROC-AUC / PR-AUC", "0.950 / 0.740"],
    ["Precision / Recall / F1 @ 0.25", "0.734 / 0.588 / 0.653"],
    ["Event positive rate", "9.23%"],
    ["Test origins", "125,747"],
], col_widths=[3.85, 2.23], font=11.0, header_font=10.2, aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT], row_h=[0.36, 0.34, 0.38, 0.34, 0.34])

# ------------------------------------------------------------------ 12 DIFFUSION
s = base_slide(prs, 12, "Spatial generation", "Conditional DDPM — South Coast ozone heat map")
kpi(s, 0.65, 1.52, 2.87, 1.22, "8.69 vs 9.06", "MAE at held-out stations: DDPM vs IDW", value_size=19)
kpi(s, 3.68, 1.52, 2.87, 1.22, "13.11 vs 14.33", "RMSE at held-out stations: DDPM vs IDW", accent=CYAN, value_size=19)
kpi(s, 6.71, 1.52, 2.87, 1.22, "3 / 4", "held-out stations where DDPM beats IDW", accent=GREEN, value_size=21)
kpi(s, 9.74, 1.52, 2.94, 1.22, "0.30", "corr(sample std, |error|) — uncertainty signal", accent=AMBER, value_size=21)
card_block(s, 0.65, 2.92, 6.0, 1.72, "Model", [
    "South Coast Air Basin (24 ozone stations), 32×32 grid; 9 conditioning channels: station values, availability mask, IDW prior, 4 weather grids, hour sin/cos.",
    "U-Net base 24 (~496k params), T = 200, trained 2,000 steps; diffusion on the residual above the IDW prior, prior added back during 25-step DDIM sampling.",
], size=9.9, gap=3, title_size=12.5)
card_block(s, 6.83, 2.92, 5.85, 1.72, "Evaluation", [
    "4 held-out stations (West LA, Pasadena, Fontana, Temecula) · 160 test hours (2025) · 4 samples per field (640 observations).",
    "DDPM beats IDW at 3 / 4 held-out stations; mean sample std 4.61 AQI; multiple samples give spatial uncertainty maps.",
], size=9.9, gap=3, bullet_color=CYAN, title_size=12.5)
picture_fit(s, FIG / "diffusion_example.png", 0.65, 4.78, 12.03, 2.24, pad=0.055)

# ------------------------------------------------------------------ 13 SHAP
s = base_slide(prs, 13, "Explainability", "What drives the forecasts? — TreeSHAP (XGBoost with weather, +6h)")
add_table(s, 0.65, 1.62, 6.35, 3.05, [
    ["Rank", "PM2.5 AQI — feature (mean |SHAP|)", "Ozone AQI — feature (mean |SHAP|)"],
    ["1", "24-hour rolling mean (7.25)", "hour-of-day sine (3.92)"],
    ["2", "current AQI lag, lag_0 (4.63)", "temperature (3.90)"],
    ["3", "local hour (2.26)", "24-hour rolling mean (3.16)"],
    ["4", "wind speed (1.61)", "current AQI lag, lag_0 (2.74)"],
    ["5", "precipitation (1.32)", "hour-of-day cosine (2.65)"],
    ["6", "station index (1.23)", "zonal wind, wind_u (1.93)"],
], col_widths=[0.7, 2.85, 2.8], font=10.4, header_font=9.8, row_h=[0.48, 0.38, 0.38, 0.38, 0.38, 0.38, 0.38])
card_block(s, 0.65, 4.95, 6.35, 1.95, "How to read it", [
    "Exact TreeSHAP contributions for weather-enabled XGBoost at horizons +1h and +6h on 2,000 sampled test rows.",
    "Recent pollution levels dominate PM2.5; ozone is strongly driven by time of day and temperature.",
    "Weather features (temperature, wind, precipitation) consistently appear among the top predictors.",
], size=10.2, gap=3, title_size=12.5)
picture_fit(s, FIG / "shap_summary_pm25.png", 7.3, 1.62, 5.38, 4.05, pad=0.06)
card_block(s, 7.3, 5.82, 5.38, 1.1, "SHAP summary — PM2.5 AQI, horizon +6h", [
    "Feature value (colour) vs impact on the predicted AQI; ozone summary plot included in the report.",
], size=9.6, gap=2, title_size=11.0, bullet_color=CYAN)

# ------------------------------------------------------------------ 14 NLP
s = base_slide(prs, 14, "Natural language assistant", "Grounded chatbox — intent, location, forecast, answer")
card_block(s, 0.65, 1.6, 6.35, 4.15, "How it works", [
    ("Intent:", " overall forecast, best time outside, unhealthy-air risk, main pollutant, peak, current conditions, uncertainty."),
    ("Location:", " station / city / site-name aliases (“LA”, “Riverside”, “Garland”); unknown places in any casing (cairo, caitro, cairo egypt…) → “unavailable”; no place → map-selected station."),
    ("Retrieval:", " reads the active dataset (live or historical), observed values, intervals and alert probabilities."),
    ("Visible reasoning:", " shows step-by-step thinking (“Understanding… → intent → location → retrieving forecast + checks → composing…”) then types the answer."),
    ("Engines:", " in-browser JS grounded templates (no API key, static site); Streamlit app adds local Ollama qwen3:4b-instruct with template fallback."),
], size=10.6, gap=5)
picture_fit(s, FIG / "ppt_chat.png", 7.25, 1.6, 5.43, 3.35, plate="0B1627", pad=0.05)
step("fade", 0.35)
card(s, 0.65, 5.95, 12.03, 0.95, fill="EAF2F7")
tx(s, 0.85, 6.05, 11.6, 0.28, "EVALUATION — 21 LABELLED QUESTIONS", size=9.5, bold=True, color=AMBER)
tx(s, 0.85, 6.34, 11.6, 0.45,
   "Local-LLM pipeline: intent 100% · location/status 100% · grounded answer checks 100% (21/21)   |   Template fallback (same logic as static chatbox): 100% across all checks (21/21).",
   size=11.5, color=INK)

# ------------------------------------------------------------------ 15 LIVE DASHBOARD
s = base_slide(prs, 15, "Product & deployment", "Live dashboard, hourly pipeline & apps")
card_block(s, 0.65, 1.6, 5.85, 4.3, "GitHub Pages dashboard", [
    ("Public URL:", " abdelrhman632.github.io/air-quality-forecasting/ — dark responsive UI."),
    ("Live mode:", " “live now” AQI refreshed in the browser from Open-Meteo on every page load."),
    ("12-hour forecast:", " our N-BEATS model + conformal intervals + alerts + DDPM heat map, regenerated hourly by GitHub Actions (cron :17 UTC)."),
    ("Historical case study:", " 10 May 2025 08:00 PDT replay on EPA AirData + NASA POWER."),
    ("Heat map overlay:", " auto-shows only for South Coast stations; feathered turbo field, region label, dynamic colorbar with hour."),
    ("Chatbox:", " interactive, thinks in visible steps, answers from the active forecast; no stored Q&A."),
], size=10.6, gap=4)
picture_fit(s, FIG / "static_live_screenshot.png", 6.72, 1.6, 5.96, 4.3, plate="0B1627", pad=0.05)
step("fade", 0.35)
card(s, 0.65, 6.08, 12.03, 0.85, fill="EAF2F7")
tx(s, 0.85, 6.17, 11.6, 0.28, "HOURLY LIVE PIPELINE  ·  .github/workflows/live-update.yml", size=9.5, bold=True, color=MINT)
tx(s, 0.85, 6.44, 11.6, 0.4,
   "Open-Meteo Air Quality + Weather APIs  →  scripts/live_update.py  →  N-BEATS · alert XGBoost · region XGBoost · DDPM (live_models/)  →  docs/data/live*  →  GitHub Pages redeploy",
   size=11.0, color=INK)

# ------------------------------------------------------------------ 16 WORK DIVISION
s = base_slide(prs, 16, "Teamwork", "Work division — equal contribution")
step("fade", 0.35)
card(s, 0.65, 1.6, 5.9, 4.55)
tx(s, 0.87, 1.78, 5.5, 0.26, "PRIMARY OWNER", size=9.0, bold=True, color=AMBER)
tx(s, 0.87, 2.08, 5.5, 0.36, "Youssef Hany", size=20, bold=True, color=INK)
tx(s, 0.87, 2.48, 5.5, 0.24, "ID 221005893 · data, tabular models, alerts, SHAP, NLP", size=10.0, color=MINT)
bullets(s, 0.87, 2.9, 5.45, 3.1, [
    ("Data acquisition & preprocessing:", " EPA AirData, NASA POWER, California filtering, station selection, AQI targets."),
    ("Tabular models & weather ablation:", " persistence, historical average, linear regression, random forest, XGBoost."),
    ("Unhealthy-air alert classifier:", " training, threshold tuning, event-level evaluation."),
    ("SHAP explainability & NLP assistant:", " TreeSHAP, intent/location rules, grounded templates, local LLM evaluation."),
], size=11.7, gap=11)
step("fade", 0.35)
card(s, 6.78, 1.6, 5.9, 4.55)
tx(s, 7.0, 1.78, 5.5, 0.26, "PRIMARY OWNER", size=9.0, bold=True, color=AMBER)
tx(s, 7.0, 2.08, 5.5, 0.36, "Abdelrhman Yasser", size=20, bold=True, color=INK)
tx(s, 7.0, 2.48, 5.5, 0.24, "ID 221004349 · features, sequence models, conformal, DDPM, deployment", size=10.0, color=CYAN)
bullets(s, 7.0, 2.9, 5.45, 3.1, [
    ("Feature engineering & evaluation protocol:", " lags, rolling, calendar, sequence windows, strict 2022–23 / 2024 / 2025 splits."),
    ("Sequence models & model selection:", " PyTorch LSTM & N-BEATS, weather ablation, selected N-BEATS with weather."),
    ("Conformal uncertainty & DDPM:", " 50/80/90% intervals, conditional diffusion model, held-out evaluation."),
    ("Web apps, chatbox, live pipeline & deployment:", " GitHub Pages dashboard, Streamlit app, hourly GitHub Actions workflow."),
], size=11.7, gap=11, bullet_color=CYAN)
step("fade", 0.35)
card(s, 0.65, 6.33, 12.03, 0.62, fill="EAF2F7")
tx(s, 0.85, 6.48, 11.6, 0.32,
   "Shared: reporting, integration testing and cross-review — each work package has a primary owner and is reviewed by the other member. Overall effort divided equally.",
   size=10.5, color=INK)

# ------------------------------------------------------------------ 17 LIMITATIONS & CONCLUSION
s = base_slide(prs, 17, "Discussion", "Limitations & conclusions")
card_block(s, 0.65, 1.6, 6.1, 4.95, "Limitations & notes", [
    ("Hourly AQI proxy:", " official averaging windows (24h PM2.5, 8h ozone) not applied; EPA breakpoints applied to hourly values."),
    ("Live mode sources:", " Open-Meteo CAMS-based AQI ≠ IQAir or EPA NowCast; live forecasts use Open-Meteo inputs + weather forecasts, shifted from the EPA + NASA POWER training distribution."),
    ("Oracle weather (historical study):", " target-hour weather from NASA POWER reanalysis; live workflow uses real forecast weather."),
    ("Extreme episodes:", " regressors smooth extremes; the separate alert classifier can still flag elevated risk."),
    ("Coverage:", " 15 California stations only; other places return “unavailable”."),
    ("Diffusion & chatbox:", " coarse 32×32 grid, MVP spatial model; static chatbox deterministic, LLM only in Streamlit app."),
], size=11.2, gap=8)
card_block(s, 6.95, 1.6, 5.73, 4.95, "Conclusions", [
    "All seven approaches compared under one strict protocol; N-BEATS with weather performed best (PM2.5 MAE 10.31, ozone 5.46).",
    "Weather features improve every learned model; overall AQI mean test MAE 9.14.",
    "Split-conformal intervals achieved near-nominal coverage at every horizon.",
    "Alert classifier ROC-AUC 0.965 per hour / 0.950 event-level.",
    "Residual conditional DDPM beats IDW at 3/4 held-out stations and quantifies spatial uncertainty.",
    "Grounded NLP assistant passed 21/21 checks; deployed as a live Open-Meteo + hourly GitHub Actions dashboard with chatbox.",
], size=11.4, gap=9, bullet_color=GREEN)

# ------------------------------------------------------------------ 18 THANK YOU
s = prs.slides.add_slide(prs.slide_layouts[6])
ANIM.append([])
no_anim()
add_rect(s, 0, 0, W, H, fill=BG, shape=MSO_SHAPE.RECTANGLE, radius=None)
add_rect(s, 8.2, -2.4, 7.6, 7.6, fill="E2F1EE", shape=MSO_SHAPE.OVAL, radius=None)
add_rect(s, 10.0, 1.0, 5.0, 5.0, fill="E3EEFA", shape=MSO_SHAPE.OVAL, radius=None)
add_rect(s, 0, 0, W, 0.08, fill=MINT, shape=MSO_SHAPE.RECTANGLE, radius=None)
step("fade", 0.3)
tx(s, 0.8, 1.15, 9.0, 0.3, "PREDICTIVE ANALYTICS · COURSE PROJECT", size=10.5, bold=True, color=MINT)
step("zoom", 0.45)
tx(s, 0.8, 1.7, 10.5, 1.3, "Thank you", size=58, bold=True, color=INK, spacing=0.95)
step("fade", 0.35)
tx(s, 0.8, 3.15, 10.2, 0.5, "Questions & discussion", size=19, color="3F536B")
step("fade", 0.35)
card(s, 0.8, 4.15, 3.75, 1.55)
tx(s, 0.98, 4.3, 3.4, 0.26, "LIVE DASHBOARD", size=8.8, bold=True, color=AMBER)
tx(s, 0.98, 4.62, 3.45, 0.5, "abdelrhman632.github.io/\nair-quality-forecasting", size=12.5, bold=True, color=MINT, spacing=1.05)
card(s, 4.78, 4.15, 3.75, 1.55)
tx(s, 4.96, 4.3, 3.4, 0.26, "GITHUB REPOSITORY", size=8.8, bold=True, color=AMBER)
tx(s, 4.96, 4.62, 3.45, 0.5, "github.com/abdelrhman632/\nair-quality-forecasting", size=12.5, bold=True, color=CYAN, spacing=1.05)
card(s, 8.76, 4.15, 3.75, 1.55)
tx(s, 8.94, 4.3, 3.4, 0.26, "REPORT", size=8.8, bold=True, color=AMBER)
tx(s, 8.94, 4.6, 3.45, 0.55, "reports/\nAir_Quality_Forecasting_Report_and\n_Work_Division.pdf", size=9.6, bold=True, color=INK, spacing=1.05)
step("fade", 0.3)
tx(s, 0.8, 6.25, 10.0, 0.35, "Youssef Hany (221005893)   ·   Abdelrhman Yasser (221004349)", size=13, color=INK)
tx(s, 0.8, 6.65, 10.0, 0.3, "Predictive Analytics · 25 December 2026 · California, USA", size=10, color=MUTED)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
with open(ANIM_MANIFEST, "w", encoding="utf-8") as fh:
    json.dump({"slides": [{"steps": steps} for steps in ANIM]}, fh)
print("Saved", OUT, OUT.stat().st_size // 1024, "KB", "slides:", len(prs.slides), "| anim steps:", sum(len(x) for x in ANIM))
