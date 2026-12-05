"""GeoIntel AI — Full-screen Gradio interface (70% Cohere + 20% Claude + 10% Runway)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import gradio as gr

from samples.generate_samples import generate_all
from satquery.agent.controller import run
from satquery.validator import infer_modalities, validate

SAMPLE_DIR = Path("samples")
ICON_EXAMPLES = str(Path("docs/examples_icon.svg"))

EXAMPLES_DATA = [
    {
        "id": "vqa",
        "tag": "SINGLE OPTICAL",
        "title": "Land-Cover & Water Inspection",
        "query": "Is there water or built-up area in this scene?",
        "files": [str(SAMPLE_DIR / "single_scene.tif")],
        "summary": "Queries Sentinel-2 spectral indices (NDWI/NDBI/NDVI) or VLM reasoning on a single scene.",
    },
    {
        "id": "caption",
        "tag": "SCENE CAPTIONING",
        "title": "Automated Scene Overview",
        "query": "Describe what is in this satellite image.",
        "files": [str(SAMPLE_DIR / "single_scene.tif")],
        "summary": "Summarizes vegetation, water bodies, and urban structures with a color-coded overlay.",
    },
    {
        "id": "change",
        "tag": "BI-TEMPORAL PAIR",
        "title": "Urban Growth & Change Detection",
        "query": "Has the built-up area changed between the two dates?",
        "files": [str(SAMPLE_DIR / "sentinel2_t1.tif"), str(SAMPLE_DIR / "sentinel2_t2.tif")],
        "summary": "Compares t1 and t2 GeoTIFFs, removes speckles, and highlights gained vs. lost pixels.",
    },
    {
        "id": "fusion",
        "tag": "OPTICAL + SAR",
        "title": "Cross-Sensor Water Fusion",
        "query": "Detect water using optical and SAR fusion.",
        "files": [str(SAMPLE_DIR / "sentinel2_t2.tif"), str(SAMPLE_DIR / "sentinel1_sar.tif")],
        "summary": "Combines optical NDWI with Sentinel-1 VV dB backscatter to map high-confidence agreement.",
    },
]

HEAD_HTML = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600&display=swap" rel="stylesheet">
<script>
  (function() {
    const forceLight = () => {
      document.documentElement.classList.remove('dark');
      if (document.body) document.body.classList.remove('dark');
    };
    forceLight();
    const obs = new MutationObserver(forceLight);
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  })();
</script>
"""

CUSTOM_CSS = """
:root, .dark {
  color-scheme: light !important;
  --cohere-bg: #ffffff;
  --cohere-stone: #eeece7;
  --cohere-ink: #17171c;
  --cohere-green: #003c33;
  --cohere-hairline: #d9d9dd;
  --claude-cream: #faf9f5;
  --claude-card: #efe9de;
  --claude-coral: #cc785c;
  --claude-coral-active: #a9583e;
  --claude-hairline: #e6dfd8;
  --runway-black: #000000;
  --runway-border: #27272a;
  --runway-slate: #767d88;

  /* Force Gradio light-mode design tokens */
  --body-background-fill: #ffffff !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #faf9f5 !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #e5e7eb !important;
  --block-label-background-fill: #faf9f5 !important;
  --block-label-text-color: #3d3d3a !important;
  --block-title-text-color: #17171c !important;
  --body-text-color: #212121 !important;
  --body-text-color-subdued: #616161 !important;
  --input-background-fill: #ffffff !important;
  --input-border-color: #e6dfd8 !important;
  --border-color-primary: #e5e7eb !important;
  --button-secondary-background-fill: #ffffff !important;
  --button-secondary-text-color: #17171c !important;
  --button-secondary-border-color: #d9d9dd !important;
  --button-primary-background-fill: #17171c !important;
  --button-primary-background-fill-hover: #cc785c !important;
  --button-primary-text-color: #ffffff !important;
}

/* Edge-to-edge full-screen layout */
html, body {
  width: 100% !important;
  min-height: 100vh !important;
  margin: 0 !important;
  padding: 0 !important;
  background: #ffffff !important;
  overflow-x: hidden !important;
}

gradio-app,
.gradio-container,
.gradio-container > .main,
.gradio-container .wrap,
.gradio-container .contain {
  width: 100% !important;
  max-width: 100% !important;
  margin: 0 !important;
  background: #ffffff !important;
  color: #212121 !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
  min-height: 100vh !important;
  padding: 12px 28px 20px 28px !important;
  box-sizing: border-box !important;
}

footer { display: none !important; }

/* Persistent Top Navigation Bar */
#topbar-row {
  align-items: center !important;
  justify-content: space-between !important;
  border-bottom: 1px solid #e5e7eb;
  padding: 6px 0 14px 0 !important;
  margin-bottom: 16px !important;
  background: #ffffff !important;
}

.geointel-brand {
  display: flex;
  align-items: center;
  gap: 10px;
}

.geointel-wordmark {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  font-size: 23px;
  font-weight: 500;
  letter-spacing: -0.5px;
  color: var(--cohere-ink);
  line-height: 1;
}

#nav-buttons-group {
  display: flex !important;
  justify-content: flex-end !important;
  align-items: center !important;
}

#nav-buttons-group > .wrap,
#nav-buttons-group > div {
  display: flex !important;
  justify-content: flex-end !important;
  align-items: center !important;
  gap: 8px !important;
  flex-wrap: nowrap !important;
}

#nav-buttons-group .block,
#nav-buttons-group .gr-button-wrapper {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
}

.nav-btn,
.nav-btn > button,
button.nav-btn {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}

.nav-btn button,
button.nav-btn {
  background: #faf9f5 !important;
  color: #17171c !important;
  border: 1px solid #d6cec4 !important;
  border-radius: 32px !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 14px !important;
  font-weight: 500 !important;
  padding: 7px 18px !important;
  height: 38px !important;
  width: auto !important;
  box-shadow: none !important;
  transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}

.nav-btn button:hover,
button.nav-btn:hover {
  background: #efe9de !important;
  border-color: #bfb5a8 !important;
  color: #141413 !important;
}

.nav-btn-active button,
button.nav-btn-active {
  background: #003c33 !important;
  color: #ffffff !important;
  border: 1px solid #003c33 !important;
  border-radius: 32px !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 14px !important;
  font-weight: 500 !important;
  padding: 7px 18px !important;
  height: 38px !important;
  width: auto !important;
  box-shadow: none !important;
}

.nav-btn-active button:hover,
button.nav-btn-active:hover {
  background: #005246 !important;
  border-color: #005246 !important;
}

.icon-only-btn,
.icon-only-btn-active {
  flex: 0 0 38px !important;
  width: 38px !important;
  min-width: 38px !important;
}

.icon-only-btn button,
button.icon-only-btn {
  background: #efe9de !important;
  border: 1px solid #d6cec4 !important;
  border-radius: 9999px !important;
  width: 38px !important;
  height: 38px !important;
  min-width: 38px !important;
  max-width: 38px !important;
  padding: 0 !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  box-shadow: none !important;
}

.icon-only-btn button:hover,
button.icon-only-btn:hover {
  background: #f5e6df !important;
  border-color: #cc785c !important;
}

.icon-only-btn-active button,
button.icon-only-btn-active {
  background: #f5e6df !important;
  border: 1.5px solid #cc785c !important;
  border-radius: 9999px !important;
  width: 38px !important;
  height: 38px !important;
  min-width: 38px !important;
  max-width: 38px !important;
  padding: 0 !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  box-shadow: none !important;
}

.icon-only-btn button img,
button.icon-only-btn img,
.icon-only-btn-active button img,
button.icon-only-btn-active img {
  margin: 0 !important;
  width: 17px !important;
  height: 17px !important;
}

/* 70% Cohere Analytics Strip */
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 16px;
  width: 100%;
}

.kpi-card {
  background: #ffffff;
  border: 1px solid #e5e7eb;
  border-radius: 10px;
  padding: 14px 18px;
}

.kpi-card.stone {
  background: var(--cohere-stone);
  border-color: #e2dfd8;
}

.kpi-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  letter-spacing: 0.45px;
  text-transform: uppercase;
  color: #75758a;
  margin-bottom: 6px;
}

.kpi-value {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 21px;
  font-weight: 500;
  letter-spacing: -0.35px;
  color: var(--cohere-ink);
  line-height: 1.2;
}

.kpi-sub {
  font-size: 12px;
  color: #616161;
  margin-top: 4px;
}

.kpi-pill {
  display: inline-block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  padding: 2px 8px;
  border-radius: 999px;
  background: #edfce9;
  color: var(--cohere-green);
  border: 1px solid #c6ebd0;
}

/* Workspace Full-Height Split */
#workspace-split {
  gap: 16px !important;
  align-items: stretch !important;
  min-height: calc(100vh - 220px) !important;
}

/* 20% Claude AI Interaction Column */
#claude-panel {
  background: var(--claude-cream) !important;
  border: 1px solid var(--claude-hairline) !important;
  border-radius: 12px !important;
  padding: 18px !important;
  gap: 12px !important;
  display: flex !important;
  flex-direction: column !important;
}

#claude-panel .block {
  background: transparent !important;
  border-color: var(--claude-hairline) !important;
}

#upload-geotiff {
  background: #ffffff !important;
  border: 1px dashed #cfc6ba !important;
  border-radius: 10px !important;
}

#upload-geotiff .wrap,
#upload-geotiff .upload-container,
#upload-geotiff button {
  background: #ffffff !important;
  color: #3d3d3a !important;
}

#upload-geotiff label,
#upload-geotiff span[data-testid="block-info"] {
  background: #faf9f5 !important;
  color: #3d3d3a !important;
  border-color: var(--claude-hairline) !important;
}

#query-box textarea {
  background: #ffffff !important;
  border: 1px solid var(--claude-hairline) !important;
  border-radius: 8px !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 15px !important;
  color: #141413 !important;
  padding: 12px !important;
}

#query-box textarea::placeholder {
  color: #8e8b82 !important;
}

#query-box textarea:focus {
  border-color: var(--claude-coral) !important;
  box-shadow: 0 0 0 3px rgba(204, 120, 92, 0.16) !important;
}

#query-actions-row {
  align-items: center !important;
  gap: 10px !important;
}

#analyze-btn button,
button#analyze-btn {
  background: var(--claude-coral) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 32px !important;
  height: 40px !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 14px !important;
  font-weight: 500 !important;
  box-shadow: none !important;
  transition: background 0.15s ease;
}

#analyze-btn button:hover,
button#analyze-btn:hover {
  background: var(--claude-coral-active) !important;
}

.ai-answer-box {
  background: #ffffff;
  border: 1px solid var(--claude-hairline);
  border-left: 3px solid var(--claude-coral);
  border-radius: 10px;
  padding: 18px 20px;
  flex: 1;
}

.ai-answer-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  letter-spacing: 0.9px;
  text-transform: uppercase;
  color: var(--claude-coral);
  margin-bottom: 8px;
}

.ai-answer-text {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-size: 22px;
  font-weight: 500;
  line-height: 1.38;
  color: #141413;
}

.ai-answer-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 14px;
}

.metric-chip {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--claude-card);
  color: #252523;
}

.ai-warning {
  margin-top: 10px;
  font-size: 12px;
  color: #8a5a00;
  background: #fef9e7;
  border: 1px solid #f4e1a1;
  border-radius: 6px;
  padding: 6px 10px;
}

/* 10% Runway Satellite Imagery Presentation */
#runway-frame {
  background: var(--runway-black) !important;
  border: 1px solid var(--runway-border) !important;
  border-radius: 8px !important;
  padding: 16px !important;
  box-shadow: none !important;
  display: flex !important;
  flex-direction: column !important;
}

.runway-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 10px;
}

.runway-label {
  font-family: 'Inter', sans-serif;
  font-size: 11px;
  font-weight: 500;
  letter-spacing: 0.45px;
  text-transform: uppercase;
  color: var(--runway-slate);
}

#runway-image {
  background: #030303 !important;
  border: 1px solid #1a1a1a !important;
  border-radius: 8px !important;
  overflow: hidden !important;
  flex: 1 !important;
  height: calc(100vh - 280px) !important;
  min-height: 480px !important;
  width: 100% !important;
  padding: 0 !important;
}

#runway-image > div,
#runway-image .image-container,
#runway-image .image-frame,
#runway-image .wrap,
#runway-image .upload-container {
  width: 100% !important;
  height: 100% !important;
  max-height: 100% !important;
  max-width: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  background: #030303 !important;
}

#runway-image img {
  width: 100% !important;
  height: 100% !important;
  max-width: 100% !important;
  max-height: 100% !important;
  object-fit: contain !important;
  display: block !important;
}

/* Separate Examples & About Pages */
.page-hero {
  border-bottom: 1px solid #e5e7eb;
  padding-bottom: 16px;
  margin-bottom: 20px;
}

.page-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 32px;
  font-weight: 500;
  letter-spacing: -0.6px;
  color: var(--cohere-ink);
  margin: 0 0 6px 0;
}

.page-sub {
  font-size: 15px;
  color: #616161;
  margin: 0;
}

.example-card-html {
  background: var(--claude-cream);
  border: 1px solid var(--claude-hairline);
  border-radius: 12px;
  padding: 20px;
  height: 100%;
}

.example-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  letter-spacing: 0.5px;
  color: var(--cohere-green);
  background: #edfce9;
  border: 1px solid #c6ebd0;
  padding: 3px 9px;
  border-radius: 999px;
  display: inline-block;
  margin-bottom: 10px;
}

.example-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 20px;
  font-weight: 500;
  color: var(--cohere-ink);
  margin-bottom: 6px;
}

.example-query {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-size: 19px;
  color: #141413;
  background: #ffffff;
  border: 1px solid var(--claude-hairline);
  border-radius: 8px;
  padding: 10px 12px;
  margin: 10px 0;
}

.example-desc {
  font-size: 13px;
  color: #616161;
  line-height: 1.45;
}

.load-example-btn button,
button.load-example-btn {
  background: var(--cohere-green) !important;
  color: #ffffff !important;
  border: 1px solid var(--cohere-green) !important;
  border-radius: 32px !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  height: 38px !important;
  box-shadow: none !important;
  transition: background 0.15s ease, border-color 0.15s ease;
}

.load-example-btn button:hover,
button.load-example-btn:hover {
  background: var(--claude-coral) !important;
  border-color: var(--claude-coral) !important;
}

.about-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  margin: 16px 0 24px 0;
}

.about-card {
  background: var(--claude-cream);
  border: 1px solid var(--claude-hairline);
  border-radius: 12px;
  padding: 22px;
}

.about-card.dark {
  background: var(--cohere-green);
  border-color: var(--cohere-green);
  color: #ffffff;
}

.about-card h3 {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 18px;
  font-weight: 500;
  margin: 0 0 8px 0;
}

.about-card p {
  font-size: 14px;
  line-height: 1.55;
  margin: 0;
  opacity: 0.92;
}

@media (max-width: 900px) {
  .gradio-container { padding: 12px 14px !important; }
  .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .about-grid { grid-template-columns: 1fr; }
  #runway-image { min-height: 360px !important; }
}
"""


def _ensure_samples() -> None:
    expected = [
        SAMPLE_DIR / "single_scene.tif",
        SAMPLE_DIR / "sentinel2_t1.tif",
        SAMPLE_DIR / "sentinel2_t2.tif",
        SAMPLE_DIR / "sentinel1_sar.tif",
    ]
    if not all(p.is_file() for p in expected):
        generate_all(SAMPLE_DIR)


def _render_kpi_strip(
    task: str = "READY",
    confidence: str = "—",
    modalities: str = "AWAITING INPUT",
    key_metric_label: str = "STATUS",
    key_metric_val: str = "STANDBY",
    sub_note: str = "Upload 1 or 2 GeoTIFFs",
) -> str:
    return f"""
    <div class="kpi-strip">
      <div class="kpi-card">
        <div class="kpi-label">Task Routed</div>
        <div class="kpi-value">{html.escape(task)}</div>
        <div class="kpi-sub"><span class="kpi-pill">Registry Verified</span></div>
      </div>
      <div class="kpi-card stone">
        <div class="kpi-label">Confidence</div>
        <div class="kpi-value">{html.escape(confidence)}</div>
        <div class="kpi-sub">Grounded output score</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Sensor Modalities</div>
        <div class="kpi-value">{html.escape(modalities)}</div>
        <div class="kpi-sub">{html.escape(sub_note)}</div>
      </div>
      <div class="kpi-card stone">
        <div class="kpi-label">{html.escape(key_metric_label)}</div>
        <div class="kpi-value">{html.escape(key_metric_val)}</div>
        <div class="kpi-sub">Pixel-level telemetry</div>
      </div>
    </div>
    """


def _render_ai_card(
    answer_text: str,
    tag: str = "AI INSIGHT",
    chips: list[str] | None = None,
    warnings: list[str] | None = None,
) -> str:
    chip_html = ""
    if chips:
        chip_html = '<div class="ai-answer-meta">' + "".join(
            f'<span class="metric-chip">{html.escape(c)}</span>' for c in chips
        ) + "</div>"

    warn_html = ""
    if warnings:
        warn_html = f'<div class="ai-warning">{html.escape("; ".join(warnings))}</div>'

    return f"""
    <div class="ai-answer-box">
      <div class="ai-answer-tag">{html.escape(tag)}</div>
      <div class="ai-answer-text">{html.escape(answer_text)}</div>
      {chip_html}
      {warn_html}
    </div>
    """


def _extract_kpis(result: dict[str, Any] | None, trace: dict[str, Any]) -> tuple[str, list[str]]:
    """Build Cohere KPI strip HTML and metadata chips without exposing an execution trace."""
    task = str(trace.get("task", trace.get("status", "unsupported"))).upper()
    mods = " · ".join(m.upper() for m in trace.get("modalities", [])) or "NONE"
    latency = trace.get("latency_s")
    lat_note = f"Processed in {latency:.2f}s" if isinstance(latency, (int, float)) else "Validated"

    if result is None:
        return (
            _render_kpi_strip(
                task="REJECTED" if trace.get("status") == "rejected" else "UNSUPPORTED",
                confidence="0%",
                modalities=mods,
                key_metric_label="CHECK",
                key_metric_val="INPUT MISMATCH",
                sub_note="See message below",
            ),
            [],
        )

    conf = result.get("confidence")
    conf_str = f"{int(round(conf * 100))}%" if isinstance(conf, (int, float)) else "N/A"
    meta = result.get("metadata", {})
    chips: list[str] = []
    metric_label = "PRIMARY METRIC"
    metric_val = f"{latency:.2f}s" if isinstance(latency, (int, float)) else "OK"

    if "delta_pct" in meta:
        metric_label = f"{meta.get('target', 'area').upper()} DELTA"
        metric_val = f"{meta['delta_pct']:+.1f}%"
        chips = [
            f"t1: {meta.get('area_t1_px', 0)} px",
            f"t2: {meta.get('area_t2_px', 0)} px",
            f"+{meta.get('gained_px', 0)} / -{meta.get('lost_px', 0)} px",
        ]
    elif "agreement_pct" in meta:
        metric_label = "SENSOR AGREEMENT"
        metric_val = f"{meta['agreement_pct']}%"
        chips = [
            f"Target: {meta.get('target', 'water')}",
            f"High-conf: {meta.get('high_confidence_px', 0)} px",
            f"Coverage: {meta.get('coverage_pct', 0)}%",
        ]
    elif "water_pct" in meta:
        metric_label = "VEGETATION / BUILT"
        metric_val = f"{meta.get('veg_pct', 0)}% / {meta.get('built_pct', 0)}%"
        chips = [
            f"Water: {meta.get('water_pct', 0)}%",
            f"Vegetation: {meta.get('veg_pct', 0)}%",
            f"Built-up: {meta.get('built_pct', 0)}%",
        ]

    kpi_html = _render_kpi_strip(
        task=task,
        confidence=conf_str,
        modalities=mods,
        key_metric_label=metric_label,
        key_metric_val=metric_val,
        sub_note=lat_note,
    )
    return kpi_html, chips


def infer(files: list[Any] | None, query: str) -> tuple[str, str, Any]:
    """Validate GeoTIFF inputs, route via the controller, and return dashboard outputs."""
    try:
        paths = [f if isinstance(f, str) else f.name for f in (files or [])]
        ok, reasons, infos = validate(paths)
        modalities = infer_modalities(infos) if infos else []
        warnings = [w for info in infos for w in info.get("warnings", [])]

        result, trace = run(
            query=query,
            images=paths,
            modalities=modalities,
            validator_ok=ok,
            reasons=reasons,
            warnings=warnings,
        )

        kpi_html, chips = _extract_kpis(result, trace)
        if result is None:
            err_msg = "; ".join(trace.get("reasons", ["Unable to process input."]))
            ai_html = _render_ai_card(err_msg, tag="VALIDATION NOTICE", warnings=warnings)
            return kpi_html, ai_html, None

        ai_html = _render_ai_card(
            result["text"],
            tag=f"AI INSIGHT · {trace.get('task', 'analysis').upper()}",
            chips=chips,
            warnings=warnings,
        )
        return kpi_html, ai_html, result.get("evidence_image")
    except Exception as exc:
        kpi_html = _render_kpi_strip(task="ERROR", confidence="0%", key_metric_val="FAILED")
        ai_html = _render_ai_card(f"Unexpected error: {exc}", tag="SYSTEM NOTICE")
        return kpi_html, ai_html, None


def _example_card_html(ex: dict[str, Any]) -> str:
    return f"""
    <div class="example-card-html">
      <div class="example-tag">{html.escape(ex['tag'])}</div>
      <div class="example-title">{html.escape(ex['title'])}</div>
      <div class="example-query">"{html.escape(ex['query'])}"</div>
      <div class="example-desc">{html.escape(ex['summary'])}</div>
    </div>
    """


def _about_page_html() -> str:
    return """
    <div class="page-hero">
      <h1 class="page-title">About GeoIntel AI</h1>
      <p class="page-sub">An agentic vision-language analytics platform for multispectral optical and SAR satellite imagery.</p>
    </div>

    <div class="about-grid">
      <div class="about-card">
        <h3>Single-Image VQA &amp; Captioning</h3>
        <p>Converts 16-bit multispectral GeoTIFFs into stretched RGB previews and answers land-cover questions using Hugging Face VLMs (or deterministic NDWI/NDBI/NDVI spectral analysis on CPU).</p>
      </div>
      <div class="about-card dark">
        <h3>Bi-Temporal Change Intelligence</h3>
        <p>Compares co-registered Sentinel-2 scenes across two dates, applies morphological speckle cleanup, quantifies pixel gain/loss percentages, and renders high-contrast change maps.</p>
      </div>
      <div class="about-card dark">
        <h3>Optical + SAR Cross-Sensor Fusion</h3>
        <p>Pairs Sentinel-2 spectral indices with Sentinel-1 VV radar backscatter (in dB) to surface high-confidence agreement regions even under cloud interference, alongside a two-branch ResNet-18 FusionNet.</p>
      </div>
      <div class="about-card">
        <h3>Geospatial Input Guardrails</h3>
        <p>Every upload passes through a rasterio-backed validator enforcing format, dimensions, CRS alignment, and modality matching via an explicit tool registry.</p>
      </div>
    </div>

    <div class="about-card" style="margin-bottom: 16px;">
      <h3>Remote-Sensing Adaptation &amp; Open Benchmarks</h3>
      <p>Inspired by ISRO Problem Statement SIH26167 (Smart India Hackathon 2026 catalogue). Training and evaluation scripts support BigEarthNet (19-class multi-label Sentinel-1/2), RSVQA, VRSBench, and CDVQA.</p>
    </div>
    """


def build_demo() -> gr.Blocks:
    """Construct the full-screen multi-page GeoIntel AI Gradio interface."""
    _ensure_samples()

    brand_html = """
    <div class="geointel-brand">
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <circle cx="12" cy="12" r="9.5" stroke="#17171c" stroke-width="1.6"/>
        <path d="M12 2.5v19M2.5 12h19" stroke="#cc785c" stroke-width="1.5"/>
        <circle cx="12" cy="12" r="3.2" fill="#17171c"/>
      </svg>
      <span class="geointel-wordmark">GeoIntel AI</span>
    </div>
    """

    default_kpi = _render_kpi_strip()
    default_ai = _render_ai_card(
        "Upload one or two GeoTIFF files and ask a question, or click the examples icon to load a preset satellite scenario.",
        tag="READY",
    )

    with gr.Blocks(title="GeoIntel AI", fill_width=True, fill_height=True) as demo:
        # --- Persistent Top Navigation Bar ---
        with gr.Row(elem_id="topbar-row"):
            with gr.Column(scale=1, min_width=180):
                gr.HTML(brand_html)
            with gr.Column(scale=0, elem_id="nav-buttons-group"):
                with gr.Row():
                    nav_workspace = gr.Button(
                        "Workspace",
                        elem_classes=["nav-btn-active"],
                        size="sm",
                        scale=0,
                        min_width=110,
                    )
                    nav_examples_icon = gr.Button(
                        "",
                        icon=ICON_EXAMPLES,
                        elem_classes=["icon-only-btn"],
                        size="sm",
                        scale=0,
                        min_width=38,
                    )
                    nav_about = gr.Button(
                        "About",
                        elem_classes=["nav-btn"],
                        size="sm",
                        scale=0,
                        min_width=90,
                    )

        # --- PAGE 1: WORKSPACE (Full-screen 70% Cohere + 20% Claude + 10% Runway) ---
        with gr.Column(visible=True) as page_workspace:
            kpi_strip = gr.HTML(default_kpi)

            with gr.Row(elem_id="workspace-split", equal_height=True):
                # 20% Claude AI Interaction Column
                with gr.Column(scale=5, elem_id="claude-panel"):
                    files = gr.File(
                        file_count="multiple",
                        type="filepath",
                        file_types=[".tif", ".tiff"],
                        label="Satellite GeoTIFFs (1 or 2 files)",
                        height=135,
                        elem_id="upload-geotiff",
                    )
                    query = gr.Textbox(
                        show_label=False,
                        placeholder="Ask about land cover, bi-temporal change, or optical + SAR fusion...",
                        lines=2,
                        elem_id="query-box",
                    )
                    with gr.Row(elem_id="query-actions-row"):
                        quick_examples_icon = gr.Button(
                            "",
                            icon=ICON_EXAMPLES,
                            elem_classes=["icon-only-btn"],
                            size="sm",
                            min_width=38,
                            scale=0,
                        )
                        run_btn = gr.Button(
                            "Analyze Imagery",
                            variant="primary",
                            elem_id="analyze-btn",
                            scale=1,
                        )
                    ai_output = gr.HTML(default_ai)

                # 10% Runway Satellite Imagery Presentation
                with gr.Column(scale=7, elem_id="runway-frame"):
                    gr.HTML(
                        '<div class="runway-header">'
                        '<span class="runway-label">Satellite Imagery · Visual Evidence</span>'
                        '<span class="runway-label">GeoTIFF RGB + Overlay</span>'
                        "</div>"
                    )
                    evidence = gr.Image(
                        show_label=False,
                        type="pil",
                        buttons=["fullscreen", "download"],
                        elem_id="runway-image",
                    )

        # --- PAGE 2: SEPARATE EXAMPLES PAGE ---
        with gr.Column(visible=False) as page_examples:
            gr.HTML(
                '<div class="page-hero">'
                '<h1 class="page-title">Satellite Analysis Examples</h1>'
                '<p class="page-sub">Select a preset GeoTIFF scenario to load into the Workspace and inspect results immediately.</p>'
                "</div>"
            )
            with gr.Row():
                with gr.Column():
                    gr.HTML(_example_card_html(EXAMPLES_DATA[0]))
                    ex_btn_0 = gr.Button("Load & Run Scenario", elem_classes=["load-example-btn"])
                with gr.Column():
                    gr.HTML(_example_card_html(EXAMPLES_DATA[1]))
                    ex_btn_1 = gr.Button("Load & Run Scenario", elem_classes=["load-example-btn"])
            with gr.Row():
                with gr.Column():
                    gr.HTML(_example_card_html(EXAMPLES_DATA[2]))
                    ex_btn_2 = gr.Button("Load & Run Scenario", elem_classes=["load-example-btn"])
                with gr.Column():
                    gr.HTML(_example_card_html(EXAMPLES_DATA[3]))
                    ex_btn_3 = gr.Button("Load & Run Scenario", elem_classes=["load-example-btn"])

        # --- PAGE 3: SEPARATE ABOUT PAGE ---
        with gr.Column(visible=False) as page_about:
            gr.HTML(_about_page_html())

        # --- Navigation & Interaction Wiring ---
        def _switch_page(target: str):
            ws = target == "workspace"
            ex = target == "examples"
            ab = target == "about"
            return (
                gr.update(visible=ws),
                gr.update(visible=ex),
                gr.update(visible=ab),
                gr.update(elem_classes=["nav-btn-active" if ws else "nav-btn"]),
                gr.update(elem_classes=["icon-only-btn-active" if ex else "icon-only-btn"]),
                gr.update(elem_classes=["nav-btn-active" if ab else "nav-btn"]),
            )

        nav_outputs = [
            page_workspace,
            page_examples,
            page_about,
            nav_workspace,
            nav_examples_icon,
            nav_about,
        ]
        nav_workspace.click(lambda: _switch_page("workspace"), outputs=nav_outputs)
        nav_examples_icon.click(lambda: _switch_page("examples"), outputs=nav_outputs)
        quick_examples_icon.click(lambda: _switch_page("examples"), outputs=nav_outputs)
        nav_about.click(lambda: _switch_page("about"), outputs=nav_outputs)

        run_btn.click(
            fn=infer,
            inputs=[files, query],
            outputs=[kpi_strip, ai_output, evidence],
        )

        def _make_example_loader(ex: dict[str, Any]):
            def _load():
                kpi_html, ai_html, img = infer(ex["files"], ex["query"])
                ws_vis, ex_vis, ab_vis, nw, ne, na = _switch_page("workspace")
                return ex["files"], ex["query"], kpi_html, ai_html, img, ws_vis, ex_vis, ab_vis, nw, ne, na

            return _load

        load_outputs = [
            files,
            query,
            kpi_strip,
            ai_output,
            evidence,
            page_workspace,
            page_examples,
            page_about,
            nav_workspace,
            nav_examples_icon,
            nav_about,
        ]
        ex_btn_0.click(_make_example_loader(EXAMPLES_DATA[0]), outputs=load_outputs)
        ex_btn_1.click(_make_example_loader(EXAMPLES_DATA[1]), outputs=load_outputs)
        ex_btn_2.click(_make_example_loader(EXAMPLES_DATA[2]), outputs=load_outputs)
        ex_btn_3.click(_make_example_loader(EXAMPLES_DATA[3]), outputs=load_outputs)

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(theme=gr.themes.Base(), css=CUSTOM_CSS, head=HEAD_HTML)
