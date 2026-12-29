"""Warm editorial visual identity for TRACE.

Palette: soft cream canvas, warm ivory cards, burnt orange and rich amber accents,
deep espresso ink, Fraunces display serif + Plus Jakarta Sans + IBM Plex Mono.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

CREAM = "#FBF6EE"
SAND = "#F4E9DA"
SURFACE = "#FFFFFF"
SURFACE_WARM = "#FDF9F3"
BORDER = "#E7D9C6"
BORDER_STRONG = "#D6C2A8"

INK = "#231914"
MUTED = "#6B594D"
DIM = "#968274"

BURNT = "#C45418"
BURNT_DARK = "#A3410E"
AMBER = "#DF862A"
AMBER_SOFT = "rgba(223, 134, 42, 0.14)"
BURNT_SOFT = "rgba(196, 84, 24, 0.10)"

SAGE = "#3F7D58"
RED = "#B9382C"
SLATE_BLUE = "#3B7197"

# Compatibility aliases used by charts & views
BG = CREAM
TEXT = INK
TEAL = BURNT
CYAN = AMBER
GREEN = SAGE

CLASS_HEX = {
    "person": "#D97724",
    "car": "#3B7197",
    "bicycle": "#3F7D58",
    "motorcycle": "#C45418",
    "bus": "#8B5E83",
    "truck": "#7A6A58",
}

SERIES = ["#C45418", "#DF862A", "#3F7D58", "#3B7197", "#8B5E83", "#A44A3F", "#B5832E", "#6B594D"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea, select {{
  font-family: 'Plus Jakarta Sans', -apple-system, 'Segoe UI', sans-serif !important;
  color: {INK};
}}
.stApp {{
  background-color: {CREAM};
}}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="collapsedControl"] {{ display: none !important; }}
section[data-testid="stSidebar"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0.5rem; }}

.block-container {{
  padding-top: 1.4rem;
  padding-bottom: 4rem;
  padding-left: 2.6rem;
  padding-right: 2.6rem;
  max-width: 1380px;
}}

/* Typography */
h1, h2, h3 {{
  font-family: 'Fraunces', Georgia, serif !important;
  color: {INK};
  letter-spacing: -0.02em;
  font-weight: 600;
}}
p, li, label, .stMarkdown {{ color: {INK}; }}
code {{
  font-family: 'IBM Plex Mono', monospace !important;
  color: {BURNT_DARK};
  background: {SAND};
  border: 1px solid {BORDER};
  padding: 0.08rem 0.35rem;
  border-radius: 5px;
  font-size: 0.84em;
}}

/* Top editorial masthead */
.ed-nav-wrap {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding-bottom: 1rem;
  margin-bottom: 0.75rem;
  border-bottom: 1px solid {BORDER};
}}
.ed-brand {{
  display: flex;
  align-items: center;
  gap: 0.7rem;
}}
.ed-mark {{
  width: 34px;
  height: 34px;
  border-radius: 10px;
  background: linear-gradient(135deg, {BURNT} 0%, {AMBER} 100%);
  display: grid;
  place-items: center;
  box-shadow: 0 3px 10px rgba(196, 84, 24, 0.22);
}}
.ed-mark svg {{ width: 18px; height: 18px; }}
.ed-wordmark {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-weight: 700;
  font-size: 1.32rem;
  letter-spacing: 0.04em;
  color: {INK};
  line-height: 1;
}}
.ed-tagline {{
  font-size: 0.75rem;
  color: {MUTED};
  margin-top: 2px;
}}

/* Warm editorial hero banner (used sparingly & intentionally) */
.ed-hero {{
  background: linear-gradient(122deg, #AE4412 0%, #CC5E1A 52%, #E39236 100%);
  border-radius: 18px;
  padding: 2rem 2.3rem;
  margin-bottom: 1.8rem;
  color: #FFFBF5;
  box-shadow: 0 12px 32px rgba(174, 68, 18, 0.16);
}}
.ed-hero-kicker {{
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: rgba(255, 250, 242, 0.85);
  margin-bottom: 0.45rem;
}}
.ed-hero-title {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-size: 2.05rem;
  font-weight: 600;
  line-height: 1.15;
  color: #FFFFFF;
  margin: 0 0 0.5rem 0;
  letter-spacing: -0.02em;
}}
.ed-hero-sub {{
  font-size: 0.96rem;
  color: rgba(255, 248, 238, 0.92);
  max-width: 680px;
  line-height: 1.55;
  margin: 0;
}}

/* Clean page header (when no hero banner) */
.ed-header {{
  margin: 0.4rem 0 1.6rem 0;
  padding-bottom: 1rem;
  border-bottom: 1px solid {BORDER};
}}
.ed-kicker {{
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.7rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: {BURNT};
  margin-bottom: 0.25rem;
}}
.ed-title {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-size: 1.85rem;
  font-weight: 600;
  color: {INK};
  margin: 0;
  letter-spacing: -0.02em;
}}
.ed-sub {{
  font-size: 0.92rem;
  color: {MUTED};
  margin-top: 0.35rem;
  max-width: 720px;
  line-height: 1.5;
}}

/* Section label */
.ed-label {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  margin: 0.2rem 0 0.7rem 0;
  padding-bottom: 0.35rem;
  border-bottom: 1px solid {BORDER};
}}
.ed-label-main {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-size: 1.05rem;
  font-weight: 600;
  color: {INK};
}}
.ed-label-sub {{
  font-size: 0.78rem;
  color: {MUTED};
}}

/* Editorial telemetry strip */
.ed-strip {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 14px;
  overflow: hidden;
  margin: 1rem 0 1.5rem 0;
  box-shadow: 0 4px 16px rgba(120, 62, 18, 0.04);
}}
.ed-cell {{
  padding: 1rem 1.15rem;
  border-right: 1px solid {BORDER};
}}
.ed-cell:last-child {{ border-right: none; }}
.ed-cell-k {{
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.67rem;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: {MUTED};
}}
.ed-cell-v {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-size: 1.65rem;
  font-weight: 600;
  color: {INK};
  margin-top: 0.2rem;
  font-variant-numeric: tabular-nums;
  line-height: 1.15;
}}
.ed-cell-v.accent {{ color: {BURNT}; }}
.ed-cell-u {{
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: 0.82rem;
  font-weight: 500;
  color: {MUTED};
  margin-left: 0.22rem;
}}
.ed-cell-h {{
  font-size: 0.74rem;
  color: {DIM};
  margin-top: 0.18rem;
}}

/* Inline metadata strip */
.ed-meta {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem 1.25rem;
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.74rem;
  color: {MUTED};
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 10px;
  padding: 0.55rem 0.95rem;
  margin-bottom: 1rem;
}}
.ed-meta span b {{ color: {INK}; font-weight: 600; }}

/* Status indicator */
.ed-status {{
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.74rem;
  color: {MUTED};
  background: {SURFACE};
  border: 1px solid {BORDER};
  padding: 0.3rem 0.7rem;
  border-radius: 999px;
}}
.ed-dot {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}}
.ed-dot.ok {{ background: {SAGE}; }}
.ed-dot.bad {{ background: {RED}; }}
.ed-dot.run {{ background: {BURNT}; }}

.ed-empty {{
  border: 1.5px dashed {BORDER_STRONG};
  border-radius: 14px;
  padding: 2.8rem 1.8rem;
  text-align: center;
  background: {SURFACE_WARM};
}}
.ed-empty-t {{
  font-family: 'Fraunces', Georgia, serif !important;
  color: {INK};
  font-weight: 600;
  font-size: 1.1rem;
  margin-bottom: 0.35rem;
}}
.ed-empty-s {{
  color: {MUTED};
  font-size: 0.88rem;
  max-width: 500px;
  margin: 0 auto;
  line-height: 1.55;
}}

.ed-note {{
  font-size: 0.82rem;
  color: {MUTED};
  border-left: 3px solid {AMBER};
  background: {SURFACE_WARM};
  padding: 0.55rem 0.9rem;
  border-radius: 0 8px 8px 0;
  margin: 0.75rem 0 1rem 0;
}}

.ed-alert {{
  font-size: 0.85rem;
  color: #7F1D1D;
  border-left: 3px solid {RED};
  background: #FEF2F2;
  padding: 0.65rem 1rem;
  border-radius: 0 10px 10px 0;
  margin: 0.75rem 0 1rem 0;
}}

/* Buttons — warm editorial pill/rounded buttons */
.stButton > button, .stDownloadButton > button {{
  border-radius: 10px;
  border: 1px solid {BORDER_STRONG};
  background-color: {SURFACE};
  color: {INK};
  font-weight: 600;
  font-size: 0.86rem;
  padding: 0.52rem 1.05rem;
  box-shadow: 0 1px 2px rgba(60, 30, 10, 0.04);
  transition: all 0.14s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color: {BURNT};
  background-color: {SURFACE_WARM};
  color: {BURNT_DARK};
}}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
  background-color: {BURNT};
  border: 1px solid {BURNT};
  color: #FFFFFF;
  box-shadow: 0 4px 12px rgba(196, 84, 24, 0.22);
}}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{
  background-color: {BURNT_DARK};
  border-color: {BURNT_DARK};
  color: #FFFFFF;
}}

/* Top nav button polish (secondary active vs passive) */
div[data-testid="stVerticalBlockBorderWrapper"] {{
  border-color: {BORDER} !important;
  background: {SURFACE};
  border-radius: 14px !important;
  box-shadow: 0 4px 16px rgba(120, 62, 18, 0.04);
}}
[data-testid="stFileUploaderDropzone"] {{
  background: {SURFACE_WARM};
  border: 1.5px dashed {BORDER_STRONG};
  border-radius: 12px;
  padding: 1rem;
}}
.stTabs [data-baseweb="tab-list"] {{
  gap: 0.4rem;
  border-bottom: 1px solid {BORDER};
}}
.stTabs [data-baseweb="tab"] {{
  height: 2.5rem;
  padding: 0 1rem;
  color: {MUTED};
  font-size: 0.88rem;
  font-weight: 500;
  background: transparent;
}}
.stTabs [aria-selected="true"] {{
  color: {BURNT_DARK} !important;
  background: {BURNT_SOFT};
  border-radius: 8px 8px 0 0;
  font-weight: 600;
}}
.stTabs [data-baseweb="tab-highlight"] {{
  background-color: {BURNT};
}}
div[data-testid="stExpander"] details {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 12px;
}}
.stProgress > div > div > div > div {{
  background: linear-gradient(90deg, {BURNT}, {AMBER});
}}
[data-testid="stDataFrame"] {{
  border: 1px solid {BORDER};
  border-radius: 12px;
  overflow: hidden;
  background: {SURFACE};
}}
[data-testid="stImage"] img, video {{
  border-radius: 12px;
  border: 1px solid {BORDER};
  background: #1B1410;
  box-shadow: 0 6px 24px rgba(70, 38, 16, 0.08);
}}
video {{
  max-height: 66vh;
  object-fit: contain;
}}
</style>
"""

LOGO_SVG = """<svg viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round">
<path d="M4 9V5h4M20 9V5h-4M4 15v4h4M20 15v4h-4"/>
<circle cx="12" cy="12" r="2.4" fill="#FFF7ED"/>
</svg>"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    template = go.layout.Template()
    template.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=SURFACE,
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color=MUTED, size=12),
        colorway=SERIES,
        margin=dict(l=14, r=14, t=34, b=14),
        xaxis=dict(gridcolor="#EFE5D8", zerolinecolor=BORDER, linecolor=BORDER, tickcolor=BORDER),
        yaxis=dict(gridcolor="#EFE5D8", zerolinecolor=BORDER, linecolor=BORDER, tickcolor=BORDER),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12, x=0, font=dict(color=INK)),
        hoverlabel=dict(bgcolor=INK, bordercolor=BURNT, font=dict(color="#FFFBF5")),
        title=dict(font=dict(family="Fraunces, Georgia, serif", color=INK, size=14)),
    )
    pio.templates["trace"] = template
    pio.templates.default = "trace"


def esc(value) -> str:
    return html.escape(str(value))


def brand() -> str:
    return (
        f'<div class="ed-brand"><div class="ed-mark">{LOGO_SVG}</div>'
        '<div><div class="ed-wordmark">TRACE</div>'
        '<div class="ed-tagline">Spatial Vision &amp; Live Tracking</div></div></div>'
    )


def hero_banner(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="ed-hero">'
        f'<div class="ed-hero-kicker">{esc(kicker)}</div>'
        f'<div class="ed-hero-title">{esc(title)}</div>'
        f'<p class="ed-hero-sub">{esc(subtitle)}</p>'
        '</div>',
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = "", kicker: str = "") -> None:
    k_html = f'<div class="ed-kicker">{esc(kicker)}</div>' if kicker else ""
    sub_html = f'<div class="ed-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="ed-header">{k_html}<h1 class="ed-title">{esc(title)}</h1>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def panel_label(title: str, subtitle: str = "") -> None:
    sub_html = f'<span class="ed-label-sub">{esc(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f'<div class="ed-label"><span class="ed-label-main">{esc(title)}</span>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def metric_strip(cells: list[tuple[str, str, str, str, bool]]) -> None:
    parts = []
    for label, value, unit, hint, highlight in cells:
        cls = "ed-cell-v accent" if highlight else "ed-cell-v"
        u_html = f'<span class="ed-cell-u">{esc(unit)}</span>' if unit else ""
        h_html = f'<div class="ed-cell-h">{esc(hint)}</div>' if hint else ""
        parts.append(
            f'<div class="ed-cell"><div class="ed-cell-k">{esc(label)}</div>'
            f'<div class="{cls}">{esc(value)}{u_html}</div>{h_html}</div>'
        )
    st.markdown(f'<div class="ed-strip">{"".join(parts)}</div>', unsafe_allow_html=True)


def meta_bar(items: list[tuple[str, str]]) -> None:
    body = "".join(f"<span>{esc(k)}: <b>{esc(v)}</b></span>" for k, v in items)
    st.markdown(f'<div class="ed-meta">{body}</div>', unsafe_allow_html=True)


def empty_state(title: str, text: str) -> None:
    st.markdown(
        f'<div class="ed-empty"><div class="ed-empty-t">{esc(title)}</div>'
        f'<div class="ed-empty-s">{esc(text)}</div></div>',
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    st.markdown(f'<div class="ed-note">{esc(text)}</div>', unsafe_allow_html=True)


def alert_box(text: str) -> None:
    st.markdown(f'<div class="ed-alert">{esc(text)}</div>', unsafe_allow_html=True)


def status_line(ok: bool, text: str, running: bool = False) -> str:
    cls = "run" if running else ("ok" if ok else "bad")
    return f'<span class="ed-status"><span class="ed-dot {cls}"></span>{esc(text)}</span>'
