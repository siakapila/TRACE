"""Computer-vision control-room theme for TRACE.

Flat matte charcoal/navy surfaces, crisp hairline borders, restrained teal/cyan
accents and tabular monospace telemetry. No glows, no decorative gradients.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BG = "#0B1117"
SIDEBAR_BG = "#0D141C"
SURFACE = "#111821"
SURFACE_ALT = "#16202C"
BORDER = "#1F2B38"
BORDER_STRONG = "#2E3F52"
TEXT = "#E5ECF4"
MUTED = "#8B9BB0"
DIM = "#5C6D82"

TEAL = "#14B8A6"
TEAL_DARK = "#0D9488"
TEAL_TINT = "rgba(20, 184, 166, 0.10)"
CYAN = "#22D3EE"
GREEN = "#10B981"
AMBER = "#F59E0B"
RED = "#EF4444"

# Matches annotator class colours in hex
CLASS_HEX = {
    "person": "#20D4C3",
    "car": "#F5B937",
    "bicycle": "#4BD47D",
    "motorcycle": "#F87D55",
    "bus": "#B491EB",
    "truck": "#50A8F0",
}

SERIES = ["#14B8A6", "#22D3EE", "#F59E0B", "#10B981", "#A78BFA", "#F87171", "#38BDF8", "#94A3B8"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea, select {{
  font-family: 'IBM Plex Sans', -apple-system, 'Segoe UI', sans-serif !important;
}}
.stApp {{
  background-color: {BG};
}}
#MainMenu, footer, [data-testid="stDecoration"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 2.2rem; }}
.block-container {{
  padding-top: 1.25rem;
  padding-bottom: 2.5rem;
  max-width: 1460px;
}}

/* Sidebar */
section[data-testid="stSidebar"] {{
  background-color: {SIDEBAR_BG};
  border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] .block-container {{
  padding-top: 1.1rem;
  padding-left: 1rem;
  padding-right: 1rem;
}}

/* Typography */
h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.015em; font-weight: 600; }}
p, li, label, .stMarkdown {{ color: {TEXT}; }}
code {{
  font-family: 'IBM Plex Mono', monospace !important;
  color: {CYAN};
  background: {SURFACE};
  border: 1px solid {BORDER};
  padding: 0.08rem 0.3rem;
  border-radius: 4px;
}}

/* Brand mark */
.tr-brand {{
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding-bottom: 0.9rem;
  margin-bottom: 0.9rem;
  border-bottom: 1px solid {BORDER};
}}
.tr-mark {{
  width: 32px;
  height: 32px;
  border-radius: 6px;
  background: {SURFACE_ALT};
  border: 1px solid {BORDER_STRONG};
  display: grid;
  place-items: center;
}}
.tr-mark svg {{ width: 18px; height: 18px; }}
.tr-wordmark {{
  font-family: 'IBM Plex Mono', monospace !important;
  font-weight: 600;
  font-size: 1rem;
  letter-spacing: 0.18em;
  color: {TEXT};
  line-height: 1.1;
}}
.tr-tagline {{
  font-size: 0.72rem;
  color: {MUTED};
  margin-top: 2px;
}}

/* Page header — restrained, technical */
.tr-header {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  padding-bottom: 0.75rem;
  margin-bottom: 1.15rem;
  border-bottom: 1px solid {BORDER};
}}
.tr-title {{
  font-size: 1.35rem;
  font-weight: 600;
  color: {TEXT};
  margin: 0;
  letter-spacing: -0.015em;
}}
.tr-sub {{
  font-size: 0.85rem;
  color: {MUTED};
  margin-top: 0.2rem;
}}

/* Section label */
.tr-label {{
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: {MUTED};
  margin: 0 0 0.5rem 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
}}
.tr-label-sub {{
  font-family: 'IBM Plex Sans', sans-serif !important;
  text-transform: none;
  letter-spacing: 0;
  font-weight: 400;
  font-size: 0.78rem;
  color: {DIM};
}}

/* Flat hairline telemetry strip */
.tr-strip {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  border: 1px solid {BORDER};
  border-radius: 8px;
  background: {SURFACE};
  overflow: hidden;
  margin: 0.75rem 0 1.1rem 0;
}}
.tr-cell {{
  padding: 0.75rem 0.95rem;
  border-right: 1px solid {BORDER};
}}
.tr-cell:last-child {{ border-right: none; }}
.tr-cell-k {{
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.67rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: {MUTED};
}}
.tr-cell-v {{
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 1.35rem;
  font-weight: 600;
  color: {TEXT};
  margin-top: 0.18rem;
  font-variant-numeric: tabular-nums;
}}
.tr-cell-v.accent {{ color: {TEAL}; }}
.tr-cell-u {{
  font-size: 0.78rem;
  font-weight: 400;
  color: {MUTED};
  margin-left: 0.2rem;
}}
.tr-cell-h {{
  font-size: 0.73rem;
  color: {DIM};
  margin-top: 0.12rem;
}}

/* Inline metadata bar */
.tr-meta {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem 1.1rem;
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.75rem;
  color: {MUTED};
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 6px;
  padding: 0.45rem 0.8rem;
  margin-bottom: 0.75rem;
}}
.tr-meta span b {{
  color: {TEXT};
  font-weight: 500;
}}

/* Status dot & badges — flat, zero glow */
.tr-status {{
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.75rem;
  color: {TEXT};
}}
.tr-dot {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}}
.tr-dot.ok {{ background: {GREEN}; }}
.tr-dot.bad {{ background: {RED}; }}
.tr-dot.run {{ background: {AMBER}; }}

.tr-badge {{
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.68rem;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 0.14rem 0.45rem;
  border-radius: 4px;
  border: 1px solid {BORDER_STRONG};
  color: {MUTED};
  background: {SURFACE_ALT};
}}
.tr-badge.completed {{ color: {GREEN}; border-color: rgba(16,185,129,0.35); background: rgba(16,185,129,0.08); }}
.tr-badge.failed {{ color: {RED}; border-color: rgba(239,68,68,0.35); background: rgba(239,68,68,0.08); }}
.tr-badge.processing, .tr-badge.queued {{ color: {AMBER}; border-color: rgba(245,158,11,0.35); background: rgba(245,158,11,0.08); }}

.tr-empty {{
  border: 1px dashed {BORDER_STRONG};
  border-radius: 8px;
  padding: 2.5rem 1.5rem;
  text-align: center;
  background: {SURFACE};
}}
.tr-empty-t {{ color: {TEXT}; font-weight: 600; font-size: 0.95rem; margin-bottom: 0.25rem; }}
.tr-empty-s {{ color: {MUTED}; font-size: 0.84rem; max-width: 480px; margin: 0 auto; }}

.tr-note {{
  font-size: 0.78rem;
  color: {MUTED};
  border-left: 2px solid {TEAL};
  padding: 0.25rem 0 0.25rem 0.7rem;
  margin: 0.5rem 0 0.75rem 0;
}}

/* Sidebar navigation radio styled as clean flat list */
section[data-testid="stSidebar"] div[role="radiogroup"] {{
  gap: 0.2rem;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
  padding: 0.45rem 0.65rem;
  border-radius: 6px;
  border: 1px solid transparent;
  transition: background 0.12s ease, border-color 0.12s ease;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
  background: {SURFACE};
  border-color: {BORDER};
}}

/* Clean, easy-to-use flat buttons */
.stButton > button, .stDownloadButton > button {{
  border-radius: 6px;
  border: 1px solid {BORDER_STRONG};
  background-color: {SURFACE_ALT};
  color: {TEXT};
  font-weight: 500;
  font-size: 0.86rem;
  padding: 0.48rem 0.9rem;
  box-shadow: none !important;
  transition: background-color 0.12s ease, border-color 0.12s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color: {TEAL};
  background-color: #1B2836;
  color: #FFFFFF;
}}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
  background-color: {TEAL_DARK};
  border: 1px solid {TEAL};
  color: #FFFFFF;
  font-weight: 600;
}}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{
  background-color: {TEAL};
  border-color: {CYAN};
  color: #061312;
}}

/* Containers, tabs, uploader, media */
[data-testid="stFileUploaderDropzone"] {{
  background: {SURFACE};
  border: 1px dashed {BORDER_STRONG};
  border-radius: 8px;
  padding: 0.85rem;
}}
div[data-testid="stVerticalBlockBorderWrapper"] {{
  border-color: {BORDER} !important;
  background: {SURFACE};
  border-radius: 8px !important;
}}
.stTabs [data-baseweb="tab-list"] {{
  gap: 0.25rem;
  border-bottom: 1px solid {BORDER};
}}
.stTabs [data-baseweb="tab"] {{
  height: 2.35rem;
  padding: 0 0.85rem;
  color: {MUTED};
  font-size: 0.84rem;
  font-weight: 500;
  background: transparent;
}}
.stTabs [aria-selected="true"] {{
  color: {TEXT} !important;
  background: {TEAL_TINT};
  border-radius: 6px 6px 0 0;
}}
.stTabs [data-baseweb="tab-highlight"] {{
  background-color: {TEAL};
}}
div[data-testid="stExpander"] details {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 6px;
}}
.stProgress > div > div > div > div {{
  background-color: {TEAL};
}}
[data-testid="stDataFrame"] {{
  border: 1px solid {BORDER};
  border-radius: 6px;
  overflow: hidden;
}}
[data-testid="stImage"] img, video {{
  border-radius: 6px;
  border: 1px solid {BORDER};
  background: #05080D;
}}
video {{
  max-height: 68vh;
  object-fit: contain;
}}
</style>
"""

LOGO_SVG = f"""<svg viewBox="0 0 24 24" fill="none" stroke="{TEAL}" stroke-width="1.9" stroke-linecap="square">
<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>
<circle cx="12" cy="12" r="2.2" stroke="{CYAN}"/>
</svg>"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    template = go.layout.Template()
    template.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=SURFACE,
        font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", color=MUTED, size=12),
        colorway=SERIES,
        margin=dict(l=12, r=12, t=34, b=12),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, tickcolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, tickcolor=BORDER),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.1, x=0),
        hoverlabel=dict(bgcolor=SURFACE_ALT, bordercolor=BORDER_STRONG, font=dict(color=TEXT)),
        title=dict(font=dict(color=TEXT, size=13)),
    )
    pio.templates["trace"] = template
    pio.templates.default = "trace"


def esc(value) -> str:
    return html.escape(str(value))


def brand() -> str:
    return (
        f'<div class="tr-brand"><div class="tr-mark">{LOGO_SVG}</div>'
        '<div><div class="tr-wordmark">TRACE</div>'
        '<div class="tr-tagline">Spatial Video Analytics</div></div></div>'
    )


def page_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="tr-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="tr-header"><div><h1 class="tr-title">{esc(title)}</h1>{sub_html}</div></div>',
        unsafe_allow_html=True,
    )


def panel_label(title: str, subtitle: str = "") -> None:
    sub_html = f'<span class="tr-label-sub">{esc(subtitle)}</span>' if subtitle else ""
    st.markdown(f'<div class="tr-label"><span>{esc(title)}</span>{sub_html}</div>', unsafe_allow_html=True)


def metric_strip(cells: list[tuple[str, str, str, str, bool]]) -> None:
    """Render a compact horizontal strip of flat telemetry cells.

    Each cell is ``(label, value, unit, hint, highlight)``.
    """
    parts = []
    for label, value, unit, hint, highlight in cells:
        cls = "tr-cell-v accent" if highlight else "tr-cell-v"
        u_html = f'<span class="tr-cell-u">{esc(unit)}</span>' if unit else ""
        h_html = f'<div class="tr-cell-h">{esc(hint)}</div>' if hint else ""
        parts.append(
            f'<div class="tr-cell"><div class="tr-cell-k">{esc(label)}</div>'
            f'<div class="{cls}">{esc(value)}{u_html}</div>{h_html}</div>'
        )
    st.markdown(f'<div class="tr-strip">{"".join(parts)}</div>', unsafe_allow_html=True)


def meta_bar(items: list[tuple[str, str]]) -> None:
    body = "".join(f"<span>{esc(k)}: <b>{esc(v)}</b></span>" for k, v in items)
    st.markdown(f'<div class="tr-meta">{body}</div>', unsafe_allow_html=True)


def empty_state(title: str, text: str) -> None:
    st.markdown(
        f'<div class="tr-empty"><div class="tr-empty-t">{esc(title)}</div>'
        f'<div class="tr-empty-s">{esc(text)}</div></div>',
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    st.markdown(f'<div class="tr-note">{esc(text)}</div>', unsafe_allow_html=True)


def badge(status: str) -> str:
    return f'<span class="tr-badge {esc(status)}">{esc(status)}</span>'


def status_line(ok: bool, text: str, running: bool = False) -> str:
    cls = "run" if running else ("ok" if ok else "bad")
    return f'<span class="tr-status"><span class="tr-dot {cls}"></span>{esc(text)}</span>'
