"""UI theme, responsive styling and Plotly defaults for TRACE."""

from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

CREAM = "#FBF6EE"
SAND = "#F4E9DA"
SURFACE = "#FFFFFF"
SURFACE_WARM = "#F9F1E5"
BORDER = "#E7D9C6"
BORDER_STRONG = "#D6C2A8"

INK = "#231914"
MUTED = "#6B594D"
DIM = "#8E7A6C"

BURNT = "#C45418"
BURNT_DARK = "#A3410E"
AMBER = "#DF862A"
AMBER_SOFT = "rgba(223, 134, 42, 0.14)"
BURNT_SOFT = "rgba(196, 84, 24, 0.10)"

SAGE = "#2F7A4D"
SAGE_SOFT = "rgba(47, 122, 77, 0.12)"
RED = "#B9382C"
RED_SOFT = "rgba(185, 56, 44, 0.10)"
SLATE_BLUE = "#3B7197"

BG = CREAM
TEXT = INK
TEAL = BURNT
CYAN = AMBER
GREEN = SAGE

CLASS_HEX = {
    "person": "#D97724",
    "car": "#3B7197",
    "bicycle": "#2F7A4D",
    "motorcycle": "#C45418",
    "bus": "#8B5E83",
    "truck": "#7A6A58",
}

SERIES = ["#C45418", "#DF862A", "#2F7A4D", "#3B7197", "#8B5E83", "#A44A3F", "#B5832E", "#6B594D"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea, select {{
  font-family: 'Plus Jakarta Sans', -apple-system, 'Segoe UI', sans-serif !important;
  color: {INK};
}}
.stApp {{
  background-color: {CREAM};
  font-size: 16px;
  overflow-x: hidden;
}}
.ed-nav-anchor, .ed-nav-row-anchor {{
  display: none;
}}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="collapsedControl"] {{ display: none !important; }}
section[data-testid="stSidebar"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0.35rem; }}

.block-container {{
  padding-top: 1.15rem;
  padding-bottom: 3rem;
  padding-left: 2.2rem;
  padding-right: 2.2rem;
  max-width: 1340px;
}}

/* Readable typography */
h1, h2, h3 {{
  font-family: 'Fraunces', Georgia, serif !important;
  color: {INK};
  letter-spacing: -0.02em;
  font-weight: 600;
}}
p, li, label, .stMarkdown {{
  color: {INK};
  font-size: 0.98rem;
  line-height: 1.5;
}}
code {{
  font-family: 'IBM Plex Mono', monospace !important;
  color: {BURNT_DARK};
  background: {SAND};
  border: 1px solid {BORDER};
  padding: 0.08rem 0.35rem;
  border-radius: 5px;
  font-size: 0.85em;
}}

/* Brand mark */
.ed-brand {{
  display: inline-flex;
  align-items: center;
  gap: 0.65rem;
}}
.ed-mark {{
  width: 32px;
  height: 32px;
  border-radius: 9px;
  background: linear-gradient(135deg, {BURNT} 0%, {AMBER} 100%);
  display: grid;
  place-items: center;
  box-shadow: 0 2px 8px rgba(196, 84, 24, 0.20);
  flex-shrink: 0;
}}
.ed-mark svg {{ width: 17px; height: 17px; }}
.ed-wordmark {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-weight: 700;
  font-size: 1.28rem;
  letter-spacing: 0.04em;
  color: {INK};
  line-height: 1;
}}

/* Home entry hero */
.ed-home-wrap {{
  max-width: 920px;
  margin: 1.8rem auto 1.2rem auto;
}}
.ed-home-kicker {{
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.8rem;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: {BURNT};
  margin-bottom: 0.55rem;
}}
.ed-home-title {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-size: clamp(2rem, 4vw, 2.75rem);
  font-weight: 600;
  color: {INK};
  line-height: 1.12;
  margin: 0 0 0.55rem 0;
  letter-spacing: -0.025em;
}}
.ed-home-sub {{
  font-size: 1.08rem;
  color: {MUTED};
  margin: 0 0 1.6rem 0;
}}
.ed-choice-card {{
  background: {SURFACE_WARM};
  border: 1.5px solid {BORDER};
  border-radius: 16px;
  padding: 1.6rem 1.6rem 1.15rem 1.6rem;
  margin-bottom: 0.65rem;
}}
.ed-choice-icon {{
  width: 40px;
  height: 40px;
  border-radius: 10px;
  background: {BURNT_SOFT};
  color: {BURNT};
  display: grid;
  place-items: center;
  margin-bottom: 0.9rem;
}}
.ed-choice-icon svg {{ width: 22px; height: 22px; }}
.ed-choice-title {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-size: 1.42rem;
  font-weight: 600;
  color: {INK};
  margin: 0 0 0.35rem 0;
}}
.ed-choice-desc {{
  font-size: 0.98rem;
  color: {MUTED};
  margin: 0;
  line-height: 1.45;
}}
.ed-home-foot {{
  font-size: 0.9rem;
  color: {DIM};
  margin-top: 1.15rem;
}}
.ed-signature {{
  position: fixed;
  right: 1.4rem;
  bottom: 0.75rem;
  font-family: 'Fraunces', Georgia, serif !important;
  font-style: italic;
  font-size: 0.9rem;
  color: {MUTED};
  background: rgba(251, 246, 238, 0.88);
  padding: 0.22rem 0.65rem;
  border-radius: 999px;
  border: 1px solid {BORDER};
  z-index: 999;
  pointer-events: none;
}}

/* Compact page header */
.ed-header {{
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.4rem 1rem;
  margin: 0 0 1rem 0;
}}
.ed-title {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-size: clamp(1.5rem, 2.5vw, 1.95rem);
  font-weight: 600;
  color: {INK};
  margin: 0;
  letter-spacing: -0.02em;
}}
.ed-sub {{
  font-size: 0.96rem;
  color: {MUTED};
  margin: 0.15rem 0 0 0;
}}

/* Section label */
.ed-label {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.5rem;
  margin: 0.15rem 0 0.6rem 0;
}}
.ed-label-main {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-size: 1.08rem;
  font-weight: 600;
  color: {INK};
}}
.ed-label-sub {{
  font-size: 0.84rem;
  color: {MUTED};
}}

/* Badges for Demo vs Live Camera vs Status */
.ed-badge {{
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.82rem;
  font-weight: 600;
  padding: 0.28rem 0.78rem;
  border-radius: 999px;
  white-space: nowrap;
}}
.ed-badge-live {{
  background: {SAGE_SOFT};
  color: {SAGE};
  border: 1px solid rgba(47, 122, 77, 0.28);
}}
.ed-badge-demo {{
  background: {AMBER_SOFT};
  color: {BURNT_DARK};
  border: 1px solid rgba(223, 134, 42, 0.38);
}}
.ed-badge-warn {{
  background: {RED_SOFT};
  color: {RED};
  border: 1px solid rgba(185, 56, 44, 0.28);
}}
.ed-badge-idle {{
  background: {SURFACE};
  color: {MUTED};
  border: 1px solid {BORDER};
}}

/* Telemetry strip */
.ed-strip {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 14px;
  overflow: hidden;
  margin: 0.85rem 0 1.1rem 0;
}}
.ed-cell {{
  padding: 0.85rem 1rem;
  border-right: 1px solid {BORDER};
}}
.ed-cell:last-child {{ border-right: none; }}
.ed-cell-k {{
  font-size: 0.76rem;
  font-weight: 600;
  color: {MUTED};
  letter-spacing: 0.02em;
}}
.ed-cell-v {{
  font-family: 'Fraunces', Georgia, serif !important;
  font-size: 1.6rem;
  font-weight: 600;
  color: {INK};
  margin-top: 0.15rem;
  font-variant-numeric: tabular-nums;
  line-height: 1.15;
}}
.ed-cell-v.accent {{ color: {BURNT}; }}
.ed-cell-u {{
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: 0.85rem;
  font-weight: 500;
  color: {MUTED};
  margin-left: 0.2rem;
}}
.ed-cell-h {{
  font-size: 0.78rem;
  color: {DIM};
  margin-top: 0.15rem;
}}

/* Subtle inline info bar */
.ed-meta {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem 1.1rem;
  font-size: 0.84rem;
  color: {MUTED};
  margin: 0.25rem 0 0.75rem 0;
}}
.ed-meta span b {{ color: {INK}; font-weight: 600; }}

/* Status pill */
.ed-status {{
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  font-size: 0.82rem;
  font-weight: 500;
  color: {MUTED};
  background: {SURFACE};
  border: 1px solid {BORDER};
  padding: 0.28rem 0.72rem;
  border-radius: 999px;
  white-space: nowrap;
}}
.ed-dot {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}}
.ed-dot.ok {{ background: {SAGE}; }}
.ed-dot.bad {{ background: {RED}; }}
.ed-dot.run {{ background: {BURNT}; }}

.ed-empty {{
  border: 1.5px dashed {BORDER_STRONG};
  border-radius: 14px;
  padding: 2.6rem 1.5rem;
  text-align: center;
  background: {SURFACE_WARM};
}}
.ed-empty-t {{
  font-family: 'Fraunces', Georgia, serif !important;
  color: {INK};
  font-weight: 600;
  font-size: 1.18rem;
  margin-bottom: 0.35rem;
}}
.ed-empty-s {{
  color: {MUTED};
  font-size: 0.94rem;
  max-width: 460px;
  margin: 0 auto;
  line-height: 1.5;
}}

.ed-note {{
  font-size: 0.88rem;
  color: {MUTED};
  border-left: 3px solid {AMBER};
  background: {SURFACE_WARM};
  padding: 0.55rem 0.9rem;
  border-radius: 0 8px 8px 0;
  margin: 0.65rem 0 0.85rem 0;
}}

.ed-alert {{
  font-size: 0.92rem;
  color: #7F1D1D;
  border-left: 3px solid {RED};
  background: #FEF2F2;
  padding: 0.65rem 0.95rem;
  border-radius: 0 10px 10px 0;
  margin: 0.65rem 0 0.85rem 0;
}}

/* Buttons — tactile, accessible touch targets */
.stButton > button, .stDownloadButton > button {{
  border-radius: 10px;
  border: 1px solid {BORDER_STRONG};
  background-color: {SURFACE};
  color: {INK};
  font-weight: 600;
  font-size: 0.94rem;
  min-height: 42px;
  padding: 0.48rem 1rem;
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
  box-shadow: 0 3px 10px rgba(196, 84, 24, 0.22);
}}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{
  background-color: {BURNT_DARK};
  border-color: {BURNT_DARK};
  color: #FFFFFF;
}}

div[data-testid="stVerticalBlockBorderWrapper"] {{
  border-color: {BORDER} !important;
  background: {SURFACE};
  border-radius: 14px !important;
}}
[data-testid="stFileUploaderDropzone"] {{
  background: {SURFACE_WARM};
  border: 1.5px dashed {BORDER_STRONG};
  border-radius: 12px;
  padding: 0.95rem;
}}
.stTabs [data-baseweb="tab-list"] {{
  gap: 0.35rem;
  border-bottom: 1px solid {BORDER};
  overflow-x: auto;
}}
.stTabs [data-baseweb="tab"] {{
  height: 2.6rem;
  padding: 0 0.95rem;
  color: {MUTED};
  font-size: 0.94rem;
  font-weight: 500;
  background: transparent;
  white-space: nowrap;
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
}}
video {{
  max-height: 64vh;
  width: 100%;
  object-fit: contain;
}}

/* Laptop & tablet responsiveness */
@media (max-width: 1024px) {{
  .block-container {{
    padding-left: 1.25rem;
    padding-right: 1.25rem;
  }}
}}

/* Mobile & tablet responsiveness */
@media (max-width: 768px) {{
  .block-container {{
    padding-top: 0.7rem;
    padding-left: 0.85rem;
    padding-right: 0.85rem;
    padding-bottom: 1.5rem;
  }}
  /* Keep top navigation buttons in one horizontal row instead of stacking vertically */
  div:has(> div > .ed-nav-row-anchor) + div[data-testid="stHorizontalBlock"] {{
    display: grid !important;
    grid-template-columns: repeat(5, minmax(0, 1fr)) !important;
    gap: 0.28rem !important;
    flex-direction: row !important;
  }}
  div:has(> div > .ed-nav-row-anchor) + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
    width: 100% !important;
    min-width: 0 !important;
    flex: 1 1 0 !important;
  }}
  div:has(> div > .ed-nav-row-anchor) + div[data-testid="stHorizontalBlock"] button {{
    min-height: 38px !important;
    padding: 0.35rem 0.2rem !important;
    font-size: 0.78rem !important;
    white-space: nowrap !important;
  }}
  /* Prevent iOS Safari auto-zoom on input focus */
  input, textarea, select {{
    font-size: 16px !important;
  }}
  /* Let horizontal radio controls wrap cleanly on narrow screens */
  div[role="radiogroup"] {{
    flex-wrap: wrap !important;
    gap: 0.45rem 0.8rem !important;
  }}
  .ed-home-wrap {{
    margin: 0.5rem auto 0.8rem auto;
  }}
  .ed-home-title {{
    font-size: 1.75rem;
  }}
  .ed-home-sub {{
    font-size: 0.96rem;
    margin-bottom: 1rem;
  }}
  .ed-choice-card {{
    padding: 1.1rem 1.05rem 0.85rem 1.05rem;
    margin-bottom: 0.45rem;
  }}
  .ed-choice-icon {{
    width: 34px;
    height: 34px;
    margin-bottom: 0.6rem;
  }}
  .ed-choice-title {{
    font-size: 1.22rem;
  }}
  .ed-choice-desc {{
    font-size: 0.9rem;
  }}
  .ed-header {{
    margin-bottom: 0.65rem;
  }}
  .ed-strip {{
    grid-template-columns: repeat(2, 1fr);
  }}
  .ed-cell {{
    border-bottom: 1px solid {BORDER};
    padding: 0.7rem 0.8rem;
  }}
  .ed-cell-v {{
    font-size: 1.35rem;
  }}
  .stButton > button, .stDownloadButton > button {{
    min-height: 44px;
    font-size: 0.92rem;
    padding: 0.45rem 0.75rem;
  }}
  video {{
    max-height: 44vh;
  }}
  .ed-empty {{
    padding: 1.8rem 1rem;
  }}
  /* Keep signature clean in flow on mobile so it never overlaps buttons */
  .ed-signature {{
    position: static;
    display: table;
    margin: 1.6rem auto 0.4rem auto;
    pointer-events: auto;
  }}
}}
</style>
"""

LOGO_SVG = """<svg viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round">
<path d="M4 9V5h4M20 9V5h-4M4 15v4h4M20 15v4h-4"/>
<circle cx="12" cy="12" r="2.4" fill="#FFF7ED"/>
</svg>"""

UPLOAD_SVG = """<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
<polyline points="17 8 12 3 7 8"/>
<line x1="12" y1="3" x2="12" y2="15"/>
</svg>"""

CAMERA_SVG = """<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
<polygon points="23 7 16 12 23 17 23 7"/>
<rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>
</svg>"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    template = go.layout.Template()
    template.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=SURFACE,
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color=MUTED, size=13),
        colorway=SERIES,
        margin=dict(l=12, r=12, t=30, b=12),
        xaxis=dict(gridcolor="#EFE5D8", zerolinecolor=BORDER, linecolor=BORDER, tickcolor=BORDER),
        yaxis=dict(gridcolor="#EFE5D8", zerolinecolor=BORDER, linecolor=BORDER, tickcolor=BORDER),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.14, x=0, font=dict(color=INK)),
        hoverlabel=dict(bgcolor=INK, bordercolor=BURNT, font=dict(color="#FFFBF5")),
        title=dict(font=dict(family="Fraunces, Georgia, serif", color=INK, size=14)),
    )
    pio.templates["trace"] = template
    pio.templates.default = "trace"


def esc(value) -> str:
    return html.escape(str(value))


def brand() -> str:
    return f'<div class="ed-brand"><div class="ed-mark">{LOGO_SVG}</div><div class="ed-wordmark">TRACE</div></div>'


def page_header(title: str, subtitle: str = "", badge_html: str = "") -> None:
    sub_html = f'<div class="ed-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="ed-header"><div><h1 class="ed-title">{esc(title)}</h1>{sub_html}</div>{badge_html}</div>',
        unsafe_allow_html=True,
    )


def feed_badge(kind: str, text: str) -> str:
    cls_map = {
        "live": ("ed-badge-live", "ok"),
        "demo": ("ed-badge-demo", "run"),
        "warn": ("ed-badge-warn", "bad"),
        "idle": ("ed-badge-idle", "bad"),
    }
    b_cls, d_cls = cls_map.get(kind, ("ed-badge-idle", "ok"))
    dot = f'<span class="ed-dot {d_cls}"></span>' if kind != "idle" else ""
    return f'<span class="ed-badge {b_cls}">{dot}{esc(text)}</span>'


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
    body = " · ".join(f"<span>{esc(k)}: <b>{esc(v)}</b></span>" for k, v in items)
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
