"""TRACE Streamlit Control-Room Entrypoint.

Run from the repository root:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

import streamlit as st  # noqa: E402

import theme as t  # noqa: E402
from api_client import DEFAULT_API_URL, TraceClient  # noqa: E402
from views import analyze, history, results  # noqa: E402

st.set_page_config(
    page_title="TRACE — Spatial Video Analytics",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="expanded",
)

t.apply_theme()

PAGES = ["New Analysis", "Results", "Job History"]
if "nav" not in st.session_state:
    st.session_state["nav"] = "New Analysis"
if pending := st.session_state.pop("pending_nav", None):
    if pending in PAGES:
        st.session_state["nav"] = pending

api_url = os.environ.get("TRACE_API_URL", DEFAULT_API_URL)
public_docs_url = os.environ.get("TRACE_PUBLIC_DOCS_URL", f"{api_url.rstrip('/')}/docs")
client = TraceClient(api_url)
health = client.health()
api_ok = health is not None

with st.sidebar:
    st.markdown(t.brand(), unsafe_allow_html=True)
    t.panel_label("Workspace")
    page = st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed")

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    t.panel_label("Engine")
    if api_ok:
        st.markdown(t.status_line(True, f"API Online · {health.get('device', 'cpu').upper()}"), unsafe_allow_html=True)
        st.caption(f"Weights: `{health.get('weights', 'yolo11n.pt')}`")
        st.caption(f"Tracker: ByteTrack · [API Docs]({public_docs_url})")
    else:
        st.markdown(t.status_line(False, "API Offline"), unsafe_allow_html=True)
        st.caption("Run `python scripts/run_local.py` to start the backend.")

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    st.markdown(
        f'<div style="font-size:0.74rem;color:{t.DIM};border-top:1px solid {t.BORDER};padding-top:0.8rem;line-height:1.45;">'
        'Anonymous track IDs only. No facial or identity recognition. All metrics computed directly from video frames.</div>',
        unsafe_allow_html=True,
    )

if page == "New Analysis":
    analyze.render(client, api_ok)
elif page == "Results":
    results.render(client, api_ok)
else:
    history.render(client, api_ok)
