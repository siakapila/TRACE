"""TRACE — Warm Editorial Spatial Video Analytics & Real-Time RTSP Monitoring.

Works both with an external FastAPI backend (`python scripts/run_local.py` or Docker)
and standalone (`streamlit run frontend/app.py`, e.g., on Streamlit Community Cloud),
automatically starting FastAPI in a background thread when no local backend is running.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

import streamlit as st  # noqa: E402

import theme as t  # noqa: E402
from api_client import DEFAULT_API_URL, TraceClient  # noqa: E402
from views import analyze, live, results, settings_history  # noqa: E402

st.set_page_config(
    page_title="TRACE — Spatial Vision & Live Tracking",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def _ensure_embedded_backend(api_url: str) -> bool:
    """Start the FastAPI backend in a daemon thread when running standalone."""
    if TraceClient(api_url).health() is not None:
        return False

    parsed = urlparse(api_url)
    host = parsed.hostname or "127.0.0.1"
    if host not in {"127.0.0.1", "localhost"}:
        return False
    port = parsed.port or 8000

    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))

    import uvicorn
    from app.main import create_app

    config = uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    thread = threading.Thread(target=server.run, name="trace-embedded-api", daemon=True)
    thread.start()

    client = TraceClient(api_url)
    for _ in range(40):
        if client.health() is not None:
            return True
        time.sleep(0.25)
    return True


t.apply_theme()

# Clean session defaults shared with Settings
st.session_state.setdefault("pref_mode", "multi_class")
st.session_state.setdefault("pref_conf", 0.25)
st.session_state.setdefault("pref_imgsz", 640)
st.session_state.setdefault("pref_iou", 0.50)
st.session_state.setdefault("pref_rtsp", "rtsp://127.0.0.1:8554/trace")

PAGES = ["Live Monitor", "Video Analysis", "Analytics", "Settings"]
# Map legacy nav targets gracefully
NAV_ALIASES = {
    "New Analysis": "Video Analysis",
    "Results": "Analytics",
    "Job History": "Settings",
}
if "nav" not in st.session_state or st.session_state["nav"] not in PAGES:
    st.session_state["nav"] = "Live Monitor"
if pending := st.session_state.pop("pending_nav", None):
    mapped = NAV_ALIASES.get(pending, pending)
    if mapped in PAGES:
        st.session_state["nav"] = mapped

api_url = os.environ.get("TRACE_API_URL", DEFAULT_API_URL)
embedded_mode = False
if os.environ.get("TRACE_AUTO_START_API", "1") != "0":
    embedded_mode = _ensure_embedded_backend(api_url)

public_docs_url = os.environ.get("TRACE_PUBLIC_DOCS_URL", "" if embedded_mode else f"{api_url.rstrip('/')}/docs")
client = TraceClient(api_url)
health = client.health()
api_ok = health is not None

# Minimal editorial top navigation bar
nav_brand, nav_btns, nav_stat = st.columns([1.45, 2.5, 1.05], vertical_alignment="center")
with nav_brand:
    st.markdown(t.brand(), unsafe_allow_html=True)

with nav_btns:
    bcols = st.columns(len(PAGES), gap="small")
    current = st.session_state["nav"]
    for col, label in zip(bcols, PAGES):
        is_active = current == label
        if col.button(
            label,
            key=f"topnav_{label}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            st.session_state["nav"] = label
            st.rerun()

with nav_stat:
    st.markdown(
        '<div style="display:flex;justify-content:flex-end;">'
        + (
            t.status_line(True, f"Engine Ready · {health.get('device', 'cpu').upper()}")
            if api_ok
            else t.status_line(False, "Engine Offline")
        )
        + "</div>",
        unsafe_allow_html=True,
    )

st.markdown(f'<hr style="margin:0.55rem 0 1.35rem 0;border:none;border-top:1px solid {t.BORDER};">', unsafe_allow_html=True)

page = st.session_state["nav"]
if page == "Live Monitor":
    live.render(client, api_ok, api_url=api_url, embedded_mode=embedded_mode)
elif page == "Video Analysis":
    analyze.render(client, api_ok)
elif page == "Analytics":
    results.render(client, api_ok)
else:
    settings_history.render(client, api_ok, health=health, public_docs_url=public_docs_url, embedded_mode=embedded_mode)
