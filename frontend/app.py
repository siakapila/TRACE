"""TRACE Streamlit Control-Room Entrypoint.

Works both with an external FastAPI backend (`python scripts/run_local.py` or Docker)
and standalone (`streamlit run frontend/app.py`, e.g., on Streamlit Community Cloud),
automatically starting the FastAPI backend in a background thread when no local
server is already running on TRACE_API_URL.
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
from views import analyze, history, results  # noqa: E402

st.set_page_config(
    page_title="TRACE — Spatial Video Analytics",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def _ensure_embedded_backend(api_url: str) -> bool:
    """Start the FastAPI backend in a daemon thread when running standalone (e.g. Streamlit Cloud).

    Returns True if an embedded backend was started by this process, False if an external
    backend is already serving ``api_url``.
    """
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
    # Prevent uvicorn from trying to register OS signal handlers outside the main thread.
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

PAGES = ["New Analysis", "Results", "Job History"]
if "nav" not in st.session_state:
    st.session_state["nav"] = "New Analysis"
if pending := st.session_state.pop("pending_nav", None):
    if pending in PAGES:
        st.session_state["nav"] = pending

api_url = os.environ.get("TRACE_API_URL", DEFAULT_API_URL)
embedded_mode = False
if os.environ.get("TRACE_AUTO_START_API", "1") != "0":
    embedded_mode = _ensure_embedded_backend(api_url)

public_docs_url = os.environ.get("TRACE_PUBLIC_DOCS_URL", "" if embedded_mode else f"{api_url.rstrip('/')}/docs")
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
        if public_docs_url:
            st.caption(f"Tracker: ByteTrack · [API Docs]({public_docs_url})")
        else:
            st.caption("Tracker: ByteTrack · Embedded FastAPI")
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
