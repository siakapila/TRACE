"""Clean entry view: choose between recorded video analysis and live camera monitoring."""

from __future__ import annotations

import streamlit as st

import theme as t
from api_client import ApiError, TraceClient


def render(client: TraceClient, api_ok: bool) -> None:
    st.markdown(
        '<div class="ed-home-wrap">'
        '<div class="ed-home-kicker">TRACE</div>'
        '<h1 class="ed-home-title">What would you like to analyse?</h1>'
        '<p class="ed-home-sub">Choose how you want to start.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([0.12, 1.0, 0.12])
    with center:
        c1, c2 = st.columns(2, gap="large")

        with c1:
            st.markdown(
                f'<div class="ed-choice-card">'
                f'<div class="ed-choice-icon">{t.UPLOAD_SVG}</div>'
                f'<div class="ed-choice-title">Upload a video</div>'
                f'<p class="ed-choice-desc">Analyse recorded footage and view detection results.</p>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if st.button("Upload a video", key="home_go_video", type="primary", width="stretch"):
                st.session_state["nav"] = "Video"
                st.rerun()

        with c2:
            st.markdown(
                f'<div class="ed-choice-card">'
                f'<div class="ed-choice-icon">{t.CAMERA_SVG}</div>'
                f'<div class="ed-choice-title">Connect a camera</div>'
                f'<p class="ed-choice-desc">Monitor an RTSP/IP camera in real time.</p>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if st.button("Connect a camera", key="home_go_camera", width="stretch"):
                st.session_state["nav"] = "Camera"
                st.rerun()

        if not api_ok:
            t.alert_box("Engine offline. Start TRACE locally with `python scripts/run_local.py`.")
            return

        try:
            completed = [j for j in client.jobs() if j.get("status") == "completed"]
        except ApiError:
            completed = []

        if completed:
            st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
            t.panel_label("Recent results")
            recent = completed[:3]
            rcols = st.columns(len(recent), gap="small")
            for col, job in zip(rcols, recent):
                label = job["filename"]
                if len(label) > 26:
                    label = label[:23] + "…"
                if col.button(f"Open {label}", key=f"home_recent_{job['job_id']}", width="stretch"):
                    st.session_state["selected_job"] = job["job_id"]
                    st.session_state["nav"] = "Results"
                    st.rerun()
