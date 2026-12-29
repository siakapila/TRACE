"""'Settings' view: default analysis preferences, engine status and job history table."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

import theme as t
from api_client import ApiError, TraceClient


def _render_history_tab(client: TraceClient, api_ok: bool) -> None:
    top_l, top_r = st.columns([4.2, 1], vertical_alignment="center")
    with top_l:
        t.panel_label("Processed Video Archive", "Open any completed analysis or clean up stored artefacts")
    with top_r:
        if st.button("Refresh", width="stretch", key="hist_refresh"):
            st.rerun()

    if not api_ok:
        t.empty_state("Backend offline", "Start the FastAPI backend to list recorded video analysis jobs.")
        return

    try:
        jobs = client.jobs()
    except ApiError as exc:
        st.error(str(exc))
        return

    if not jobs:
        t.empty_state("No recorded clips yet", "Uploaded video analyses will appear here once processed.")
        return

    counts = {s: sum(1 for j in jobs if j["status"] == s) for s in ("completed", "processing", "queued", "failed")}
    t.metric_strip([
        ("Total Jobs", str(len(jobs)), "", "", False),
        ("Completed", str(counts["completed"]), "", "", True),
        ("In Progress", str(counts["processing"] + counts["queued"]), "", "", False),
        ("Failed", str(counts["failed"]), "", "", False),
    ])

    rows = []
    for j in jobs:
        vid = j.get("video") or {}
        cfg = j.get("config") or {}
        raw_mode = cfg.get("detection_mode") or "person_only"
        mode = "YOLO-World" if raw_mode == "open_vocab" else ("Multi-class" if raw_mode == "multi_class" else "Person only")
        rows.append({
            "Job ID": j["job_id"],
            "Video": j["filename"],
            "Mode": mode,
            "Status": j["status"].upper(),
            "Resolution": f"{vid.get('width', '?')}×{vid.get('height', '?')}" if vid else "—",
            "Progress": f"{j.get('progress', 0.0) * 100:.0f}%",
            "Created (UTC)": str(j.get("created_at", ""))[:19].replace("T", " "),
            "Note": j.get("error") or j.get("message") or "",
        })

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    t.panel_label("Actions", "Select a job to inspect or remove")
    by_id = {j["job_id"]: j for j in jobs}
    c_sel, c_open, c_del = st.columns([2.6, 1, 1], vertical_alignment="bottom")
    with c_sel:
        target_id = st.selectbox(
            "Target job",
            list(by_id.keys()),
            format_func=lambda jid: f"{by_id[jid]['filename']}  (#{jid} · {by_id[jid]['status']})",
            label_visibility="collapsed",
        )
    target = by_id[target_id]
    with c_open:
        if st.button("Open Analytics", type="primary", width="stretch", disabled=target["status"] != "completed"):
            st.session_state["selected_job"] = target_id
            st.session_state["pending_nav"] = "Analytics"
            st.rerun()
    with c_del:
        if st.button("Delete Job", width="stretch", disabled=target["status"] in ("queued", "processing")):
            try:
                client.delete(target_id)
                if st.session_state.get("selected_job") == target_id:
                    st.session_state.pop("selected_job", None)
                st.rerun()
            except ApiError as exc:
                st.error(str(exc))


def _render_settings_tab(
    health: dict[str, Any] | None,
    public_docs_url: str,
    embedded_mode: bool,
) -> None:
    left, right = st.columns([1.3, 1], gap="large")

    with left:
        with st.container(border=True):
            t.panel_label("Default Detection Preferences", "Applied automatically in Live Monitor & Video Analysis")
            mode_map = {
                "Multi-class COCO (YOLO11n)": "multi_class",
                "Person tracking (YOLO11n)": "person_only",
                "Weapons & Custom Objects (YOLO-World)": "open_vocab",
            }
            inv_mode = {v: k for k, v in mode_map.items()}
            chosen_mode = st.selectbox(
                "Default detection mode",
                list(mode_map.keys()),
                index=list(mode_map.keys()).index(inv_mode.get(st.session_state.get("pref_mode", "multi_class"), "Multi-class COCO (YOLO11n)")),
            )
            c1, c2 = st.columns(2)
            pref_conf = c1.slider("Default confidence", 0.10, 0.90, float(st.session_state.get("pref_conf", 0.25)), 0.05)
            pref_iou = c2.slider("Default NMS IoU", 0.30, 0.85, float(st.session_state.get("pref_iou", 0.50)), 0.05)

            pref_imgsz = st.select_slider(
                "Default inference size",
                [320, 480, 640, 800, 960, 1280],
                value=int(st.session_state.get("pref_imgsz", 640)),
            )
            pref_rtsp = st.text_input(
                "Default RTSP camera URL",
                value=st.session_state.get("pref_rtsp", "rtsp://127.0.0.1:8554/trace"),
            )

            if st.button("Save Preferences", type="primary"):
                st.session_state["pref_mode"] = mode_map[chosen_mode]
                st.session_state["pref_conf"] = pref_conf
                st.session_state["pref_iou"] = pref_iou
                st.session_state["pref_imgsz"] = pref_imgsz
                st.session_state["pref_rtsp"] = pref_rtsp
                st.success("Preferences updated for this session.")

    with right:
        with st.container(border=True):
            t.panel_label("Engine Diagnostics", "Active runtime & API")
            if health:
                t.meta_bar([
                    ("Status", "ONLINE"),
                    ("Device", str(health.get("device", "cpu")).upper()),
                    ("Weights", str(health.get("weights", "yolo11n.pt"))),
                    ("Version", str(health.get("version", "0.1.0"))),
                ])
                if public_docs_url:
                    st.markdown(f"Interactive OpenAPI documentation: [{public_docs_url}]({public_docs_url})")
                elif embedded_mode:
                    st.caption("Running in unified single-container cloud mode with embedded FastAPI on `127.0.0.1:8000`.")
            else:
                t.alert_box("FastAPI backend is currently unreachable.")

            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            t.panel_label("Privacy & Integrity")
            st.caption(
                "TRACE assigns anonymous numeric ByteTrack IDs solely for spatial counting and trajectory analysis. "
                "No facial recognition or identity recognition is performed. All displayed counts, alerts, and heatmaps "
                "are computed directly from real YOLO detections."
            )


def render(
    client: TraceClient,
    api_ok: bool,
    health: dict[str, Any] | None = None,
    public_docs_url: str = "",
    embedded_mode: bool = False,
) -> None:
    t.page_header(
        "Settings & Archive",
        "Manage detection defaults, inspect engine health, and revisit processed video analyses.",
        kicker="Workspace Configuration",
    )
    tab_hist, tab_set = st.tabs(["Job History", "Detection & Engine Settings"])
    with tab_hist:
        _render_history_tab(client, api_ok)
    with tab_set:
        _render_settings_tab(health, public_docs_url, embedded_mode)
