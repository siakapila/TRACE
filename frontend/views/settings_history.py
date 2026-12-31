"""History and defaults view."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

import theme as t
from api_client import ApiError, TraceClient


def _render_history_tab(client: TraceClient, api_ok: bool) -> None:
    if not api_ok:
        t.empty_state("Engine offline", "Start the backend to view past analyses.")
        return

    try:
        jobs = client.jobs()
    except ApiError as exc:
        st.error(str(exc))
        return

    if not jobs:
        t.empty_state("No analyses yet", "Videos you analyse will appear here.")
        return

    rows = []
    for j in jobs:
        vid = j.get("video") or {}
        cfg = j.get("config") or {}
        raw_mode = cfg.get("detection_mode") or "person_only"
        mode = "Safety & custom" if raw_mode == "open_vocab" else ("People & objects" if raw_mode == "multi_class" else "People only")
        rows.append({
            "Video": j["filename"],
            "Mode": mode,
            "Status": j["status"].capitalize(),
            "Resolution": f"{vid.get('width', '?')}×{vid.get('height', '?')}" if vid else "—",
            "Date (UTC)": str(j.get("created_at", ""))[:16].replace("T", " "),
        })

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    by_id = {j["job_id"]: j for j in jobs}
    c_sel, c_open, c_del = st.columns([2.5, 1, 1], vertical_alignment="bottom")
    with c_sel:
        target_id = st.selectbox(
            "Select analysis",
            list(by_id.keys()),
            format_func=lambda jid: f"{by_id[jid]['filename']} ({by_id[jid]['status']})",
            label_visibility="collapsed",
        )
    target = by_id[target_id]
    with c_open:
        if st.button("Open Results", type="primary", width="stretch", disabled=target["status"] != "completed"):
            st.session_state["selected_job"] = target_id
            st.session_state["pending_nav"] = "Results"
            st.rerun()
    with c_del:
        if st.button("Delete", width="stretch", disabled=target["status"] in ("queued", "processing")):
            try:
                client.delete(target_id)
                if st.session_state.get("selected_job") == target_id:
                    st.session_state.pop("selected_job", None)
                st.rerun()
            except ApiError as exc:
                st.error(str(exc))


def _render_defaults_tab(
    health: dict[str, Any] | None,
    public_docs_url: str,
    embedded_mode: bool,
) -> None:
    left, right = st.columns([1.3, 1], gap="large")

    with left:
        with st.container(border=True):
            t.panel_label("Default preferences")
            mode_map = {
                "People & objects": "multi_class",
                "People only": "person_only",
                "Safety & custom items": "open_vocab",
            }
            inv_mode = {v: k for k, v in mode_map.items()}
            chosen_mode = st.selectbox(
                "Default detection mode",
                list(mode_map.keys()),
                index=list(mode_map.keys()).index(inv_mode.get(st.session_state.get("pref_mode", "multi_class"), "People & objects")),
            )
            c1, c2 = st.columns(2)
            pref_conf = c1.slider("Sensitivity (confidence)", 0.10, 0.90, float(st.session_state.get("pref_conf", 0.25)), 0.05)
            pref_iou = c2.slider("Overlap filter (IoU)", 0.30, 0.85, float(st.session_state.get("pref_iou", 0.50)), 0.05)
            pref_imgsz = st.select_slider("Detail level (px)", [320, 480, 640, 800, 960, 1280], value=int(st.session_state.get("pref_imgsz", 640)))
            pref_rtsp = st.text_input("Saved camera URL (without password)", value=st.session_state.get("pref_rtsp", ""))

            if st.button("Save Defaults", type="primary"):
                st.session_state["pref_mode"] = mode_map[chosen_mode]
                st.session_state["pref_conf"] = pref_conf
                st.session_state["pref_iou"] = pref_iou
                st.session_state["pref_imgsz"] = pref_imgsz
                st.session_state["pref_rtsp"] = pref_rtsp.strip()
                st.success("Defaults saved.")

    with right:
        with st.container(border=True):
            t.panel_label("System status")
            if health:
                t.meta_bar([
                    ("Status", "Ready"),
                    ("Device", str(health.get("device", "cpu")).upper()),
                    ("Model", str(health.get("weights", "yolo11n.pt"))),
                ])
                if public_docs_url:
                    st.markdown(f"API docs: [{public_docs_url}]({public_docs_url})")
                elif embedded_mode:
                    st.caption("Running with embedded local API.")
            else:
                t.alert_box("Backend is offline.")
            st.caption("Anonymous numeric tracking IDs only — no facial recognition or identity recognition.")


def render(
    client: TraceClient,
    api_ok: bool,
    health: dict[str, Any] | None = None,
    public_docs_url: str = "",
    embedded_mode: bool = False,
) -> None:
    t.page_header("History & Defaults")
    tab_hist, tab_set = st.tabs(["History", "Defaults"])
    with tab_hist:
        _render_history_tab(client, api_ok)
    with tab_set:
        _render_defaults_tab(health, public_docs_url, embedded_mode)
