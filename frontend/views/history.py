"""'Job History' view: clean, practical table of processing jobs with status and actions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import theme as t
from api_client import ApiError, TraceClient


def render(client: TraceClient, api_ok: bool) -> None:
    top_l, top_r = st.columns([4, 1], vertical_alignment="bottom")
    with top_l:
        t.page_header("Job History", "Inspect past and active video analytics runs.")
    with top_r:
        if st.button("Refresh", width="stretch"):
            st.rerun()

    if not api_ok:
        t.empty_state("API offline", "Start the backend service to view job history.")
        return

    try:
        jobs = client.jobs()
    except ApiError as exc:
        st.error(str(exc))
        return

    if not jobs:
        t.empty_state("No jobs recorded", "Completed and running analyses will appear in this table.")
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

    t.panel_label("Jobs Table", f"{len(rows)} recorded")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    t.panel_label("Job Actions", "Select a job to open its dashboard or remove stored artefacts")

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
        if st.button(
            "Open Results",
            type="primary",
            width="stretch",
            disabled=target["status"] != "completed",
        ):
            st.session_state["selected_job"] = target_id
            st.session_state["pending_nav"] = "Results"
            st.rerun()

    with c_del:
        if st.button(
            "Delete Job",
            width="stretch",
            disabled=target["status"] in ("queued", "processing"),
        ):
            try:
                client.delete(target_id)
                if st.session_state.get("selected_job") == target_id:
                    st.session_state.pop("selected_job", None)
                st.rerun()
            except ApiError as exc:
                st.error(str(exc))
