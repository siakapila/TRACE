"""Results view: annotated video playback, downloads and concise analytics."""

from __future__ import annotations

import base64
import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts
import theme as t
from api_client import ApiError, TraceClient
from utils import bytes_to_rgb, fmt_num, fmt_seconds, rgb_to_data_uri


@st.cache_data(show_spinner=False, max_entries=16)
def _fetch_results(base_url: str, job_id: str) -> dict[str, Any]:
    return TraceClient(base_url).results(job_id)


@st.cache_data(show_spinner=False, max_entries=24)
def _fetch_artifact(base_url: str, job_id: str, name: str) -> bytes:
    return TraceClient(base_url).artifact(job_id, name)


ALERT_KEYWORDS = (
    "knife", "gun", "pistol", "handgun", "rifle", "firearm", "weapon",
    "scissors", "nail cutter", "nail clipper", "box cutter", "blade",
    "razor", "dagger", "machete", "sword", "baseball bat", "axe", "crowbar", "sharp",
)


def _is_alert(name: str) -> bool:
    low = name.strip().lower()
    return any(kw in low for kw in ALERT_KEYWORDS)


def _mode_label(mode: str) -> str:
    if mode == "open_vocab":
        return "Safety & custom"
    if mode == "multi_class":
        return "People & objects"
    return "People only"


def _render_exports(base_url: str, job_id: str, res: dict[str, Any], vid_bytes: bytes | None, stacked: bool) -> None:
    artifacts = set(res.get("artifacts") or [])
    tracks = res.get("tracks") or []

    def _btn_video():
        if vid_bytes is not None:
            st.download_button(
                f"Download Video ({len(vid_bytes) / 1e6:.1f} MB)",
                vid_bytes,
                file_name=f"trace_{job_id}_annotated.mp4",
                mime="video/mp4",
                type="primary",
                width="stretch",
            )
        else:
            st.button("Video Unavailable", disabled=True, width="stretch")

    def _btn_heatmap():
        if "heatmap" in artifacts:
            try:
                raw = _fetch_artifact(base_url, job_id, "heatmap")
                st.download_button("Heatmap PNG", raw, file_name=f"trace_{job_id}_heatmap.png", mime="image/png", width="stretch")
                return
            except ApiError:
                pass
        st.button("Heatmap PNG", disabled=True, width="stretch")

    def _btn_trajectories():
        if "trajectories" in artifacts:
            try:
                raw = _fetch_artifact(base_url, job_id, "trajectories")
                st.download_button("Paths PNG", raw, file_name=f"trace_{job_id}_trajectories.png", mime="image/png", width="stretch")
                return
            except ApiError:
                pass
        st.button("Paths PNG", disabled=True, width="stretch")

    def _btn_json():
        st.download_button(
            "JSON",
            json.dumps(res, indent=2),
            file_name=f"trace_{job_id}_results.json",
            mime="application/json",
            width="stretch",
        )

    def _btn_csv():
        if tracks:
            csv_df = pd.DataFrame([{k: v for k, v in tr.items() if k != "points"} for tr in tracks])
            st.download_button("Tracks CSV", csv_df.to_csv(index=False), file_name=f"trace_{job_id}_tracks.csv", mime="text/csv", width="stretch")
        else:
            st.button("Tracks CSV", disabled=True, width="stretch")

    if stacked:
        with st.container(border=True):
            t.panel_label("Downloads")
            _btn_video()
            r1, r2 = st.columns(2, gap="small")
            with r1:
                _btn_heatmap()
                _btn_json()
            with r2:
                _btn_trajectories()
                _btn_csv()
    else:
        cols = st.columns([1.6, 1, 1, 1, 1], gap="small")
        with cols[0]:
            _btn_video()
        with cols[1]:
            _btn_heatmap()
        with cols[2]:
            _btn_trajectories()
        with cols[3]:
            _btn_json()
        with cols[4]:
            _btn_csv()


def _render_video_stage(base_url: str, job_id: str, res: dict[str, Any]) -> None:
    artifacts = set(res.get("artifacts") or [])
    proc = res["processing"]

    hdr_l, hdr_r = st.columns([2.2, 1], vertical_alignment="center")
    with hdr_l:
        vid = res["video"]
        t.meta_bar([
            ("File", vid["filename"]),
            ("Mode", _mode_label(proc.get("detection_mode", "person_only"))),
            ("Resolution", f"{vid['width']}×{vid['height']}"),
        ])
    with hdr_r:
        size = st.radio(
            "Player size",
            ["Compact", "Medium", "Large"],
            index=1,
            horizontal=True,
            key="results_video_size",
            label_visibility="collapsed",
        )

    vid_bytes: bytes | None = None
    load_error: str | None = None
    if "annotated_video" in artifacts:
        try:
            vid_bytes = _fetch_artifact(base_url, job_id, "annotated_video")
        except ApiError as exc:
            load_error = str(exc)

    def _player():
        if load_error:
            st.error(f"Could not load video: {load_error}")
        elif vid_bytes is not None:
            if proc.get("annotated_codec") == "mp4v":
                st.warning("Saved as MPEG-4 (mp4v). Download the video to play locally.")
            st.video(vid_bytes, format="video/mp4")
        else:
            t.empty_state("No exported video", "Enable video export in Advanced options to view annotated playback.")

    if size == "Compact":
        c_vid, c_side = st.columns([1.05, 1], gap="large")
        with c_vid:
            _player()
        with c_side:
            _render_exports(base_url, job_id, res, vid_bytes, stacked=True)
    elif size == "Medium":
        c_vid, c_side = st.columns([1.7, 1], gap="large")
        with c_vid:
            _player()
        with c_side:
            _render_exports(base_url, job_id, res, vid_bytes, stacked=True)
    else:
        _player()
        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        _render_exports(base_url, job_id, res, vid_bytes, stacked=False)


def _render_metric_strip(res: dict[str, Any]) -> None:
    s = res["summary"]
    proc = res["processing"]
    line = res.get("line")
    class_counts = res.get("class_counts") or []

    cells: list[tuple[str, str, str, str, bool]] = [
        ("Unique People", fmt_num(s["confirmed_people"], 0), "", "", True),
        (
            "Peak in Frame",
            fmt_num(s["peak_people"], 0),
            "",
            f"at {fmt_seconds(s['peak_people_time_s'])}" if s["peak_people_time_s"] is not None else "",
            False,
        ),
        ("Avg Occupancy", fmt_num(s["avg_people"], 1), "people", "", False),
    ]
    if line:
        cells.append((f"{line['name']}", f"+{line['entries']} / -{line['exits']}", "", f"net {line['net']:+d}", True))
    elif proc.get("detection_mode") in ("multi_class", "open_vocab"):
        alerts = res.get("alert_events") or []
        if alerts:
            unique_alert_cls = sorted({a["class_name"] for a in alerts})
            cells.append(("Safety Alerts", str(len(alerts)), "", ", ".join(unique_alert_cls[:2]), True))
        else:
            cells.append(("Categories", str(len(class_counts)), "", "", False))

    cells.append(("Speed", fmt_num(proc["processing_fps"], 1), "fps", f"{proc['elapsed_s']:.1f}s", False))
    t.metric_strip(cells)


def _render_summary_tab(res: dict[str, Any]) -> None:
    ts = res.get("timeseries") or []
    zones = res.get("zones") or []
    line = res.get("line")
    class_counts = res.get("class_counts") or []

    show_classes = res["processing"].get("detection_mode") in ("multi_class", "open_vocab") and len(class_counts) > 0
    if show_classes:
        c_left, c_right = st.columns([1.6, 1], gap="large")
    else:
        c_left, c_right = st.container(), None

    with c_left:
        t.panel_label("People over time")
        if ts:
            df_ts = pd.DataFrame(ts)
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df_ts["time_s"],
                    y=df_ts["people"],
                    mode="lines",
                    name="People",
                    line=dict(color=t.BURNT, width=2.4),
                    fill="tozeroy",
                    fillcolor="rgba(196,84,24,0.10)",
                    hovertemplate="%{x:.1f}s · %{y} people<extra></extra>",
                )
            )
            for i, z in enumerate(zones):
                zname = z["name"]
                fig.add_trace(
                    go.Scatter(
                        x=df_ts["time_s"],
                        y=[row.get("zones", {}).get(zname, 0) for row in ts],
                        mode="lines",
                        name=zname,
                        line=dict(color=t.SERIES[(i + 1) % len(t.SERIES)], width=1.6, dash="dot"),
                    )
                )
            fig.update_layout(height=280, xaxis_title="Time (s)", yaxis_title="People", yaxis=dict(rangemode="tozero"), hovermode="x unified")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        else:
            t.empty_state("No timeline data", "No frames were recorded.")

    if show_classes and c_right is not None:
        with c_right:
            t.panel_label("Detected objects")
            bar = go.Figure(
                go.Bar(
                    x=[c["total_detections"] for c in class_counts],
                    y=[c["class_name"] for c in class_counts],
                    orientation="h",
                    marker_color=[t.RED if _is_alert(c["class_name"]) else t.CLASS_HEX.get(c["class_name"], t.CYAN) for c in class_counts],
                    text=[f"{c['total_detections']}" for c in class_counts],
                    textposition="auto",
                )
            )
            bar.update_layout(height=280, xaxis_title="Detections", yaxis=dict(autorange="reversed"), margin=dict(l=10, r=12, t=20, b=12))
            st.plotly_chart(bar, width="stretch", config={"displayModeBar": False})

    alerts = res.get("alert_events") or []
    active_classes = res["processing"].get("classes") or []
    if alerts:
        t.panel_label("Safety alerts", f"{len(alerts)} detected")
        adf = pd.DataFrame([
            {"Item": a["class_name"], "Time (s)": a["time_s"], "Frame": a["frame"], "Confidence": f"{a['confidence']:.0%}"}
            for a in alerts
        ])
        st.dataframe(adf, width="stretch", hide_index=True, height=min(260, 42 + 35 * len(alerts)))
    elif any(_is_alert(c) for c in active_classes):
        t.note("No sharp objects or weapons detected above the confidence threshold.")

    if zones:
        t.panel_label("Zones")
        zdf = pd.DataFrame([
            {
                "Zone": z["name"],
                "Visitors": z["unique_visitors"],
                "Peak": z["peak_occupancy"],
                "Avg": round(z["avg_occupancy"], 2),
                "Avg dwell (s)": z["avg_dwell_s"],
            }
            for z in zones
        ])
        st.dataframe(zdf, width="stretch", hide_index=True)

    if line:
        t.panel_label(f"Line crossings — {line['name']}", f"IN {line['entries']} · OUT {line['exits']}")
        events = line.get("events") or []
        if events:
            edf = pd.DataFrame([
                {"ID": e["track_id"], "Direction": e["direction"].upper(), "Time (s)": e["time_s"]}
                for e in events
            ])
            st.dataframe(edf, width="stretch", hide_index=True, height=min(260, 42 + 35 * len(events)))


def _render_spatial_tab(base_url: str, job_id: str, res: dict[str, Any]) -> None:
    artifacts = set(res.get("artifacts") or [])
    grid = res.get("heatmap_grid") or []
    w, h = res["video"]["width"], res["video"]["height"]

    c1, c2 = st.columns(2, gap="large")
    with c1:
        t.panel_label("Heatmap")
        hmode = st.radio("Heatmap view", ["Overlay", "Interactive"], horizontal=True, label_visibility="collapsed")
        if hmode == "Overlay" and "heatmap" in artifacts:
            try:
                st.image(_fetch_artifact(base_url, job_id, "heatmap"), width="stretch")
            except ApiError as exc:
                st.warning(str(exc))
        elif grid:
            fig_hm = go.Figure(go.Heatmap(z=grid, colorscale="Turbo", zmin=0, zmax=1, colorbar=dict(thickness=10)))
            fig_hm.update_yaxes(autorange="reversed", scaleanchor="x")
            fig_hm.update_layout(height=380, margin=dict(l=0, r=0, t=8, b=0))
            st.plotly_chart(fig_hm, width="stretch", config={"displayModeBar": False})
        else:
            t.empty_state("No heatmap", "No people were detected in this clip.")

    with c2:
        t.panel_label("Movement paths")
        tmode = st.radio("Path view", ["Image", "Interactive"], horizontal=True, label_visibility="collapsed")
        if tmode == "Image" and "trajectories" in artifacts:
            try:
                st.image(_fetch_artifact(base_url, job_id, "trajectories"), width="stretch")
            except ApiError as exc:
                st.warning(str(exc))
        elif "background" in artifacts:
            try:
                rgb = bytes_to_rgb(_fetch_artifact(base_url, job_id, "background"))
                if rgb is not None:
                    uri, pw, ph = rgb_to_data_uri(rgb, max_width=900)
                    fig_t = charts.scene_figure(uri, pw, ph, w, h, height=380)
                    for idx, tr in enumerate([x for x in res.get("tracks", []) if x["confirmed"]][:60]):
                        pts = tr.get("points") or []
                        if len(pts) < 2:
                            continue
                        fig_t.add_trace(
                            go.Scatter(
                                x=[p[0] for p in pts],
                                y=[p[1] for p in pts],
                                mode="lines",
                                name=f"ID {tr['track_id']}",
                                line=dict(color=t.SERIES[idx % len(t.SERIES)], width=2),
                            )
                        )
                    st.plotly_chart(fig_t, width="stretch", config={"displayModeBar": False})
            except ApiError as exc:
                st.warning(str(exc))
        else:
            t.empty_state("No paths", "Trajectory overlay was not produced.")


def _render_tracks_tab(res: dict[str, Any]) -> None:
    tracks = res.get("tracks") or []
    if not tracks:
        t.empty_state("No people tracked", "No people were detected above the confidence threshold.")
        return

    only_conf = st.checkbox("Confirmed tracks only", value=True, key=f"conf_tbl_{res['job_id']}")
    filtered = [tr for tr in tracks if (tr["confirmed"] or not only_conf)]
    df = pd.DataFrame([
        {
            "ID": tr["track_id"],
            "Confirmed": tr["confirmed"],
            "Start (s)": tr["first_time_s"],
            "End (s)": tr["last_time_s"],
            "Duration (s)": tr["duration_s"],
            "Frames": tr["frames_observed"],
            "Confidence": tr["mean_confidence"],
        }
        for tr in filtered
    ])
    st.dataframe(df, width="stretch", hide_index=True)


def _render_diagnostics_tab(client: TraceClient, job_id: str, res: dict[str, Any]) -> None:
    s = res["summary"]
    ts = res.get("timeseries") or []
    cfg = res.get("config") or {}
    vid = res["video"]
    has_raw_series = any(p.get("raw_people") is not None for p in ts)

    if has_raw_series:
        peak_raw = s.get("peak_raw_people")
        t.panel_label("Raw detections vs. tracked people")
        df_ts = pd.DataFrame(ts)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_ts["time_s"], y=df_ts["raw_people"], mode="lines", name="Raw detections", line=dict(color=t.AMBER, width=1.8, dash="dot")))
        fig.add_trace(go.Scatter(x=df_ts["time_s"], y=df_ts["people"], mode="lines", name="Tracked", line=dict(color=t.BURNT, width=2.2)))
        fig.update_layout(height=240, xaxis_title="Time (s)", yaxis_title="People", yaxis=dict(rangemode="tozero"), hovermode="x unified")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption(f"Peak raw: {peak_raw} · Peak tracked: {s['peak_people']}")

    t.panel_label("Frame inspector", "Inspect raw vs. tracked boxes at any timestamp")
    max_dur = float(vid.get("duration_s") or s.get("analysed_duration_s") or 60.0)
    default_t = float(s.get("peak_people_time_s") or 0.0)
    imgsz_opts = [320, 480, 640, 800, 960, 1280]
    cfg_imgsz = int(cfg.get("imgsz") or 640)
    if cfg_imgsz not in imgsz_opts:
        cfg_imgsz = 640

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1], vertical_alignment="bottom")
    inspect_t = c1.number_input("Time (s)", 0.0, max(max_dur, 0.1), min(default_t, max_dur), 0.1, key=f"dbg_t_{job_id}")
    inspect_imgsz = c2.selectbox("Size (px)", imgsz_opts, index=imgsz_opts.index(cfg_imgsz), key=f"dbg_sz_{job_id}")
    inspect_conf = c3.number_input("Confidence", 0.05, 0.95, float(cfg.get("confidence") or 0.25), 0.05, key=f"dbg_c_{job_id}")
    run_inspect = c4.button("Inspect Frame", type="primary", width="stretch", key=f"dbg_btn_{job_id}")

    state_key = f"dbg_res_{job_id}"
    if run_inspect:
        with st.spinner("Inspecting frame…"):
            try:
                st.session_state[state_key] = client.debug_frame(
                    job_id,
                    time_s=float(inspect_t),
                    confidence=float(inspect_conf),
                    iou=float(cfg.get("iou") or 0.50),
                    imgsz=int(inspect_imgsz),
                )
            except ApiError as exc:
                st.error(str(exc))

    dbg = st.session_state.get(state_key)
    if dbg:
        t.metric_strip([
            ("Frame", f"#{dbg['frame']}", "", f"{dbg['time_s']:.2f}s", False),
            ("Raw", str(dbg["raw_people"]), "", "", False),
            ("Tracked", str(dbg["tracked_people"]), "", "", True),
            ("Untracked", str(dbg["untracked_people"]), "", "", False),
        ])
        col_img, col_tbl = st.columns([1.3, 1], gap="large")
        with col_img:
            st.image(base64.b64decode(dbg["image_b64"]), width="stretch")
        with col_tbl:
            dets = dbg.get("detections") or []
            if dets:
                rows = [
                    {
                        "Status": "Tracked" if d["status"] == "tracked" else "Raw only",
                        "ID": f"#{d['track_id']}" if d["track_id"] is not None else "—",
                        "Conf.": f"{d['confidence']:.2f}",
                    }
                    for d in dets
                ]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render(client: TraceClient, api_ok: bool) -> None:
    if not api_ok:
        t.page_header("Results")
        t.empty_state("Engine offline", "Start the backend service to view results.")
        return

    try:
        jobs = client.jobs()
    except ApiError as exc:
        st.error(str(exc))
        return

    completed = [j for j in jobs if j["status"] == "completed"]
    if not completed:
        t.page_header("Results")
        t.empty_state("No results yet", "Upload a video to see annotated playback and counts here.")
        if st.button("Upload a video", type="primary"):
            st.session_state["nav"] = "Video"
            st.rerun()
        return

    ids = [j["job_id"] for j in completed]
    selected = st.session_state.get("selected_job")
    if selected not in ids:
        selected = ids[0]
        st.session_state["selected_job"] = selected

    labels = {j["job_id"]: f"{j['filename']} ({j['created_at'][:16].replace('T', ' ')})" for j in completed}

    h_l, h_sel, h_new = st.columns([1.3, 1.8, 0.9], vertical_alignment="bottom")
    with h_l:
        t.page_header("Results")
    with h_sel:
        if len(ids) > 1:
            chosen = st.selectbox("Analysis", ids, index=ids.index(selected), format_func=lambda jid: labels[jid], label_visibility="collapsed")
            if chosen != selected:
                st.session_state["selected_job"] = chosen
                selected = chosen
    with h_new:
        if st.button("New video", width="stretch"):
            st.session_state["nav"] = "Video"
            st.rerun()

    base_url = client.base.removesuffix("/api/v1")
    try:
        res = _fetch_results(base_url, selected)
    except ApiError as exc:
        st.error(f"Could not load results: {exc}")
        return

    for wmsg in res.get("warnings") or []:
        st.warning(wmsg)

    _render_video_stage(base_url, selected, res)
    _render_metric_strip(res)

    tab_s, tab_m, tab_t, tab_d = st.tabs(["Summary", "Heatmap & Paths", "People Log", "Diagnostics"])
    with tab_s:
        _render_summary_tab(res)
    with tab_m:
        _render_spatial_tab(base_url, selected, res)
    with tab_t:
        _render_tracks_tab(res)
    with tab_d:
        _render_diagnostics_tab(client, selected, res)
