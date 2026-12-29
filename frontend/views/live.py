"""'Live Monitor' view: real-time RTSP / IP camera feeds with YOLO + ByteTrack detection."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as t
from api_client import ApiError, TraceClient
from views.analyze import DEFAULT_MULTI_CLASSES, DEFAULT_OPEN_VOCAB_TEXT, SUPPORTED_MULTI_CLASSES


def _render_live_stage(client: TraceClient) -> None:
    try:
        st_data = client.live_status()
    except ApiError as exc:
        st.error(str(exc))
        return

    state = st_data.get("state", "idle")
    running = bool(st_data.get("running"))

    if state == "error":
        t.alert_box(f"Live stream error: {st_data.get('error') or 'Unknown stream failure.'}")
    elif not running and st_data.get("frames_processed", 0) == 0:
        t.empty_state(
            "Camera feed on standby",
            "Select the Simulated RTSP / Demo Feed or enter any live rtsp:// CCTV camera URL on the right, "
            "choose your detection mode, and click Start Live Feed.",
        )
        return

    frame_bytes = client.live_frame()
    if frame_bytes:
        st.image(frame_bytes, width="stretch")
    elif running:
        t.empty_state("Connecting to stream…", "Initialising YOLO model and reading live video frames.")

    # Compact editorial live telemetry strip
    cur_cls = st_data.get("current_classes") or {}
    other_cnt = sum(v for k, v in cur_cls.items() if k != "person")
    cls_summary = ", ".join(f"{k}: {v}" for k, v in cur_cls.items()) or "none in frame"
    alerts = st_data.get("recent_alerts") or []

    cells = [
        ("People in Frame", str(st_data.get("people_in_frame", 0)), "", f"raw YOLO: {st_data.get('raw_people_in_frame', 0)}", True),
        ("Confirmed Tracked", str(st_data.get("confirmed_people", 0)), "", f"{st_data.get('unique_track_ids', 0)} track IDs", False),
        ("Peak Occupancy", str(st_data.get("peak_people", 0)), "people", f"uptime {st_data.get('uptime_s', 0):.0f}s", False),
        ("Live Speed", f"{st_data.get('fps', 0.0):.1f}", "fps", f"{st_data.get('frames_processed', 0):,} frames", False),
    ]
    if st_data.get("detection_mode") in ("multi_class", "open_vocab"):
        cells.append(("Other Objects", str(other_cnt), "", cls_summary[:34], False))
    t.metric_strip(cells)

    t.meta_bar([
        ("State", state.upper()),
        ("Source", st_data.get("source_kind") or st_data.get("source") or "—"),
        ("Model", st_data.get("model") or "—"),
        ("Mode", st_data.get("detection_mode") or "—"),
    ])

    if alerts:
        latest = alerts[0]
        t.alert_box(
            f"Flagged detection: {latest['class_name']} ({latest['confidence']:.2f}) at {latest['time_s']:.1f}s "
            f"— {len(alerts)} recent alert(s)."
        )

    # Rolling live occupancy chart + cumulative class totals
    hist = st_data.get("history") or []
    totals = st_data.get("total_class_detections") or {}
    if len(hist) >= 2:
        c_chart, c_cls = st.columns([1.65, 1], gap="large") if totals else (st.container(), None)
        with c_chart:
            t.panel_label("Live Occupancy Timeline", "Tracked people vs. raw YOLO detections")
            df_h = pd.DataFrame(hist)
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df_h["time_s"],
                    y=df_h["people"],
                    mode="lines",
                    name="Tracked people",
                    line=dict(color=t.BURNT, width=2.4),
                    fill="tozeroy",
                    fillcolor="rgba(196, 84, 24, 0.10)",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df_h["time_s"],
                    y=df_h["raw_people"],
                    mode="lines",
                    name="Raw YOLO",
                    line=dict(color=t.AMBER, width=1.6, dash="dot"),
                )
            )
            fig.update_layout(height=245, xaxis_title="Elapsed (s)", yaxis_title="People", yaxis=dict(rangemode="tozero"))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        if c_cls is not None and totals:
            with c_cls:
                t.panel_label("Detected Classes", "Cumulative live detections")
                df_c = pd.DataFrame(
                    [{"Class": k, "Detections": v, "In Frame": cur_cls.get(k, 0)} for k, v in sorted(totals.items(), key=lambda x: -x[1])]
                )
                st.dataframe(df_c, width="stretch", hide_index=True, height=245)


def render(client: TraceClient, api_ok: bool, api_url: str = "", embedded_mode: bool = False) -> None:
    t.hero_banner(
        "Real-Time Monitoring · RTSP & Live CCTV",
        "Watch scenes unfold with live people counting and multi-class tracking.",
        "Connect any RTSP camera feed — or launch the built-in MediaMTX/FFmpeg simulated stream — powered by TRACE's live YOLO + ByteTrack pipeline.",
    )

    if not api_ok:
        t.empty_state("Backend engine offline", "Start TRACE with `python scripts/run_local.py` to enable live monitoring.")
        return

    try:
        current = client.live_status()
    except ApiError as exc:
        st.error(str(exc))
        return
    is_running = bool(current.get("running"))

    left, right = st.columns([1.75, 1], gap="large")

    with right:
        with st.container(border=True):
            t.panel_label("Camera Source", "RTSP or simulated")
            src_choice = st.radio(
                "Stream source",
                ["Simulated RTSP / Demo Feed", "Custom RTSP / IP Camera URL"],
                label_visibility="collapsed",
            )
            if src_choice.startswith("Custom"):
                source_val = st.text_input(
                    "RTSP stream URL",
                    value=st.session_state.get("pref_rtsp", "rtsp://127.0.0.1:8554/trace"),
                    placeholder="rtsp://username:password@camera-ip:554/stream1",
                )
            else:
                source_val = "simulated"
                st.caption("Connects to `rtsp://127.0.0.1:8554/trace` if MediaMTX is running locally, or streams the sample pedestrian & vehicle feed in real time.")

            st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
            t.panel_label("Detection Setup")
            mode_opts = [
                "Multi-class COCO (YOLO11n)",
                "Person tracking (YOLO11n)",
                "Weapons & Custom Objects (YOLO-World)",
            ]
            pref_idx = {"multi_class": 0, "person_only": 1, "open_vocab": 2}.get(st.session_state.get("pref_mode", "multi_class"), 0)
            mode_label = st.radio("Live detection mode", mode_opts, index=pref_idx, label_visibility="collapsed")
            if mode_label.startswith("Weapons"):
                mode = "open_vocab"
            elif mode_label.startswith("Multi-class"):
                mode = "multi_class"
            else:
                mode = "person_only"

            classes = list(DEFAULT_MULTI_CLASSES)
            custom_classes = ["person"] + [c.strip() for c in DEFAULT_OPEN_VOCAB_TEXT.split(",") if c.strip()]
            if mode == "multi_class":
                classes = st.multiselect("Classes", SUPPORTED_MULTI_CLASSES, default=DEFAULT_MULTI_CLASSES, key="live_classes")
                if "person" not in classes:
                    classes = ["person"] + classes
            elif mode == "open_vocab":
                raw_v = st.text_area("Custom classes", value=DEFAULT_OPEN_VOCAB_TEXT, height=70, key="live_vocab")
                parsed = [tok.strip().lower() for tok in raw_v.replace("\n", ",").split(",") if tok.strip()]
                custom_classes = ["person"] + [c for c in dict.fromkeys(parsed) if c != "person"][:24]

            c1, c2 = st.columns(2)
            conf = c1.slider("Confidence", 0.10, 0.90, float(st.session_state.get("pref_conf", 0.25)), 0.05, key="live_conf")
            imgsz = c2.select_slider(
                "Image size",
                [320, 480, 640, 800, 960],
                value=min(960, int(st.session_state.get("pref_imgsz", 640))),
                key="live_imgsz",
            )
            show_raw = st.checkbox("Show untracked raw YOLO boxes", value=False, key="live_raw")

            b1, b2 = st.columns(2, gap="small")
            start_clicked = b1.button("Start Live Feed", type="primary", width="stretch")
            stop_clicked = b2.button("Stop Feed", disabled=not is_running, width="stretch")

            if start_clicked:
                payload = {
                    "source": source_val.strip() or "simulated",
                    "detection_mode": mode,
                    "classes": classes,
                    "custom_classes": custom_classes,
                    "confidence": conf,
                    "iou": float(st.session_state.get("pref_iou", 0.50)),
                    "imgsz": imgsz,
                    "show_raw_detections": show_raw,
                }
                try:
                    client.live_start(payload)
                    st.rerun()
                except ApiError as exc:
                    st.error(str(exc))

            if stop_clicked:
                try:
                    client.live_stop()
                    st.rerun()
                except ApiError as exc:
                    st.error(str(exc))

        with st.expander("Local RTSP simulator (MediaMTX + FFmpeg)", expanded=False):
            st.markdown(
                "Run a real local RTSP server pushing looping H.264 footage to `rtsp://127.0.0.1:8554/trace`:\n"
                "```powershell\n"
                ".venv\\Scripts\\python.exe scripts\\start_rtsp_sim.py\n"
                "```\n"
                "Then select **Simulated RTSP / Demo Feed** (auto-detects port `8554`) or enter `rtsp://127.0.0.1:8554/trace`."
            )
            if not embedded_mode and api_url:
                st.caption(f"Direct MJPEG endpoint: `{api_url.rstrip('/')}/api/v1/live/stream.mjpg`")

    with left:
        t.panel_label("Live Camera Feed", "Annotated with bounding boxes, class labels & ByteTrack IDs")

        if is_running:
            @st.fragment(run_every=0.55)
            def _live_poller():
                _render_live_stage(client)

            _live_poller()
        else:
            _render_live_stage(client)
