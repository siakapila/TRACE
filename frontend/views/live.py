"""Live Camera view: connect a real RTSP/IP camera or run the built-in demo feed."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as t
from api_client import ApiError, TraceClient
from views.analyze import (
    DEFAULT_MULTI_CLASSES,
    DEFAULT_OPEN_VOCAB_TEXT,
    SUPPORTED_MULTI_CLASSES,
    _available_samples,
)


def _status_badge(st_data: dict) -> str:
    state = st_data.get("state", "idle")
    is_demo = bool(st_data.get("is_demo"))
    if state == "running":
        return t.feed_badge("demo", "Demo feed") if is_demo else t.feed_badge("live", "Live camera")
    if state == "connecting":
        return t.feed_badge("demo", "Connecting…")
    if state == "reconnecting":
        return t.feed_badge("warn", "Reconnecting…")
    if state == "error":
        return t.feed_badge("warn", "Connection failed")
    return t.feed_badge("idle", "Standby")


def _render_live_stage(client: TraceClient) -> None:
    try:
        st_data = client.live_status()
    except ApiError as exc:
        st.error(str(exc))
        return

    state = st_data.get("state", "idle")
    running = bool(st_data.get("running"))
    is_demo = bool(st_data.get("is_demo"))

    if state == "error":
        t.alert_box(st_data.get("error") or "Could not connect to camera stream.")
        return

    if not running and st_data.get("frames_processed", 0) == 0:
        t.empty_state(
            "No camera connected",
            "Start the demo feed to test live tracking, or switch to Connect camera to enter your RTSP URL.",
        )
        return

    frame_bytes = client.live_frame()
    if frame_bytes:
        st.image(frame_bytes, width="stretch")
    elif running:
        t.empty_state("Connecting to feed…", "Loading detection model and waiting for the first frame.")

    cur_cls = st_data.get("current_classes") or {}
    other_cnt = sum(v for k, v in cur_cls.items() if k != "person")
    alerts = st_data.get("recent_alerts") or []

    cells = [
        ("In Frame", str(st_data.get("people_in_frame", 0)), "people", "", True),
        ("Unique People", str(st_data.get("confirmed_people", 0)), "", "", False),
        ("Peak", str(st_data.get("peak_people", 0)), "", "", False),
        ("Speed", f"{st_data.get('fps', 0.0):.1f}", "fps", "", False),
    ]
    if st_data.get("detection_mode") in ("multi_class", "open_vocab") and other_cnt > 0:
        cells.append(("Other Objects", str(other_cnt), "", "", False))
    t.metric_strip(cells)

    feed_label = "Demo feed" if is_demo else "Live camera"
    t.meta_bar([
        ("Feed", f"{feed_label} · {st_data.get('source_kind') or '—'}"),
        ("Source", st_data.get("source") or "—"),
        ("Status", state.capitalize()),
    ])

    if alerts:
        latest = alerts[0]
        t.alert_box(
            f"Safety alert: {latest['class_name']} detected ({latest['confidence']:.0%}) · {len(alerts)} recent alert(s)"
        )

    hist = st_data.get("history") or []
    totals = st_data.get("total_class_detections") or {}
    if len(hist) >= 4:
        with st.expander("Live activity & detected objects", expanded=False):
            c_chart, c_cls = st.columns([1.6, 1], gap="medium") if totals else (st.container(), None)
            with c_chart:
                df_h = pd.DataFrame(hist)
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=df_h["time_s"],
                        y=df_h["people"],
                        mode="lines",
                        name="People",
                        line=dict(color=t.BURNT, width=2.4),
                        fill="tozeroy",
                        fillcolor="rgba(196, 84, 24, 0.10)",
                    )
                )
                fig.update_layout(height=220, xaxis_title="Elapsed (s)", yaxis_title="People", yaxis=dict(rangemode="tozero"))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

            if c_cls is not None and totals:
                with c_cls:
                    df_c = pd.DataFrame(
                        [{"Object": k, "Detections": v, "Now": cur_cls.get(k, 0)} for k, v in sorted(totals.items(), key=lambda x: -x[1])]
                    )
                    st.dataframe(df_c, width="stretch", hide_index=True, height=220)


def render(client: TraceClient, api_ok: bool, api_url: str = "", embedded_mode: bool = False) -> None:
    if not api_ok:
        t.page_header("Live camera", "Monitor an RTSP/IP camera in real time.", badge_html=t.feed_badge("warn", "Offline"))
        t.empty_state("Engine offline", "Start TRACE locally with `python scripts/run_local.py` to use live monitoring.")
        return

    try:
        current = client.live_status()
    except ApiError as exc:
        st.error(str(exc))
        return
    is_running = bool(current.get("running"))

    t.page_header(
        "Live camera",
        "Monitor a real RTSP/IP camera or test with the built-in demo feed.",
        badge_html=_status_badge(current),
    )

    left, right = st.columns([1.85, 1], gap="large")

    with right:
        with st.container(border=True):
            src_choice = st.radio(
                "Feed type",
                ["Demo feed", "Connect camera"],
                horizontal=True,
                label_visibility="collapsed",
                key="live_src_choice",
            )
            use_camera = src_choice == "Connect camera"

            rtsp_user = ""
            rtsp_pass = ""
            demo_clip_name: str | None = None
            if use_camera:
                source_val = st.text_input(
                    "Camera URL (RTSP)",
                    value=st.session_state.get("pref_rtsp", ""),
                    placeholder="rtsp://192.168.1.50:554/stream1",
                    key="live_rtsp_url",
                )
                u1, u2 = st.columns(2, gap="small")
                rtsp_user = u1.text_input("Username (optional)", value="", placeholder="admin", key="live_rtsp_user")
                rtsp_pass = u2.text_input(
                    "Password (optional)",
                    value="",
                    type="password",
                    placeholder="••••••••",
                    key="live_rtsp_pass",
                )
                st.caption("Credentials are sent only to open the stream and are never saved or displayed.")
            else:
                source_val = "simulated"
                samples = _available_samples()
                sample_labels = [lbl for lbl, _ in samples]
                chosen_lbl = st.selectbox("Demo feed", sample_labels, key="live_demo_clip")
                chosen_path = next(p for lbl, p in samples if lbl == chosen_lbl)
                demo_clip_name = chosen_path.name if chosen_path else "vtest.avi"
                st.caption("Simulated camera feed for testing — switch to Connect camera for a live RTSP stream.")

            mode_opts = ["People & objects", "People only", "Safety & custom items"]
            pref_idx = {"multi_class": 0, "person_only": 1, "open_vocab": 2}.get(
                st.session_state.get("pref_mode", "multi_class"), 0
            )
            mode_label = st.radio("What to detect", mode_opts, index=pref_idx, key="live_mode")
            if mode_label == "Safety & custom items":
                mode = "open_vocab"
            elif mode_label == "People only":
                mode = "person_only"
            else:
                mode = "multi_class"

            classes = list(DEFAULT_MULTI_CLASSES)
            custom_classes = ["person"] + [c.strip() for c in DEFAULT_OPEN_VOCAB_TEXT.split(",") if c.strip()]
            if mode == "open_vocab":
                raw_v = st.text_area("Items to look for", value=DEFAULT_OPEN_VOCAB_TEXT, height=68, key="live_vocab")
                parsed = [tok.strip().lower() for tok in raw_v.replace("\n", ",").split(",") if tok.strip()]
                custom_classes = ["person"] + [c for c in dict.fromkeys(parsed) if c != "person"][:24]

            action_label = "Connect Camera" if use_camera else "Start Demo"
            b1, b2 = st.columns(2, gap="small")
            start_clicked = b1.button(action_label, type="primary", width="stretch")
            stop_clicked = b2.button("Stop", disabled=not is_running, width="stretch")

        with st.expander("Advanced options", expanded=False):
            if mode == "multi_class":
                classes = st.multiselect("Object categories", SUPPORTED_MULTI_CLASSES, default=DEFAULT_MULTI_CLASSES, key="live_classes")
                if "person" not in classes:
                    classes = ["person"] + classes

            c1, c2 = st.columns(2)
            conf = c1.slider("Sensitivity (confidence)", 0.10, 0.90, float(st.session_state.get("pref_conf", 0.25)), 0.05, key="live_conf")
            imgsz = c2.select_slider(
                "Detail level (px)",
                [320, 480, 640, 800, 960],
                value=min(960, int(st.session_state.get("pref_imgsz", 640))),
                key="live_imgsz",
            )
            show_raw = st.checkbox("Show untracked raw detections", value=False, key="live_raw")
            st.divider()
            st.caption("Local RTSP simulator (MediaMTX + FFmpeg):")
            st.code(".venv\\Scripts\\python.exe scripts\\start_rtsp_sim.py", language="powershell")
            if not embedded_mode and api_url:
                st.caption(f"MJPEG endpoint: `{api_url.rstrip('/')}/api/v1/live/stream.mjpg`")

        if start_clicked:
            clean_src = source_val.strip()
            if use_camera:
                if not clean_src:
                    st.error("Enter a camera URL (for example `rtsp://192.168.1.50:554/stream1`).")
                elif not clean_src.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
                    st.error("Camera URL must start with `rtsp://`, `rtsps://`, `http://`, or `https://`.")
                else:
                    st.session_state["pref_rtsp"] = clean_src
                    payload = {
                        "source": clean_src,
                        "username": rtsp_user.strip() or None,
                        "password": rtsp_pass or None,
                        "detection_mode": mode,
                        "classes": classes,
                        "custom_classes": custom_classes,
                        "confidence": conf,
                        "iou": float(st.session_state.get("pref_iou", 0.50)),
                        "imgsz": imgsz,
                        "show_raw_detections": show_raw,
                    }
                    try:
                        with st.spinner("Connecting to camera…"):
                            client.live_start(payload)
                        st.rerun()
                    except ApiError as exc:
                        st.error(str(exc))
            else:
                payload = {
                    "source": "simulated",
                    "demo_clip": demo_clip_name,
                    "detection_mode": mode,
                    "classes": classes,
                    "custom_classes": custom_classes,
                    "confidence": conf,
                    "iou": float(st.session_state.get("pref_iou", 0.50)),
                    "imgsz": imgsz,
                    "show_raw_detections": show_raw,
                }
                try:
                    with st.spinner("Starting demo feed…"):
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

    with left:
        if is_running:
            @st.fragment(run_every=0.55)
            def _live_poller():
                _render_live_stage(client)

            _live_poller()
        else:
            _render_live_stage(client)

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        with st.expander("How to connect a camera", expanded=False):
            st.markdown(
                "**CCTV / IP camera (same Wi-Fi)**\n"
                "1. Enable RTSP in your camera app and note its IP address.\n"
                "2. Switch to **Connect camera** and paste the stream URL (examples):\n"
                "   - Tapo: `rtsp://<ip>:554/stream1`\n"
                "   - Hikvision: `rtsp://<ip>:554/Streaming/Channels/101`\n"
                "   - Dahua: `rtsp://<ip>:554/cam/realmonitor?channel=1&subtype=0`\n"
                "   - Reolink: `rtsp://<ip>:554/h264Preview_01_main`\n"
                "3. Enter your optional **Username** and **Password** (never saved or shown) and click **Connect Camera**.\n\n"
                "**Use your phone as a camera**\n"
                "- **Android (IP Webcam):** Start server, then enter `http://<phone-ip>:8080/video`.\n"
                "- **iPhone (Larix / RTSP app):** Start stream, then paste the `rtsp://...` URL shown.\n\n"
                "**Testing locally without a camera**\n"
                "- Use **Demo feed** on the right, or enter `rtsp://127.0.0.1:8554/trace` when the local simulator is running.\n\n"
                "*Note: Local `192.168.x.x` cameras require TRACE to run on the same network.*"
            )
