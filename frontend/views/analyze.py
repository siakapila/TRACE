"""'New Analysis' view: large video preview, intuitive upload controls and detection settings."""

from __future__ import annotations

import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import theme as t
from api_client import ApiError, TraceClient
from utils import first_frame, parse_points, rgb_to_data_uri

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = PROJECT_ROOT / "sample_videos"
SAMPLE_VIDEO = SAMPLE_DIR / "vtest.avi"
SAMPLE_VIDEO_URL = "https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi"

SAMPLE_LABELS: dict[str, str] = {
    "vtest.avi": "Pedestrians & Parked Cars — tracking, zones & heatmaps",
    "traffic_cyclists.mp4": "Street Traffic & Pedestrians — multi-class cars & people",
    "knife_cutting.mp4": "Kitchen Knife — sharp-object alert demo (YOLO-World)",
    "scissors_cutting.mp4": "Scissors Cutting — sharp-object alert demo (YOLO11n COCO)",
}


def _available_samples() -> list[tuple[str, Path | None]]:
    """Return (display_label, local_path_or_None) for built-in sample clips."""
    found: dict[str, Path] = {}
    if SAMPLE_DIR.exists():
        for p in sorted(SAMPLE_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov") and p.stat().st_size > 0:
                found[p.name] = p
    items: list[tuple[str, Path | None]] = []
    # Preserve curated order first
    for fname, label in SAMPLE_LABELS.items():
        if fname in found:
            items.append((label, found.pop(fname)))
        elif fname == "vtest.avi":
            items.append((label, None))  # auto-downloads on demand
    for fname, path in found.items():
        items.append((f"{fname}", path))
    return items

SUPPORTED_MULTI_CLASSES = [
    "person",
    "car",
    "bicycle",
    "motorcycle",
    "bus",
    "truck",
    "backpack",
    "handbag",
    "suitcase",
    "knife",
    "scissors",
    "baseball bat",
]
DEFAULT_MULTI_CLASSES = ["person", "car", "bicycle", "motorcycle", "knife", "scissors"]
DEFAULT_OPEN_VOCAB_TEXT = "knife, gun, pistol, scissors, nail cutter, box cutter, blade, car, bicycle, motorcycle"

DEFAULT_ZONES = pd.DataFrame(
    [{"Enabled": False, "Zone": "Walkway Zone", "Points (x,y %)": "25,45; 75,45; 75,92; 25,92"}]
)


@st.cache_data(show_spinner=False, max_entries=6)
def _preview(key: str, suffix: str, _data: bytes):
    rgb, info = first_frame(_data, suffix)
    if rgb is None:
        return None, info
    uri, pw, ph = rgb_to_data_uri(rgb, max_width=1200)
    return (uri, pw, ph), info


@st.cache_data(show_spinner="Loading sample clip…", max_entries=6)
def _load_sample_bytes(path_str: str | None) -> bytes | None:
    if path_str:
        p = Path(path_str)
        if p.exists() and p.stat().st_size > 0:
            return p.read_bytes()
    if SAMPLE_VIDEO.exists() and SAMPLE_VIDEO.stat().st_size > 0:
        return SAMPLE_VIDEO.read_bytes()
    cached = Path(tempfile.gettempdir()) / "trace_vtest.avi"
    if cached.exists() and cached.stat().st_size > 0:
        return cached.read_bytes()
    try:
        with urllib.request.urlopen(SAMPLE_VIDEO_URL, timeout=60) as resp:
            data = resp.read()
        try:
            cached.write_bytes(data)
        except OSError:
            pass
        return data
    except Exception:
        return None


def _detection_panel(is_sample: bool, high_res: bool = False) -> dict:
    t.panel_label("Detection Mode")
    mode_opts = [
        "Person tracking (YOLO11n)",
        "Multi-class COCO (YOLO11n)",
        "Weapons & Custom Objects (YOLO-World)",
    ]
    pref_idx = {"person_only": 0, "multi_class": 1, "open_vocab": 2}.get(st.session_state.get("pref_mode", "multi_class"), 1)
    mode_label = st.radio(
        "Detection mode",
        mode_opts,
        index=pref_idx,
        label_visibility="collapsed",
        help="YOLO11n handles fast person tracking and standard COCO objects (including knife & scissors). "
             "YOLO-World adds open-vocabulary detection for custom classes like gun, pistol, nail cutter, or blade.",
    )
    if mode_label.startswith("Weapons"):
        detection_mode = "open_vocab"
    elif mode_label.startswith("Multi-class"):
        detection_mode = "multi_class"
    else:
        detection_mode = "person_only"

    selected_classes = list(DEFAULT_MULTI_CLASSES)
    custom_classes = ["person"] + [c.strip() for c in DEFAULT_OPEN_VOCAB_TEXT.split(",") if c.strip()]

    if detection_mode == "multi_class":
        selected_classes = st.multiselect(
            "COCO classes to detect",
            SUPPORTED_MULTI_CLASSES,
            default=DEFAULT_MULTI_CLASSES,
            help="'person' is always tracked with ByteTrack IDs; all selected classes are drawn with labels & confidence.",
        )
        if "person" not in selected_classes:
            selected_classes = ["person"] + selected_classes
    elif detection_mode == "open_vocab":
        raw_vocab = st.text_area(
            "Objects to detect (comma-separated, 'person' always included)",
            value=DEFAULT_OPEN_VOCAB_TEXT,
            height=78,
            help="Pretrained YOLO-World v2 detects any listed object classes using text prompts. Weapon & sharp-object detections are highlighted in red.",
        )
        parsed = []
        for tok in raw_vocab.replace("\n", ",").split(","):
            name = " ".join(tok.strip().lower().split())
            if name and name not in parsed and name != "person":
                parsed.append(name[:40])
        custom_classes = ["person"] + parsed[:24]
        st.caption(
            "Open-vocabulary YOLO-World v2 runs slower on CPU than YOLO11n — consider Frame stride 2–3 on long videos. "
            "Small items (e.g. nail cutter, blade) require clear close-up visibility."
        )

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    t.panel_label("Parameters")
    default_imgsz = 480 if is_sample else (960 if (high_res and detection_mode != "open_vocab") else int(st.session_state.get("pref_imgsz", 640)))
    c1, c2 = st.columns(2)
    conf = c1.slider(
        "Confidence",
        0.10,
        0.90,
        float(st.session_state.get("pref_conf", 0.25)),
        0.05,
        help="0.25 catches entering/distant people earlier; raise to 0.35–0.45 if you see false positives.",
    )
    imgsz = c2.select_slider(
        "Image size",
        [320, 480, 640, 800, 960, 1280],
        value=default_imgsz,
        help="Higher image size (960–1280) improves small/distant people and sharp-object recall on 1080p+ footage.",
    )
    if high_res and imgsz <= 640 and detection_mode != "open_vocab":
        st.caption("Tip: For 1080p+ footage with distant people, 960 or 1280 detects people much earlier.")

    c3, c4 = st.columns(2)
    stride = c3.slider(
        "Frame stride",
        1,
        5,
        2 if detection_mode == "open_vocab" else 1,
        help="Process every Nth frame to speed up CPU execution.",
    )
    max_frames = c4.number_input(
        "Frame limit (0 = all)",
        0,
        1_000_000,
        120 if is_sample else 0,
        step=60,
        help="Stop after N processed frames for fast previews.",
    )
    export = st.checkbox("Export annotated video (MP4)", value=True)

    with st.expander("Tracking & debug fine-tuning", expanded=False):
        a1, a2 = st.columns(2)
        iou = a1.slider("NMS IoU", 0.30, 0.85, 0.50, 0.05, help="Higher IoU (0.65–0.70) keeps closely overlapping people in crowds.")
        min_frames = a2.number_input("Min. track frames", 1, 120, 5)
        trail = st.slider("Trail length", 0, 120, 40)
        show_raw = st.checkbox(
            "Overlay untracked raw YOLO detections (debug)",
            value=False,
            help="Draws dashed amber boxes for raw YOLO person detections not currently active in ByteTrack.",
        )

    return dict(
        detection_mode=detection_mode,
        classes=selected_classes,
        custom_classes=custom_classes,
        confidence=conf,
        iou=iou,
        imgsz=imgsz,
        frame_stride=stride,
        min_track_frames=int(min_frames),
        max_frames=int(max_frames) or None,
        trail_length=trail,
        export_video=export,
        show_raw_detections=show_raw,
    )


def _line_controls() -> dict | None:
    enabled = st.checkbox("Enable entry / exit counting line", value=False)
    if not enabled:
        return None
    name = st.text_input("Line label", "Entrance", max_chars=40)
    c1, c2 = st.columns(2)
    x1 = c1.number_input("Start X (%)", 0.0, 100.0, 10.0, 1.0)
    y1 = c2.number_input("Start Y (%)", 0.0, 100.0, 58.0, 1.0)
    x2 = c1.number_input("End X (%)", 0.0, 100.0, 90.0, 1.0)
    y2 = c2.number_input("End Y (%)", 0.0, 100.0, 58.0, 1.0)
    reverse = st.checkbox("Flip IN direction")
    start, end = (x1 / 100, y1 / 100), (x2 / 100, y2 / 100)
    if reverse:
        start, end = end, start
    return {"name": name.strip() or "Line", "start": start, "end": end}


def _zone_controls() -> tuple[list[dict], list[str]]:
    st.caption("Format: `x,y; x,y; ...` in frame percentages (hover preview for coordinates).")
    df = st.data_editor(
        DEFAULT_ZONES,
        key="zones_editor",
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        column_config={
            "Enabled": st.column_config.CheckboxColumn(width="small", default=True),
            "Zone": st.column_config.TextColumn(max_chars=40, required=True),
            "Points (x,y %)": st.column_config.TextColumn(width="large", required=True),
        },
    )
    zones, errors, seen = [], [], set()
    for _, row in df.iterrows():
        if not row.get("Enabled"):
            continue
        name = str(row.get("Zone") or "").strip()
        if not name:
            errors.append("Every enabled zone needs a name.")
            continue
        if name in seen:
            errors.append(f"Duplicate zone name '{name}'.")
            continue
        try:
            zones.append({"name": name, "points": parse_points(row.get("Points (x,y %)") or "")})
            seen.add(name)
        except ValueError as exc:
            errors.append(f"{name}: {exc}")
    if len(zones) > 8:
        errors.append("Maximum 8 occupancy zones supported.")
    return zones, errors


def _submit_and_monitor(client: TraceClient, filename: str, data: bytes, config: dict) -> None:
    try:
        with st.spinner("Uploading video to TRACE API…"):
            job = client.create_job(filename, data, config)
    except ApiError as exc:
        st.error(f"Upload rejected: {exc}")
        return

    job_id = job["job_id"]
    st.session_state["active_job"] = job_id
    bar = st.progress(0.0, text="Queued")
    started = time.time()
    while True:
        try:
            job = client.job(job_id)
        except ApiError as exc:
            st.error(str(exc))
            return
        pct = float(job.get("progress") or 0.0)
        bar.progress(
            min(max(pct, 0.0), 1.0),
            text=f"{job.get('message') or job['status']} · {pct * 100:.0f}% · {time.time() - started:.0f}s",
        )
        if job["status"] == "completed":
            st.session_state["selected_job"] = job_id
            st.session_state["pending_nav"] = "Analytics"
            st.rerun()
        if job["status"] == "failed":
            st.error(f"Processing failed: {job.get('error')}")
            return
        time.sleep(0.8)


def render(client: TraceClient, api_ok: bool) -> None:
    t.page_header(
        "Video Analysis",
        "Upload recorded MP4, AVI, or MOV footage — or use the built-in sample clip — to run full YOLO + ByteTrack tracking, occupancy zones, heatmaps, and H.264 annotated export.",
        kicker="Recorded Footage Pipeline",
    )

    left, right = st.columns([1.8, 1], gap="large")

    # Right panel: neatly organised detection settings & spatial overlays
    with right:
        with st.container(border=True):
            t.panel_label("Input Source")
            source_mode = st.radio(
                "Input source",
                ["Upload video", "Sample clips"],
                horizontal=True,
                label_visibility="collapsed",
            )
            is_sample = source_mode != "Upload video"
            selected_sample: tuple[str, Path | None] | None = None
            if is_sample:
                samples = _available_samples()
                sample_labels = [lbl for lbl, _ in samples]
                chosen_lbl = st.selectbox("Choose a sample clip", sample_labels, key="selected_sample_clip")
                selected_sample = next(item for item in samples if item[0] == chosen_lbl)

            upload = None
            if not is_sample:
                upload = st.file_uploader(
                    "Upload MP4, AVI or MOV",
                    type=["mp4", "avi", "mov"],
                    label_visibility="collapsed",
                )

            high_res = False
            if not is_sample and upload is not None:
                _, _probe_info = _preview(f"upload:{upload.name}:{upload.size}", Path(upload.name).suffix.lower(), upload.getvalue())
                if _probe_info.get("width") and _probe_info.get("height"):
                    high_res = max(_probe_info["width"], _probe_info["height"]) >= 1280

            st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
            config = _detection_panel(is_sample=is_sample, high_res=high_res)

        with st.expander("Counting line (optional)", expanded=False):
            line = _line_controls()
        with st.expander("Occupancy zones (optional)", expanded=False):
            zones, zone_errors = _zone_controls()
        for err in zone_errors:
            st.warning(err)

        config.update(line=line, zones=zones)
        run_slot = st.container()

    # Left panel: adjustable video preview monitor
    with left:
        ph_l, ph_r = st.columns([2, 1], vertical_alignment="center")
        with ph_l:
            t.panel_label("Video Preview", "Hover frame for X / Y (%)")
        with ph_r:
            preview_size = st.radio(
                "Preview size",
                ["Compact", "Medium", "Large"],
                index=1,
                horizontal=True,
                key="analyze_preview_size",
                label_visibility="collapsed",
            )
        max_h = {"Compact": 340, "Medium": 460, "Large": 620}[preview_size]

        if is_sample:
            s_path = selected_sample[1] if selected_sample else None
            filename = s_path.name if s_path else "vtest.avi"
            suffix = s_path.suffix.lower() if s_path else ".avi"
            data = _load_sample_bytes(str(s_path) if s_path else None)
            if not data:
                st.error("Could not load the sample clip. Upload an MP4, AVI or MOV file instead.")
                return
            cache_key = f"sample:{filename}:{len(data)}"
        else:
            if upload is None:
                t.empty_state(
                    "No video loaded",
                    "Upload an MP4, AVI or MOV file on the right — or switch to the built-in sample clip "
                    "to test person tracking and multi-class detection immediately.",
                )
                with run_slot:
                    st.button("Start Analysis", type="primary", width="stretch", disabled=True)
                return
            filename = upload.name
            suffix = Path(upload.name).suffix.lower()
            data = upload.getvalue()
            cache_key = f"upload:{filename}:{upload.size}"

        img, info = _preview(cache_key, suffix, data)
        if img is None:
            st.error("Unable to decode video frames. Verify the file is a valid MP4, AVI or MOV.")
            return

        uri, pw, ph = img
        w, h = info["width"], info["height"]
        fps, frames = info["fps"], info["frames"]
        t.meta_bar([
            ("File", filename),
            ("Resolution", f"{w}×{h}"),
            ("FPS", f"{fps:.1f}" if fps else "unknown"),
            ("Duration", f"{frames / fps:.1f}s" if fps and frames else "unknown"),
            ("Size", f"{len(data) / 1e6:.1f} MB"),
        ])

        fig = charts.scene_figure(uri, pw, ph, 100, 100, height=min(max_h, int(max_h * ph / pw) + 80))
        for i, z in enumerate(zones):
            charts.add_zone(fig, [(x * 100, y * 100) for x, y in z["points"]], z["name"], t.SERIES[(i + 1) % len(t.SERIES)])
        if line:
            charts.add_line(
                fig,
                [c * 100 for c in line["start"]],
                [c * 100 for c in line["end"]],
                line["name"],
                aspect=w / h,
            )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        if fps and frames:
            n = max(1, (frames + config["frame_stride"] - 1) // config["frame_stride"])
            if config["max_frames"]:
                n = min(n, config["max_frames"])
            if config["detection_mode"] == "open_vocab":
                mode_txt = f"YOLO-World Open-Vocab ({len(config['custom_classes'])} classes)"
            elif config["detection_mode"] == "multi_class":
                mode_txt = "Multi-class (" + ", ".join(config["classes"]) + ")"
            else:
                mode_txt = "Person tracking"
            t.note(f"{n:,} frames queued · Mode: {mode_txt} · Running on CPU")

    with run_slot:
        clicked = st.button(
            "Start Analysis",
            type="primary",
            width="stretch",
            disabled=bool(zone_errors) or not api_ok,
        )
        if not api_ok:
            st.caption("Backend API is offline.")
        if clicked:
            _submit_and_monitor(client, filename, data, config)
