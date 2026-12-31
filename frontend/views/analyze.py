"""Video Analysis view: upload recorded footage or pick a sample clip."""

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
    "vtest.avi": "CCTV — Pedestrians & parked cars",
    "cctv_knife_person.mp4": "CCTV — Person holding knife (safety demo)",
    "cctv_gun_person.mp4": "CCTV — Person with handgun (safety demo)",
    "traffic_cyclists.mp4": "Street — Traffic & pedestrians (multi-class)",
    "motorcycles_crowd.mp4": "Street — Motorcycles, buses & crowd (multi-class)",
    "cyclist_road.mp4": "Road — Cyclist & person (multi-class)",
}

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
    [{"Enabled": False, "Zone": "Walkway", "Points (x,y %)": "25,45; 75,45; 75,92; 25,92"}]
)


def _available_samples() -> list[tuple[str, Path | None]]:
    found: dict[str, Path] = {}
    if SAMPLE_DIR.exists():
        for p in sorted(SAMPLE_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov") and p.stat().st_size > 0:
                found[p.name] = p
    items: list[tuple[str, Path | None]] = []
    for fname, label in SAMPLE_LABELS.items():
        if fname in found:
            items.append((label, found.pop(fname)))
        elif fname == "vtest.avi":
            items.append((label, None))
    for fname, path in found.items():
        items.append((fname, path))
    return items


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


def _line_controls() -> dict | None:
    enabled = st.checkbox("Add entry / exit counting line", value=False, key="vid_line_en")
    if not enabled:
        return None
    name = st.text_input("Line label", "Entrance", max_chars=40, key="vid_line_name")
    c1, c2 = st.columns(2)
    x1 = c1.number_input("Start X (%)", 0.0, 100.0, 10.0, 1.0, key="vid_lx1")
    y1 = c2.number_input("Start Y (%)", 0.0, 100.0, 58.0, 1.0, key="vid_ly1")
    x2 = c1.number_input("End X (%)", 0.0, 100.0, 90.0, 1.0, key="vid_lx2")
    y2 = c2.number_input("End Y (%)", 0.0, 100.0, 58.0, 1.0, key="vid_ly2")
    reverse = st.checkbox("Flip IN direction", key="vid_lrev")
    start, end = (x1 / 100, y1 / 100), (x2 / 100, y2 / 100)
    if reverse:
        start, end = end, start
    return {"name": name.strip() or "Line", "start": start, "end": end}


def _zone_controls() -> tuple[list[dict], list[str]]:
    st.caption("Points in frame % (`x,y; x,y; ...`). Hover the video preview for coordinates.")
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
        errors.append("Maximum 8 zones supported.")
    return zones, errors


def _submit_and_monitor(client: TraceClient, filename: str, data: bytes, config: dict) -> None:
    try:
        with st.spinner("Uploading video…"):
            job = client.create_job(filename, data, config)
    except ApiError as exc:
        st.error(f"Could not start analysis: {exc}")
        return

    job_id = job["job_id"]
    st.session_state["active_job"] = job_id
    bar = st.progress(0.0, text="Starting analysis…")
    started = time.time()
    while True:
        try:
            job = client.job(job_id)
        except ApiError as exc:
            st.error(str(exc))
            return
        pct = float(job.get("progress") or 0.0)
        elapsed = int(time.time() - started)
        stage = job.get("message") or job["status"]
        bar.progress(min(max(pct, 0.0), 1.0), text=f"{stage} · {pct * 100:.0f}% ({elapsed}s)")
        if job["status"] == "completed":
            st.session_state["selected_job"] = job_id
            st.session_state["pending_nav"] = "Results"
            st.rerun()
        if job["status"] == "failed":
            st.error(f"Analysis failed: {job.get('error')}")
            return
        time.sleep(0.8)


def render(client: TraceClient, api_ok: bool) -> None:
    t.page_header("Upload a video", "Analyse recorded footage and view detection results.")

    left, right = st.columns([1.85, 1], gap="large")

    with right:
        with st.container(border=True):
            source_mode = st.radio(
                "Source",
                ["Upload file", "Try a sample"],
                horizontal=True,
                label_visibility="collapsed",
                key="vid_source_mode",
            )
            is_sample = source_mode != "Upload file"

            selected_sample: tuple[str, Path | None] | None = None
            upload = None
            if is_sample:
                samples = _available_samples()
                sample_labels = [lbl for lbl, _ in samples]
                chosen_lbl = st.selectbox("Sample video", sample_labels, key="selected_sample_clip")
                selected_sample = next(item for item in samples if item[0] == chosen_lbl)
            else:
                upload = st.file_uploader(
                    "Choose MP4, AVI or MOV",
                    type=["mp4", "avi", "mov"],
                    label_visibility="collapsed",
                )

            high_res = False
            if not is_sample and upload is not None:
                _, probe = _preview(f"upload:{upload.name}:{upload.size}", Path(upload.name).suffix.lower(), upload.getvalue())
                if probe.get("width") and probe.get("height"):
                    high_res = max(probe["width"], probe["height"]) >= 1280

            mode_opts = ["People & objects", "People only", "Safety & custom items"]
            pref_idx = {"multi_class": 0, "person_only": 1, "open_vocab": 2}.get(
                st.session_state.get("pref_mode", "multi_class"), 0
            )
            mode_label = st.radio("What to detect", mode_opts, index=pref_idx, key="vid_mode")
            if mode_label == "Safety & custom items":
                detection_mode = "open_vocab"
            elif mode_label == "People only":
                detection_mode = "person_only"
            else:
                detection_mode = "multi_class"

            selected_classes = list(DEFAULT_MULTI_CLASSES)
            custom_classes = ["person"] + [c.strip() for c in DEFAULT_OPEN_VOCAB_TEXT.split(",") if c.strip()]

            if detection_mode == "open_vocab":
                raw_vocab = st.text_area(
                    "Items to look for (comma-separated)",
                    value=DEFAULT_OPEN_VOCAB_TEXT,
                    height=74,
                    key="vid_custom_vocab",
                )
                parsed = []
                for tok in raw_vocab.replace("\n", ",").split(","):
                    name = " ".join(tok.strip().lower().split())
                    if name and name not in parsed and name != "person":
                        parsed.append(name[:40])
                custom_classes = ["person"] + parsed[:24]

            run_slot = st.container()

        # Advanced options hidden until needed
        default_imgsz = (
            480
            if is_sample
            else (960 if (high_res and detection_mode != "open_vocab") else int(st.session_state.get("pref_imgsz", 640)))
        )
        with st.expander("Advanced options", expanded=False):
            if detection_mode == "multi_class":
                selected_classes = st.multiselect(
                    "Object categories",
                    SUPPORTED_MULTI_CLASSES,
                    default=DEFAULT_MULTI_CLASSES,
                    key="vid_multi_classes",
                )
                if "person" not in selected_classes:
                    selected_classes = ["person"] + selected_classes

            c1, c2 = st.columns(2)
            conf = c1.slider(
                "Sensitivity (confidence)",
                0.10,
                0.90,
                float(st.session_state.get("pref_conf", 0.25)),
                0.05,
                key="vid_conf",
            )
            imgsz = c2.select_slider(
                "Detail level (px)",
                [320, 480, 640, 800, 960, 1280],
                value=default_imgsz,
                key="vid_imgsz",
            )

            c3, c4 = st.columns(2)
            stride = c3.slider(
                "Frame stride",
                1,
                5,
                2 if detection_mode == "open_vocab" else 1,
                key="vid_stride",
            )
            max_frames = c4.number_input(
                "Frame limit (0 = full)",
                0,
                1_000_000,
                120 if is_sample else 0,
                step=60,
                key="vid_max_frames",
            )

            export = st.checkbox("Export annotated MP4 video", value=True, key="vid_export")

            a1, a2 = st.columns(2)
            iou = a1.slider("Overlap filter (IoU)", 0.30, 0.85, float(st.session_state.get("pref_iou", 0.50)), 0.05, key="vid_iou")
            min_frames = a2.number_input("Min. track frames", 1, 120, 5, key="vid_min_frames")
            trail = st.slider("Motion trail length", 0, 120, 40, key="vid_trail")
            show_raw = st.checkbox("Show untracked raw detections", value=False, key="vid_show_raw")

            st.divider()
            line = _line_controls()
            zones, zone_errors = _zone_controls()

        for err in zone_errors:
            st.warning(err)

        config = dict(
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
            line=line,
            zones=zones,
        )

    # Left panel: video preview as main focus
    with left:
        if is_sample:
            s_path = selected_sample[1] if selected_sample else None
            filename = s_path.name if s_path else "vtest.avi"
            suffix = s_path.suffix.lower() if s_path else ".avi"
            data = _load_sample_bytes(str(s_path) if s_path else None)
            if not data:
                st.error("Could not load the sample clip. Try uploading a video file instead.")
                return
            cache_key = f"sample:{filename}:{len(data)}"
        else:
            if upload is None:
                t.empty_state(
                    "Select a video to begin",
                    "Upload an MP4, AVI or MOV file — or switch to Try a sample to test immediately.",
                )
                with run_slot:
                    st.button("Analyse Video", type="primary", width="stretch", disabled=True)
                return
            filename = upload.name
            suffix = Path(upload.name).suffix.lower()
            data = upload.getvalue()
            cache_key = f"upload:{filename}:{upload.size}"

        img, info = _preview(cache_key, suffix, data)
        if img is None:
            st.error("Could not read video frames. Please check that the file is a valid MP4, AVI or MOV.")
            return

        uri, pw, ph = img
        w, h = info["width"], info["height"]
        fps, frames = info["fps"], info["frames"]

        ph_l, ph_r = st.columns([2.2, 1], vertical_alignment="center")
        with ph_l:
            dur = f"{frames / fps:.1f}s" if fps and frames else "—"
            t.meta_bar([("File", filename), ("Size", f"{w}×{h}"), ("Duration", dur)])
        with ph_r:
            preview_size = st.radio(
                "Preview size",
                ["Compact", "Medium", "Large"],
                index=1,
                horizontal=True,
                key="analyze_preview_size",
                label_visibility="collapsed",
            )
        max_h = {"Compact": 320, "Medium": 450, "Large": 600}[preview_size]

        fig = charts.scene_figure(uri, pw, ph, 100, 100, height=min(max_h, int(max_h * ph / pw) + 70))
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

    with run_slot:
        clicked = st.button(
            "Analyse Video",
            type="primary",
            width="stretch",
            disabled=bool(zone_errors) or not api_ok,
        )
        if not api_ok:
            st.caption("Engine is offline.")
        if clicked:
            _submit_and_monitor(client, filename, data, config)
