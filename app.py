from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

        _in_streamlit = get_script_run_ctx() is not None
    except Exception:
        _in_streamlit = True
    if not _in_streamlit:
        import socket

        def _find_free_port(start: int = 8501, end: int = 8521) -> int:
            for port in range(start, end):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    try:
                        s.bind(("127.0.0.1", port))
                        return port
                    except OSError:
                        continue
            return start

        _port = _find_free_port()
        raise SystemExit(
            subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), "--server.port", str(_port)])
        )

from lane_engine import (
    ARTIFACTS_DIR,
    BASE_DIR,
    METHOD_LABELS,
    REPORTS_DIR,
    LaneInferenceEngine,
    load_experiment_record,
)

st.set_page_config(
    page_title="Lane Line Segmentation | Live ADAS Demo",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 1.5rem;
    }
    .hero-banner {
        background: linear-gradient(120deg, #0f172a 0%, #132a3e 55%, #0d3b3e 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        padding: 14px 20px;
        margin-bottom: 12px;
        color: #f8fafc;
    }
    .hero-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .hero-sub {
        font-size: 0.88rem;
        color: #cbd5e1;
        margin-top: 4px;
        margin-bottom: 0;
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 10px 14px;
    }
    .kpi-label {
        font-size: 0.74rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-val {
        font-size: 1.35rem;
        font-weight: 700;
        color: #34d399;
        margin-top: 2px;
    }
    .kpi-delta {
        font-size: 0.78rem;
        color: #38bdf8;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.25rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading models (U-Net-small & baselines)...")
def get_engine() -> LaneInferenceEngine:
    return LaneInferenceEngine(ARTIFACTS_DIR)


def discover_local_videos() -> Dict[str, Path]:
    exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    found: Dict[str, Path] = {}
    search_dirs = [BASE_DIR, BASE_DIR.parent]
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                label = f"{p.name} ({p.stat().st_size / (1024 * 1024):.1f} MB)"
                if label not in found:
                    found[label] = p
    return found


def save_uploaded_video(uploaded_file) -> Path:
    tmp_dir = Path(tempfile.gettempdir()) / "lane_demo_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_bytes = uploaded_file.getvalue()
    digest = hashlib.md5(raw_bytes).hexdigest()[:10]
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    target = tmp_dir / f"{digest}_{Path(uploaded_file.name).stem}{suffix}"
    if not target.exists():
        target.write_bytes(raw_bytes)
    return target


@st.cache_data(show_spinner=False)
def get_video_meta(video_path_str: str) -> dict:
    cap = cv2.VideoCapture(video_path_str)
    if not cap.isOpened():
        return {"ok": False, "width": 0, "height": 0, "fps": 25.0, "frames": 0}
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {"ok": n > 0, "width": w, "height": h, "fps": fps, "frames": max(1, n)}


def read_frame_at(video_path_str: str, frame_idx: int) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(video_path_str)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def resolve_video_choice(
    side_tag: str,
    local_videos: Dict[str, Path],
    default_keyword: str,
    container,
) -> Optional[Path]:
    names = list(local_videos.keys())
    default_idx = 0
    for idx, nm in enumerate(names):
        if default_keyword in nm.lower():
            default_idx = idx
            break

    upload_opt = "📤 Upload Custom Video"
    options = names + [upload_opt] if names else [upload_opt]
    chosen = container.selectbox(
        f"{side_tag} Video Source",
        options=options,
        index=default_idx if names else 0,
        key=f"vid_sel_{side_tag}",
    )
    if chosen == upload_opt:
        up = container.file_uploader(
            f"{side_tag} Video File (.mp4, .avi, .mov, .mkv)",
            type=["mp4", "avi", "mov", "mkv"],
            key=f"vid_up_{side_tag}",
        )
        if up is not None:
            return save_uploaded_video(up)
        return None
    return local_videos[chosen]


def export_demo_mp4(
    engine: LaneInferenceEngine,
    mode: str,
    left_path: Path,
    right_path: Optional[Path],
    left_method: str,
    right_method: Optional[str],
    threshold: float,
    ema_alpha: float,
    hood_crop_pct: int,
    view_style: str,
    overlay_alpha: float,
    frame_stride: int,
    show_hud: bool,
    max_frames: int = 1500,
) -> Path:
    export_dir = ARTIFACTS_DIR / "demo_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    if mode == "side_by_side":
        out_name = f"demo_split_{left_method}_vs_{right_method}_{left_path.stem}_{ts}.mp4"
    else:
        out_name = f"demo_single_{left_method}_{left_path.stem}_{ts}.mp4"
    out_path = export_dir / out_name

    cap_l = cv2.VideoCapture(str(left_path))
    cap_r = cv2.VideoCapture(str(right_path)) if (mode == "side_by_side" and right_path is not None) else None

    fps = float(cap_l.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 25.0
    out_fps = max(8.0, fps / max(1, frame_stride))

    panel_size = (640, 360) if mode == "side_by_side" else (960, 540)
    canvas_size = (panel_size[0] * 2 + 8, panel_size[1]) if mode == "side_by_side" else panel_size

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, canvas_size)

    total_l = int(cap_l.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    total_r = int(cap_r.get(cv2.CAP_PROP_FRAME_COUNT) or total_l) if cap_r is not None else total_l
    total_steps = min(max_frames, max(1, min(total_l, total_r) // frame_stride))

    prog = st.progress(0.0, text="Rendering backup presentation MP4...")
    prev_l, prev_r = None, None
    idx_out = 0
    raw_idx = 0

    try:
        while idx_out < max_frames:
            ok_l, fr_l = cap_l.read()
            if not ok_l:
                break
            fr_r = None
            if cap_r is not None:
                if str(right_path) == str(left_path):
                    fr_r = fr_l
                else:
                    ok_r, fr_r = cap_r.read()
                    if not ok_r:
                        break

            if raw_idx % frame_stride != 0:
                raw_idx += 1
                continue
            raw_idx += 1

            res_l = engine.predict_frame(
                fr_l, left_method, threshold=threshold, prev_prob=prev_l, ema_alpha=ema_alpha, hood_crop_pct=hood_crop_pct
            )
            prev_l = res_l["prob"]
            vis_l = engine.render_frame(
                fr_l, res_l, left_method, view_style=view_style, overlay_alpha=overlay_alpha, show_hud=show_hud, out_size=panel_size
            )

            if mode == "side_by_side" and right_method is not None and fr_r is not None:
                res_r = engine.predict_frame(
                    fr_r, right_method, threshold=threshold, prev_prob=prev_r, ema_alpha=ema_alpha, hood_crop_pct=hood_crop_pct
                )
                prev_r = res_r["prob"]
                vis_r = engine.render_frame(
                    fr_r, res_r, right_method, view_style=view_style, overlay_alpha=overlay_alpha, show_hud=show_hud, out_size=panel_size
                )
                sep = np.full((panel_size[1], 8, 3), 24, dtype=np.uint8)
                combined_rgb = np.hstack([vis_l, sep, vis_r])
            else:
                combined_rgb = vis_l

            writer.write(cv2.cvtColor(combined_rgb, cv2.COLOR_RGB2BGR))
            idx_out += 1
            if idx_out % 10 == 0 or idx_out == total_steps:
                prog.progress(min(1.0, idx_out / total_steps), text=f"Encoding MP4: {idx_out}/{total_steps} frames")
    finally:
        cap_l.release()
        if cap_r is not None:
            cap_r.release()
        writer.release()
        prog.empty()

    return out_path


# === Initialization & Top KPI Strip ===
engine = get_engine()
exp_rec = load_experiment_record(ARTIFACTS_DIR)
models_rec = exp_rec.get("models", {})
b1_m = models_rec.get("baseline_1_hsv_hough", {}).get("test_metrics", {})
un_m = models_rec.get("advanced_unet_small", {}).get("test_metrics", {})
un_lat = models_rec.get("advanced_unet_small", {}).get("latency_ms", 6.75)
un_params = models_rec.get("advanced_unet_small", {}).get("trainable_params", 1_942_577)

st.markdown(
    """
<div class="hero-banner">
  <div class="hero-title">🛣️ Real-Time ADAS Lane Line Segmentation</div>
  <div class="hero-sub">
    Lightweight <b>U-Net-small</b> (1.94M Parameters · 7.5 MB) vs. Classical Computer Vision Baselines — Interactive Video Demo
  </div>
</div>
""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    iou_u = un_m.get("IoU", 0.6476)
    iou_b1 = b1_m.get("IoU", 0.2541)
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Locked Test IoU</div>'
        f'<div class="kpi-val">{iou_u:.4f}</div>'
        f'<div class="kpi-delta">+{iou_u - iou_b1:.4f} vs HSV+Hough</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    dice_u = un_m.get("Dice", 0.7861)
    mf1_u = un_m.get("Macro_F1", 0.8882)
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Test Dice / Macro-F1</div>'
        f'<div class="kpi-val">{dice_u:.4f}</div>'
        f'<div class="kpi-delta">Macro-F1: {mf1_u:.4f} | Recall: {un_m.get("Recall", 0.8177):.4f}</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    fps_est = 1000.0 / max(un_lat, 0.1)
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Inference Speed ({engine.device.type.upper()})</div>'
        f'<div class="kpi-val">{un_lat:.1f} ms</div>'
        f'<div class="kpi-delta">~{fps_est:.0f} FPS Real-Time</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Model Footprint</div>'
        f'<div class="kpi-val">{un_params / 1e6:.2f}M Params</div>'
        f'<div class="kpi-delta">7.5 MB (~1/16 of standard U-Net)</div></div>',
        unsafe_allow_html=True,
    )
with k5:
    n_sel = exp_rec.get("data", {}).get("selected_samples", 5580)
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Balanced Data & Zero Leakage</div>'
        f'<div class="kpi-val">{n_sel:,} Frames</div>'
        f'<div class="kpi-delta">1:1:1 Lighting | Shadow ΔRecall: 0.0353</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

# === Sidebar Controls ===
st.sidebar.header("🎛️ Demo & Comparison Controls")
local_videos = discover_local_videos()
available_keys = engine.available_methods()

mode_label = st.sidebar.radio(
    "View Mode",
    ["Side-by-Side Comparison (Left / Right)", "Single Video (Full Width)"],
    index=0,
    key="view_mode_radio",
)
mode = "side_by_side" if mode_label.startswith("Side-by-Side") else "single"

st.sidebar.divider()
st.sidebar.subheader("📹 Video & Method Selection")

if mode == "side_by_side":
    diff_videos = st.sidebar.checkbox("Use different videos for left & right", value=False, key="diff_videos_chk")
    if diff_videos:
        left_video_path = resolve_video_choice("Left", local_videos, "project_video", st.sidebar)
        right_video_path = resolve_video_choice("Right", local_videos, "challenge_video", st.sidebar)
    else:
        left_video_path = resolve_video_choice("Shared", local_videos, "project_video", st.sidebar)
        right_video_path = left_video_path

    default_left_idx = available_keys.index("hough") if "hough" in available_keys else 0
    default_right_idx = available_keys.index("unet") if "unet" in available_keys else 0
    left_method = st.sidebar.selectbox(
        "Left Panel Method",
        options=available_keys,
        format_func=lambda k: METHOD_LABELS[k],
        index=default_left_idx,
        key="left_method_sel",
    )
    right_method = st.sidebar.selectbox(
        "Right Panel Method",
        options=available_keys,
        format_func=lambda k: METHOD_LABELS[k],
        index=default_right_idx,
        key="right_method_sel",
    )
else:
    left_video_path = resolve_video_choice("Video", local_videos, "project_video", st.sidebar)
    right_video_path = None
    default_single_idx = available_keys.index("unet") if "unet" in available_keys else 0
    left_method = st.sidebar.selectbox(
        "Active Method",
        options=available_keys,
        format_func=lambda k: METHOD_LABELS[k],
        index=default_single_idx,
        key="single_method_sel",
    )
    right_method = None

st.sidebar.divider()
st.sidebar.subheader("⚙️ Model & Display Settings")

threshold = st.sidebar.slider("Decision Threshold", 0.20, 0.90, float(engine.default_unet_thr), 0.05)
ema_alpha = st.sidebar.slider("Temporal Smoothing (EMA)", 0.00, 0.80, 0.30, 0.05, help="Reduces frame-to-frame flicker across consecutive frames.")
hood_crop_pct = st.sidebar.slider("Bottom Hood Crop (%)", 0, 20, 0, 1, help="Excludes vehicle hood reflections on custom dashcams.")

view_style_map = {
    "Lane Overlay": "overlay",
    "Binary Mask": "mask",
    "Probability Heatmap": "heatmap",
}
view_style_lbl = st.sidebar.selectbox("Render Style", list(view_style_map.keys()), index=0)
view_style = view_style_map[view_style_lbl]

overlay_alpha = st.sidebar.slider("Overlay Opacity", 0.20, 0.90, 0.60, 0.05)
frame_stride = st.sidebar.select_slider("Frame Stride (Speed)", options=[1, 2, 3], value=1)
show_hud = st.sidebar.checkbox("Show In-Frame HUD", value=True)

if not engine.has_baseline2:
    st.sidebar.info("Baseline 2 (HSV+LBP+RF) model not found. Run `python lane_engine.py --train-baseline2` to enable it.")

# === Main Tabs ===
tab_demo, tab_metrics = st.tabs(["🎥 Live Video Demo & Comparison", "📊 Test Metrics, Shadow Analysis & Cards"])

with tab_demo:
    if left_video_path is None or (mode == "side_by_side" and right_video_path is None):
        st.info("Select a local video or upload a custom `.mp4/.avi/.mov` file from the sidebar to begin.")
    else:
        meta_l = get_video_meta(str(left_video_path))
        meta_r = get_video_meta(str(right_video_path)) if right_video_path is not None else meta_l

        if not meta_l["ok"] or not meta_r["ok"]:
            st.error("Unable to open the selected video file. Please choose a valid MP4/AVI/MOV video.")
        else:
            max_common_frames = min(meta_l["frames"], meta_r["frames"]) if mode == "side_by_side" else meta_l["frames"]
            if "is_playing" not in st.session_state:
                st.session_state["is_playing"] = False
            if "current_frame" not in st.session_state:
                st.session_state["current_frame"] = 0
            st.session_state["current_frame"] = min(st.session_state["current_frame"], max_common_frames - 1)

            c_btn1, c_btn2, c_btn3, c_info = st.columns([1.2, 1.0, 1.5, 3.0])
            with c_btn1:
                if st.button("▶️ Start Live", type="primary", width="stretch"):
                    st.session_state["is_playing"] = True
            with c_btn2:
                if st.button("⏹️ Stop", width="stretch"):
                    st.session_state["is_playing"] = False
            with c_btn3:
                export_clicked = st.button("🎞️ Export Backup MP4", width="stretch")
            with c_info:
                if mode == "side_by_side":
                    st.caption(
                        f"**Left:** `{left_video_path.name}` ({meta_l['width']}x{meta_l['height']}, {meta_l['fps']:.0f} fps) | "
                        f"**Right:** `{right_video_path.name}` ({meta_r['width']}x{meta_r['height']}, {meta_r['fps']:.0f} fps)"
                    )
                else:
                    st.caption(
                        f"**Video:** `{left_video_path.name}` ({meta_l['width']}x{meta_l['height']}, {meta_l['fps']:.0f} fps, {meta_l['frames']} frames)"
                    )

            if export_clicked:
                st.session_state["is_playing"] = False
                exported_path = export_demo_mp4(
                    engine=engine,
                    mode=mode,
                    left_path=left_video_path,
                    right_path=right_video_path,
                    left_method=left_method,
                    right_method=right_method,
                    threshold=threshold,
                    ema_alpha=ema_alpha,
                    hood_crop_pct=hood_crop_pct,
                    view_style=view_style,
                    overlay_alpha=overlay_alpha,
                    frame_stride=frame_stride,
                    show_hud=show_hud,
                )
                st.success(f"Backup presentation MP4 saved: `{exported_path}`")
                with open(exported_path, "rb") as f_mp4:
                    st.download_button(
                        label="⬇️ Download Generated MP4",
                        data=f_mp4,
                        file_name=exported_path.name,
                        mime="video/mp4",
                    )

            if not st.session_state["is_playing"]:
                scrub_idx = st.slider(
                    "Frame Scrubber (Jump directly to shadow / curve segments)",
                    min_value=0,
                    max_value=max(1, max_common_frames - 1),
                    value=int(st.session_state["current_frame"]),
                    step=1,
                    key="frame_scrubber",
                )
                st.session_state["current_frame"] = int(scrub_idx)

            if mode == "side_by_side":
                col_l, col_r = st.columns(2, gap="small")
                with col_l:
                    st.markdown(f"**Left:** `{METHOD_LABELS[left_method]}` — *{left_video_path.name}*")
                    ph_left = st.empty()
                with col_r:
                    st.markdown(f"**Right:** `{METHOD_LABELS[right_method]}` — *{right_video_path.name}*")
                    ph_right = st.empty()
            else:
                st.markdown(f"**Active Model:** `{METHOD_LABELS[left_method]}` — *{left_video_path.name}*")
                ph_single = st.empty()

            ph_telemetry = st.empty()
            ph_progress = st.empty()

            if st.session_state["is_playing"]:
                cap_l = cv2.VideoCapture(str(left_video_path))
                cap_l.set(cv2.CAP_PROP_POS_FRAMES, st.session_state["current_frame"])
                same_vid = mode == "side_by_side" and str(right_video_path) == str(left_video_path)
                cap_r = None
                if mode == "side_by_side" and not same_vid:
                    cap_r = cv2.VideoCapture(str(right_video_path))
                    cap_r.set(cv2.CAP_PROP_POS_FRAMES, st.session_state["current_frame"])

                prev_l, prev_r = None, None
                idx_pos = int(st.session_state["current_frame"])
                panel_sz = (640, 360) if mode == "side_by_side" else (960, 540)

                try:
                    while st.session_state["is_playing"] and idx_pos < max_common_frames:
                        t_loop = time.perf_counter()
                        ok_l, fr_l = cap_l.read()
                        if not ok_l:
                            st.session_state["current_frame"] = 0
                            st.session_state["is_playing"] = False
                            break

                        if mode == "side_by_side":
                            if same_vid:
                                fr_r = fr_l
                            else:
                                ok_r, fr_r = cap_r.read()
                                if not ok_r:
                                    st.session_state["current_frame"] = 0
                                    st.session_state["is_playing"] = False
                                    break

                        if idx_pos % frame_stride == 0:
                            res_l = engine.predict_frame(
                                fr_l, left_method, threshold=threshold, prev_prob=prev_l, ema_alpha=ema_alpha, hood_crop_pct=hood_crop_pct
                            )
                            prev_l = res_l["prob"]
                            vis_l = engine.render_frame(
                                fr_l, res_l, left_method, view_style=view_style, overlay_alpha=overlay_alpha, show_hud=show_hud, out_size=panel_sz
                            )

                            if mode == "side_by_side" and right_method is not None:
                                res_r = engine.predict_frame(
                                    fr_r, right_method, threshold=threshold, prev_prob=prev_r, ema_alpha=ema_alpha, hood_crop_pct=hood_crop_pct
                                )
                                prev_r = res_r["prob"]
                                vis_r = engine.render_frame(
                                    fr_r, res_r, right_method, view_style=view_style, overlay_alpha=overlay_alpha, show_hud=show_hud, out_size=panel_sz
                                )
                                ph_left.image(vis_l, channels="RGB", width="stretch")
                                ph_right.image(vis_r, channels="RGB", width="stretch")

                                with ph_telemetry.container():
                                    m1, m2, m3, m4 = st.columns(4)
                                    m1.metric("Left Latency", f"{res_l['latency_ms']:.1f} ms", f"Lane {res_l['lane_pct']:.2f}%")
                                    m2.metric("Right Latency", f"{res_r['latency_ms']:.1f} ms", f"Lane {res_r['lane_pct']:.2f}%")
                                    loop_fps = 1.0 / max(1e-4, time.perf_counter() - t_loop)
                                    m3.metric("Stream Rate", f"{loop_fps:.1f} FPS", f"Frame {idx_pos + 1}/{max_common_frames}")
                                    m4.metric("Shadow Score", f"{res_r['shadow_score']:.1f}", f"Brightness V={res_r['road_v_mean']:.0f}")
                            else:
                                ph_single.image(vis_l, channels="RGB", width="stretch")
                                with ph_telemetry.container():
                                    m1, m2, m3, m4 = st.columns(4)
                                    m1.metric("Inference Latency", f"{res_l['latency_ms']:.1f} ms")
                                    m2.metric("Model Throughput", f"{1000.0 / max(res_l['latency_ms'], 0.1):.0f} FPS" if res_l["latency_ms"] > 0.1 else "—")
                                    m3.metric("Lane Pixel Ratio", f"{res_l['lane_pct']:.2f}%")
                                    m4.metric("Shadow / Brightness", f"{res_l['shadow_score']:.1f}", f"V={res_l['road_v_mean']:.0f}")

                            ph_progress.progress(min(1.0, (idx_pos + 1) / max_common_frames))

                        idx_pos += 1
                        st.session_state["current_frame"] = idx_pos
                finally:
                    cap_l.release()
                    if cap_r is not None:
                        cap_r.release()
            else:
                cur_idx = int(st.session_state["current_frame"])
                fr_l = read_frame_at(str(left_video_path), cur_idx)
                if fr_l is not None:
                    panel_sz = (640, 360) if mode == "side_by_side" else (960, 540)
                    res_l = engine.predict_frame(
                        fr_l, left_method, threshold=threshold, prev_prob=None, ema_alpha=0.0, hood_crop_pct=hood_crop_pct
                    )
                    vis_l = engine.render_frame(
                        fr_l, res_l, left_method, view_style=view_style, overlay_alpha=overlay_alpha, show_hud=show_hud, out_size=panel_sz
                    )

                    if mode == "side_by_side" and right_method is not None and right_video_path is not None:
                        fr_r = fr_l if str(right_video_path) == str(left_video_path) else read_frame_at(str(right_video_path), cur_idx)
                        if fr_r is not None:
                            res_r = engine.predict_frame(
                                fr_r, right_method, threshold=threshold, prev_prob=None, ema_alpha=0.0, hood_crop_pct=hood_crop_pct
                            )
                            vis_r = engine.render_frame(
                                fr_r, res_r, right_method, view_style=view_style, overlay_alpha=overlay_alpha, show_hud=show_hud, out_size=panel_sz
                            )
                            ph_left.image(vis_l, channels="RGB", width="stretch")
                            ph_right.image(vis_r, channels="RGB", width="stretch")
                            with ph_telemetry.container():
                                m1, m2, m3, m4 = st.columns(4)
                                m1.metric("Left Latency", f"{res_l['latency_ms']:.1f} ms", f"Lane {res_l['lane_pct']:.2f}%")
                                m2.metric("Right Latency", f"{res_r['latency_ms']:.1f} ms", f"Lane {res_r['lane_pct']:.2f}%")
                                m3.metric("Frame Position", f"{cur_idx + 1} / {max_common_frames}")
                                m4.metric("Shadow Score", f"{res_r['shadow_score']:.1f}", f"Brightness V={res_r['road_v_mean']:.0f}")
                    else:
                        ph_single.image(vis_l, channels="RGB", width="stretch")
                        with ph_telemetry.container():
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("Inference Latency", f"{res_l['latency_ms']:.1f} ms")
                            m2.metric("Frame Position", f"{cur_idx + 1} / {max_common_frames}")
                            m3.metric("Lane Pixel Ratio", f"{res_l['lane_pct']:.2f}%")
                            m4.metric("Shadow / Brightness", f"{res_l['shadow_score']:.1f}", f"V={res_l['road_v_mean']:.0f}")

                    ph_progress.progress(min(1.0, (cur_idx + 1) / max_common_frames))

with tab_metrics:
    st.subheader("Locked Test Set Comparison (TuSimple, n = 834, Zero Leakage)")
    col_t1, col_t2 = st.columns([1.15, 1.0])
    with col_t1:
        comp_path = ARTIFACTS_DIR / "metrics_comparison.csv"
        if comp_path.exists():
            st.dataframe(pd.read_csv(comp_path), width="stretch", hide_index=True)
        sub_path = ARTIFACTS_DIR / "subgroup_shadow_metrics.csv"
        if sub_path.exists():
            st.markdown("**Lighting & Shadow Subgroup Performance**")
            st.dataframe(pd.read_csv(sub_path), width="stretch", hide_index=True)
    with col_t2:
        chart_cmp = ARTIFACTS_DIR / "test_metrics_comparison.png"
        if chart_cmp.exists():
            st.image(str(chart_cmp), caption="Locked Test Metrics and Per-Image IoU Distribution", width="stretch")

    st.divider()
    g1, g2 = st.columns(2)
    with g1:
        p_sh = ARTIFACTS_DIR / "subgroup_shadow_chart.png"
        if p_sh.exists():
            st.image(str(p_sh), caption="Performance Across Lighting & Shadow Subgroups", width="stretch")
        p_cal = ARTIFACTS_DIR / "calibration_threshold.png"
        if p_cal.exists():
            st.image(str(p_cal), caption="Validation Threshold Sweep & Probability Calibration", width="stretch")
    with g2:
        p_err = ARTIFACTS_DIR / "shadow_error_analysis.png"
        if p_err.exists():
            st.image(str(p_err), caption="Visual Error Analysis (TP / FP / FN)", width="stretch")
        p_eda = ARTIFACTS_DIR / "eda_analysis.png"
        if p_eda.exists():
            st.image(str(p_eda), caption="Exploratory Data Analysis (Class Imbalance & Lighting)", width="stretch")

    with st.expander("📄 Data Card, Model Card, and Risk Register"):
        c_dc, c_mc, c_rk = st.columns(3)
        for col_obj, fname in [(c_dc, "data_card.md"), (c_mc, "model_card.md"), (c_rk, "risk_register.md")]:
            fpath = REPORTS_DIR / fname
            if fpath.exists():
                col_obj.markdown(fpath.read_text(encoding="utf-8"))
