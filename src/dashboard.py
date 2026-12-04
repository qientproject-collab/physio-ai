"""AI'm Physio — Optimized Auto-detect & Live Webcam Dashboard (Streamlit).
Upload 1 file (gambar/video), Google Drive link, atau Webcam Live (Posture/Movement/Gait) → AI Report.
Run: streamlit run src/dashboard.py
"""

import hashlib
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "aim_physio_mpl"))

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
import requests
import streamlit as st

from src.analysis.gait import GaitAnalyzer
from src.analysis.movement import MovementAnalyzer
from src.analysis.posture import PostureAnalyzer
from src.reports.generator import ReportGenerator

UPLOAD_CACHE_DIR = Path(tempfile.gettempdir()) / "aim_physio_uploads"
MAX_WC_HISTORY = 300

POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (27, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (28, 32),
)


# ─── Throttling & Frame Optimization ───
class FrameThrottler:
    """Controls FPS pacing, MediaPipe inference cadence, and Streamlit UI update rate."""

    def __init__(
        self,
        target_fps: float = 15.0,
        inference_interval_ms: float = 150.0,
        ui_interval_ms: float = 250.0,
    ):
        self.min_frame_dt = 1.0 / max(float(target_fps), 1.0)
        self.inference_interval_s = max(float(inference_interval_ms), 20.0) / 1000.0
        self.ui_interval_s = max(float(ui_interval_ms), 50.0) / 1000.0
        self._last_infer_t: float = -1e9
        self._last_ui_t: float = -1e9

    def should_infer(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else float(now)
        if t - self._last_infer_t >= self.inference_interval_s:
            self._last_infer_t = t
            return True
        return False

    def should_update_ui(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else float(now)
        if t - self._last_ui_t >= self.ui_interval_s:
            self._last_ui_t = t
            return True
        return False

    def pace_frame(self, frame_start: float) -> float:
        elapsed = time.perf_counter() - frame_start
        remaining = self.min_frame_dt - elapsed
        if remaining > 0.002:
            time.sleep(remaining)
            return remaining
        return 0.0


def resize_frame(frame_bgr: np.ndarray, max_width: int = 640) -> np.ndarray:
    """Downscale high-resolution frames for faster inference & JPEG WebSocket streaming."""
    h, w = frame_bgr.shape[:2]
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(frame_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)
    return frame_bgr.copy()


def draw_pose_skeleton(
    frame_bgr: np.ndarray,
    landmarks: Optional[dict],
    highlight_points: Optional[Tuple[Tuple[float, float], ...]] = None,
) -> None:
    """Draw anatomical skeleton & active joint vertices onto frame_bgr in-place."""
    if not landmarks:
        return

    for i, j in POSE_CONNECTIONS:
        p1 = landmarks.get(i)
        p2 = landmarks.get(j)
        if p1 and p2 and p1.get("visibility", 1.0) > 0.35 and p2.get("visibility", 1.0) > 0.35:
            cv2.line(
                frame_bgr,
                (int(p1["x"]), int(p1["y"])),
                (int(p2["x"]), int(p2["y"])),
                (80, 220, 100),
                2,
                cv2.LINE_AA,
            )

    for idx in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30):
        pt = landmarks.get(idx)
        if pt and pt.get("visibility", 1.0) > 0.35:
            cv2.circle(
                frame_bgr,
                (int(pt["x"]), int(pt["y"])),
                4,
                (255, 200, 0),
                -1,
                cv2.LINE_AA,
            )

    if highlight_points and len(highlight_points) == 3:
        pts = [(int(px), int(py)) for px, py in highlight_points]
        cv2.line(frame_bgr, pts[0], pts[1], (0, 165, 255), 3, cv2.LINE_AA)
        cv2.line(frame_bgr, pts[1], pts[2], (0, 165, 255), 3, cv2.LINE_AA)
        cv2.circle(frame_bgr, pts[1], 7, (0, 69, 255), -1, cv2.LINE_AA)

    # Dynamic vertical line: trunk midline (head to pelvis) with curvature
    sh_l = landmarks.get(11)
    sh_r = landmarks.get(12)
    pv_l = landmarks.get(23)
    pv_r = landmarks.get(24)
    if sh_l and sh_r and pv_l and pv_r:
        # Mid-shoulder and mid-pelvis
        mid_sh = ((sh_l["x"] + sh_r["x"]) / 2, (sh_l["y"] + sh_r["y"]) / 2)
        mid_pv = ((pv_l["x"] + pv_r["x"]) / 2, (pv_l["y"] + pv_r["y"]) / 2)
        top_y = int(min(sh_l["y"], sh_r["y"], landmarks.get(0, {}).get("y", sh_l["y"])))
        bot_y = int(max(pv_l["y"], pv_r["y"]))
        
        # Draw curved vertical line using Bezier
        pts = []
        for t in np.linspace(0, 1, 20):
            x = int((1-t)**2 * mid_sh[0] + 2*(1-t)*t * ((mid_sh[0]+mid_pv[0])/2) + t**2 * mid_pv[0])
            y = int(top_y + t * (bot_y - top_y))
            pts.append((x, y))
        for i in range(len(pts)-1):
            cv2.line(frame_bgr, pts[i], pts[i+1], (0, 255, 0), 2, cv2.LINE_AA)
        
        # Static vertical reference line (straight, no curve)
        static_x = int((mid_sh[0] + mid_pv[0]) / 2)
        cv2.line(frame_bgr, (static_x, top_y), (static_x, bot_y), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame_bgr, "Ref", (static_x + 5, top_y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Labels: Kanan (right) and Kiri (left) with angle
        sh_angle = abs(sh_r["y"] - sh_l["y"]) / abs(sh_r["x"] - sh_l["x"] + 1e-6) * 57.3  # approx deg
        pv_angle = abs(pv_r["y"] - pv_l["y"]) / abs(pv_r["x"] - pv_l["x"] + 1e-6) * 57.3
        
        cv2.putText(frame_bgr, f"KANAN ({sh_angle:.1f}°)", (int(sh_r["x"]) - 40, int(sh_r["y"]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame_bgr, f"KIRI ({sh_angle:.1f}°)", (int(sh_l["x"]) - 30, int(sh_l["y"]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1, cv2.LINE_AA)
        
        # Joint angle labels
        cv2.putText(frame_bgr, f"PV L: {pv_l['visibility']*100:.0f}%", (int(pv_l["x"]) - 20, int(pv_l["y"]) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame_bgr, f"PV R: {pv_r['visibility']*100:.0f}%", (int(pv_r["x"]) + 5, int(pv_r["y"]) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1, cv2.LINE_AA)


def draw_hud_overlay(frame_bgr: np.ndarray, text: str, detected: bool = True) -> None:
    """Draw readable ASCII HUD banner (avoids OpenCV Unicode '??' rendering)."""
    h, w = frame_bgr.shape[:2]
    bar_h = min(44, h)
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 24, 28), -1)
    cv2.addWeighted(overlay, 0.65, frame_bgr, 0.35, 0, frame_bgr)
    color = (80, 255, 120) if detected else (80, 200, 255)
    cv2.putText(
        frame_bgr,
        text,
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


# ─── Cached Singletons & Data Memoization ───
@st.cache_resource(show_spinner=False)
def get_posture_analyzer() -> PostureAnalyzer:
    return PostureAnalyzer()


@st.cache_resource(show_spinner=False)
def get_movement_analyzer() -> MovementAnalyzer:
    return MovementAnalyzer()


@st.cache_resource(show_spinner=False)
def get_gait_analyzer() -> GaitAnalyzer:
    return GaitAnalyzer()


@st.cache_resource(show_spinner=False)
def get_report_generator(use_llm: bool = True) -> ReportGenerator:
    return ReportGenerator(use_llm=use_llm)


def get_analyzer_for_mode(mode: str):
    if mode == "Posture":
        return get_posture_analyzer()
    if mode == "Movement":
        return get_movement_analyzer()
    if mode == "Gait":
        return get_gait_analyzer()
    raise ValueError(f"Unsupported mode: {mode}")


# ─── File / GDrive Helpers ───
def extract_gdrive_id(url: str) -> Optional[str]:
    if not url:
        return None
    m = re.search(r"/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    return None


def sniff_media_extension(head_bytes: bytes, filename_hint: str = "") -> str:
    ext = os.path.splitext(filename_hint.split("?")[0])[1].lower()
    if ext in {".jpg", ".jpeg", ".png", ".mp4", ".mov", ".avi"}:
        return ext
    if head_bytes.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if len(head_bytes) >= 12 and head_bytes[4:8] in {b"ftyp", b"moov", b"mdat", b"wide"}:
        return ".mp4"
    if head_bytes.startswith(b"RIFF") and b"AVI " in head_bytes[:16]:
        return ".avi"
    return ".mp4"


def save_hashed_temp_file(content: bytes, filename_hint: str = "") -> Tuple[str, str]:
    """Persist uploaded/downloaded bytes keyed by SHA-256 hash and prune old temp files."""
    UPLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    file_hash = hashlib.sha256(content).hexdigest()[:24]
    ext = sniff_media_extension(content[:32], filename_hint=filename_hint)
    target = UPLOAD_CACHE_DIR / f"{file_hash}{ext}"
    if not target.is_file() or target.stat().st_size != len(content):
        with open(target, "wb") as fp:
            fp.write(content)
            fp.flush()

    # Keep cache directory bounded to 24 recent files
    files = sorted(UPLOAD_CACHE_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in files[24:]:
        try:
            stale.unlink()
        except OSError:
            pass

    return file_hash, str(target)


@st.cache_data(ttl=900, max_entries=16, show_spinner=False)
def download_gdrive_bytes(file_id: str) -> Tuple[bytes, str]:
    session = requests.Session()
    download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    resp = session.get(download_url, allow_redirects=True, stream=True, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"Gagal mengunduh (HTTP {resp.status_code}). Pastikan share 'Anyone with link'.")

    # Handle Google Drive large-file confirmation cookie if present
    for k, v in resp.cookies.items():
        if k.startswith("download_warning"):
            resp = session.get(
                download_url, params={"confirm": v}, allow_redirects=True, stream=True, timeout=60
            )
            break

    cd = resp.headers.get("Content-Disposition", "")
    fn_match = re.search(r'filename="?([^";]+)"?', cd)
    filename_hint = fn_match.group(1) if fn_match else ""

    chunks = [chunk for chunk in resp.iter_content(1024 * 1024) if chunk]
    data = b"".join(chunks)
    if not data:
        raise RuntimeError("File Google Drive kosong atau tidak dapat diakses.")
    return data, filename_hint


def gdrive_download(url: str, tmp_dir: Optional[str] = None) -> Optional[str]:
    file_id = extract_gdrive_id(url)
    if not file_id:
        st.error("URL Google Drive tidak valid.")
        return None
    try:
        with st.spinner("Mengunduh dari Google Drive..."):
            data, hint = download_gdrive_bytes(file_id)
            if tmp_dir:
                os.makedirs(tmp_dir, exist_ok=True)
                ext = sniff_media_extension(data[:32], filename_hint=hint or url)
                out_path = os.path.join(tmp_dir, f"gdrive_{file_id[:10]}{ext}")
                with open(out_path, "wb") as f:
                    f.write(data)
            else:
                _, out_path = save_hashed_temp_file(data, filename_hint=hint or url)
        st.success(f"Download selesai: {len(data) / 1024:.0f} KB")
        return out_path
    except Exception as exc:
        st.error(str(exc))
        return None


# ─── Auto-detect & Cached Batch Analysis ───
def _run_media_analysis(
    local_path: str, joint: str = "knee", pixel_scale: float = 0.5
) -> Dict[str, Any]:
    img_ext = os.path.splitext(local_path)[1].lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    is_video = False
    duration = 0.0

    if not img_ext:
        cap = cv2.VideoCapture(local_path)
        try:
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            fps = max(cap.get(cv2.CAP_PROP_FPS), 1.0)
            is_video = cap.isOpened() and frame_count > 1
            if is_video:
                duration = float(frame_count / fps)
        finally:
            cap.release()

    result: Dict[str, Any] = {
        "type": None,
        "duration": round(duration, 2),
        "data": None,
        "error": None,
    }

    try:
        if not is_video:
            result["type"] = "posture"
            img = cv2.imread(local_path)
            if img is None:
                raise ValueError("File bukan gambar atau video yang valid.")
            rep = get_posture_analyzer().analyze_image(img)
            data = asdict(rep)
            data.pop("raw_landmarks", None)
            result["data"] = data
        elif duration < 15.0:
            result["type"] = "movement"
            rep = get_movement_analyzer().analyze_video(local_path, joint=joint)
            result["data"] = asdict(rep)
        else:
            result["type"] = "gait"
            rep = get_gait_analyzer().analyze_video(local_path, pixel_scale=pixel_scale)
            result["data"] = asdict(rep)
    except Exception as exc:
        result["error"] = str(exc)

    return result


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def analyze_media_cached(
    file_hash: str, local_path: str, joint: str = "knee", pixel_scale: float = 0.5
) -> Dict[str, Any]:
    return _run_media_analysis(local_path, joint=joint, pixel_scale=pixel_scale)


def detect_and_analyze(
    local_path: str,
    joint: str = "knee",
    pixel_scale: float = 0.5,
    file_hash: Optional[str] = None,
) -> Dict[str, Any]:
    if file_hash is None and os.path.isfile(local_path):
        stat = os.stat(local_path)
        file_hash = f"{os.path.basename(local_path)}:{stat.st_size}:{int(stat.st_mtime_ns)}"
    if file_hash:
        return analyze_media_cached(file_hash, local_path, joint=joint, pixel_scale=pixel_scale)
    return _run_media_analysis(local_path, joint=joint, pixel_scale=pixel_scale)


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def generate_report_cached(
    report_type: str, patient_name: str, data_json: str, use_llm: bool = True
) -> str:
    data = json.loads(data_json)
    recs = data.get("recommendations", [])
    gen = get_report_generator(use_llm=use_llm)
    if report_type == "posture":
        return gen.generate_posture_report(patient_name, data, recs)
    if report_type == "gait":
        return gen.generate_gait_report(patient_name, data, recs)
    return gen.generate_movement_report(patient_name, data, recs)


# ─── Live Webcam Step Engine (Posture / Movement / Gait) ───
def process_webcam_step(
    frame_bgr: np.ndarray,
    mode: str,
    analyzer: Any,
    history: List[dict],
    last_state: Optional[dict] = None,
    *,
    run_inference: bool = True,
    joint: str = "knee",
    scale: float = 0.5,
    timestamp_ms: Optional[int] = None,
    max_width: int = 640,
    max_history: int = MAX_WC_HISTORY,
) -> Tuple[np.ndarray, List[dict], dict]:
    """Process a single webcam frame cleanly across Posture, Movement, and Gait modes."""
    display_frame = resize_frame(frame_bgr, max_width=max_width)
    now_ms = int(timestamp_ms if timestamp_ms is not None else time.monotonic() * 1000)
    now_s = now_ms / 1000.0

    state: dict = (
        dict(last_state)
        if (last_state is not None and not run_inference)
        else {
            "mode": mode,
            "detected": False,
            "hud_text": f"[{mode}] Menunggu subjek di kamera...",
            "summary": None,
            "landmarks": None,
            "highlight_points": None,
            "error": None,
        }
    )

    if run_inference:
        try:
            if mode == "Posture":
                rep = analyzer.analyze_frame(display_frame, timestamp_ms=now_ms)
                if rep is None:
                    state = {
                        "mode": "Posture",
                        "detected": False,
                        "hud_text": "[Posture] Menunggu tubuh penuh terlihat...",
                        "summary": last_state.get("summary") if last_state else None,
                        "landmarks": None,
                        "highlight_points": None,
                        "error": None,
                    }
                else:
                    entry = {
                        "time_s": round(now_s, 2),
                        "shoulder_tilt_deg": rep.shoulder_tilt_deg,
                        "head_tilt_deg": rep.head_tilt_deg,
                        "pelvic_tilt_deg": rep.pelvic_tilt_deg,
                        "spinal_alignment": rep.spinal_alignment,
                        "asymmetry_score": rep.asymmetry_score,
                    }
                    history.append(entry)
                    summary = asdict(rep)
                    landmarks = summary.pop("raw_landmarks", None)
                    hud = (
                        f"Posture | Shld:{rep.shoulder_tilt_deg}deg "
                        f"Head:{rep.head_tilt_deg}deg Spine:{rep.spinal_alignment}"
                    )
                    state = {
                        "mode": "Posture",
                        "detected": True,
                        "hud_text": hud,
                        "summary": summary,
                        "landmarks": landmarks,
                        "highlight_points": None,
                        "error": None,
                    }

            elif mode == "Movement":
                obs = analyzer.analyze_frame(display_frame, joint=joint, timestamp_ms=now_ms)
                if obs is None:
                    state = {
                        "mode": "Movement",
                        "detected": False,
                        "hud_text": f"[Movement:{joint}] Menunggu sendi terlihat...",
                        "summary": last_state.get("summary") if last_state else None,
                        "landmarks": None,
                        "highlight_points": None,
                        "error": None,
                    }
                else:
                    history.append(
                        {
                            "time_s": round(now_s, 2),
                            "joint": joint,
                            "side": obs["side"],
                            "angle": obs["angle"],
                        }
                    )
                    angles = [h["angle"] for h in history if h.get("joint") == joint]
                    if len(history) >= 2:
                        dt = max(history[-1]["time_s"] - history[0]["time_s"], 0.2)
                        eff_fps = (len(history) - 1) / dt
                    else:
                        eff_fps = 5.0
                    mov_rep = analyzer.summarize_angles(angles, joint=joint, sample_fps=eff_fps)
                    summary = asdict(mov_rep)
                    summary["current_angle"] = obs["angle"]
                    summary["joint"] = joint
                    summary["side"] = obs["side"]
                    hud = (
                        f"{joint.capitalize()} ({obs['side']}) | Angle:{obs['angle']:.1f}deg "
                        f"ROM:{mov_rep.range_of_motion:.1f}deg Reps:{mov_rep.rep_count}"
                    )
                    state = {
                        "mode": "Movement",
                        "detected": True,
                        "hud_text": hud,
                        "summary": summary,
                        "landmarks": obs["landmarks"],
                        "highlight_points": obs["points"],
                        "error": None,
                    }

            elif mode == "Gait":
                obs = analyzer.analyze_frame(
                    display_frame, pixel_scale=scale, timestamp_ms=now_ms, time_s=now_s
                )
                if obs is None:
                    state = {
                        "mode": "Gait",
                        "detected": False,
                        "hud_text": "[Gait] Menunggu subjek berjalan menyamping...",
                        "summary": last_state.get("summary") if last_state else None,
                        "landmarks": None,
                        "highlight_points": None,
                        "error": None,
                    }
                else:
                    sample_entry = {k: v for k, v in obs.items() if k != "landmarks"}
                    history.append(sample_entry)
                    if len(history) >= 2:
                        dt = max(history[-1]["time_s"] - history[0]["time_s"], 0.2)
                        eff_fps = (len(history) - 1) / dt
                    else:
                        eff_fps = 8.0
                    gait_rep = analyzer.summarize_samples(
                        history, pixel_scale=scale, sample_fps=eff_fps
                    )
                    summary = asdict(gait_rep)
                    summary["instant_stride_cm"] = obs["stride_est_cm"]
                    hud = (
                        f"Gait | Stride:{gait_rep.stride_length_cm:.1f}cm "
                        f"Cadence:{gait_rep.cadence_steps_per_min:.0f}spm "
                        f"Vel:{gait_rep.velocity_cm_per_s:.1f}cm/s"
                    )
                    state = {
                        "mode": "Gait",
                        "detected": True,
                        "hud_text": hud,
                        "summary": summary,
                        "landmarks": obs["landmarks"],
                        "highlight_points": None,
                        "error": None,
                    }
            else:
                raise ValueError(f"Mode tidak dikenal: {mode}")

        except Exception as exc:
            state = {
                "mode": mode,
                "detected": False,
                "hud_text": f"[{mode}] Error pemrosesan frame",
                "summary": last_state.get("summary") if last_state else None,
                "landmarks": None,
                "highlight_points": None,
                "error": str(exc),
            }

    if len(history) > max_history:
        del history[:-max_history]

    draw_pose_skeleton(
        display_frame,
        state.get("landmarks"),
        highlight_points=state.get("highlight_points"),
    )
    draw_hud_overlay(
        display_frame,
        state.get("hud_text", f"[{mode}] Ready"),
        detected=bool(state.get("detected")),
    )
    return display_frame, history, state


def render_live_status(placeholder: Any, mode: str, state: dict, frame_count: int) -> None:
    """Render structured multi-column metrics inside a single placeholder without overwriting."""
    with placeholder.container():
        if state.get("error"):
            st.error(f"Error pemrosesan: {state['error']}")
            return

        summary = state.get("summary")
        if not state.get("detected") and not summary:
            st.info(state.get("hud_text", "Menunggu subjek terlihat di kamera..."))
            return

        if not state.get("detected"):
            st.warning("Subjek keluar dari frame — menampilkan metrik terakhir.")

        if not summary:
            return

        if mode == "Posture":
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Shoulder Tilt", f"{summary['shoulder_tilt_deg']}°")
            m2.metric("Head Tilt", f"{summary['head_tilt_deg']}°")
            m3.metric("Pelvic Tilt", f"{summary['pelvic_tilt_deg']}°")
            m4.metric("Spinal Alignment", summary["spinal_alignment"])
            m5.metric("Scoliosis", summary.get("scoliosis_status", "normal"))
        elif mode == "Movement":
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                f"Sudut ({summary.get('joint', 'knee')})",
                f"{summary.get('current_angle', 0.0):.1f}°",
            )
            m2.metric("ROM", f"{summary['range_of_motion']:.1f}°")
            m3.metric("Repetisi", f"{summary['rep_count']}")
            m4.metric("Peak Velocity", f"{summary['peak_velocity']:.1f}°/s")
        elif mode == "Gait":
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Stride Length", f"{summary['stride_length_cm']:.1f} cm")
            m2.metric("Cadence", f"{summary['cadence_steps_per_min']:.1f} spm")
            m3.metric("Velocity", f"{summary['velocity_cm_per_s']:.1f} cm/s")
            m4.metric("Knee Flexion", f"{summary['knee_flexion_deg']:.1f}°")

        st.caption(f"Frames diproses: {frame_count}")


def open_webcam(camera_idx: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_idx)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def _init_session_state() -> None:
    defaults = {
        "wc_running": False,
        "wc_results": [],
        "wc_mode": "Posture",
        "wc_joint": "knee",
        "wc_scale": 0.5,
        "wc_last_state": None,
        "wc_max_frames": 0,
        "last_analysis": None,
        "last_report_text": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_ai_report_section(report_type: str, data: dict, use_llm: bool, key_prefix: str) -> None:
    st.divider()
    patient = st.text_input("Nama Pasien (untuk AI Report)", "Fahmi", key=f"{key_prefix}_patient")
    btn_label = "🤖 Generate AI Report (llama3 / Template)"
    if st.button(btn_label, key=f"{key_prefix}_gen_btn"):
        payload = {k: v for k, v in data.items() if k not in {"raw_landmarks", "joint_angles"}}
        with st.spinner("Menyusun laporan fisioterapi..."):
            text = generate_report_cached(
                report_type,
                patient,
                json.dumps(payload, sort_keys=True, default=str),
                use_llm=use_llm,
            )
            st.session_state.last_report_text = {
                "key": key_prefix,
                "patient": patient,
                "type": report_type,
                "text": text,
            }

    saved = st.session_state.get("last_report_text")
    if saved and saved.get("key") == key_prefix:
        st.success("Report siap!")
        st.text_area("AI Report", saved["text"], height=260, key=f"{key_prefix}_report_area")
        st.download_button(
            "📥 Unduh Report",
            data=saved["text"],
            file_name=f"report_{saved['patient']}_{saved['type']}.txt",
            mime="text/plain",
            key=f"{key_prefix}_dl_btn",
        )


# ─── Main Streamlit UI ───
def render_dashboard() -> None:
    st.set_page_config(page_title="AI'm Physio", page_icon="🏥", layout="wide")
    _init_session_state()

    st.title("🏥 AI'm Physio")
    st.markdown("Auto-detect: upload foto/video, Google Drive, atau Webcam Live → analisis biomekanika → AI Report")

    # Sidebar performance & camera controls
    with st.sidebar:
        st.header("⚙️ Performa & Pengaturan")
        camera_idx = st.selectbox("Kamera (Device Index)", [0, 1, 2], index=0)
        target_fps = st.slider("Target Stream FPS (Throttling)", 5, 30, 15)
        infer_interval_ms = st.slider("Interval Inferensi MediaPipe (ms)", 80, 500, 150, step=10)
        stream_width = st.select_slider("Resolusi Stream (lebar px)", options=[480, 640, 960], value=640)
        use_llm = st.toggle("Gunakan Local LLM (Ollama llama3)", value=True)
        if st.button("🧹 Bersihkan Cache"):
            st.cache_data.clear()
            st.toast("Cache data dibersihkan.")

    source = st.radio(
        "Sumber",
        ["📁 Upload File", "☁️ Google Drive URL", "📷 Webcam Live"],
        horizontal=True,
    )

    # ─── Webcam Live ───
    if source == "📷 Webcam Live":
        st.subheader("📷 Webcam Live Analysis")
        st.caption("Analisis real-time dengan overlay skeleton, throttling adaptif, dan caching model.")

        wc_mode = st.radio(
            "Mode Analisis",
            ["Posture", "Movement", "Gait"],
            index=["Posture", "Movement", "Gait"].index(st.session_state.wc_mode),
            horizontal=True,
        )

        # Synchronize mode changes cleanly without mixing result schemas
        if wc_mode != st.session_state.wc_mode:
            st.session_state.wc_mode = wc_mode
            st.session_state.wc_results = []
            st.session_state.wc_last_state = None

        if wc_mode == "Movement":
            joints = ["knee", "hip", "elbow", "shoulder"]
            st.session_state.wc_joint = st.selectbox(
                "Pilih Joint",
                joints,
                index=joints.index(st.session_state.wc_joint),
            )
            st.caption("Posisikan sendi terlihat jelas dari samping atau depan.")
        elif wc_mode == "Gait":
            st.session_state.wc_scale = st.number_input(
                "Pixel Scale (cm/pixel)",
                min_value=0.01,
                max_value=10.0,
                value=float(st.session_state.wc_scale),
                step=0.01,
            )
            st.caption("Side view: pastikan kamera sejajar tegak lurus dengan jalur jalan.")
        else:
            st.caption("Berdiri 2–3 m dari kamera, seluruh tubuh terlihat dalam frame.")

        joint = st.session_state.wc_joint
        scale = float(st.session_state.wc_scale)

        use_browser_cam = st.checkbox(
            "Gunakan Browser Snapshot Camera (mode alternatif tanpa akses webcam lokal)",
            value=False,
        )

        if use_browser_cam:
            snap = st.camera_input("Ambil frame dari kamera browser")
            if snap is not None:
                arr = np.frombuffer(snap.getvalue(), dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    analyzer = get_analyzer_for_mode(wc_mode)
                    vis_frame, st.session_state.wc_results, state = process_webcam_step(
                        frame,
                        wc_mode,
                        analyzer,
                        st.session_state.wc_results,
                        st.session_state.wc_last_state,
                        run_inference=True,
                        joint=joint,
                        scale=scale,
                        max_width=stream_width,
                    )
                    st.session_state.wc_last_state = state
                    st.image(vis_frame, channels="BGR", output_format="JPEG", width="stretch")
                    snap_ph = st.empty()
                    render_live_status(snap_ph, wc_mode, state, len(st.session_state.wc_results))
        else:
            c1, c2, c3 = st.columns([1, 1, 2])
            with c1:
                if st.button("▶️ Start"):
                    st.session_state.wc_running = True
                    st.session_state.wc_results = []
                    st.session_state.wc_last_state = None
                    st.session_state.wc_mode = wc_mode
            with c2:
                if st.button("⏹️ Stop"):
                    st.session_state.wc_running = False
            with c3:
                st.info("🔴 LIVE ON" if st.session_state.wc_running else "⚪ Webcam off")

            if st.session_state.wc_running:
                mode = st.session_state.wc_mode
                cap = open_webcam(camera_idx)
                if not cap.isOpened():
                    st.error(
                        "Webcam tidak dapat dibuka. Cek System Settings → Privacy & Security → Camera, "
                        "atau aktifkan opsi 'Browser Snapshot Camera' di atas."
                    )
                    st.session_state.wc_running = False
                else:
                    analyzer = get_analyzer_for_mode(mode)
                    throttler = FrameThrottler(
                        target_fps=target_fps,
                        inference_interval_ms=infer_interval_ms,
                        ui_interval_ms=250.0,
                    )
                    img_ph = st.empty()
                    status_ph = st.empty()
                    fc = 0
                    max_frames = int(st.session_state.get("wc_max_frames", 0))

                    try:
                        while cap.isOpened() and st.session_state.wc_running:
                            loop_start = time.perf_counter()
                            ret, frame = cap.read()
                            if not ret or frame is None:
                                st.session_state.wc_running = False
                                break
                            fc += 1

                            now_mono = time.monotonic()
                            do_infer = throttler.should_infer(now_mono)
                            vis_frame, st.session_state.wc_results, state = process_webcam_step(
                                frame,
                                mode,
                                analyzer,
                                st.session_state.wc_results,
                                st.session_state.wc_last_state,
                                run_inference=do_infer,
                                joint=joint,
                                scale=scale,
                                timestamp_ms=int(now_mono * 1000),
                                max_width=stream_width,
                            )
                            st.session_state.wc_last_state = state

                            img_ph.image(
                                vis_frame,
                                channels="BGR",
                                output_format="JPEG",
                                width="stretch",
                            )
                            if throttler.should_update_ui(now_mono):
                                render_live_status(status_ph, mode, state, fc)

                            if max_frames > 0 and fc >= max_frames:
                                st.session_state.wc_running = False
                                break

                            throttler.pace_frame(loop_start)
                    finally:
                        cap.release()

        if st.session_state.wc_results:
            st.subheader("Hasil Real-time")
            st.json(st.session_state.wc_results[-5:], expanded=False)

            last_state = st.session_state.get("wc_last_state") or {}
            summary = last_state.get("summary")
            if summary and summary.get("recommendations"):
                st.markdown("**Rekomendasi Live:**")
                for rec in summary["recommendations"]:
                    st.write(f"• {rec}")

            if st.button("🗑️ Clear Results"):
                st.session_state.wc_results = []
                st.session_state.wc_last_state = None
                st.rerun()

            if summary:
                render_ai_report_section(
                    st.session_state.wc_mode.lower(),
                    summary,
                    use_llm=use_llm,
                    key_prefix="wc",
                )

    # ─── Upload / GDrive ───
    elif source in ("📁 Upload File", "☁️ Google Drive URL"):
        with st.expander("Parameter Analisis Video (Opsional)", expanded=False):
            col_j, col_s = st.columns(2)
            with col_j:
                upload_joint = st.selectbox(
                    "Joint (untuk video Movement < 15s)",
                    ["knee", "hip", "elbow", "shoulder"],
                    index=0,
                )
            with col_s:
                upload_scale = st.number_input(
                    "Pixel Scale cm/px (untuk video Gait >= 15s)",
                    min_value=0.01,
                    max_value=10.0,
                    value=0.5,
                    step=0.01,
                )

        if source == "📁 Upload File":
            uploaded = st.file_uploader(
                "Upload foto atau video",
                type=["jpg", "jpeg", "png", "mp4", "mov", "avi"],
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                file_hash, local_path = save_hashed_temp_file(raw_bytes, filename_hint=uploaded.name)
                cache_key = f"{file_hash}:{upload_joint}:{upload_scale}"
                prev = st.session_state.get("last_analysis")
                if not prev or prev.get("cache_key") != cache_key:
                    with st.spinner("Mendeteksi tipe & menganalisis..."):
                        res = detect_and_analyze(
                            local_path,
                            joint=upload_joint,
                            pixel_scale=upload_scale,
                            file_hash=file_hash,
                        )
                    st.session_state.last_analysis = {
                        "cache_key": cache_key,
                        "filename": uploaded.name,
                        "result": res,
                    }
        else:
            gurl = st.text_input("Google Drive URL (share link)")
            if gurl and st.button("⬇️ Download & Analyze"):
                local_path = gdrive_download(gurl)
                if local_path:
                    with st.spinner("Mendeteksi tipe & menganalisis..."):
                        res = detect_and_analyze(
                            local_path,
                            joint=upload_joint,
                            pixel_scale=upload_scale,
                        )
                    st.session_state.last_analysis = {
                        "cache_key": f"gdrive:{gurl}:{upload_joint}:{upload_scale}",
                        "filename": os.path.basename(local_path),
                        "result": res,
                    }

        active = st.session_state.get("last_analysis")
        if active:
            st.info(f"File: {active['filename']}")
            res = active["result"]
            if res["error"]:
                st.error(f"Gagal: {res['error']}")
                st.code(res["error"])
            else:
                type_label = {
                    "posture": "🖼️ Posture",
                    "movement": "🏋️ Movement",
                    "gait": "🚶 Gait",
                }
                st.subheader(f"Deteksi: {type_label.get(res['type'], res['type'])}")
                st.caption(f"Durasi: {res['duration']:.1f}s → otomatis {res['type']}")
                d = res["data"]
                display_data = {k: v for k, v in d.items() if k != "joint_angles"}
                st.json(display_data, expanded=False)
                if "joint_angles" in d and d["joint_angles"]:
                    st.line_chart(d["joint_angles"], height=180)
                st.markdown("**Rekomendasi:**")
                for r in d.get("recommendations", []):
                    st.write(f"• {r}")

                render_ai_report_section(
                    res["type"],
                    d,
                    use_llm=use_llm,
                    key_prefix="upload",
                )


if __name__ == "__main__":
    render_dashboard()
