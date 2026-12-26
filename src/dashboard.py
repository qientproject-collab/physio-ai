"""AI'm Physio — Optimized Auto-detect & Live Webcam Dashboard (Streamlit).
Upload 1 file (gambar/video), Google Drive link, atau Webcam Live (Posture/Movement/Gait) → AI Report.
Run: streamlit run src/dashboard.py
"""

import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "aim_physio_mpl"))

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st

from src.analysis.gait import ALL_PHASES, GAIT_PHASES, PHASE_LABELS_ID, GaitAnalyzer
from src.analysis.movement import MovementAnalyzer
from src.analysis.posture import PostureAnalyzer, compute_trunk_curve
from src.analysis.rom import (
    CLINICAL_ROM_THRESHOLDS,
    JOINTS_25,
    ROMAnalyzer,
    ROMAssessmentReport,
    assess_joint_rom,
    get_clinical_threshold,
)
from src.analysis.sitting import CVA_THRESHOLD_DEG, SeatedPostureAnalyzer, SeatedReport
from src.edu_diagram import (
    FIELDS as EDU_FIELDS,
    PRESETS as EDU_PRESETS,
    NINEROUTER_IMAGE_MODEL,
    SAFETY_DISCLAIMER as EDU_SAFETY,
    build_prompt as edu_build_prompt,
    generate_diagram as edu_generate_diagram,
)
from src.reports.generator import ReportGenerator

from src.upload_cache import prune_cache

UPLOAD_CACHE_DIR = Path(tempfile.gettempdir()) / "aim_physio_uploads"
prune_cache(UPLOAD_CACHE_DIR)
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


SKELETON_COLOR = (80, 220, 100)   # BGR green, drawn thin
TRUNK_COLOR = (0, 215, 255)       # BGR yellow, dynamic trunk midline
TRUNK_LABEL_COLOR = (255, 0, 0)   # blue BGR
PLUMB_COLOR = (255, 255, 255)     # white gravity reference
HALO_COLOR = (0, 0, 0)


def _put_label(
    img: np.ndarray, text: str, org: Tuple[int, int], color: Tuple[int, int, int],
    scale: float = 0.5, thickness: int = 1,
) -> None:
    """Plain text. ASCII only: OpenCV Hershey fonts render '°' as '?'.
    """
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def _draw_dashed_line(
    img: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int],
    color: Tuple[int, int, int], thickness: int = 1, dash: int = 10, gap: int = 6,
    halo: bool = True,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    length = float(np.hypot(x2 - x1, y2 - y1))
    if length < 1:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    pos = 0.0
    while pos < length:
        end = min(pos + dash, length)
        a = (int(x1 + ux * pos), int(y1 + uy * pos))
        b = (int(x1 + ux * end), int(y1 + uy * end))
        if halo:
            cv2.line(img, a, b, HALO_COLOR, thickness + 2, cv2.LINE_AA)
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        pos += dash + gap


def _side_label(
    img: np.ndarray, pt: dict, other: Optional[dict], text: str,
    color: Tuple[int, int, int], scale: float, dy: int,
) -> None:
    """Put 'L'/'R' just outside the landmark, away from the opposite landmark."""
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    outward_right = other is None or pt["x"] >= other["x"]
    x = int(pt["x"]) + 8 if outward_right else int(pt["x"]) - 8 - tw
    _put_label(img, text, (x, int(pt["y"]) + dy), color, scale=scale)


def _draw_pair_lr(
    img: np.ndarray,
    left_lm: Optional[dict],
    right_lm: Optional[dict],
    scale: float,
    dy: int,
) -> None:
    """Draw L/R labels for a left/right landmark pair, hiding the far side
    when the two overlap (e.g. side view where |x_L - x_R| < 18 px)."""
    vis = lambda p: bool(p) and p.get("visibility", 1.0) > 0.35  # noqa: E731
    if not vis(left_lm) and not vis(right_lm):
        return
    overlap = (
        vis(left_lm)
        and vis(right_lm)
        and abs(left_lm["x"] - right_lm["x"]) < 18
    )
    if overlap:
        # Only show the higher-visibility landmark
        if left_lm.get("visibility", 0) >= right_lm.get("visibility", 0):
            _side_label(img, left_lm, None, "L", (255, 0, 255), scale, dy)
        else:
            _side_label(img, right_lm, None, "R", (0, 255, 255), scale, dy)
    else:
        if vis(left_lm):
            _side_label(img, left_lm, right_lm, "L", (255, 0, 255), scale, dy)
        if vis(right_lm):
            _side_label(img, right_lm, left_lm, "R", (0, 255, 255), scale, dy)


def draw_pose_skeleton(
    frame_bgr: np.ndarray,
    landmarks: Optional[dict],
    highlight_points: Optional[Tuple[Tuple[float, float], ...]] = None,
) -> None:
    """Draw skeleton, dynamic trunk midline, plumb reference and L/R labels in-place."""
    if not landmarks:
        return

    h, w = frame_bgr.shape[:2]
    scale = max(w / 640.0, 0.75)
    line_w = max(1, int(round(scale)))          # 1px @640, 2px @960 (was fixed 2px)
    dot_r = max(2, int(round(3 * scale)))
    font = 0.45 * scale

    for i, j in POSE_CONNECTIONS:
        p1 = landmarks.get(i)
        p2 = landmarks.get(j)
        if p1 and p2 and p1.get("visibility", 1.0) > 0.35 and p2.get("visibility", 1.0) > 0.35:
            cv2.line(
                frame_bgr,
                (int(p1["x"]), int(p1["y"])),
                (int(p2["x"]), int(p2["y"])),
                SKELETON_COLOR,
                line_w,
                cv2.LINE_AA,
            )

    for idx in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30):
        pt = landmarks.get(idx)
        if pt and pt.get("visibility", 1.0) > 0.35:
            cv2.circle(frame_bgr, (int(pt["x"]), int(pt["y"])), dot_r, (255, 200, 0), -1, cv2.LINE_AA)

    if highlight_points and len(highlight_points) == 3:
        pts = [(int(px), int(py)) for px, py in highlight_points]
        cv2.line(frame_bgr, pts[0], pts[1], (0, 165, 255), line_w + 1, cv2.LINE_AA)
        cv2.line(frame_bgr, pts[1], pts[2], (0, 165, 255), line_w + 1, cv2.LINE_AA)
        cv2.circle(frame_bgr, pts[1], dot_r + 3, (0, 69, 255), -1, cv2.LINE_AA)

    trunk = compute_trunk_curve(landmarks)
    if trunk:
        px, py = trunk["pelvis"]
        head_x, head_y = int(trunk["head"][0]), int(trunk["head"][1])
        neck_x, neck_y = int(trunk["neck"][0]), int(trunk["neck"][1])
        top_y = min(head_y, neck_y)
        plumb_top = max(0, top_y - 12)
        plumb_bot = min(h - 1, int(py) + 12)
        label_font = max(0.5, font * 0.9)

        # 1) Dynamic trunk midline
        curve = np.array(trunk["curve"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame_bgr, [curve], False, TRUNK_COLOR, line_w, cv2.LINE_AA)
        # Label: sisi kiri atas frame, bukan di atas kepala (anti-terpotong)
        trunk_label = f"Trunk {trunk['lean_deg']:+.1f}deg"
        tx, ty = max(8, head_x - 110), max(20, top_y + 8)
        _put_label(frame_bgr, trunk_label, (tx, ty), TRUNK_LABEL_COLOR, scale=label_font)

        # 2) Gravity plumb line (dashed, dark halo)
        _draw_dashed_line(
            frame_bgr, (int(px), plumb_bot), (int(px), plumb_top),
            PLUMB_COLOR, thickness=max(1, line_w), halo=False,
        )
        cv2.circle(frame_bgr, (int(px), int(py)), max(2, dot_r), PLUMB_COLOR, -1, cv2.LINE_AA)
        # Label "Ref" di samping garis, bukan di ujung bawah
        _put_label(frame_bgr, "Ref", (int(px) + 8, top_y + 20), PLUMB_COLOR, scale=label_font)

    # L/R = the SUBJECT's left/right (MediaPipe anatomical landmarks 11/23 = left, 12/24 = right)
    _draw_pair_lr(frame_bgr, landmarks.get(11), landmarks.get(12), font * 1.25, -10)
    _draw_pair_lr(frame_bgr, landmarks.get(23), landmarks.get(24), font, 18)


def draw_hud_overlay(frame_bgr: np.ndarray, text: str, detected: bool = True) -> None:
    """Draw readable ASCII HUD banner (avoids OpenCV Unicode '??' rendering)."""
    h, w = frame_bgr.shape[:2]
    bar_h = min(44, h)
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 24, 28), -1)
    cv2.addWeighted(overlay, 0.65, frame_bgr, 0.35, 0, frame_bgr)
    color = (80, 255, 120) if detected else (80, 200, 255)
    safe_text = text.replace("°", "deg")
    cv2.putText(
        frame_bgr,
        safe_text,
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


# ─── Cached Singletons & Data Memoization ───
# P1-3: MediaPipe landmarker tidak thread-safe; kunci akses per-analyzer
import threading

_ANALYZER_LOCKS: Dict[str, threading.Lock] = {
    "posture": threading.Lock(),
    "movement": threading.Lock(),
    "gait": threading.Lock(),
    "sitting": threading.Lock(),
    "rom": threading.Lock(),
}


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
def get_sitting_analyzer() -> SeatedPostureAnalyzer:
    return SeatedPostureAnalyzer()


@st.cache_resource(show_spinner=False)
def get_rom_analyzer() -> ROMAnalyzer:
    return ROMAnalyzer()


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
    if mode == "Sitting":
        return get_sitting_analyzer()
    if mode == "ROM":
        return get_rom_analyzer()
    raise ValueError(f"Unsupported mode: {mode}")


# ─── File / GDrive Helpers ───
# P1-3: SSRF guard — hanya izinkan URL drive.google.com (host valid)
_GDRIVE_HOSTS = {"drive.google.com", "drive.google.com/uc"}


def _validate_gdrive_url(url: str) -> bool:
    """Return True hanya jika url adalah GDrive share link dari host resmi."""
    if not url:
        return False
    try:
        host = (urlparse(url).netloc or "").lower()
    except Exception:
        return False
    return host in {"drive.google.com", "www.drive.google.com"}


def extract_gdrive_id(url: str) -> Optional[str]:
    # P1-3: blokir SSRF — tolak URL non-GDrive
    if not _validate_gdrive_url(url):
        return None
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
    UPLOAD_CACHE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    file_hash = hashlib.sha256(content).hexdigest()[:24]
    ext = sniff_media_extension(content[:32], filename_hint=filename_hint)
    target = UPLOAD_CACHE_DIR / f"{file_hash}{ext}"
    try:
        os.utime(target)  # segarkan umur dulu supaya tidak ikut terhapus
        complete = target.stat().st_size == len(content)
    except FileNotFoundError:
        complete = False
    if not complete:
        target.write_bytes(content)

    prune_cache(UPLOAD_CACHE_DIR)


def fmt_val(value, unit, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f} {unit}"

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
    local_path: str, 
    joint: str = "knee", 
    pixel_scale: Optional[float] = None, 
    side: Optional[str] = None,
    mode: str = "Auto",
    leg_length_cm: Optional[float] = None,
    auto_calibrate: bool = False,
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
        # P1-1: Mode override manual
        forced_mode = mode.lower() if mode != "Auto" else None

        if not is_video or forced_mode == "posture":
            result["type"] = "posture"
            img = cv2.imread(local_path)
            if img is None:
                raise ValueError("File bukan gambar atau video yang valid.")
            # P1-3: kunci akses landmarker (tidak thread-safe)
            with _ANALYZER_LOCKS["posture"]:
                rep = get_posture_analyzer().analyze_image(img)
            data = asdict(rep)
            # Keep annotated preview so the user sees posture overlay even on upload
            vis_img = resize_frame(img, max_width=640)
            scale_xy = vis_img.shape[1] / float(img.shape[1])
            scaled_lm = {
                k: {**v, "x": v["x"] * scale_xy, "y": v["y"] * scale_xy}
                for k, v in (data.pop("raw_landmarks", None) or {}).items()
            }
            draw_pose_skeleton(vis_img, scaled_lm)
            ok_jpg, buf_jpg = cv2.imencode(".jpg", vis_img)
            if ok_jpg:
                result["preview_jpeg"] = buf_jpg.tobytes()
            result["data"] = data
        elif forced_mode == "movement" or (forced_mode is None and duration < 15.0):
            result["type"] = "movement"
            # P1-3: kunci akses landmarker (tidak thread-safe)
            with _ANALYZER_LOCKS["movement"]:
                rep = get_movement_analyzer().analyze_video(local_path, joint=joint, side=side)
            result["data"] = asdict(rep)
        else:  # forced_mode == "gait" or (forced_mode is None and duration >= 15.0)
            result["type"] = "gait"
            # P1-3: kunci akses landmarker (tidak thread-safe)
            with _ANALYZER_LOCKS["gait"]:
                # P2-1: auto-calibrate jika pixel_scale=None & auto_calibrate=True
                rep = get_gait_analyzer().analyze_video(
                    local_path,
                    pixel_scale=pixel_scale,
                    leg_length_cm=leg_length_cm,
                    auto_calibrate=bool(auto_calibrate and pixel_scale is None),
                )
            result["data"] = asdict(rep)
    except Exception as exc:
        result["error"] = str(exc)

    return result


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def analyze_media_cached(
    file_hash: str, 
    local_path: str, 
    joint: str = "knee", 
    pixel_scale: Optional[float] = None, 
    side: Optional[str] = None,
    mode: str = "Auto",
    leg_length_cm: Optional[float] = None,
    auto_calibrate: bool = False,
) -> Dict[str, Any]:
    return _run_media_analysis(
        local_path,
        joint=joint,
        pixel_scale=pixel_scale,
        side=side,
        mode=mode,
        leg_length_cm=leg_length_cm,
        auto_calibrate=auto_calibrate,
    )


def detect_and_analyze(
    local_path: str,
    joint: str = "knee",
    pixel_scale: Optional[float] = None,
    side: Optional[str] = None,
    file_hash: Optional[str] = None,
    mode: str = "Auto",
    leg_length_cm: Optional[float] = None,
    auto_calibrate: bool = False,
) -> Dict[str, Any]:
    if file_hash is None and os.path.isfile(local_path):
        stat = os.stat(local_path)
        file_hash = f"{os.path.basename(local_path)}:{stat.st_size}:{int(stat.st_mtime_ns)}"
    if file_hash:
        return analyze_media_cached(
            file_hash,
            local_path,
            joint=joint,
            pixel_scale=pixel_scale,
            side=side,
            mode=mode,
            leg_length_cm=leg_length_cm,
            auto_calibrate=auto_calibrate,
        )
    return _run_media_analysis(
        local_path,
        joint=joint,
        pixel_scale=pixel_scale,
        side=side,
        mode=mode,
        leg_length_cm=leg_length_cm,
        auto_calibrate=auto_calibrate,
    )


def analysis_to_csv(
    analysis_type: str,
    data: Optional[Dict[str, Any]],
    history: Optional[List[dict]] = None,
) -> str:
    """Serialize posture, movement, or gait analysis results into tabular CSV text."""
    mode_key = (analysis_type or "analysis").strip().lower()
    payload = dict(data or {})
    recs_raw = payload.get("recommendations") or []
    if isinstance(recs_raw, (list, tuple)):
        recs_str = "; ".join(str(r) for r in recs_raw)
    else:
        recs_str = str(recs_raw)

    scalar_summary = {
        k: v
        for k, v in payload.items()
        if k not in {"raw_landmarks", "landmarks", "joint_angles", "recommendations"}
        and not isinstance(v, (dict, list, tuple))
    }

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")

    if history:
        clean_rows = [
            {k: v for k, v in row.items() if k not in {"landmarks", "raw_landmarks"}}
            for row in history
        ]
        hist_keys: List[str] = []
        for row in clean_rows:
            for k in row:
                if k not in hist_keys:
                    hist_keys.append(k)
        extra_keys = [k for k in scalar_summary if k not in hist_keys]
        writer.writerow(["analysis_type"] + hist_keys + extra_keys + ["recommendations"])
        for row in clean_rows:
            writer.writerow(
                [mode_key]
                + [row.get(k, "") for k in hist_keys]
                + [scalar_summary.get(k, "") for k in extra_keys]
                + [recs_str]
            )
    elif mode_key == "movement" and isinstance(payload.get("joint_angles"), list) and payload["joint_angles"]:
        summary_keys = list(scalar_summary.keys())
        writer.writerow(["analysis_type", "sample_idx", "angle_deg"] + summary_keys + ["recommendations"])
        for idx, angle in enumerate(payload["joint_angles"]):
            writer.writerow(
                [mode_key, idx, angle]
                + [scalar_summary[k] for k in summary_keys]
                + [recs_str]
            )
    else:
        summary_keys = list(scalar_summary.keys())
        writer.writerow(["analysis_type"] + summary_keys + ["recommendations"])
        writer.writerow([mode_key] + [scalar_summary[k] for k in summary_keys] + [recs_str])

    return buf.getvalue()


def generate_report_cached(
    report_type: str, patient_name: str, data_json: str, use_llm: bool = True,
    patient: "Optional[Any]" = None,
    goni_entries: "Optional[List[dict]]" = None,
) -> str:
    # P3: tanpa @st.cache_data karena patient (mutable dataclass) tidak hashable
    data = json.loads(data_json)
    recs = data.get("recommendations", [])
    gen = get_report_generator(use_llm=use_llm)
    if report_type == "posture":
        return gen.generate_posture_report(patient_name, data, recs, patient=patient, goni_entries=goni_entries)
    if report_type == "gait":
        return gen.generate_gait_report(patient_name, data, recs, patient=patient, goni_entries=goni_entries)
    return gen.generate_movement_report(patient_name, data, recs, patient=patient, goni_entries=goni_entries)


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
                    short_align = rep.spinal_alignment.split("(")[0].strip()
                    hud = (
                        f"Posture | Shld:{rep.shoulder_tilt_deg}deg "
                        f"Head:{rep.head_tilt_deg}deg Spine:{short_align}"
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
                    side_tag = "L" if obs["side"] == "left" else "R"
                    hud = (
                        f"{joint.capitalize()} ({side_tag}) | Angle:{obs['angle']:.1f}deg "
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
                        f"Gait | Stride:{fmt_val(gait_rep.stride_length_cm, 'cm')} "
                        f"Cadence:{fmt_val(gait_rep.cadence_steps_per_min, 'spm', 0)} "
                        f"Vel:{fmt_val(gait_rep.velocity_cm_per_s, 'cm/s')}"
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
            m1.metric("Shoulder Tilt", fmt_val(summary['shoulder_tilt_deg'], "°"))
            m2.metric("Head Tilt", fmt_val(summary['head_tilt_deg'], "°"))
            m3.metric("Pelvic Tilt", fmt_val(summary['pelvic_tilt_deg'], "°"))
            m4.metric("Spinal Alignment", summary["spinal_alignment"])
            # P0-3: Rename "Scoliosis" → "Trunk Lean (Frontal)" + guardrail
            scoliosis_status = summary.get("scoliosis_status", "normal")
            if scoliosis_status == "not_assessed":
                m5.metric("Trunk Lean (Frontal)", "N/A (side view)")
            else:
                m5.metric("Trunk Lean (Frontal)", scoliosis_status)
            st.caption("⚠️ Screening bukan diagnosis. Konsultasi fisioterapis untuk evaluasi klinis.")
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
            m1.metric("Stride Length", fmt_val(summary['stride_length_cm'], 'cm'))
            m2.metric("Cadence", fmt_val(summary['cadence_steps_per_min'], 'spm'))
            m3.metric("Velocity", fmt_val(summary['velocity_cm_per_s'], 'cm/s'))
            m4.metric("Knee Flexion", f"{summary['knee_flexion_deg']:.1f}°")

        st.caption(f"Frames diproses: {frame_count}")


ALLOWED_STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://")
CamSource = Union[int, str]


def validate_stream_url(url: str) -> Optional[str]:
    """Return a cleaned network-camera URL, or None. Blocks file:/ and other ffmpeg protocols."""
    url = (url or "").strip()
    if url.lower().startswith(ALLOWED_STREAM_SCHEMES) and len(url) > 10:
        return url
    return None


def rotate_frame(frame_bgr: np.ndarray, degrees: int = 0) -> np.ndarray:
    """Rotate for portrait/landscape-locked phone streams (0/90/180/270 clockwise)."""
    code = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }.get(int(degrees) % 360)
    return cv2.rotate(frame_bgr, code) if code is not None else frame_bgr


def open_webcam(
    source: CamSource = 0, width: int = 1280, height: int = 720
) -> cv2.VideoCapture:
    """Open a local device index (built-in cam, iPhone Continuity Camera) or a network URL."""
    if isinstance(source, str):
        cap = cv2.VideoCapture(
            source,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
            ],
        )
    elif sys.platform == "darwin":
        cap = cv2.VideoCapture(int(source), cv2.CAP_AVFOUNDATION)  # Continuity Camera shows up here
    else:
        cap = cv2.VideoCapture(int(source))
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not isinstance(source, str):  # network streams dictate their own resolution
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def probe_cameras(max_index: int = 5) -> List[dict]:
    """Find working local cameras (incl. a nearby iPhone via Continuity Camera) with a thumbnail."""
    found: List[dict] = []
    for idx in range(max_index):
        cap = open_webcam(idx)
        try:
            if not cap.isOpened():
                continue
            ok, frame = False, None
            for _ in range(5):  # first frames are often black while exposure settles
                ok, frame = cap.read()
                if ok and frame is not None and frame.mean() > 3:
                    break
            if ok and frame is not None:
                fh, fw = frame.shape[:2]
                found.append({"index": idx, "size": f"{fw}x{fh}", "thumb": resize_frame(frame, 240)})
        finally:
            cap.release()
    return found


def _init_session_state() -> None:
    defaults = {
        "wc_running": False,
        "wc_results": [],
        "wc_mode": "Posture",
        "wc_joint": "knee",
        "wc_scale": None,
        "wc_last_state": None,
        "wc_max_frames": 0,
        "last_analysis": None,
        "last_report_text": None,
        "sit_wc_running": False,
        "sit_history": [],
        "sit_last_state": None,
        "sit_analysis": None,
        "rom_wc_running": False,
        "rom_history": {},
        "rom_last_state": None,
        "rom_analysis": None,
        "gp_analysis": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_ai_report_section(
    report_type: str,
    data: dict,
    use_llm: bool,
    key_prefix: str,
    button_label: str = "🤖 Generate AI Report (llama3 / Template)",
) -> None:
    st.divider()
    # P3: Form identitas pasien
    st.subheader("👤 Identitas Pasien")
    col1, col2, col3 = st.columns(3)
    with col1:
        patient_name = st.text_input("Nama", "", key=f"{key_prefix}_pat_name")
        age = st.number_input("Usia", min_value=0, max_value=120, value=None, key=f"{key_prefix}_pat_age")
        gender = st.selectbox("Gender", ["Laki-laki", "Perempuan", "Lainnya"], key=f"{key_prefix}_pat_gender")
    with col2:
        height_cm = st.number_input("Tinggi (cm)", min_value=0.0, max_value=250.0, value=None, key=f"{key_prefix}_pat_height")
        weight_kg = st.number_input("Berat (kg)", min_value=0.0, max_value=300.0, value=None, key=f"{key_prefix}_pat_weight")
        pain_vas = st.slider("Nyeri VAS (0-10)", 0, 10, 0, key=f"{key_prefix}_pat_vas")
    with col3:
        diagnosis = st.text_input("Keluhan / Diagnosis", "", key=f"{key_prefix}_pat_dx")
        comorbid = st.text_input("Comorbiditas", "", key=f"{key_prefix}_pat_comorbid")
        pain_loc = st.text_input("Lokasi Nyeri", "", key=f"{key_prefix}_pat_loc")

    # P3: Tampilkan ICF mapping di UI
    from src.icf import map_to_icf, icf_summary_label
    icf_map = map_to_icf(report_type, data)
    if icf_map:
        st.info(f"📋 ICF: {icf_summary_label(icf_map)}")
        with st.expander("Detail ICF Mapping", expanded=False):
            for m in icf_map:
                st.write(f"**[{m.code}]** Level {m.level}/4 — {m.descriptor}")
                for r in m.recommendations:
                    st.caption(f"  → {r}")
    else:
        st.success("✅ ICF: Tidak ada temuan dari metrik yang terukur (n/a tidak dinilai)")

    # Generate
    from src.patient import PatientIdentity
    patient_obj = PatientIdentity(
        name=patient_name or "Tanpa Nama",
        age=None if age is None else int(age),
        gender="male" if gender == "Laki-laki" else ("female" if gender == "Perempuan" else "other"),
        height_cm=float(height_cm) if height_cm else None,
        weight_kg=float(weight_kg) if weight_kg else None,
        diagnosis=diagnosis,
        comorbidities=comorbid,
        pain_vas=int(pain_vas),
        pain_location=pain_loc,
    )
    if st.button(button_label, key=f"{key_prefix}_gen_btn"):
        payload = {
            k: v
            for k, v in data.items()
            if k not in {"raw_landmarks", "joint_angles", "phase_timeline", "rom_table", "results"}
        }
        with st.spinner("Menyusun laporan fisioterapi..."):
            text = generate_report_cached(
                report_type,
                patient_name,
                json.dumps(payload, sort_keys=True, default=str),
                use_llm=use_llm,
                patient=patient_obj,
            )
            st.session_state.last_report_text = {
                "key": key_prefix,
                "patient": patient_name,
                "type": report_type,
                "text": text,
            }

    saved = st.session_state.get("last_report_text")
    if saved and saved.get("key") == key_prefix:
        st.success("Report siap!")
        st.text_area("AI Report", saved["text"], height=380, key=f"{key_prefix}_report_area")
        st.download_button(
            "📥 Unduh Report (.txt)",
            data=saved["text"],
            file_name=f"report_{saved['patient']}_{saved['type']}.txt",
            mime="text/plain",
            key=f"{key_prefix}_dl_btn",
        )
        # P0-4: Safety disclaimer UI banner
        st.warning("⚠️ **SCREENING BUKAN DIAGNOSIS** - Hasil ini bersifat skrining & edukasi. Konsultasikan fisioterapis/ahli untuk evaluasi klinis.")


def draw_sitting_cva_overlay(
    frame_bgr: np.ndarray,
    landmarks: Optional[dict],
    cva_deg: Optional[float] = None,
    forward_head: bool = False,
) -> None:
    """Gambar overlay skeleton duduk beserta vektor Craniovertebral Angle (C7 -> tragus telinga)."""
    draw_pose_skeleton(frame_bgr, landmarks)
    if not landmarks:
        return
    sh_l, sh_r = landmarks.get(11), landmarks.get(12)
    ear_l, ear_r = landmarks.get(7), landmarks.get(8)
    if not (sh_l and sh_r and (ear_l or ear_r)):
        return

    c7_x = int(round((sh_l["x"] + sh_r["x"]) / 2.0))
    c7_y = int(round((sh_l["y"] + sh_r["y"]) / 2.0))
    if ear_l and ear_r:
        vis_l = ear_l.get("visibility", 1.0)
        vis_r = ear_r.get("visibility", 1.0)
        if abs(ear_l["x"] - ear_r["x"]) < 24:
            ear = ear_l if vis_l >= vis_r else ear_r
        else:
            ear = {"x": (ear_l["x"] + ear_r["x"]) / 2.0, "y": (ear_l["y"] + ear_r["y"]) / 2.0}
    else:
        ear = ear_l or ear_r
    ear_x, ear_y = int(round(ear["x"])), int(round(ear["y"]))

    horiz_dir = 1 if ear_x >= c7_x else -1
    _draw_dashed_line(
        frame_bgr,
        (c7_x, c7_y),
        (c7_x + horiz_dir * 70, c7_y),
        (220, 220, 220),
        thickness=1,
        halo=True,
    )
    vec_color = (60, 80, 255) if forward_head else (80, 230, 120)
    cv2.line(frame_bgr, (c7_x, c7_y), (ear_x, ear_y), vec_color, 2, cv2.LINE_AA)
    cv2.circle(frame_bgr, (ear_x, ear_y), 4, vec_color, -1, cv2.LINE_AA)
    if cva_deg is not None:
        tag = "FHP" if forward_head else "OK"
        lbl = f"CVA {cva_deg:.1f}deg ({tag})"
        _put_label(
            frame_bgr,
            lbl,
            (max(8, min(c7_x, ear_x) + 10), max(56, min(c7_y, ear_y) - 6)),
            vec_color,
            scale=0.52,
            thickness=2,
        )


def process_sitting_webcam_step(
    frame_bgr: np.ndarray,
    analyzer: Any,
    history: List[dict],
    last_state: Optional[dict] = None,
    *,
    run_inference: bool = True,
    timestamp_ms: Optional[int] = None,
    max_width: int = 640,
    max_history: int = MAX_WC_HISTORY,
) -> Tuple[np.ndarray, List[dict], dict]:
    """Proses satu frame webcam untuk analisis postur duduk real-time."""
    display_frame = resize_frame(frame_bgr, max_width=max_width)
    now_ms = int(timestamp_ms if timestamp_ms is not None else time.monotonic() * 1000)
    now_s = now_ms / 1000.0

    state: dict = (
        dict(last_state)
        if (last_state is not None and not run_inference)
        else {
            "detected": False,
            "hud_text": "[Sitting] Menunggu subjek duduk terlihat...",
            "summary": None,
            "landmarks": None,
            "error": None,
        }
    )

    if run_inference:
        try:
            rep = analyzer.analyze_frame(display_frame, timestamp_ms=now_ms)
            if rep is None:
                state = {
                    "detected": False,
                    "hud_text": "[Sitting] Pastikan kepala & bahu terlihat di kamera...",
                    "summary": last_state.get("summary") if last_state else None,
                    "landmarks": None,
                    "error": None,
                }
            else:
                history.append(
                    {
                        "time_s": round(now_s, 2),
                        "cva_deg": rep.cva_deg,
                        "forward_head": rep.forward_head,
                        "shoulder_tilt_deg": rep.shoulder_tilt_deg,
                        "lumbar_flexion_deg": rep.lumbar_flexion_deg,
                        "screen_distance_cm": rep.screen_distance_cm,
                        "ergonomic_score": rep.ergonomic_score,
                    }
                )
                summary = asdict(rep)
                landmarks = summary.pop("raw_landmarks", None)
                fhp_txt = "FHP!" if rep.forward_head else "OK"
                hud = (
                    f"Sitting | CVA:{rep.cva_deg:.1f}deg({fhp_txt}) "
                    f"Shld:{rep.shoulder_tilt_deg:.1f}deg "
                    f"Dist:{rep.screen_distance_cm:.0f}cm"
                )
                state = {
                    "detected": True,
                    "hud_text": hud,
                    "summary": summary,
                    "landmarks": landmarks,
                    "error": None,
                }
        except Exception as exc:
            state = {
                "detected": False,
                "hud_text": "[Sitting] Error pemrosesan frame",
                "summary": last_state.get("summary") if last_state else None,
                "landmarks": None,
                "error": str(exc),
            }

    if len(history) > max_history:
        del history[:-max_history]

    summary_cur = state.get("summary") or {}
    draw_sitting_cva_overlay(
        display_frame,
        state.get("landmarks"),
        cva_deg=summary_cur.get("cva_deg"),
        forward_head=bool(summary_cur.get("forward_head", False)),
    )
    draw_hud_overlay(
        display_frame,
        state.get("hud_text", "[Sitting] Ready"),
        detected=bool(state.get("detected")),
    )
    return display_frame, history, state


@st.cache_data(ttl=900, max_entries=24, show_spinner=False)
def analyze_sitting_media_cached(file_hash: str, local_path: str) -> Dict[str, Any]:
    """Analisis file gambar atau video untuk tab Sitting Posture dengan caching."""
    ext = os.path.splitext(local_path)[1].lower()
    is_img = ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    out: Dict[str, Any] = {
        "is_video": not is_img,
        "summary": None,
        "timeline": [],
        "preview_jpeg": None,
        "error": None,
    }
    try:
        with _ANALYZER_LOCKS["sitting"]:
            analyzer = get_sitting_analyzer()
            if is_img:
                img = cv2.imread(local_path)
                if img is None:
                    raise ValueError("File gambar tidak dapat dibaca.")
                rep = analyzer.analyze_image(img)
                summary = asdict(rep)
                raw_lm = summary.pop("raw_landmarks", None) or {}
                vis_img = resize_frame(img, max_width=640)
                sx = vis_img.shape[1] / float(img.shape[1])
                scaled_lm = {k: {**v, "x": v["x"] * sx, "y": v["y"] * sx} for k, v in raw_lm.items()}
                draw_sitting_cva_overlay(
                    vis_img, scaled_lm, cva_deg=rep.cva_deg, forward_head=rep.forward_head
                )
                ok_jpg, buf = cv2.imencode(".jpg", vis_img)
                if ok_jpg:
                    out["preview_jpeg"] = buf.tobytes()
                out["summary"] = summary
            else:
                reports = analyzer.analyze_video_timeline(local_path, sample_fps=5, max_frames=300)
                agg = analyzer.summarize_reports(reports)
                summary = asdict(agg)
                summary.pop("raw_landmarks", None)
                out["summary"] = summary
                out["timeline"] = [
                    {
                        "frame_idx": idx,
                        "cva_deg": r.cva_deg,
                        "shoulder_tilt_deg": r.shoulder_tilt_deg,
                        "lumbar_flexion_deg": r.lumbar_flexion_deg,
                        "screen_distance_cm": r.screen_distance_cm,
                        "ergonomic_score": r.ergonomic_score,
                    }
                    for idx, r in enumerate(reports)
                ]
    except Exception as exc:
        out["error"] = str(exc)
    return out


@st.cache_data(ttl=900, max_entries=24, show_spinner=False)
def analyze_rom_video_cached(
    file_hash: str,
    local_path: str,
    joints_tuple: Tuple[str, ...],
    side: Optional[str] = None,
) -> Dict[str, Any]:
    """Analisis video ROM multi-sendi (JOINTS_25) dengan caching."""
    out: Dict[str, Any] = {"report": None, "error": None}
    try:
        with _ANALYZER_LOCKS["rom"]:
            rep = get_rom_analyzer().analyze_video(
                local_path, joints=joints_tuple, sample_fps=5, side=side
            )
            out["report"] = asdict(rep)
    except Exception as exc:
        out["error"] = str(exc)
    return out


@st.cache_data(ttl=900, max_entries=16, show_spinner=False)
def analyze_gait_phases_cached(file_hash: str, local_path: str) -> Dict[str, Any]:
    """Analisis detail fase gait (heel_strike, foot_flat, midstance, heel_off) dari video."""
    out: Dict[str, Any] = {"phase_table": [], "timeline": [], "summary": None, "error": None}
    try:
        with _ANALYZER_LOCKS["gait"]:
            rep = get_gait_analyzer().analyze_video_phases(local_path, sample_fps=20)
            out["phase_table"] = rep.phase_table()
            out["timeline"] = rep.timeline()
            out["summary"] = {
                "cycles_left": rep.cycles_left,
                "cycles_right": rep.cycles_right,
                "phase_symmetry": rep.phase_symmetry,
                "overall_phase_symmetry": rep.overall_phase_symmetry,
                "stance_percent": rep.stance_percent,
                "method": rep.method,
                "recommendations": rep.recommendations,
            }
    except Exception as exc:
        out["error"] = str(exc)
    return out


def _style_rom_dataframe(df: pd.DataFrame):
    """Beri kode warna klinis pada kolom status rom_table (tetap terbaca di tema terang & gelap)."""

    def color_status(val: Any) -> str:
        if val == "normal":
            return "background-color: #dcfce7; color: #14532d; font-weight: 600;"
        if val == "restricted":
            return "background-color: #fee2e2; color: #7f1d1d; font-weight: 600;"
        return ""

    styler = df.style
    map_fn = getattr(styler, "map", None) or getattr(styler, "applymap")
    if "status" in df.columns:
        styler = map_fn(color_status, subset=["status"])
    return styler


def _render_sitting_summary_block(
    summary: Dict[str, Any],
    timeline: Optional[List[dict]] = None,
    preview_img: Optional[Any] = None,
    use_llm: bool = True,
    key_prefix: str = "sit",
) -> None:
    """Tampilkan ringkasan klinis postur duduk, grafik tren CVA, CSV, dan laporan AI."""
    if preview_img is not None:
        is_ndarray = isinstance(preview_img, np.ndarray)
        st.image(
            preview_img,
            channels="BGR" if is_ndarray else "RGB",
            caption="Visualisasi kerangka duduk & sudut Craniovertebral (CVA)",
            width="stretch",
            alt="Visualisasi postur duduk dengan vektor sudut craniovertebral dari bahu ke telinga",
        )

    fhp = bool(summary.get("forward_head", False))
    cva_val = float(summary.get("cva_deg", 0.0))
    if fhp:
        st.warning(
            f"CVA terukur {cva_val:.1f}° (< {CVA_THRESHOLD_DEG:.0f}°). Posisi kepala terlalu maju terhadap bahu.",
            title="Forward head posture terdeteksi",
        )
    else:
        st.success(
            f"CVA terukur {cva_val:.1f}° (≥ {CVA_THRESHOLD_DEG:.0f}°). Alignment servikal-kepala baik.",
            title="CVA dalam rentang ergonomis",
        )

    lumbar_labels = {
        "normal": "Normal",
        "mild_flexion": "Fleksi ringan",
        "excessive_flexion": "Fleksi berlebih",
        "reclined_slouch": "Terlalu bersandar",
        "not_assessed": "Pinggul di luar frame",
    }
    dist_labels = {
        "too_close": "Terlalu dekat (<45 cm)",
        "optimal": "Optimal (45–85 cm)",
        "too_far": "Jauh (>85 cm)",
    }

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "CVA (Craniovertebral)",
        f"{cva_val:.1f}°",
        delta="Forward head (<50°)" if fhp else "Normal (≥50°)",
        delta_color="inverse" if fhp else "normal",
    )
    c2.metric("Kemiringan bahu", f"{float(summary.get('shoulder_tilt_deg', 0.0)):.1f}°")
    c3.metric(
        "Fleksi lumbal",
        f"{float(summary.get('lumbar_flexion_deg', 0.0)):.1f}°",
        delta=lumbar_labels.get(str(summary.get("lumbar_status", "normal")), "Normal"),
        delta_color="off",
    )
    c4.metric(
        "Jarak layar (proxy)",
        f"{float(summary.get('screen_distance_cm', 0.0)):.0f} cm",
        delta=dist_labels.get(str(summary.get("screen_distance_status", "optimal")), "Optimal"),
        delta_color="off",
    )
    st.caption(
        f"Skor ergonomi duduk: **{float(summary.get('ergonomic_score', 100.0)):.1f}/100** · "
        f"Bidang kamera: `{summary.get('view_plane', 'frontal')}` · "
        "Skrining ergonomi bukan diagnosis klinis."
    )

    if timeline and len(timeline) >= 2:
        tl_df = pd.DataFrame(timeline).reset_index(drop=True)
        x_col = "time_s" if "time_s" in tl_df.columns else "frame_idx"
        tl_df[x_col] = tl_df[x_col].astype(str)
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": tl_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "Derajat / cm"},
                "series": [
                    {"type": "line", "name": "CVA (°)", "encode": {"x": x_col, "y": "cva_deg"}},
                    {
                        "type": "line",
                        "name": "Fleksi Lumbal (°)",
                        "encode": {"x": x_col, "y": "lumbar_flexion_deg"},
                    },
                    {
                        "type": "line",
                        "name": "Jarak Layar (cm)",
                        "encode": {"x": x_col, "y": "screen_distance_cm"},
                    },
                ],
            },
            height=260,
            key=f"{key_prefix}_echarts_tl",
            alt="Tren sudut CVA, fleksi lumbal, dan estimasi jarak layar sepanjang sesi duduk",
        )

    recs = summary.get("recommendations") or []
    if recs:
        st.markdown("**Rekomendasi ergonomi & fisioterapi:**")
        for rec in recs:
            st.write(f"• {rec}")

    sit_csv = analysis_to_csv("sitting_posture", summary, history=timeline)
    st.download_button(
        ":material/download: Unduh CSV Postur Duduk",
        data=sit_csv,
        file_name="sitting_posture_report.csv",
        mime="text/csv",
        key=f"{key_prefix}_csv_dl",
    )

    report_payload = {
        "shoulder_tilt_deg": summary.get("shoulder_tilt_deg", 0.0),
        "head_tilt_deg": summary.get("head_tilt_deg", 0.0),
        "pelvic_tilt_deg": None,
        "spinal_alignment": (
            f"seated (CVA: {cva_val:.1f}°, lumbar flexion: {summary.get('lumbar_flexion_deg', 0.0)}°, "
            f"screen dist: {summary.get('screen_distance_cm', 0.0)} cm)"
        ),
        "scoliosis_index": None,
        "scoliosis_status": "not_assessed",
        "asymmetry_score": None,
        "cva_deg": cva_val,
        "forward_head": fhp,
        "lumbar_flexion_deg": summary.get("lumbar_flexion_deg", 0.0),
        "screen_distance_cm": summary.get("screen_distance_cm", 0.0),
        "recommendations": recs,
    }
    render_ai_report_section(
        "posture",
        report_payload,
        use_llm=use_llm,
        key_prefix=f"{key_prefix}_ai",
        button_label=":material/description: Susun Laporan AI Postur Duduk",
    )


def render_sitting_posture_tab(
    camera_source: Optional[CamSource],
    frame_rotation: int,
    target_fps: int,
    infer_interval_ms: int,
    stream_width: int,
    use_llm: bool,
) -> None:
    """Render tab 'Sitting Posture' untuk analisis ergonomi duduk via upload atau webcam live."""
    st.subheader("Ergonomi & Postur Duduk (Sitting Posture)")
    st.caption(
        "Evaluasi Craniovertebral Angle (CVA < 50° = Forward Head Posture), kemiringan bahu, "
        "fleksi lumbal, serta estimasi jarak layar secara lokal."
    )

    sit_mode = st.segmented_control(
        "Metode input postur duduk",
        ["Upload Foto / Video", "Snapshot Browser", "Webcam Live Duduk"],
        default="Upload Foto / Video",
        required=True,
        key="sit_input_mode",
    )

    if sit_mode == "Upload Foto / Video":
        up = st.file_uploader(
            "Unggah foto atau video posisi duduk kerja",
            type=["jpg", "jpeg", "png", "mp4", "mov", "avi"],
            key="sit_file_uploader",
        )
        if up is not None:
            raw = up.getvalue()
            f_hash, local_path = save_hashed_temp_file(raw, filename_hint=up.name)
            with st.spinner("Menganalisis postur duduk..."):
                res = analyze_sitting_media_cached(f_hash, local_path)
            st.session_state.sit_analysis = {"filename": up.name, "result": res}

        active_sit = st.session_state.get("sit_analysis")
        if active_sit:
            res = active_sit["result"]
            if res.get("error"):
                st.error(res["error"], title="Gagal menganalisis postur duduk")
            elif res.get("summary"):
                _render_sitting_summary_block(
                    res["summary"],
                    timeline=res.get("timeline"),
                    preview_img=res.get("preview_jpeg"),
                    use_llm=use_llm,
                    key_prefix="sit_upload",
                )
        else:
            st.info(
                "Unggah foto atau video posisi duduk dari samping (direkomendasikan untuk akurasi CVA & lumbal) "
                "atau dari depan layar kerja.",
                title="Panduan pengambilan gambar duduk",
            )

    elif sit_mode == "Snapshot Browser":
        snap = st.camera_input("Ambil foto posisi duduk dari kamera browser", key="sit_browser_snap")
        if snap is not None:
            arr = np.frombuffer(snap.getvalue(), dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                frame = rotate_frame(frame, frame_rotation)
                with _ANALYZER_LOCKS["sitting"]:
                    analyzer = get_sitting_analyzer()
                    vis_frame, st.session_state.sit_history, state = process_sitting_webcam_step(
                        frame,
                        analyzer,
                        st.session_state.sit_history,
                        st.session_state.sit_last_state,
                        run_inference=True,
                        max_width=stream_width,
                    )
                st.session_state.sit_last_state = state
                if state.get("error"):
                    st.error(state["error"], title="Gagal memproses snapshot")
                elif state.get("summary"):
                    _render_sitting_summary_block(
                        state["summary"],
                        timeline=st.session_state.sit_history,
                        preview_img=vis_frame,
                        use_llm=use_llm,
                        key_prefix="sit_snap",
                    )
                else:
                    st.warning(
                        "Pastikan kepala dan kedua bahu terlihat jelas di kamera.",
                        title="Subjek belum terdeteksi",
                    )

    else:
        with st.container(horizontal=True):
            if st.button(":material/play_arrow: Mulai Kamera Duduk", key="sit_wc_start"):
                st.session_state.sit_wc_running = True
                st.session_state.sit_history = []
                st.session_state.sit_last_state = None
            if st.button(":material/stop: Hentikan Kamera Duduk", key="sit_wc_stop"):
                st.session_state.sit_wc_running = False
            if st.button(":material/delete: Reset Sesi Duduk", key="sit_wc_clear"):
                st.session_state.sit_wc_running = False
                st.session_state.sit_history = []
                st.session_state.sit_last_state = None
                st.rerun()

        if st.session_state.sit_wc_running:
            cap = open_webcam(camera_source) if camera_source is not None else cv2.VideoCapture()
            if not cap.isOpened():
                st.error(
                    "Kamera tidak dapat dibuka. Periksa izin kamera atau gunakan mode Snapshot Browser.",
                    title="Kamera tidak tersedia",
                )
                st.session_state.sit_wc_running = False
            else:
                analyzer = get_sitting_analyzer()
                throttler = FrameThrottler(
                    target_fps=target_fps,
                    inference_interval_ms=infer_interval_ms,
                    ui_interval_ms=250.0,
                )
                img_ph = st.empty()
                kpi_ph = st.empty()
                fc = 0
                empty_reads = 0
                max_frames = int(st.session_state.get("wc_max_frames", 0))
                try:
                    while cap.isOpened() and st.session_state.sit_wc_running:
                        t0 = time.perf_counter()
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            if fc == 0 and empty_reads < 8:
                                empty_reads += 1
                                time.sleep(0.05)
                                continue
                            st.session_state.sit_wc_running = False
                            break
                        empty_reads = 0
                        fc += 1
                        frame = rotate_frame(frame, frame_rotation)
                        now_mono = time.monotonic()
                        with _ANALYZER_LOCKS["sitting"]:
                            vis_frame, st.session_state.sit_history, state = process_sitting_webcam_step(
                                frame,
                                analyzer,
                                st.session_state.sit_history,
                                st.session_state.sit_last_state,
                                run_inference=throttler.should_infer(now_mono),
                                timestamp_ms=int(now_mono * 1000),
                                max_width=stream_width,
                            )
                        state["frame_preview"] = vis_frame.copy()
                        st.session_state.sit_last_state = state
                        img_ph.image(
                            vis_frame,
                            channels="BGR",
                            output_format="JPEG",
                            width="stretch",
                            alt="Streaming webcam postur duduk dengan overlay sudut CVA",
                        )
                        if throttler.should_update_ui(now_mono) and state.get("summary"):
                            s = state["summary"]
                            with kpi_ph.container():
                                k1, k2, k3, k4 = st.columns(4)
                                k1.metric("CVA", f"{s['cva_deg']:.1f}°")
                                k2.metric("Kemiringan bahu", f"{s['shoulder_tilt_deg']:.1f}°")
                                k3.metric("Fleksi lumbal", f"{s['lumbar_flexion_deg']:.1f}°")
                                k4.metric("Jarak layar", f"{s['screen_distance_cm']:.0f} cm")
                        if max_frames > 0 and fc >= max_frames:
                            st.session_state.sit_wc_running = False
                            break
                        throttler.pace_frame(t0)
                finally:
                    cap.release()

        sit_state = st.session_state.get("sit_last_state") or {}
        if sit_state.get("summary") and not st.session_state.sit_wc_running:
            _render_sitting_summary_block(
                sit_state["summary"],
                timeline=st.session_state.sit_history,
                preview_img=sit_state.get("frame_preview"),
                use_llm=use_llm,
                key_prefix="sit_wc",
            )


def _render_rom_report_view(report_dict: Dict[str, Any], key_prefix: str = "rom") -> None:
    """Tampilkan KPI ROM, rom_table dengan kode warna normal/restricted, dan grafik perbandingan."""
    rows = report_dict.get("rom_table") or []
    if not rows:
        st.info("Belum ada data pengukuran ROM untuk ditampilkan.")
        return

    normal_cnt = int(report_dict.get("normal_count", 0))
    restricted_cnt = int(report_dict.get("restricted_count", 0))
    overall = str(report_dict.get("overall_status", "normal"))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sendi dievaluasi", f"{len(rows)}")
    m2.metric("Status normal", f"{normal_cnt}")
    m3.metric("Status restricted", f"{restricted_cnt}")
    m4.metric("Kesimpulan ROM", "NORMAL" if overall == "normal" else "RESTRICTED")

    df = pd.DataFrame(rows)
    display_cols = [
        c
        for c in (
            "joint",
            "label",
            "side",
            "measured_rom_deg",
            "threshold_min_deg",
            "normal_max_deg",
            "percent_of_normal",
            "deficit_deg",
            "status",
        )
        if c in df.columns
    ]
    df_view = df[display_cols].copy()

    st.dataframe(
        _style_rom_dataframe(df_view),
        column_config={
            "joint": st.column_config.TextColumn("Kode sendi"),
            "label": st.column_config.TextColumn("Nama klinis"),
            "side": st.column_config.TextColumn("Sisi"),
            "measured_rom_deg": st.column_config.NumberColumn("ROM terukur", format="%.1f°"),
            "threshold_min_deg": st.column_config.NumberColumn("Ambang klinis min", format="%.1f°"),
            "normal_max_deg": st.column_config.NumberColumn("Referensi normal", format="%.1f°"),
            "percent_of_normal": st.column_config.NumberColumn("% Normal", format="%.1f%%"),
            "deficit_deg": st.column_config.NumberColumn("Defisit", format="%.1f°"),
            "status": st.column_config.TextColumn("Status klinis"),
        },
        hide_index=True,
        key=f"{key_prefix}_table_df",
        alt="Tabel perbandingan ROM terukur terhadap ambang batas klinis dengan status normal atau restricted",
    )

    chart_df = df[["label", "measured_rom_deg", "threshold_min_deg", "normal_max_deg"]].copy()
    chart_df["label"] = chart_df["label"].astype(str)
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": chart_df.reset_index(drop=True)},
            "xAxis": {"type": "category", "axisLabel": {"rotate": 25}},
            "yAxis": {"type": "value", "name": "Derajat (°)"},
            "series": [
                {
                    "type": "bar",
                    "name": "ROM Terukur (°)",
                    "encode": {"x": "label", "y": "measured_rom_deg"},
                },
                {
                    "type": "bar",
                    "name": "Ambang Klinis Min (°)",
                    "encode": {"x": "label", "y": "threshold_min_deg"},
                },
                {
                    "type": "line",
                    "name": "Referensi Normal Maks (°)",
                    "encode": {"x": "label", "y": "normal_max_deg"},
                },
            ],
        },
        height=340,
        key=f"{key_prefix}_echarts_bar",
        alt="Grafik batang perbandingan ROM terukur terhadap ambang batas klinis dan referensi normal per sendi",
    )

    recs = report_dict.get("recommendations") or []
    if recs:
        st.markdown("**Rekomendasi klinis ROM:**")
        for r in recs:
            st.write(f"• {r}")

    csv_buf = df_view.to_csv(index=False)
    st.download_button(
        ":material/download: Unduh Tabel ROM (CSV)",
        data=csv_buf,
        file_name="rom_assessment_table.csv",
        mime="text/csv",
        key=f"{key_prefix}_csv_dl",
    )


CAMERA_JOINTS = ("shoulder_flex", "shoulder_abduction", "elbow_flex", "hip_flex", "knee_flex")


def render_rom_assessment_tab(
    camera_source: Optional[CamSource],
    frame_rotation: int,
    target_fps: int,
    infer_interval_ms: int,
    stream_width: int,
) -> None:
    """Render tab 'ROM Assessment' berbasis JOINTS_25 dengan pemilih sendi, tabel, dan grafik ROM."""
    st.subheader("Asesmen Range of Motion (ROM Assessment — JOINTS_25)")
    st.caption(
        "Evaluasi rentang gerak aktif terhadap ambang klinis fisioterapi pada sendi yang dapat diukur kamera 2D "
        "(status `normal` vs `restricted`)."
    )

    default_subset = list(CAMERA_JOINTS)
    col_sel1, col_sel2 = st.columns([3, 1])
    with col_sel1:
        picked_joints = st.multiselect(
            "Pilih sendi dari JOINTS_25 untuk dievaluasi",
            options=list(CAMERA_JOINTS),
            default=default_subset,
            format_func=lambda j: f"{get_clinical_threshold(j).label} ({j})",
            key="rom_joints_multiselect",
        )
    with col_sel2:
        side_choice = st.segmented_control(
            "Sisi tubuh",
            ["Auto", "Left", "Right"],
            default="Auto",
            required=True,
            key="rom_side_choice",
        )

    active_joints: Tuple[str, ...] = tuple(picked_joints) if picked_joints else CAMERA_JOINTS
    side_arg = None if side_choice == "Auto" else side_choice.lower()

    rom_mode = st.segmented_control(
        "Sumber pengukuran ROM",
        ["Upload Video Gerakan", "Webcam Live ROM", "Kalkulator / Input ROM Klinis"],
        default="Upload Video Gerakan",
        required=True,
        key="rom_input_mode",
    )

    if rom_mode == "Upload Video Gerakan":
        vid = st.file_uploader(
            "Unggah video gerakan aktif pasien",
            type=["mp4", "mov", "avi"],
            key="rom_video_uploader",
        )
        if vid is not None:
            raw = vid.getvalue()
            f_hash, local_path = save_hashed_temp_file(raw, filename_hint=vid.name)
            with st.spinner("Menghitung ROM seluruh sendi pilihan..."):
                res = analyze_rom_video_cached(f_hash, local_path, active_joints, side=side_arg)
            st.session_state.rom_analysis = {"filename": vid.name, "result": res}

        active_rom = st.session_state.get("rom_analysis")
        if active_rom:
            res = active_rom["result"]
            if res.get("error"):
                st.error(res["error"], title="Gagal menganalisis video ROM")
            elif res.get("report"):
                _render_rom_report_view(res["report"], key_prefix="rom_vid")
        else:
            with st.expander("Lihat tabel referensi ambang batas klinis JOINTS_25", expanded=True):
                ref_rows = [
                    {
                        "Kode sendi": j,
                        "Nama klinis": get_clinical_threshold(j).label,
                        "Bidang gerak": get_clinical_threshold(j).plane,
                        "Ambang normal min (°)": get_clinical_threshold(j).min_normal_deg,
                        "ROM normal penuh (°)": get_clinical_threshold(j).normal_max_deg,
                        "Referensi": get_clinical_threshold(j).reference,
                    }
                    for j in active_joints
                ]
                st.dataframe(
                    pd.DataFrame(ref_rows),
                    hide_index=True,
                    key="rom_ref_table",
                    alt="Tabel referensi nilai ambang batas klinis dan ROM normal penuh untuk setiap sendi JOINTS_25",
                )

    elif rom_mode == "Webcam Live ROM":
        focus_joint = st.selectbox(
            "Pilih sendi fokus untuk highlight overlay kamera",
            options=list(active_joints),
            format_func=lambda j: f"{get_clinical_threshold(j).label} ({j})",
            key="rom_focus_joint",
        )
        with st.container(horizontal=True):
            if st.button(":material/play_arrow: Mulai Rekam ROM", key="rom_wc_start"):
                st.session_state.rom_wc_running = True
                st.session_state.rom_history = {j: [] for j in active_joints}
                st.session_state.rom_last_state = None
            if st.button(":material/stop: Hentikan Rekam ROM", key="rom_wc_stop"):
                st.session_state.rom_wc_running = False
            if st.button(":material/delete: Reset Data ROM", key="rom_wc_reset"):
                st.session_state.rom_wc_running = False
                st.session_state.rom_history = {}
                st.session_state.rom_last_state = None
                st.rerun()

        if st.session_state.rom_wc_running:
            cap = open_webcam(camera_source) if camera_source is not None else cv2.VideoCapture()
            if not cap.isOpened():
                st.error(
                    "Kamera tidak dapat dibuka. Periksa pengaturan perangkat kamera di sidebar.",
                    title="Kamera tidak tersedia",
                )
                st.session_state.rom_wc_running = False
            else:
                rom_analyzer = get_rom_analyzer()
                throttler = FrameThrottler(
                    target_fps=target_fps,
                    inference_interval_ms=infer_interval_ms,
                    ui_interval_ms=250.0,
                )
                img_ph = st.empty()
                stat_ph = st.empty()
                fc = 0
                empty_reads = 0
                max_frames = int(st.session_state.get("wc_max_frames", 0))
                hist_map: Dict[str, List[float]] = st.session_state.rom_history or {
                    j: [] for j in active_joints
                }
                for j in active_joints:
                    hist_map.setdefault(j, [])

                try:
                    while cap.isOpened() and st.session_state.rom_wc_running:
                        t0 = time.perf_counter()
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            if fc == 0 and empty_reads < 8:
                                empty_reads += 1
                                time.sleep(0.05)
                                continue
                            st.session_state.rom_wc_running = False
                            break
                        empty_reads = 0
                        fc += 1
                        vis_frame = resize_frame(rotate_frame(frame, frame_rotation), max_width=stream_width)
                        now_mono = time.monotonic()
                        if throttler.should_infer(now_mono):
                            with _ANALYZER_LOCKS["rom"]:
                                obs = rom_analyzer.analyze_frame(
                                    vis_frame,
                                    joints=active_joints,
                                    timestamp_ms=int(now_mono * 1000),
                                    side=side_arg,
                                )
                            if obs is not None:
                                for j_name, j_info in obs["joints"].items():
                                    hist_map.setdefault(j_name, []).append(float(j_info["angle"]))
                                    if len(hist_map[j_name]) > MAX_WC_HISTORY:
                                        del hist_map[j_name][:-MAX_WC_HISTORY]
                                foc = obs["joints"].get(focus_joint)
                                cur_ang = foc["angle"] if foc else 0.0
                                foc_series = hist_map.get(focus_joint, [cur_ang])
                                cur_rom = max(foc_series) - min(foc_series) if foc_series else 0.0
                                st.session_state.rom_last_state = {
                                    "detected": True,
                                    "landmarks": obs["landmarks"],
                                    "highlight_points": foc["points"] if foc else None,
                                    "hud_text": f"ROM {focus_joint} | Angle:{cur_ang:.1f}deg ROM:{cur_rom:.1f}deg",
                                }
                        cur_st = st.session_state.get("rom_last_state") or {}
                        draw_pose_skeleton(
                            vis_frame,
                            cur_st.get("landmarks"),
                            highlight_points=cur_st.get("highlight_points"),
                        )
                        draw_hud_overlay(
                            vis_frame,
                            cur_st.get("hud_text", "[ROM] Menunggu subjek terlihat..."),
                            detected=bool(cur_st.get("detected")),
                        )
                        img_ph.image(
                            vis_frame,
                            channels="BGR",
                            output_format="JPEG",
                            width="stretch",
                            alt="Streaming webcam asesmen ROM dengan highlight sendi fokus",
                        )
                        if throttler.should_update_ui(now_mono) and any(hist_map.values()):
                            rep_live = rom_analyzer.summarize_joint_history(
                                hist_map, joints=active_joints
                            )
                            with stat_ph.container():
                                st.caption(
                                    f"Frame: {fc} · Normal: {rep_live.normal_count} · "
                                    f"Restricted: {rep_live.restricted_count}"
                                )
                        if max_frames > 0 and fc >= max_frames:
                            st.session_state.rom_wc_running = False
                            break
                        throttler.pace_frame(t0)
                finally:
                    cap.release()
                st.session_state.rom_history = hist_map

        hist_saved = st.session_state.get("rom_history") or {}
        if any(hist_saved.values()) and not st.session_state.rom_wc_running:
            rep_done = get_rom_analyzer().summarize_joint_history(
                hist_saved,
                sides={j: (side_arg or "left") for j in active_joints},
                joints=active_joints,
            )
            _render_rom_report_view(asdict(rep_done), key_prefix="rom_wc")

    else:
        st.caption(
            "Masukkan hasil pengukuran ROM (mis. dari goniometer atau observasi klinis) untuk "
            "mengevaluasi status `normal` vs `restricted` dan membandingkannya pada grafik."
        )
        manual_results = []
        manual_table = []
        cols = st.columns(2)
        chosen_side_str = side_arg or "left"
        for idx, j in enumerate(active_joints):
            th = get_clinical_threshold(j)
            with cols[idx % 2]:
                val = st.slider(
                    f"{th.label} ({j}) [target ≥ {th.min_normal_deg:.0f}°]",
                    min_value=0.0,
                    max_value=float(max(190.0, th.normal_max_deg + 20.0)),
                    value=float(th.min_normal_deg),
                    step=1.0,
                    key=f"rom_manual_slider_{j}",
                )
            res_j = assess_joint_rom(j, val, side=chosen_side_str)
            manual_results.append(asdict(res_j))
            manual_table.append(
                {
                    "joint": res_j.joint,
                    "label": res_j.label,
                    "side": res_j.side,
                    "measured_rom_deg": res_j.measured_rom_deg,
                    "min_angle_deg": res_j.min_angle_deg,
                    "max_angle_deg": res_j.max_angle_deg,
                    "threshold_min_deg": res_j.threshold_min_deg,
                    "normal_max_deg": res_j.normal_max_deg,
                    "percent_of_normal": res_j.percent_of_normal,
                    "deficit_deg": res_j.deficit_deg,
                    "status": res_j.status,
                    "color": res_j.color,
                }
            )
        norm_c = sum(1 for r in manual_results if r["status"] == "normal")
        rest_c = sum(1 for r in manual_results if r["status"] == "restricted")
        recs_m = [r["recommendation"] for r in manual_results if r["status"] == "restricted"] or [
            "Seluruh sendi yang dievaluasi berada dalam batas klinis normal."
        ]
        manual_report = {
            "results": manual_results,
            "rom_table": manual_table,
            "normal_count": norm_c,
            "restricted_count": rest_c,
            "overall_status": "normal" if rest_c == 0 else "restricted",
            "recommendations": recs_m,
        }
        _render_rom_report_view(manual_report, key_prefix="rom_manual")


def render_gait_phases_tab() -> None:
    """Render tab 'Gait Phases' untuk visualisasi timeline fase gait dan simetri per fase."""
    st.subheader("Analisis Fase Gait & Simetri Per Fase (Gait Phases)")
    st.caption(
        "Deteksi sub-fase stance (`heel_strike`, `foot_flat`, `midstance`, `heel_off`) "
        "dan fase `swing` beserta indeks simetri kiri-kanan per fase."
    )

    gp_vid = st.file_uploader(
        "Unggah video berjalan untuk analisis detail fase gait",
        type=["mp4", "mov", "avi"],
        key="gp_video_uploader",
    )
    if gp_vid is not None:
        raw = gp_vid.getvalue()
        f_hash, local_path = save_hashed_temp_file(raw, filename_hint=gp_vid.name)
        with st.spinner("Mendeteksi fase gait per frame..."):
            st.session_state.gp_analysis = {
                "filename": gp_vid.name,
                "result": analyze_gait_phases_cached(f_hash, local_path),
            }

    active_gp = st.session_state.get("gp_analysis")
    if active_gp and active_gp["result"].get("error"):
        st.error(active_gp["result"]["error"], title="Gagal mendeteksi fase gait")
        return

    phase_table: List[dict] = []
    timeline: List[dict] = []
    phase_sym: Dict[str, float] = {}
    recs: List[str] = []

    if active_gp and active_gp["result"].get("summary"):
        res = active_gp["result"]
        phase_table = res["phase_table"]
        timeline = res["timeline"]
        phase_sym = res["summary"].get("phase_symmetry") or {}
        recs = res["summary"].get("recommendations") or []
    else:
        # Fallback: tampilkan data fase dari sesi Gait di tab utama bila sudah tersedia
        last_up = st.session_state.get("last_analysis")
        if last_up and (last_up.get("result") or {}).get("type") == "gait":
            gdata = last_up["result"].get("data") or {}
            phase_sym = gdata.get("phase_symmetry") or {}
            timeline = gdata.get("phase_timeline") or []
            durs = gdata.get("phase_durations_s") or {}
            props = gdata.get("phase_proportions") or {}
            if durs or phase_sym:
                phase_table = [
                    {
                        "phase": ph,
                        "label": PHASE_LABELS_ID.get(ph, ph),
                        "duration_s": durs.get(ph, 0.0),
                        "stance_share": props.get(ph, 0.0),
                        "symmetry": phase_sym.get(ph, 1.0),
                    }
                    for ph in GAIT_PHASES
                ]
            recs = gdata.get("recommendations") or []

    if not phase_table and not timeline:
        st.info(
            "Unggah video berjalan pada form di atas (atau jalankan analisis video Gait di tab utama) "
            "untuk menampilkan timeline `heel_strike`, `foot_flat`, `midstance`, dan `heel_off`.",
            title="Belum ada data siklus gait",
        )
        return

    if phase_sym:
        cols = st.columns(4)
        for idx, ph in enumerate(GAIT_PHASES):
            sym_val = phase_sym.get(ph)
            cols[idx].metric(
                PHASE_LABELS_ID.get(ph, ph).split("(")[0].strip(),
                f"{sym_val:.2f}" if sym_val is not None else "N/A",
                delta="Simetris" if (sym_val is None or sym_val >= 0.8) else "Asimetri (<0.80)",
                delta_color="normal" if (sym_val is None or sym_val >= 0.8) else "inverse",
            )

    if phase_table:
        st.dataframe(
            pd.DataFrame(phase_table),
            hide_index=True,
            key="gp_phase_df",
            alt="Tabel durasi dan indeks simetri kiri-kanan untuk setiap fase gait",
        )

    if timeline:
        phase_to_num = {
            "swing": 0,
            "heel_off": 1,
            "midstance": 2,
            "foot_flat": 3,
            "heel_strike": 4,
        }
        tl_df = pd.DataFrame(timeline).copy()
        if "left" in tl_df.columns and "right" in tl_df.columns:
            tl_df["time_label"] = tl_df["time_s"].astype(str)
            tl_df["left_code"] = tl_df["left"].map(phase_to_num).fillna(0).astype(int)
            tl_df["right_code"] = tl_df["right"].map(phase_to_num).fillna(0).astype(int)
            st.echarts_chart(
                {
                    "legend": {},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": tl_df[["time_label", "left_code", "right_code"]].reset_index(drop=True)},
                    "xAxis": {"type": "category", "name": "Waktu (s)"},
                    "yAxis": {
                        "type": "value",
                        "min": 0,
                        "max": 4,
                        "interval": 1,
                        "name": "Kode Fase (0=Swing .. 4=Heel Strike)",
                    },
                    "series": [
                        {
                            "type": "line",
                            "step": "end",
                            "name": "Tungkai Kiri",
                            "encode": {"x": "time_label", "y": "left_code"},
                        },
                        {
                            "type": "line",
                            "step": "end",
                            "name": "Tungkai Kanan",
                            "encode": {"x": "time_label", "y": "right_code"},
                        },
                    ],
                },
                height=280,
                key="gp_timeline_echarts",
                alt="Timeline transisi fase gait tungkai kiri dan kanan dari heel strike hingga swing",
            )

    if recs:
        st.markdown("**Catatan klinis fase gait:**")
        for r in recs:
            st.write(f"• {r}")


def _render_primary_analysis_tab(
    camera_source: Optional[CamSource],
    frame_rotation: int,
    target_fps: int,
    infer_interval_ms: int,
    stream_width: int,
    use_llm: bool,
) -> None:
    """Render alur utama Posture, Movement, dan Gait (Upload, Google Drive, dan Webcam Live)."""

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
            joints = list(MovementAnalyzer.JOINT_MAP.keys())
            default_idx = joints.index(st.session_state.wc_joint) if st.session_state.wc_joint in joints else 0
            st.session_state.wc_joint = st.selectbox(
                "Pilih Joint",
                joints,
                index=default_idx,
            )
            # P0-2: Kunci sisi L/R per klip
            st.session_state.wc_side = st.selectbox(
                "Sisi (opsional - biarkan 'Auto' untuk deteksi otomatis)",
                ["Auto", "Left", "Right"],
                index=0,
            )
            st.caption("Posisikan sendi terlihat jelas dari samping atau depan.")
        elif wc_mode == "Gait":
            st.session_state.wc_scale = st.number_input(
                "Pixel Scale (cm/pixel)",
                min_value=0.01,
                max_value=10.0,
                value=st.session_state.wc_scale,
                step=0.01,
            )
            st.caption("Side view: pastikan kamera sejajar tegak lurus dengan jalur jalan.")
        else:
            st.caption("Berdiri 2–3 m dari kamera, seluruh tubuh terlihat dalam frame.")

        joint = st.session_state.wc_joint
        scale = st.session_state.wc_scale
        side = st.session_state.get("wc_side", "Auto")
        side_param = None if side == "Auto" else side.lower()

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
                    frame = rotate_frame(frame, frame_rotation)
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
                    state["frame_preview"] = vis_frame.copy()
                    st.image(
                        vis_frame,
                        channels="BGR",
                        output_format="JPEG",
                        width="stretch",
                        alt="Hasil tangkapan kamera browser dengan overlay kerangka tubuh",
                    )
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
                cap = open_webcam(camera_source) if camera_source is not None else cv2.VideoCapture()
                if not cap.isOpened():
                    st.error(
                        "Webcam tidak dapat dibuka (kamera lokal / iPhone). Cek System Settings → Privacy & Security → Camera, "
                        "pastikan iPhone/stream URL aktif, atau pakai 'Browser Snapshot Camera' di atas."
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
                    empty_reads = 0
                    max_frames = int(st.session_state.get("wc_max_frames", 0))

                    try:
                        while cap.isOpened() and st.session_state.wc_running:
                            loop_start = time.perf_counter()
                            ret, frame = cap.read()
                            if not ret or frame is None:
                                # Allow brief warmup while Continuity Camera / RTSP stream initializes
                                if fc == 0 and empty_reads < 8:
                                    empty_reads += 1
                                    time.sleep(0.05)
                                    continue
                                st.session_state.wc_running = False
                                break
                            empty_reads = 0
                            fc += 1
                            frame = rotate_frame(frame, frame_rotation)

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
                            # Simpan frame overlay terakhir untuk ditampilkan setelah Stop
                            state["frame_preview"] = vis_frame.copy()

                            img_ph.image(
                                vis_frame,
                                channels="BGR",
                                output_format="JPEG",
                                width="stretch",
                                alt="Streaming webcam live dengan overlay analisis biomekanik",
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
            last_state = st.session_state.get("wc_last_state") or {}
            summary = last_state.get("summary")
            wc_mode = st.session_state.wc_mode

            # ── Tampilkan frame terakhir dengan overlay (skeleton + trunk + plumb) ──
            if last_state.get("frame_preview") is not None:
                st.markdown("**Frame terakhir (overlay):**")
                st.image(
                    last_state["frame_preview"],
                    channels="BGR",
                    width="stretch",
                    alt="Frame terakhir sesi webcam dengan garis referensi postur dan sendi",
                )

            # ── Ringkasan metrik ──
            st.success(f"✅ {len(st.session_state.wc_results)} frame terproses — {wc_mode}")
            if summary:
                metric_cols = st.columns(4)
                if wc_mode == "Posture":
                    # Cek apakah hip terdeteksi di frame terakhir
                    lm = last_state.get("landmarks") or []
                    pelvis_ok = False
                    if lm and hasattr(lm[0], "name"):
                        hip_l = next((l for l in lm if getattr(l, "name", "") == "left_hip"), None)
                        hip_r = next((l for l in lm if getattr(l, "name", "") == "right_hip"), None)
                        pelvis_ok = (
                            hip_l is not None and hip_r is not None
                            and getattr(hip_l, "visibility", 0) > 0.5
                            and getattr(hip_r, "visibility", 0) > 0.5
                        )

                    metric_cols[0].metric("Shoulder Tilt", fmt_val(summary.get('shoulder_tilt_deg'), "°"))
                    metric_cols[1].metric("Head Tilt", fmt_val(summary.get('head_tilt_deg'), "°"))
                    if pelvis_ok:
                        metric_cols[2].metric("Pelvic Tilt", fmt_val(summary.get('pelvic_tilt_deg'), "°"))
                    else:
                        metric_cols[2].metric("Pelvic Tilt", "N/A")
                        st.warning("Hip tidak terdeteksi — pastikan pinggul terlihat penuh di frame. "
                                   "Nilai pelvic tilt hanya valid jika kedua hip visible.")
                    metric_cols[3].metric("Asymmetry", f"{summary.get('asymmetry_score', 0):.2f}")
                    st.caption(f"Spinal alignment: {summary.get('spinal_alignment', 'N/A')}")
                    if pelvis_ok:
                        st.caption(
                            f"ℹ️ Pelvic tilt {fmt_val(summary.get('pelvic_tilt_deg'), '°')} = sudut garis "
                            f"hip-kiri ↔ hip-kanan terhadap horizontal. "
                            f">5° asimetri; >10° perlu evaluasi klinis."
                        )
                elif wc_mode == "Movement":
                    metric_cols[0].metric("Joint", str(summary.get('joint', '-')))
                    metric_cols[1].metric("ROM", f"{summary.get('range_of_motion', 0):.1f}°")
                    metric_cols[2].metric("Reps", str(summary.get('rep_count', 0)))
                    metric_cols[3].metric("Avg Angle", f"{summary.get('avg_angle', 0):.1f}°")
                elif wc_mode == "Gait":
                    metric_cols[0].metric("Cadence", fmt_val(summary.get('cadence_steps_per_min'), 'spm', 0))
                    metric_cols[1].metric("Stride", fmt_val(summary.get('stride_length_cm'), 'cm', 0))
                    metric_cols[2].metric("Velocity", fmt_val(summary.get('velocity_cm_per_s'), 'cm/s', 0))
                    metric_cols[3].metric("Symmetry", f"{summary.get('step_symmetry_ratio', 1.0):.2f}")
                    if "knee_flexion_deg" in summary:
                        st.caption(f"Knee flex: {summary.get('knee_flexion_deg', 0):.0f}° | Hip flex: {summary.get('hip_flexion_deg', 0):.0f}°")

                # ── Chart (line chart dari history) ──
                if len(st.session_state.wc_results) >= 2:
                    if wc_mode == "Posture":
                        st.caption("Postur per frame (°)")
                        st.line_chart(
                            st.session_state.wc_results,
                            height=200,
                            alt="Tren sudut kemiringan postur tubuh per frame selama sesi webcam",
                        )
                    elif wc_mode == "Gait":
                        gait_samples = [e for e in st.session_state.wc_results if "stride_est_cm" in e]
                        if gait_samples:
                            st.caption("Gait per sample (cm)")
                            st.line_chart(
                                gait_samples,
                                height=200,
                                alt="Tren estimasi panjang langkah dan kinematika gait per sampel",
                            )
                    elif wc_mode == "Movement":
                        mov_angles = [e for e in st.session_state.wc_results if "angle" in e]
                        if mov_angles:
                            st.caption(f"{summary.get('joint','joint')} angle per frame (°)")
                            st.line_chart(
                                mov_angles,
                                height=200,
                                alt="Tren perubahan sudut sendi per frame selama sesi latihan",
                            )

                # ── Rekomendasi ──
                if summary.get("recommendations"):
                    st.markdown("**Rekomendasi:**")
                    for rec in summary["recommendations"]:
                        st.write(f"• {rec}")

            # ── CSV download ──
            wc_type = st.session_state.wc_mode.lower()
            wc_csv = analysis_to_csv(
                wc_type,
                summary or {},
                history=st.session_state.wc_results,
            )
            st.download_button(
                "📊 Download CSV",
                data=wc_csv,
                file_name=f"webcam_{wc_type}.csv",
                mime="text/csv",
                key="wc_csv_dl_btn",
            )

            if st.button("🗑️ Clear Results"):
                st.session_state.wc_results = []
                st.session_state.wc_last_state = None
                st.rerun()

            # ── Form identitas + Goniometer + ICF + Generate Report ──
            if summary:
                render_ai_report_section(
                    st.session_state.wc_mode.lower(),
                    summary,
                    use_llm=use_llm,
                    key_prefix="wc",
                )
            else:
                st.warning("⚠️ Belum ada deteksi tubuh. Pastikan pasien terlihat penuh di kamera, lalu klik **▶️ Start** lagi.")
        elif not st.session_state.wc_running:
            st.info("📌 **Cara pakai Webcam:** Klik **▶️ Start** → pasien berpose/bergerak → klik **⏹️ Stop** → hasil + form report muncul otomatis di sini.")

    # ─── Upload / GDrive ───
    elif source in ("📁 Upload File", "☁️ Google Drive URL"):
        st.info(
            "📌 **Cara pakai Upload:** Pilih file (foto .jpg/.png atau video .mp4/.mov) "
            "→ analisa jalan **otomatis** → hasil + form identitas + tombol Generate Report muncul di bawah. "
            "Tidak perlu klik tombol apa-apa setelah upload."
        )
        with st.expander("Parameter Analisis Video (Opsional)", expanded=False):
            col_j, col_s = st.columns(2)
            with col_j:
                upload_joint = st.selectbox(
                    "Joint (untuk video Movement < 15s)",
                    list(MovementAnalyzer.JOINT_MAP.keys()),
                    index=0,
                )
            with col_s:
                # P2-1: pilihan kalibrasi pixel scale
                upload_scale_mode = st.radio(
                    "Kalibrasi Pixel Scale (Gait)",
                    ["Manual", "Auto-Calibrate"],
                    horizontal=True,
                    key="upload_scale_mode",
                )
                if upload_scale_mode == "Manual":
                    upload_scale = st.number_input(
                        "Pixel Scale cm/px",
                        min_value=0.01,
                        max_value=10.0,
                        value=None,
                        step=0.01,
                    )
                    upload_leg_cm = None
                    st.caption(
                        "💡 Kalibrasi: ukur objek diketahui di video (mis. penggaris 100 cm), "
                        "hitung berapa pixel, lalu cm/pixel = panjang_cm / panjang_px."
                    )
                else:
                    upload_leg_cm = st.number_input(
                        "Panjang tungkai cm (hip→ankle)",
                        min_value=30.0,
                        max_value=90.0,
                        value=None,
                        step=1.0,
                        key="upload_leg_cm",
                    )
                    st.caption(
                        "Auto-calibrate: ukur hip→ankle dari video, lalu cm/px = "
                        f"tungkai_cm / tungkai_px. Ukur per pasien; kosong = jarak dan kecepatan tidak dihitung."
                    )
                    upload_scale = None  # sinyal: gunakan auto-calibrate
            # P0-2: Sisi L/R per klip
            upload_side = st.selectbox(
                "Sisi (opsional - biarkan 'Auto' untuk deteksi otomatis)",
                ["Auto", "Left", "Right"],
                index=0,
                key="upload_side",
            )
            upload_side_param = None if upload_side == "Auto" else upload_side.lower()
            # P1-1: Mode override manual
            upload_mode = st.selectbox(
                "Mode Analisis (biarkan 'Auto' untuk deteksi otomatis)",
                ["Auto", "Posture", "Movement", "Gait"],
                index=0,
                key="upload_mode",
            )
            st.caption(
                "Auto: foto → Posture, video < 15s → Movement, video ≥ 15s → Gait\n"
                "Manual: paksa mode tertentu (mis. video pendek tapi mau Gait)"
            )

        if source == "📁 Upload File":
            uploaded = st.file_uploader(
                "Upload foto atau video",
                type=["jpg", "jpeg", "png", "mp4", "mov", "avi"],
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                file_hash, local_path = save_hashed_temp_file(raw_bytes, filename_hint=uploaded.name)
                auto_cal = upload_scale is None
                cache_key = f"{file_hash}:{upload_joint}:{upload_scale}:{upload_side}:{upload_mode}:{auto_cal}:{upload_leg_cm}"
                prev = st.session_state.get("last_analysis")
                if not prev or prev.get("cache_key") != cache_key:
                    with st.spinner("Mendeteksi tipe & menganalisis..."):
                        res = detect_and_analyze(
                            local_path,
                            joint=upload_joint,
                            pixel_scale=upload_scale,
                            side=upload_side_param,
                            file_hash=file_hash,
                            mode=upload_mode,
                            leg_length_cm=upload_leg_cm if auto_cal else None,
                            auto_calibrate=auto_cal,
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
                    auto_cal = upload_scale is None
                    with st.spinner("Mendeteksi tipe & menganalisis..."):
                        res = detect_and_analyze(
                            local_path,
                            joint=upload_joint,
                            pixel_scale=upload_scale,
                            side=upload_side_param,
                            mode=upload_mode,
                            leg_length_cm=upload_leg_cm if auto_cal else None,
                            auto_calibrate=auto_cal,
                        )
                    st.session_state.last_analysis = {
                        "cache_key": f"gdrive:{gurl}:{upload_joint}:{upload_scale}:{upload_side}:{upload_mode}:{auto_cal}:{upload_leg_cm}",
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
                if res.get("preview_jpeg"):
                    st.image(
                        res["preview_jpeg"],
                        caption="Visualisasi Postur & Plumb Line",
                        width="stretch",
                        alt="Visualisasi kerangka postur dan garis referensi gravitasi pada gambar unggahan",
                    )
                d = res["data"]
                display_data = {
                    k: v for k, v in d.items() if k not in {"joint_angles", "phase_timeline"}
                }
                st.json(display_data, expanded=False)
                if "joint_angles" in d and d["joint_angles"]:
                    st.line_chart(
                        d["joint_angles"],
                        height=180,
                        alt="Kurva perubahan sudut sendi sepanjang durasi video yang diunggah",
                    )
                st.markdown("**Rekomendasi:**")
                for r in d.get("recommendations", []):
                    st.write(f"• {r}")

                csv_data = analysis_to_csv(res["type"], d)
                base_name = os.path.splitext(os.path.basename(active["filename"]))[0] or "analysis"
                st.download_button(
                    "📊 Download CSV",
                    data=csv_data,
                    file_name=f"{base_name}_{res['type']}.csv",
                    mime="text/csv",
                    key="upload_csv_dl_btn",
                )

                render_ai_report_section(
                    res["type"],
                    d,
                    use_llm=use_llm,
                    key_prefix="upload",
                )


# ─── Main Streamlit UI ───
def render_dashboard() -> None:
    st.set_page_config(page_title="AI'm Physio", page_icon="🏥", layout="wide")
    _init_session_state()

    st.title("🏥 AI'm Physio")
    st.markdown(
        "Auto-detect: upload foto/video, Google Drive, atau Webcam Live → analisis biomekanika → AI Report"
    )

    # Sidebar performance & camera controls
    with st.sidebar:
        st.header("⚙️ Performa & Pengaturan")
        cam_kind = st.radio(
            "Sumber kamera",
            ["Kamera lokal / iPhone (Continuity)", "iPhone via Stream URL"],
            help="Lihat docs/IPHONE_CAMERA_GUIDE.md untuk panduan setup iPhone.",
        )
        camera_source: Optional[CamSource] = 0
        if cam_kind.startswith("Kamera lokal"):
            camera_source = st.selectbox("Kamera (Device Index)", [0, 1, 2, 3, 4], index=0)
            if st.button("🔍 Scan kamera (termasuk iPhone)"):
                with st.spinner("Memindai kamera..."):
                    st.session_state.cam_scan = probe_cameras()
            for cam in st.session_state.get("cam_scan", []):
                st.image(
                    cam["thumb"],
                    channels="BGR",
                    caption=f"Index {cam['index']} · {cam['size']}",
                    alt=f"Pratinjau kamera lokal indeks {cam['index']} beresolusi {cam['size']}",
                )
            if "cam_scan" in st.session_state and not st.session_state.cam_scan:
                st.warning("Tidak ada kamera terdeteksi. Cek izin Camera untuk Terminal.")
        else:
            stream_url_raw = st.text_input(
                "Stream URL",
                placeholder="rtsp://192.168.1.20:8554/live  atau  http://192.168.1.20:8080/video",
            )
            camera_source = validate_stream_url(stream_url_raw)
            if stream_url_raw and camera_source is None:
                st.error("URL harus diawali rtsp://, http://, atau https://")
        frame_rotation = st.selectbox("Rotasi frame (°)", [0, 90, 180, 270], index=0)
        target_fps = st.slider("Target Stream FPS (Throttling)", 5, 30, 15)
        infer_interval_ms = st.slider("Interval Inferensi MediaPipe (ms)", 80, 500, 150, step=10)
        stream_width = st.select_slider("Resolusi Stream (lebar px)", options=[480, 640, 960], value=640)
        use_llm = st.toggle("Gunakan Local LLM (Ollama llama3)", value=True)
        if st.button("🧹 Bersihkan Cache"):
            st.cache_data.clear()
            st.toast("Cache data dibersihkan.")

    tab_main, tab_sitting, tab_rom, tab_gait_phases, tab_edu = st.tabs(
        ["Posture, Movement & Gait", "Sitting Posture", "ROM Assessment", "Gait Phases", "Diagram Edukasi"]
    )
    with tab_main:
        _render_primary_analysis_tab(
            camera_source=camera_source,
            frame_rotation=frame_rotation,
            target_fps=target_fps,
            infer_interval_ms=infer_interval_ms,
            stream_width=stream_width,
            use_llm=use_llm,
        )
    with tab_sitting:
        render_sitting_posture_tab(
            camera_source=camera_source,
            frame_rotation=frame_rotation,
            target_fps=target_fps,
            infer_interval_ms=infer_interval_ms,
            stream_width=stream_width,
            use_llm=use_llm,
        )
    with tab_rom:
        render_rom_assessment_tab(
            camera_source=camera_source,
            frame_rotation=frame_rotation,
            target_fps=target_fps,
            infer_interval_ms=infer_interval_ms,
            stream_width=stream_width,
        )
    with tab_gait_phases:
        render_gait_phases_tab()
    with tab_edu:
        render_edu_diagram_tab()


# ─── Tab: Diagram Edukasi ─────────────────────────────────────────────────────
def render_edu_diagram_tab() -> None:
    st.header("📐 Diagram Edukasi AI")
    st.markdown(
        "Generate diagram neuro/anatomi dari deskripsi 6 field — "
        "untuk menjelaskan kondisi & penanganan ke pasien."
    )

    # Preset selector
    preset_names = [p["title"] for p in EDU_PRESETS] + ["— Kosong (custom) —"]
    preset_choice = st.selectbox("Pilih template", preset_names, index=0)

    if preset_choice != "— Kosong (custom) —":
        init_fields = EDU_PRESETS[preset_names.index(preset_choice)]["fields"]
    else:
        init_fields = {f["key"]: "" for f in EDU_FIELDS}

    # 6-field form
    st.subheader("Formulir 6 Field")
    c1, c2 = st.columns(2)
    fvals: Dict[str, str] = {}
    for i, f in enumerate(EDU_FIELDS):
        with c1 if i % 2 == 0 else c2:
            fvals[f["key"]] = st.text_input(
                f["label"],
                value=init_fields.get(f["key"], ""),
                placeholder=f["placeholder"],
                key=f"edu_{f['key']}",
            )

    prompt_preview = edu_build_prompt(fvals)
    with st.expander("🔍 Preview prompt"):
        st.code(prompt_preview, language="text")

    st.markdown("---")
    st.markdown(EDU_SAFETY)

    col_a, col_b = st.columns([1, 2])
    with col_a:
        size_choice = st.selectbox("Resolusi", ["1024x1024", "1024x768", "768x1024", "512x512"], index=0)
        model_choice = st.text_input(
            "Model",
            value=NINEROUTER_IMAGE_MODEL,
            help="Override model gambar. Default: openrouter/google/gemini-3.1-flash-image",
        )
        gen_btn = st.button("⚡ Generate Diagram", type="primary")

    if gen_btn:
        with st.spinner(f"Generating diagram via {model_choice}..."):
            res = edu_generate_diagram(fvals, model=model_choice, size=size_choice)
        if res["ok"] and res["image_bytes"]:
            import io
            buf = io.BytesIO(res["image_bytes"])
            st.image(buf, caption=f"Model: {res['model']}", use_container_width=True)
            st.download_button(
                "⬇️ Unduh PNG",
                data=res["image_bytes"],
                file_name=f"diagram_{res['model'].split('/')[-1]}.png",
                mime="image/png",
            )
            st.success(f"✅ Generated ({len(res['image_bytes'])} bytes)")
        else:
            st.error(f"❌ Gagal: {res['error']}")
            st.info(f"Model: `{res['model']}`")


if __name__ == "__main__":
    render_dashboard()
