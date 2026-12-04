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
import requests
import streamlit as st

from src.analysis.gait import GaitAnalyzer
from src.analysis.movement import MovementAnalyzer
from src.analysis.posture import PostureAnalyzer, compute_trunk_curve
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


SKELETON_COLOR = (80, 220, 100)   # BGR green, drawn thin
TRUNK_COLOR = (0, 215, 255)       # BGR yellow, dynamic trunk midline
PLUMB_COLOR = (255, 255, 255)     # white gravity reference, always drawn on a dark halo
HALO_COLOR = (0, 0, 0)


def _put_label(
    img: np.ndarray, text: str, org: Tuple[int, int], color: Tuple[int, int, int],
    scale: float = 0.5, thickness: int = 1,
) -> None:
    """Text with a dark outline so it stays readable on any background.
    ASCII only: OpenCV Hershey fonts render '°' as '?'.
    """
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, HALO_COLOR,
                thickness + 2, cv2.LINE_AA)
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
        top_y = int(min(trunk["head"][1], trunk["neck"][1]))
        plumb_top = max(0, top_y - 12)
        plumb_bot = min(h - 1, int(py) + 12)

        # 1) Dynamic trunk midline: bends with head / shoulder / pelvis positions.
        curve = np.array(trunk["curve"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame_bgr, [curve], False, HALO_COLOR, line_w + 2, cv2.LINE_AA)
        cv2.polylines(frame_bgr, [curve], False, TRUNK_COLOR, line_w + 1, cv2.LINE_AA)
        _put_label(
            frame_bgr, f"Trunk {trunk['lean_deg']:+.1f}deg",
            (int(trunk["head"][0]) + 10, max(top_y - 8, 14)), TRUNK_COLOR, scale=font,
        )

        # 2) Gravity reference drawn ON TOP of the curve (a straight body would otherwise hide it):
        #    truly vertical, anchored at the pelvis, dashed + dark halo => visible on any background.
        _draw_dashed_line(
            frame_bgr, (int(px), plumb_bot), (int(px), plumb_top),
            PLUMB_COLOR, thickness=max(1, line_w), halo=True,
        )
        cv2.circle(frame_bgr, (int(px), int(py)), dot_r + 1, HALO_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, (int(px), int(py)), max(2, dot_r - 1), PLUMB_COLOR, -1, cv2.LINE_AA)
        _put_label(frame_bgr, "Ref", (int(px) + 6, plumb_bot), PLUMB_COLOR, scale=font * 0.85)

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
    local_path: str, 
    joint: str = "knee", 
    pixel_scale: float = 0.5, 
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
    pixel_scale: Optional[float] = 0.5, 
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
    pixel_scale: Optional[float] = 0.5,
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
            m1.metric("Stride Length", f"{summary['stride_length_cm']:.1f} cm")
            m2.metric("Cadence", f"{summary['cadence_steps_per_min']:.1f} spm")
            m3.metric("Velocity", f"{summary['velocity_cm_per_s']:.1f} cm/s")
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
    # P3: Form identitas pasien
    st.subheader("👤 Identitas Pasien")
    col1, col2, col3 = st.columns(3)
    with col1:
        patient_name = st.text_input("Nama", "Fahmi", key=f"{key_prefix}_pat_name")
        age = st.number_input("Usia", min_value=0, max_value=120, value=30, key=f"{key_prefix}_pat_age")
        gender = st.selectbox("Gender", ["Laki-laki", "Perempuan", "Lainnya"], key=f"{key_prefix}_pat_gender")
    with col2:
        height_cm = st.number_input("Tinggi (cm)", min_value=0.0, max_value=250.0, value=None, key=f"{key_prefix}_pat_height")
        weight_kg = st.number_input("Berat (kg)", min_value=0.0, max_value=300.0, value=None, key=f"{key_prefix}_pat_weight")
        pain_vas = st.slider("Nyeri VAS (0-10)", 0, 10, 0, key=f"{key_prefix}_pat_vas")
    with col3:
        diagnosis = st.text_input("Keluhan / Diagnosis", "", key=f"{key_prefix}_pat_dx")
        comorbid = st.text_input("Comorbiditas", "", key=f"{key_prefix}_pat_comorbid")
        pain_loc = st.text_input("Lokasi Nyeri", "", key=f"{key_prefix}_pat_loc")

    # P3: Goniometer input manual
    from src.goniometer import GoniometerSession, cross_check, goni_report_lines, ROM_NORMAL
    with st.expander("📐 Goniometer Statis (Input Manual)", expanded=False):
        goni_session = GoniometerSession()
        goni_joints = list(ROM_NORMAL.keys())
        goni_added = st.session_state.get(f"{key_prefix}_goni", [])
        for jn in goni_joints:
            c1, c2, c3, c4 = st.columns([1.5, 1.5, 1, 1])
            with c1:
                mov_opts = list(ROM_NORMAL[jn].keys())
                goni_mov = st.selectbox(f"Gerak {jn}", mov_opts, key=f"{key_prefix}_g_m_{jn}")
            with c2:
                goni_deg = st.number_input(
                    f"{jn} {goni_mov} (°)",
                    min_value=0.0, max_value=360.0, value=0.0,
                    step=1.0, key=f"{key_prefix}_g_d_{jn}_{goni_mov}",
                )
            with c3:
                goni_side = st.selectbox(f"Sisi {jn}", ["Unilateral", "Kiri", "Kanan"], key=f"{key_prefix}_g_s_{jn}")
            with c4:
                if st.button(f"+ Tambah {jn}", key=f"{key_prefix}_g_add_{jn}"):
                    goni_added.append({
                        "joint": jn, "movement": goni_mov,
                        "measured_deg": float(goni_deg),
                        "side": goni_side.lower(),
                    })
                    st.session_state[f"{key_prefix}_goni"] = goni_added
        if goni_added:
            st.write("**Entri goniometer:**")
            for g in goni_added:
                st.write(f"• {g['joint']} {g['movement']} ({g['side']}): {g['measured_deg']}°")
            # Cross-check vs AI
            if report_type == "movement":
                ai_rom = data.get("range_of_motion", 0)
                ai_joint = data.get("joint", "knee")
                goni_for_joint = next((g for g in goni_added if g["joint"] == ai_joint), None)
                if goni_for_joint:
                    cc = cross_check(ai_rom, goni_for_joint["measured_deg"], joint=ai_joint)
                    icon = "✅" if cc["valid"] else "⚠️"
                    st.write(
                        f"{icon} **Cross-check {ai_joint}:** AI={cc['ai_deg']}°  Goni={cc['goni_deg']}°  "
                        f"Selisih={cc['diff_deg']}° ({cc['diff_pct']}%)"
                    )
                    if cc["note"]:
                        st.caption(cc["note"])
            elif report_type == "gait":
                # Gait: periksa hip flexion & knee flexion dari data
                for jn in ["knee", "hip"]:
                    ai_val = data.get(f"{jn}_flexion_deg", 0)
                    g = next((x for x in goni_added if x["joint"] == jn and x["movement"] == "flexion"), None)
                    if ai_val > 0 and g:
                        cc = cross_check(float(ai_val), g["measured_deg"], joint=jn)
                        icon = "✅" if cc["valid"] else "⚠️"
                        st.write(
                            f"{icon} **Cross-check {jn} flexion (gait):** AI={cc['ai_deg']}°  Goni={cc['goni_deg']}°  "
                            f"Selisih={cc['diff_deg']}°"
                        )
        else:
            st.caption("Belum ada entri. Tambahkan pengukuran goniometer di atas.")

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
        st.success("✅ ICF: Semua metrik dalam rentang normal")

    # Generate
    from src.patient import PatientIdentity
    patient_obj = PatientIdentity(
        name=patient_name or "Tanpa Nama",
        age=int(age),
        gender="male" if gender == "Laki-laki" else ("female" if gender == "Perempuan" else "other"),
        height_cm=float(height_cm) if height_cm else None,
        weight_kg=float(weight_kg) if weight_kg else None,
        diagnosis=diagnosis,
        comorbidities=comorbid,
        pain_vas=int(pain_vas),
        pain_location=pain_loc,
    )
    btn_label = "🤖 Generate AI Report (llama3 / Template)"
    if st.button(btn_label, key=f"{key_prefix}_gen_btn"):
        payload = {k: v for k, v in data.items() if k not in {"raw_landmarks", "joint_angles"}}
        with st.spinner("Menyusun laporan fisioterapi..."):
            text = generate_report_cached(
                report_type,
                patient_name,
                json.dumps(payload, sort_keys=True, default=str),
                use_llm=use_llm,
                patient=patient_obj,
                goni_entries=st.session_state.get(f"{key_prefix}_goni", []),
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


# ─── Main Streamlit UI ───
def render_dashboard() -> None:
    st.set_page_config(page_title="AI'm Physio", page_icon="🏥", layout="wide")
    _init_session_state()

    st.title("🏥 AI'm Physio")
    st.markdown("Auto-detect: upload foto/video, Google Drive, atau Webcam Live → analisis biomekanika → AI Report")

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
                st.image(cam["thumb"], channels="BGR", caption=f"Index {cam['index']} · {cam['size']}")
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
                value=float(st.session_state.wc_scale),
                step=0.01,
            )
            st.caption("Side view: pastikan kamera sejajar tegak lurus dengan jalur jalan.")
        else:
            st.caption("Berdiri 2–3 m dari kamera, seluruh tubuh terlihat dalam frame.")

        joint = st.session_state.wc_joint
        scale = float(st.session_state.wc_scale)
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
            last_state = st.session_state.get("wc_last_state") or {}
            summary = last_state.get("summary")
            wc_mode = st.session_state.wc_mode

            # ── Ringkasan metrik ──
            st.success(f"✅ {len(st.session_state.wc_results)} frame terproses — {wc_mode}")
            if summary:
                metric_cols = st.columns(4)
                if wc_mode == "Posture":
                    metric_cols[0].metric("Shoulder Tilt", f"{summary.get('shoulder_tilt_deg', 0):.1f}°")
                    metric_cols[1].metric("Head Tilt", f"{summary.get('head_tilt_deg', 0):.1f}°")
                    metric_cols[2].metric("Pelvic Tilt", f"{summary.get('pelvic_tilt_deg', 0):.1f}°")
                    metric_cols[3].metric("Asymmetry", f"{summary.get('asymmetry_score', 0):.2f}")
                    st.caption(f"Spinal alignment: {summary.get('spinal_alignment', 'N/A')}")
                elif wc_mode == "Movement":
                    metric_cols[0].metric("Joint", str(summary.get('joint', '-')))
                    metric_cols[1].metric("ROM", f"{summary.get('range_of_motion', 0):.1f}°")
                    metric_cols[2].metric("Reps", str(summary.get('rep_count', 0)))
                    metric_cols[3].metric("Avg Angle", f"{summary.get('avg_angle', 0):.1f}°")
                elif wc_mode == "Gait":
                    metric_cols[0].metric("Cadence", f"{summary.get('cadence_steps_per_min', 0):.0f} spm")
                    metric_cols[1].metric("Stride", f"{summary.get('stride_length_cm', 0):.0f} cm")
                    metric_cols[2].metric("Velocity", f"{summary.get('velocity_cm_per_s', 0):.0f} cm/s")
                    metric_cols[3].metric("Symmetry", f"{summary.get('step_symmetry_ratio', 1.0):.2f}")
                    if "knee_flexion_deg" in summary:
                        st.caption(f"Knee flex: {summary.get('knee_flexion_deg', 0):.0f}° | Hip flex: {summary.get('hip_flexion_deg', 0):.0f}°")

                # ── Chart (line chart dari history) ──
                if len(st.session_state.wc_results) >= 2:
                    if wc_mode == "Posture":
                        st.caption("Postur per frame (°)")
                        st.line_chart(st.session_state.wc_results, height=200)
                    elif wc_mode == "Gait":
                        gait_samples = [e for e in st.session_state.wc_results if "stride_est_cm" in e]
                        if gait_samples:
                            st.caption("Gait per sample (cm)")
                            st.line_chart(gait_samples, height=200)
                    elif wc_mode == "Movement":
                        mov_angles = [e for e in st.session_state.wc_results if "angle" in e]
                        if mov_angles:
                            st.caption(f"{summary.get('joint','joint')} angle per frame (°)")
                            st.line_chart(mov_angles, height=200)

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
                        value=0.5,
                        step=0.01,
                    )
                    upload_leg_cm = None
                    st.caption(
                        "💡 Kalibrasi: ukur objek diketahui di video (mis. panjang kaki 50 cm), "
                        "hitung berapa pixel, lalu cm/pixel = panjang_cm / panjang_px."
                    )
                else:
                    upload_leg_cm = st.number_input(
                        "Panjang tungkai cm (hip→ankle)",
                        min_value=30.0,
                        max_value=90.0,
                        value=50.0,
                        step=1.0,
                        key="upload_leg_cm",
                    )
                    st.caption(
                        "Auto-calibrate: ukur hip→ankle dari video, lalu cm/px = "
                        f"tungkai_cm / tungkai_px. (asumsi dewasa ≈ 50 cm)"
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
                cache_key = f"{file_hash}:{upload_joint}:{upload_scale}:{upload_side}:{upload_mode}:{auto_cal}"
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
                        "cache_key": f"gdrive:{gurl}:{upload_joint}:{upload_scale}:{upload_side}:{upload_mode}:{auto_cal}",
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
                    st.image(res["preview_jpeg"], caption="Visualisasi Postur & Plumb Line", width="stretch")
                d = res["data"]
                display_data = {k: v for k, v in d.items() if k != "joint_angles"}
                st.json(display_data, expanded=False)
                if "joint_angles" in d and d["joint_angles"]:
                    st.line_chart(d["joint_angles"], height=180)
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


if __name__ == "__main__":
    render_dashboard()
