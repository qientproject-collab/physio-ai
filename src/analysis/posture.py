"""Posture analysis using MediaPipe Pose Landmarker (new tasks API, mediapipe>=0.10).
Uses pose_landmarker_heavy.task model. No API key required — fully local.
"""

import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "aim_physio_mpl"))

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
import numpy as np

DEFAULT_MODEL_PATH = str(
    Path(__file__).resolve().parents[2] / "models" / "mediapipe" / "pose_landmarker_heavy.task"
)


# shoulder_width / torso_length below this => subject is seen from the side
SIDE_VIEW_RATIO = 0.35
MIN_VISIBILITY = 0.35


def compute_trunk_curve(
    lm: dict, n_points: int = 24, min_visibility: float = MIN_VISIBILITY
) -> Optional[dict]:
    """Dynamic trunk midline that follows the body: head -> mid-shoulder -> mid-hip.

    Returns pixel-space geometry for overlays, or None if shoulders/hips are not visible:
      curve      list[(x, y)]  quadratic Bezier that passes THROUGH the neck point
      head, neck, pelvis       anchor points
      lean_deg   signed angle of pelvis->neck vs. true vertical (>0 = leans image-right)
    The caller draws its own gravity plumb line from `pelvis`; the curve bends away
    from it whenever head/shoulders shift relative to the pelvis.
    """

    def ok(i: int) -> bool:
        pt = lm.get(i)
        return bool(pt) and pt.get("visibility", 1.0) >= min_visibility

    if not all(ok(i) for i in (11, 12, 23, 24)):
        return None

    def mid(a: int, b: int) -> np.ndarray:
        return np.array(
            [(lm[a]["x"] + lm[b]["x"]) / 2.0, (lm[a]["y"] + lm[b]["y"]) / 2.0]
        )

    neck = mid(11, 12)
    pelvis = mid(23, 24)
    if ok(7) and ok(8):
        head = mid(7, 8)
    elif ok(0):
        head = np.array([lm[0]["x"], lm[0]["y"]])
    else:
        head = neck + (neck - pelvis) * 0.35  # extrapolate along torso axis

    # Control point chosen so the Bezier passes exactly through the neck at t=0.5
    ctrl = 2.0 * neck - 0.5 * (head + pelvis)
    ts = np.linspace(0.0, 1.0, max(int(n_points), 3))
    curve: List[Tuple[int, int]] = [
        (
            int(round(((1 - t) ** 2) * head[0] + 2 * (1 - t) * t * ctrl[0] + (t ** 2) * pelvis[0])),
            int(round(((1 - t) ** 2) * head[1] + 2 * (1 - t) * t * ctrl[1] + (t ** 2) * pelvis[1])),
        )
        for t in ts
    ]
    v = neck - pelvis
    lean = float(np.degrees(np.arctan2(v[0], -v[1])))
    return {
        "curve": curve,
        "head": (float(head[0]), float(head[1])),
        "neck": (float(neck[0]), float(neck[1])),
        "pelvis": (float(pelvis[0]), float(pelvis[1])),
        "lean_deg": round(lean, 1),
    }


def _validate_model_path(model_path: str) -> str:
    p = Path(model_path)
    if not p.is_file() or p.stat().st_size < 1024:
        raise FileNotFoundError(
            f"Valid MediaPipe PoseLandmarker model not found at '{model_path}'."
        )
    return str(p)


@dataclass
class PostureReport:
    shoulder_tilt_deg: float
    head_tilt_deg: float
    pelvic_tilt_deg: float
    spinal_alignment: str
    asymmetry_score: float = 0.0
    scoliosis_index: float = 0.0
    scoliosis_status: str = "normal"
    recommendations: List[str] = field(default_factory=list)
    raw_landmarks: dict = field(default_factory=dict)


class PostureAnalyzer:
    """Analyzes single-frame or video/webcam posture using MediaPipe Tasks API."""

    MODEL_PATH = DEFAULT_MODEL_PATH

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = _validate_model_path(model_path or self.MODEL_PATH)
        self._image_landmarker: Optional[vision.PoseLandmarker] = None
        self._video_landmarker: Optional[vision.PoseLandmarker] = None
        self._last_timestamp_ms: int = 0

    @property
    def image_landmarker(self) -> vision.PoseLandmarker:
        if self._image_landmarker is None:
            base_options = mp.tasks.BaseOptions(model_asset_path=self.model_path)
            opts = vision.PoseLandmarkerOptions(
                base_options=base_options,
                num_poses=1,
                running_mode=vision.RunningMode.IMAGE,
            )
            self._image_landmarker = vision.PoseLandmarker.create_from_options(opts)
        return self._image_landmarker

    @property
    def video_landmarker(self) -> vision.PoseLandmarker:
        if self._video_landmarker is None:
            base_options = mp.tasks.BaseOptions(model_asset_path=self.model_path)
            opts = vision.PoseLandmarkerOptions(
                base_options=base_options,
                num_poses=1,
                running_mode=vision.RunningMode.VIDEO,
            )
            self._video_landmarker = vision.PoseLandmarker.create_from_options(opts)
        return self._video_landmarker

    def _next_timestamp_ms(self, hint_ms: Optional[int] = None) -> int:
        candidate = hint_ms if hint_ms is not None else int(time.monotonic() * 1000)
        ts = max(self._last_timestamp_ms + 1, int(candidate))
        self._last_timestamp_ms = ts
        return ts

    def analyze_image(self, image_bgr: np.ndarray) -> PostureReport:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Invalid or empty image")
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self.image_landmarker.detect(mp_image)
        if not result.pose_landmarks:
            raise ValueError("No person detected in image")

        return self._compute_report(result.pose_landmarks[0], w, h)

    def analyze_frame(
        self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None
    ) -> Optional[PostureReport]:
        """Analyze a live webcam or video frame using VIDEO mode without raising on empty frames."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = self._next_timestamp_ms(timestamp_ms)
        result = self.video_landmarker.detect_for_video(mp_image, ts)
        if not result.pose_landmarks:
            return None

        return self._compute_report(result.pose_landmarks[0], w, h)

    def _compute_report(self, pose_landmarks, w: int, h: int) -> PostureReport:
        lm = self._extract_landmarks(pose_landmarks, w, h)

        # Landmark indices (MediaPipe Pose)
        LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
        LEFT_WRIST, RIGHT_WRIST = 15, 16
        LEFT_HIP, RIGHT_HIP = 23, 24
        NOSE, LEFT_EAR, RIGHT_EAR = 0, 7, 8

        shoulder_l = np.array([lm[LEFT_SHOULDER]["x"], lm[LEFT_SHOULDER]["y"]])
        shoulder_r = np.array([lm[RIGHT_SHOULDER]["x"], lm[RIGHT_SHOULDER]["y"]])
        shoulder_tilt = self._angle_to_horizontal(shoulder_l, shoulder_r)

        nose = np.array([lm[NOSE]["x"], lm[NOSE]["y"]])
        ear_l = np.array([lm[LEFT_EAR]["x"], lm[LEFT_EAR]["y"]])
        ear_r = np.array([lm[RIGHT_EAR]["x"], lm[RIGHT_EAR]["y"]])
        head_tilt = self._angle_from_vertical(nose, ear_l, ear_r)
        head_tilt = -head_tilt  # konvensi sama dengan bahu/panggul: >0 = sisi kiri lebih rendah

        hip_l = np.array([lm[LEFT_HIP]["x"], lm[LEFT_HIP]["y"]])
        hip_r = np.array([lm[RIGHT_HIP]["x"], lm[RIGHT_HIP]["y"]])
        pelvic_tilt = self._angle_to_horizontal(hip_l, hip_r)

        mid_shoulder = (shoulder_l + shoulder_r) / 2.0
        mid_hip = (hip_l + hip_r) / 2.0
        spinal_vec = mid_shoulder - mid_hip  # image coords: points "up" => dy < 0
        torso_len = max(float(np.linalg.norm(spinal_vec)), 1e-6)
        shoulder_width = float(np.linalg.norm(shoulder_l - shoulder_r))

        # A single 2D camera can only measure ONE plane reliably:
        #   frontal view (shoulders wide)  -> lateral lean   (frontal angle)
        #   side view    (shoulders narrow) -> forward/back  (sagittal angle)
        # The old code derived both from the same vector, so any sideways lean
        # was mislabelled "flexion" and "extension" could never trigger.
        view = "side" if shoulder_width < SIDE_VIEW_RATIO * torso_len else "frontal"

        def seen(*ids):
            return all(lm[i]["visibility"] >= MIN_VISIBILITY for i in ids)

        # Kemiringan kiri-kanan hanya terukur dari tampak depan/belakang.
        frontal_view = view == "frontal"
        if not (frontal_view and seen(11, 12)):
            shoulder_tilt = None
        if not (frontal_view and seen(7, 8)):
            head_tilt = None
        if not (frontal_view and seen(23, 24)):
            pelvic_tilt = None

        sagittal_angle = 0.0
        frontal_angle = 0.0
        if view == "frontal":
            # signed: >0 = trunk leans toward image-right, <0 = image-left
            frontal_angle = float(np.degrees(np.arctan2(spinal_vec[0], -spinal_vec[1])))
        else:
            # signed: >0 = flexion (leaning toward the direction the nose points), <0 = extension
            facing = 1.0 if (nose[0] - mid_shoulder[0]) >= 0 else -1.0
            sagittal_angle = float(
                np.degrees(np.arctan2(spinal_vec[0] * facing, -spinal_vec[1]))
            )

        if view == "frontal":
            if abs(frontal_angle) > 10:
                alignment = "lateral tilt"
            elif abs(frontal_angle) >= 5:
                alignment = "mild lateral tilt"
            else:
                alignment = "neutral"
        else:
            if sagittal_angle > 10:
                alignment = "flexion"
            elif sagittal_angle < -10:
                alignment = "extension"
            else:
                alignment = "neutral"

        wrist_l = np.array([lm[LEFT_WRIST]["x"], lm[LEFT_WRIST]["y"]])
        wrist_r = np.array([lm[RIGHT_WRIST]["x"], lm[RIGHT_WRIST]["y"]])
        arm_l = float(np.linalg.norm(shoulder_l - wrist_l))
        arm_r = float(np.linalg.norm(shoulder_r - wrist_r))
        asymmetry = abs(arm_l - arm_r) / max(arm_l + arm_r, 1e-6)

        # Trunk-lean screening (NOT a Cobb angle). Only valid in frontal view.
        scoliosis_diff = abs(frontal_angle)
        scoliosis_index = round(scoliosis_diff, 1)
        if view == "side":
            scoliosis_status = "not_assessed"
        elif scoliosis_diff < 5:
            scoliosis_status = "normal"
        elif scoliosis_diff < 15:
            scoliosis_status = "mild"
        elif scoliosis_diff < 30:
            scoliosis_status = "moderate"
        else:
            scoliosis_status = "severe"

        trunk_seen = seen(11, 12, 23, 24)
        fa = f"{frontal_angle:.1f}°" if frontal_view and trunk_seen else "n/a"
        sa = f"{sagittal_angle:.1f}°" if not frontal_view and trunk_seen else "n/a"
        if not trunk_seen:
            alignment, scoliosis_status = "tidak dinilai", "not_assessed"
        if scoliosis_status == "not_assessed":
            scoliosis_index = None
        alignment_desc = f"{alignment} (sagittal: {sa}, frontal: {fa})"

        recommendations = self._generate_recommendations(shoulder_tilt, head_tilt, alignment_desc,
                                                         scoliosis_status, scoliosis_diff)

        return PostureReport(
            shoulder_tilt_deg=None if shoulder_tilt is None else round(float(shoulder_tilt), 1),
            head_tilt_deg=None if head_tilt is None else round(float(head_tilt), 1),
            pelvic_tilt_deg=None if pelvic_tilt is None else round(float(pelvic_tilt), 1),
            spinal_alignment=alignment_desc,
            scoliosis_index=scoliosis_index,
            scoliosis_status=scoliosis_status,
            asymmetry_score=round(float(asymmetry), 3),
            recommendations=recommendations,
            raw_landmarks=lm,
        )

    def analyze_video(
        self, video_path: str, sample_fps: int = 5, max_frames: int = 300
    ) -> List[dict]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot read video: {video_path}")

        results = []
        frame_idx = 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_interval = max(1, int(round(fps / max(sample_fps, 1))))
        base_ts = self._last_timestamp_ms + 1

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_interval == 0 and len(results) < max_frames:
                    frame_ts = base_ts + int(round(frame_idx * 1000.0 / fps))
                    report = self.analyze_frame(frame, timestamp_ms=frame_ts)
                    if report is not None:
                        results.append(
                            {
                                "frame": frame_idx,
                                "shoulder_tilt": report.shoulder_tilt_deg,
                                "head_tilt": report.head_tilt_deg,
                                "pelvic_tilt": report.pelvic_tilt_deg,
                                "alignment": report.spinal_alignment,
                            }
                        )
                frame_idx += 1
        finally:
            cap.release()
        return results

    def _extract_landmarks(self, pose_landmarks, w: int, h: int) -> dict:
        lm = {}
        for i, lmk in enumerate(pose_landmarks):
            lm[i] = {
                "x": float(lmk.x * w),
                "y": float(lmk.y * h),
                "z": float(lmk.z),
                "visibility": float(getattr(lmk, "visibility", 1.0)),
            }
        return lm

    def _angle_to_horizontal(self, p_left: np.ndarray, p_right: np.ndarray) -> float:
        """Signed tilt relative to horizontal (0° = level, >0° = left side lower in frame)."""
        dx = abs(float(p_left[0] - p_right[0]))
        dy = float(p_left[1] - p_right[1])
        return float(np.degrees(np.arctan2(dy, max(dx, 1e-6))))

    def _angle_from_vertical(self, nose: np.ndarray, ear_l: np.ndarray, ear_r: np.ndarray) -> float:
        """Compute head tilt in coronal plane using ear-to-ear line (avoids singular case)."""
        mid_ear = (ear_l + ear_r) / 2.0
        # Use ear-to-ear vector for coronal tilt, not nose-to-ear (which is singular when dy≈0)
        ear_vec = ear_r - ear_l
        if np.linalg.norm(ear_vec) < 1e-6:
            return 0.0
        # Angle of ear-to-ear line relative to horizontal
        return float(np.degrees(np.arctan2(ear_vec[1], max(abs(ear_vec[0]), 1e-6))))

    def _generate_recommendations(
        self, shoulder_tilt: float, head_tilt: float, alignment_desc: str,
        scoliosis_status: str = "normal", scoliosis_diff: float = 0.0
    ) -> List[str]:
        recs = []
        if shoulder_tilt is not None and abs(shoulder_tilt) > 5:
            side = "left" if shoulder_tilt > 0 else "right"
            recs.append(
                f"Shoulder tilt: {side} shoulder is lower. Try scapular retraction exercises."
            )
        if head_tilt is not None and abs(head_tilt) > 10:
            recs.append("Head tilt detected. Practice chin tucks to realign cervical spine.")
        if "flexion" in alignment_desc:
            recs.append(
                "Forward flexion detected. Practice thoracic extension exercises and chin tucks."
            )
        if "extension" in alignment_desc:
            recs.append(
                "Excessive extension detected. Practice abdominal bracing and pelvic tilts."
            )
        if "lateral tilt" in alignment_desc and "mild lateral" not in alignment_desc:
            recs.append(
                "Lateral trunk tilt detected. Perform lateral flexion stretches and core strengthening."
            )
        if scoliosis_status not in ("normal", "not_assessed"):
            recs.append(
                f"Trunk Lean (Frontal): {scoliosis_status} ({scoliosis_diff:.1f}°). "
                "Konsultasikan fisioterapis untuk evaluasi klinis."
            )
        if not recs:
            if shoulder_tilt is None or "tidak dinilai" in alignment_desc:
                recs.append("Sebagian ukuran tidak dapat dinilai dari foto ini (n/a).")
            else:
                recs.append("Posture within normal range. Maintain current posture awareness.")
        return recs

    def close(self):
        if self._image_landmarker is not None:
            self._image_landmarker.close()
            self._image_landmarker = None
        if self._video_landmarker is not None:
            self._video_landmarker.close()
            self._video_landmarker = None


def analyze_posture_from_image(
    image_path: str, model_path: Optional[str] = None
) -> PostureReport:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    analyzer = PostureAnalyzer(model_path)
    try:
        return analyzer.analyze_image(image)
    finally:
        analyzer.close()
