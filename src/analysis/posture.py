"""Posture analysis using MediaPipe Pose Landmarker (new tasks API, mediapipe>=0.10).
Uses pose_landmarker_heavy.task model. No API key required — fully local.
"""

import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "aim_physio_mpl"))

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
import numpy as np

DEFAULT_MODEL_PATH = str(
    Path(__file__).resolve().parents[2] / "models" / "mediapipe" / "pose_landmarker_heavy.task"
)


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

        hip_l = np.array([lm[LEFT_HIP]["x"], lm[LEFT_HIP]["y"]])
        hip_r = np.array([lm[RIGHT_HIP]["x"], lm[RIGHT_HIP]["y"]])
        pelvic_tilt = self._angle_to_horizontal(hip_l, hip_r)

        mid_shoulder = (shoulder_l + shoulder_r) / 2.0
        mid_hip = (hip_l + hip_r) / 2.0
        spinal_vec = mid_shoulder - mid_hip
        spinal_norm = np.linalg.norm(spinal_vec)
        
        # Sagittal plane: angle from vertical (0° = straight, >0° = flexion, <0° = extension)
        # Using dot product with vertical unit vector
        vertical = np.array([0.0, -1.0])  # points down in image
        cos_sagittal = float(np.dot(spinal_vec, vertical) / max(spinal_norm, 1e-6))
        sagittal_angle = float(np.degrees(np.arccos(np.clip(cos_sagittal, -1.0, 1.0))))
        
        # Frontal plane: tilt from vertical (0° = straight, >0° = tilt right, <0° = tilt left)
        frontal_angle = float(np.degrees(np.arctan2(spinal_vec[0], -spinal_vec[1])))
        
        # Determine alignment category
        if abs(sagittal_angle) < 10 and abs(frontal_angle) < 5:
            alignment = "neutral"
        elif sagittal_angle > 10:
            alignment = "flexion"  # bending forward
        elif sagittal_angle < -10:
            alignment = "extension"  # arching back
        elif abs(frontal_angle) > 10:
            alignment = "lateral tilt"  # sideways lean
        else:
            alignment = "neutral"
        
        # Save both angles for reporting
        spinal_sagittal_deg = sagittal_angle
        spinal_frontal_deg = frontal_angle

        wrist_l = np.array([lm[LEFT_WRIST]["x"], lm[LEFT_WRIST]["y"]])
        wrist_r = np.array([lm[RIGHT_WRIST]["x"], lm[RIGHT_WRIST]["y"]])
        arm_l = float(np.linalg.norm(shoulder_l - wrist_l))
        arm_r = float(np.linalg.norm(shoulder_r - wrist_r))
        asymmetry = abs(arm_l - arm_r) / max(arm_l + arm_r, 1e-6)

        # Scoliosis detection: frontal plane tilt
        scoliosis_diff = abs(frontal_angle)
        scoliosis_index = round(scoliosis_diff, 1)
        if scoliosis_diff < 5:
            scoliosis_status = "normal"
        elif scoliosis_diff < 15:
            scoliosis_status = "mild"
        elif scoliosis_diff < 30:
            scoliosis_status = "moderate"
        else:
            scoliosis_status = "severe"

        # Include both planes in alignment description
        alignment_desc = f"{alignment} (sagittal: {sagittal_angle:.1f}°, frontal: {frontal_angle:.1f}°)"

        recommendations = self._generate_recommendations(shoulder_tilt, head_tilt, alignment_desc,
                                                         scoliosis_status, scoliosis_diff)

        return PostureReport(
            shoulder_tilt_deg=round(float(shoulder_tilt), 1),
            head_tilt_deg=round(float(head_tilt), 1),
            pelvic_tilt_deg=round(float(pelvic_tilt), 1),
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
        if abs(shoulder_tilt) > 5:
            side = "left" if shoulder_tilt > 0 else "right"
            recs.append(
                f"Shoulder tilt: {side} shoulder is lower. Try scapular retraction exercises."
            )
        if abs(head_tilt) > 10:
            recs.append("Head tilt detected. Practice chin tucks to realign cervical spine.")
        if "flexion" in alignment_desc:
            recs.append(
                "Forward flexion detected. Practice thoracic extension exercises and chin tucks."
            )
        if "extension" in alignment_desc:
            recs.append(
                "Excessive extension detected. Practice abdominal bracing and pelvic tilts."
            )
        if "lateral" in alignment_desc:
            recs.append(
                "Lateral trunk tilt detected. Perform lateral flexion stretches and core strengthening."
            )
        if scoliosis_status != "normal":
            recs.append(
                f"Scoliosis screening: {scoliosis_status} frontal plane tilt ({scoliosis_diff:.1f}°). "
                "Consult physical therapist for clinical evaluation."
            )
        if not recs:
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
