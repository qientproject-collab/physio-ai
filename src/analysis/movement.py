"""Movement analysis — rep counting, ROM, velocity.
Uses MediaPipe Tasks API (new, mediapipe>=0.10).
"""

import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
class MovementReport:
    joint_angles: List[float]
    rep_count: int
    peak_velocity: float
    range_of_motion: float
    peak_angle: float
    min_angle: float
    recommendations: List[str] = field(default_factory=list)


class MovementAnalyzer:
    # Anatomical 3-point joints: (proximal, vertex, distal)
    JOINT_MAP: Dict[str, Tuple[int, int, int]] = {
        "knee": (23, 25, 27),      # hip - knee - ankle
        "hip": (11, 23, 25),       # shoulder - hip - knee
        "elbow": (11, 13, 15),     # shoulder - elbow - wrist
        "shoulder": (23, 11, 13),  # hip - shoulder - elbow
    }

    JOINT_SIDES: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
        "knee": ((23, 25, 27), (24, 26, 28)),
        "hip": ((11, 23, 25), (12, 24, 26)),
        "elbow": ((11, 13, 15), (12, 14, 16)),
        "shoulder": ((23, 11, 13), (24, 12, 14)),
    }

    MODEL_PATH = DEFAULT_MODEL_PATH

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = _validate_model_path(model_path or self.MODEL_PATH)
        self._landmarker: Optional[vision.PoseLandmarker] = None
        self._last_timestamp_ms: int = 0

    @property
    def landmarker(self) -> vision.PoseLandmarker:
        if self._landmarker is None:
            base_options = mp.tasks.BaseOptions(model_asset_path=self.model_path)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                num_poses=1,
                running_mode=vision.RunningMode.VIDEO,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
        return self._landmarker

    def _next_timestamp_ms(self, hint_ms: Optional[int] = None) -> int:
        candidate = hint_ms if hint_ms is not None else int(time.monotonic() * 1000)
        ts = max(self._last_timestamp_ms + 1, int(candidate))
        self._last_timestamp_ms = ts
        return ts

    def _select_joint_triplet(
        self, pose_landmarks, joint: str
    ) -> Tuple[Tuple[int, int, int], str]:
        if joint not in self.JOINT_MAP:
            raise ValueError(f"Unsupported joint '{joint}'. Choose from {list(self.JOINT_MAP)}")
        left_triplet, right_triplet = self.JOINT_SIDES[joint]
        left_vis = sum(float(getattr(pose_landmarks[i], "visibility", 1.0)) for i in left_triplet)
        right_vis = sum(float(getattr(pose_landmarks[i], "visibility", 1.0)) for i in right_triplet)
        if right_vis > left_vis + 0.05:
            return right_triplet, "right"
        return left_triplet, "left"

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        joint: str = "knee",
        timestamp_ms: Optional[int] = None,
    ) -> Optional[dict]:
        """Analyze a single video/webcam frame and return joint angle + landmarks."""
        if joint not in self.JOINT_MAP:
            raise ValueError(f"Unsupported joint '{joint}'. Choose from {list(self.JOINT_MAP)}")
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = self._next_timestamp_ms(timestamp_ms)
        result = self.landmarker.detect_for_video(mp_image, ts)
        if not result.pose_landmarks:
            return None

        lmk = result.pose_landmarks[0]
        (a, b, c), side = self._select_joint_triplet(lmk, joint)
        p1 = np.array([lmk[a].x * w, lmk[a].y * h], dtype=float)
        p2 = np.array([lmk[b].x * w, lmk[b].y * h], dtype=float)
        p3 = np.array([lmk[c].x * w, lmk[c].y * h], dtype=float)
        angle = self._joint_angle(p1, p2, p3)

        landmarks = {
            i: {
                "x": float(pt.x * w),
                "y": float(pt.y * h),
                "visibility": float(getattr(pt, "visibility", 1.0)),
            }
            for i, pt in enumerate(lmk)
        }
        return {
            "angle": round(float(angle), 1),
            "joint": joint,
            "side": side,
            "triplet": (a, b, c),
            "points": (
                (float(p1[0]), float(p1[1])),
                (float(p2[0]), float(p2[1])),
                (float(p3[0]), float(p3[1])),
            ),
            "landmarks": landmarks,
        }

    def summarize_angles(
        self, angles: List[float], joint: str = "knee", sample_fps: float = 5.0
    ) -> MovementReport:
        if not angles:
            raise ValueError(f"No data for joint '{joint}' in video")

        angles_arr = np.asarray(angles, dtype=float)
        rep_count = self._count_reps(angles_arr)
        if len(angles_arr) >= 2:
            peak_velocity = float(np.max(np.abs(np.diff(angles_arr))) * max(sample_fps, 1e-3))
        else:
            peak_velocity = 0.0
        rom = float(np.max(angles_arr) - np.min(angles_arr))
        recs = self._recommendations(joint, round(rom, 1), rep_count)

        return MovementReport(
            joint_angles=[round(float(x), 1) for x in angles],
            rep_count=int(rep_count),
            peak_velocity=round(peak_velocity, 1),
            range_of_motion=round(rom, 1),
            peak_angle=round(float(np.max(angles_arr)), 1),
            min_angle=round(float(np.min(angles_arr)), 1),
            recommendations=recs,
        )

    def analyze_video(
        self, video_path: str, joint: str = "knee", sample_fps: int = 5
    ) -> MovementReport:
        if joint not in self.JOINT_MAP:
            raise ValueError(f"Unsupported joint '{joint}'. Choose from {list(self.JOINT_MAP)}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot read video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_interval = max(1, int(round(fps / max(sample_fps, 1))))
        effective_fps = fps / sample_interval
        base_ts = self._last_timestamp_ms + 1

        angles: List[float] = []
        frame_idx = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_interval == 0:
                    frame_ts = base_ts + int(round(frame_idx * 1000.0 / fps))
                    frame_res = self.analyze_frame(frame, joint=joint, timestamp_ms=frame_ts)
                    if frame_res is not None:
                        angles.append(frame_res["angle"])
                frame_idx += 1
        finally:
            cap.release()

        return self.summarize_angles(angles, joint=joint, sample_fps=effective_fps)

    def _joint_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        a = p1 - p2
        b = p3 - p2
        cos_a = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

    def _count_reps(self, angles: np.ndarray, threshold_factor: float = 0.25) -> int:
        if len(angles) < 3:
            return 0
        mean, std = float(np.mean(angles)), float(np.std(angles))
        if std < 5.0:
            return 0
        threshold = mean + threshold_factor * std
        above = angles > threshold
        reps, in_rep = 0, False
        for a in above:
            if a and not in_rep:
                reps += 1
                in_rep = True
            elif not a:
                in_rep = False
        return reps

    def _recommendations(self, joint: str, rom: float, reps: int) -> List[str]:
        norms = {"knee": (20, 135), "hip": (15, 125), "elbow": (20, 150), "shoulder": (20, 180)}
        min_n, max_n = norms.get(joint, (15, 150))
        recs = []
        if rom < min_n:
            recs.append(
                f"ROM too low for {joint} ({rom}° vs target {min_n}-{max_n}°). Continue progressive stretching."
            )
        elif rom > max_n:
            recs.append(
                f"ROM exceeds normal for {joint} (> {max_n}°). Check for joint laxity or hypermobility."
            )
        else:
            recs.append(f"{joint} ROM within normal range ({rom}° vs normal {min_n}-{max_n}°).")
        if reps < 3:
            recs.append(f"Only {reps} reps detected. Try a clearer movement with full range.")
        elif reps > 20:
            recs.append(f"{reps} reps detected — high volume. Ensure rest between sets.")
        return recs

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


def analyze_movement_from_video(
    video_path: str, joint: str = "knee", model_path: Optional[str] = None
) -> MovementReport:
    analyzer = MovementAnalyzer(model_path)
    try:
        return analyzer.analyze_video(video_path, joint=joint)
    finally:
        analyzer.close()
