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
    # Anatomical 3-point joints: (proximal, vertex, distal) using MediaPipe Pose indices (0..32)
    JOINT_SIDES: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
        # Legacy base joints (preserved for backward compatibility)
        "knee": ((23, 25, 27), (24, 26, 28)),                  # hip - knee - ankle
        "hip": ((11, 23, 25), (12, 24, 26)),                   # shoulder - hip - knee
        "elbow": ((11, 13, 15), (12, 14, 16)),                 # shoulder - elbow - wrist
        "shoulder": ((23, 11, 13), (24, 12, 14)),              # hip - shoulder - elbow
        # 10-keypoint expansion (foot, ankle, and frontal knee chains)
        "ankle": ((25, 27, 31), (26, 28, 32)),                 # knee - ankle - toe
        "heel": ((27, 29, 31), (28, 30, 32)),                  # ankle - heel - toe
        "midfoot": ((29, 27, 31), (30, 28, 32)),               # heel - ankle - toe
        "knee_lateral": ((23, 25, 27), (24, 26, 28)),          # ipsilateral hip - knee - ankle
        "knee_medial": ((24, 25, 27), (23, 26, 28)),           # contralateral hip - knee - ankle
        # 25-keypoint clinical joint set (5 flexion + 5 appendicular + 5 cervicothoracic + 5 lumbopelvic)
        "shoulder_flex": ((23, 11, 13), (24, 12, 14)),         # hip - shoulder - elbow
        "elbow_flex": ((11, 13, 15), (12, 14, 16)),            # shoulder - elbow - wrist
        "hip_flex": ((11, 23, 25), (12, 24, 26)),              # shoulder - hip - knee
        "knee_flex": ((23, 25, 27), (24, 26, 28)),             # hip - knee - ankle
        "ankle_flex": ((25, 27, 31), (26, 28, 32)),            # knee - ankle - toe
        "shoulder_abduction": ((23, 11, 15), (24, 12, 16)),    # hip - shoulder - wrist
        "elbow_extension": ((11, 13, 15), (12, 14, 16)),       # shoulder - elbow - wrist
        "hip_extension": ((11, 23, 25), (12, 24, 26)),         # shoulder - hip - knee
        "knee_extension": ((23, 25, 27), (24, 26, 28)),        # hip - knee - ankle
        "ankle_plantarflexion": ((25, 27, 29), (26, 28, 30)),  # knee - ankle - heel
        "scapular_retraction": ((12, 11, 13), (11, 12, 14)),   # contralateral shoulder - shoulder - elbow
        "cervical_flexion": ((0, 7, 11), (0, 8, 12)),          # nose - ear - shoulder
        "cervical_extension": ((9, 7, 11), (10, 8, 12)),       # mouth - ear - shoulder
        "thoracic_flexion": ((7, 11, 23), (8, 12, 24)),        # ear - shoulder - hip
        "thoracic_extension": ((0, 11, 23), (0, 12, 24)),      # nose - shoulder - hip
        "lumbar_flexion": ((11, 23, 25), (12, 24, 26)),        # shoulder - hip - knee
        "lumbar_extension": ((11, 23, 27), (12, 24, 28)),      # shoulder - hip - ankle
        "sacral_nutation": ((12, 23, 25), (11, 24, 26)),       # contralateral shoulder - hip - knee
        "iliac_crepe": ((11, 23, 24), (12, 24, 23)),           # shoulder - ipsilateral hip - contralateral hip
        "pubic_symphysis": ((25, 23, 24), (26, 24, 23)),       # knee - ipsilateral hip - contralateral hip
    }

    JOINT_MAP: Dict[str, Tuple[int, int, int]] = {
        name: sides[0] for name, sides in JOINT_SIDES.items()
    }

    JOINTS_10: Tuple[str, ...] = (
        "shoulder_flex",
        "elbow_flex",
        "hip_flex",
        "knee_flex",
        "ankle_flex",
        "ankle",
        "heel",
        "midfoot",
        "knee_lateral",
        "knee_medial",
    )

    JOINTS_25: Tuple[str, ...] = JOINTS_10 + (
        "shoulder_abduction",
        "elbow_extension",
        "hip_extension",
        "knee_extension",
        "ankle_plantarflexion",
        "scapular_retraction",
        "cervical_flexion",
        "cervical_extension",
        "thoracic_flexion",
        "thoracic_extension",
        "lumbar_flexion",
        "lumbar_extension",
        # P0-2: pseudo-joints CROM 3D - TIDAK bisa diukur RGB, disembunyikan di UI
        # "sacral_nutation",
        # "iliac_crepe",
        # "pubic_symphysis",
    )

    JOINT_NORMS: Dict[str, Tuple[int, int]] = {
        "knee": (20, 135),
        "hip": (15, 125),
        "elbow": (20, 150),
        "shoulder": (20, 180),
        "ankle": (10, 30),
        "heel": (10, 45),
        "midfoot": (10, 40),
        "knee_lateral": (5, 30),
        "knee_medial": (5, 30),
        "shoulder_flex": (20, 180),
        "elbow_flex": (20, 150),
        "hip_flex": (15, 125),
        "knee_flex": (20, 135),
        "ankle_flex": (10, 30),
        "shoulder_abduction": (20, 180),
        "elbow_extension": (20, 150),
        "hip_extension": (10, 30),
        "knee_extension": (20, 140),
        "ankle_plantarflexion": (10, 50),
        "scapular_retraction": (10, 45),
        "cervical_flexion": (10, 50),
        "cervical_extension": (10, 60),
        "thoracic_flexion": (10, 45),
        "thoracic_extension": (5, 25),
        "lumbar_flexion": (15, 60),
        "lumbar_extension": (10, 25),
        "sacral_nutation": (2, 15),
        "iliac_crepe": (5, 25),
        "pubic_symphysis": (5, 30),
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
                "z": float(getattr(pt, "z", 0.0)),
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
        
        # P0-2: Median filter 3-frame untuk reduce jitter
        if len(angles_arr) >= 3:
            kernel = np.ones(3) / 3
            filtered = np.convolve(angles_arr, kernel, mode='same')
            angles_arr = filtered
            # Restore ujung (median filter kehilangan endpoint)
            angles_arr[0] = angles[0]
            angles_arr[-1] = angles[-1]
        
        rep_count = self._count_reps(angles_arr)
        if len(angles_arr) >= 2:
            peak_velocity = float(np.max(np.abs(np.diff(angles_arr))) * max(sample_fps, 1e-3))
        else:
            peak_velocity = 0.0
        rom = float(np.max(angles_arr) - np.min(angles_arr))
        recs = self._recommendations(joint, round(rom, 1), rep_count)

        return MovementReport(
            joint_angles=[round(float(x), 1) for x in angles_arr],
            rep_count=int(rep_count),
            peak_velocity=round(peak_velocity, 1),
            range_of_motion=round(rom, 1),
            peak_angle=round(float(np.max(angles_arr)), 1),
            min_angle=round(float(np.min(angles_arr)), 1),
            recommendations=recs,
        )

    def analyze_video(
        self, video_path: str, joint: str = "knee", sample_fps: int = 5, side: Optional[str] = None
    ) -> MovementReport:
        if joint not in self.JOINT_MAP:
            raise ValueError(f"Unsupported joint '{joint}'. Choose from {list(self.JOINT_MAP)}")
        if side not in (None, "left", "right"):
            raise ValueError(f"Invalid side '{side}'. Choose 'left' or 'right'.")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot read video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_interval = max(1, int(round(fps / max(sample_fps, 1))))
        effective_fps = fps / sample_interval
        base_ts = self._last_timestamp_ms + 1

        angles: List[float] = []
        sides: List[str] = []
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
                        # P0-2: Kunci sisi L/R per klip
                        if side is None or frame_res["side"] == side:
                            angles.append(frame_res["angle"])
                            sides.append(frame_res["side"])
                frame_idx += 1
        finally:
            cap.release()

        if sides:  # jangan campur sudut kiri dan kanan
            main = max(set(sides), key=sides.count)
            angles = [a for a, s in zip(angles, sides) if s == main]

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
        min_n, max_n = self.JOINT_NORMS.get(joint, (15, 150))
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
