"""Gait analysis using MediaPipe Tasks API (new, mediapipe>=0.10).
Extracts stride, cadence, velocity, and phase symmetry from side-view video or live webcam.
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
import pandas as pd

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
class GaitMetrics:
    stride_length_cm: float
    cadence_steps_per_min: float
    velocity_cm_per_s: float
    stance_ratio: float
    step_symmetry: float
    knee_flexion_deg: float
    hip_flexion_deg: float
    recommendations: List[str] = field(default_factory=list)


class GaitAnalyzer:
    MODEL_PATH = DEFAULT_MODEL_PATH

    def __init__(self, pixel_scale: float = 1.0, model_path: Optional[str] = None):
        self.pixel_scale = float(pixel_scale)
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

    @staticmethod
    def estimate_pixel_scale(
        hip_ankle_px: float, leg_length_cm: float = 50.0, frame_width_px: int = 0
    ) -> float:
        """P2-1: auto-calibration pixel scale dari panjang tungkai yang terdeteksi.

        Asumsi anatomis: panjang tungkai (hip→ankle) ≈ 50 cm untuk dewasa (≈ 0.43 tinggi badan
        rata-rata 165 cm). pixel_scale = panjang_cm / panjang_px.
        Clamped ke [0.01, 10.0] agar outlier tidak merusak metrik gait.
        """
        if hip_ankle_px <= 0 or leg_length_cm <= 0:
            return 0.0
        scale = leg_length_cm / float(hip_ankle_px)
        return max(0.01, min(scale, 10.0))

    @staticmethod
    def _angle_3pt(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        a = p1 - p2
        b = p3 - p2
        cos_a = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        pixel_scale: Optional[float] = None,
        timestamp_ms: Optional[int] = None,
        time_s: Optional[float] = None,
    ) -> Optional[dict]:
        """Extract single-frame gait kinematics for live webcam or video streaming."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        scale = float(pixel_scale if pixel_scale is not None else self.pixel_scale)
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = self._next_timestamp_ms(timestamp_ms)
        result = self.landmarker.detect_for_video(mp_image, ts)
        if not result.pose_landmarks:
            return None

        lmk = result.pose_landmarks[0]

        def pt(idx: int) -> np.ndarray:
            return np.array([lmk[idx].x * w, lmk[idx].y * h], dtype=float)

        sho_l, sho_r = pt(11), pt(12)
        hip_l, hip_r = pt(23), pt(24)
        knee_l, knee_r = pt(25), pt(26)
        ankle_l, ankle_r = pt(27), pt(28)
        heel_l, heel_r = pt(29), pt(30)

        knee_flex_l = max(0.0, 180.0 - self._angle_3pt(hip_l, knee_l, ankle_l))
        knee_flex_r = max(0.0, 180.0 - self._angle_3pt(hip_r, knee_r, ankle_r))
        hip_flex_l = max(0.0, 180.0 - self._angle_3pt(sho_l, hip_l, knee_l))
        hip_flex_r = max(0.0, 180.0 - self._angle_3pt(sho_r, hip_r, knee_r))

        vis_l = float(getattr(lmk[25], "visibility", 1.0) + getattr(lmk[27], "visibility", 1.0))
        vis_r = float(getattr(lmk[26], "visibility", 1.0) + getattr(lmk[28], "visibility", 1.0))
        knee_flex = knee_flex_r if vis_r > vis_l + 0.1 else max(knee_flex_l, knee_flex_r)
        hip_flex = hip_flex_r if vis_r > vis_l + 0.1 else max(hip_flex_l, hip_flex_r)

        step_spread_px = abs(float(ankle_l[0] - ankle_r[0]))
        stride_est_cm = 2.0 * step_spread_px * scale
        mid_hip_x = float((hip_l[0] + hip_r[0]) / 2.0)

        landmarks = {
            i: {
                "x": float(p.x * w),
                "y": float(p.y * h),
                "visibility": float(getattr(p, "visibility", 1.0)),
            }
            for i, p in enumerate(lmk)
        }

        return {
            "time_s": float(time_s if time_s is not None else ts / 1000.0),
            "hip_x": mid_hip_x,
            "heel_y": float(heel_l[1] if vis_l >= vis_r else heel_r[1]),
            "heel_l_y": float(heel_l[1]),
            "heel_r_y": float(heel_r[1]),
            "ankle_l_x": float(ankle_l[0]),
            "ankle_r_x": float(ankle_r[0]),
            "step_spread_px": step_spread_px,
            "stride_est_cm": round(stride_est_cm, 1),
            "knee_flexion_deg": round(knee_flex, 1),
            "hip_flexion_deg": round(hip_flex, 1),
            "landmarks": landmarks,
        }

    def summarize_samples(
        self,
        samples: List[dict],
        pixel_scale: Optional[float] = None,
        sample_fps: float = 15.0,
    ) -> GaitMetrics:
        scale = float(pixel_scale if pixel_scale is not None else self.pixel_scale)
        if not samples:
            raise ValueError("Not enough valid frames. Ensure side-view video of full gait cycle.")

        heel_arr = np.array([s["heel_y"] for s in samples], dtype=float)
        hip_x_arr = np.array([s["hip_x"] for s in samples], dtype=float)
        spread_arr = np.array([s["step_spread_px"] for s in samples], dtype=float)
        knee_arr = np.array([s["knee_flexion_deg"] for s in samples], dtype=float)
        hip_flex_arr = np.array([s["hip_flexion_deg"] for s in samples], dtype=float)
        times = np.array([s["time_s"] for s in samples], dtype=float)

        duration_s = float(times[-1] - times[0]) if len(times) > 1 else 0.0
        min_dist = max(3, int(round(0.35 * max(sample_fps, 1.0))))

        # In image coordinates (y downward), ground contact corresponds to local maxima of heel_y.
        heel_strikes = self._find_peaks(heel_arr, min_distance=min_dist)
        if len(heel_strikes) < 2:
            # Fallback to swing-peak minima if camera angle obscures ground maxima
            heel_strikes = self._find_minima(heel_arr, sample_fps, min_distance=min_dist)

        spread_stride_cm = float(2.0 * np.percentile(spread_arr, 90) * scale) if len(spread_arr) else 0.0

        if len(heel_strikes) >= 2 and duration_s > 0:
            n_cycles = len(heel_strikes) - 1
            hip_displacements = np.abs(np.diff(hip_x_arr[heel_strikes])) * scale
            overground_stride = float(np.mean(hip_displacements)) if len(hip_displacements) else 0.0
            stride_length = max(overground_stride, spread_stride_cm)
            cycle_duration = float(times[heel_strikes[-1]] - times[heel_strikes[0]])
            eff_duration = cycle_duration if cycle_duration > 0.2 else duration_s
            # Cadence = steps per minute (1 cycle = 2 steps)
            cadence = (n_cycles * 2.0 * 60.0) / max(eff_duration, 1e-3)
            # Velocity = stride_length / (time per stride) = stride_length * steps_per_minute / 120
            # (divide by 120, not 60, because cadence counts individual steps not full strides)
            velocity = stride_length * cadence / 120.0 if cadence > 0 else 0.0
        else:
            stride_length = spread_stride_cm
            cadence = 0.0
            velocity = 0.0

        # Compute actual stance ratio from heel-strike to toe-off per leg
        stance_ratio = 0.6  # default fallback
        if len(heel_strikes) >= 4:
            hl = np.array([s["heel_l_y"] for s in samples], dtype=float) if "heel_l_y" in samples[0] else None
            hr = np.array([s["heel_r_y"] for s in samples], dtype=float) if "heel_r_y" in samples[0] else None
            if hl is not None and hr is not None and len(hl) > len(heel_strikes):
                # Find toe-off: local minima in heel_y (foot leaves ground)
                toe_offs_l = self._find_minima(hl, sample_fps, min_distance=min_dist)
                toe_offs_r = self._find_minima(hr, sample_fps, min_distance=min_dist)
                # Pair each heel-strike with its subsequent toe-off
                stance_times_l, stance_times_r = [], []
                for hs_idx in heel_strikes:
                    # Find next toe-off after this heel-strike
                    ts_l = [t for t in toe_offs_l if t > hs_idx]
                    ts_r = [t for t in toe_offs_r if t > hs_idx]
                    if ts_l and ts_l[0] - hs_idx < len(times) // 2:
                        stance_times_l.append(times[min(ts_l[0], len(times)-1)] - times[hs_idx])
                    if ts_r and ts_r[0] - hs_idx < len(times) // 2:
                        stance_times_r.append(times[min(ts_r[0], len(times)-1)] - times[hs_idx])
                total_stance = sum(stance_times_l) + sum(stance_times_r)
                mean_cycle_s = (times[heel_strikes[-1]] - times[heel_strikes[0]]) / max(len(heel_strikes) - 1, 1)
                total_cycle = (len(stance_times_l) + len(stance_times_r)) * mean_cycle_s if len(heel_strikes) > 1 else duration_s
                if total_cycle > 0 and total_stance > 0:
                    stance_ratio = min(0.8, max(0.3, total_stance / total_cycle))
        step_symmetry = 1.0
        if "heel_l_y" in samples[0] and "heel_r_y" in samples[0]:
            hl = np.array([s["heel_l_y"] for s in samples], dtype=float)
            hr = np.array([s["heel_r_y"] for s in samples], dtype=float)
            rom_l = float(np.ptp(hl))
            rom_r = float(np.ptp(hr))
            if rom_l + rom_r > 2.0:
                step_symmetry = float(np.clip(1.0 - abs(rom_l - rom_r) / (rom_l + rom_r), 0.0, 1.0))

        if len(heel_strikes) >= 4:
            intervals = np.diff(times[heel_strikes])
            odd_i = intervals[1::2]
            even_i = intervals[::2]
            if len(odd_i) > 0 and len(even_i) > 0:
                m_odd, m_even = float(np.mean(odd_i)), float(np.mean(even_i))
                if m_odd + m_even > 1e-6:
                    temporal_sym = 1.0 - abs(m_odd - m_even) / (m_odd + m_even)
                    step_symmetry = float(np.clip((step_symmetry + temporal_sym) / 2.0, 0.0, 1.0))

        knee_flexion = float(np.max(knee_arr)) if len(knee_arr) else 0.0
        hip_flexion = float(np.max(hip_flex_arr)) if len(hip_flex_arr) else 0.0
        recs = self._recommendations(
            round(velocity, 1), round(cadence, 1), round(step_symmetry, 2)
        )

        return GaitMetrics(
            stride_length_cm=round(stride_length, 1),
            cadence_steps_per_min=round(cadence, 1),
            velocity_cm_per_s=round(velocity, 1),
            stance_ratio=round(stance_ratio, 2),
            step_symmetry=round(step_symmetry, 2),
            knee_flexion_deg=round(knee_flexion, 1),
            hip_flexion_deg=round(hip_flexion, 1),
            recommendations=recs,
        )

    def analyze_video(
        self,
        video_path: str,
        sample_fps: int = 15,
        max_frames: int = 1000,
        pixel_scale: Optional[float] = None,
        leg_length_cm: Optional[float] = None,
        auto_calibrate: bool = False,
    ) -> GaitMetrics:
        scale = float(pixel_scale if pixel_scale is not None else self.pixel_scale)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot read video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_interval = max(1, int(round(fps / max(sample_fps, 1))))
        effective_fps = fps / sample_interval
        base_ts = self._last_timestamp_ms + 1

        samples: List[dict] = []
        frame_idx = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_interval == 0 and len(samples) < max_frames:
                    time_s = frame_idx / fps
                    frame_ts = base_ts + int(round(time_s * 1000.0))
                    sample = self.analyze_frame(
                        frame,
                        pixel_scale=scale,
                        timestamp_ms=frame_ts,
                        time_s=time_s,
                    )
                    if sample is not None:
                        samples.append(sample)
                frame_idx += 1
        finally:
            cap.release()

        if len(samples) < 10:
            raise ValueError("Not enough valid frames. Ensure side-view video of full gait cycle.")

        # P2-1: auto-calibration dari hip→ankle di sample pertama yang valid
        if auto_calibrate and leg_length_cm and len(samples):
            # Estimate hip-ankle px from the first sample's landmarks (in original px)
            first = samples[0]
            lm = first.get("landmarks", {})
            hip_l, hip_r = lm.get(23, {}), lm.get(24, {})
            ank_l, ank_r = lm.get(27, {}), lm.get(28, {})
            hip_x = (hip_l.get("x", 0) + hip_r.get("x", 0)) / 2.0
            hip_y = (hip_l.get("y", 0) + hip_r.get("y", 0)) / 2.0
            ank_x = (ank_l.get("x", 0) + ank_r.get("x", 0)) / 2.0
            ank_y = (ank_l.get("y", 0) + ank_r.get("y", 0)) / 2.0
            hip_ankle_px = float(np.hypot(ank_x - hip_x, ank_y - hip_y))
            scale = self.estimate_pixel_scale(hip_ankle_px, leg_length_cm=leg_length_cm)

        return self.summarize_samples(
            samples, pixel_scale=scale, sample_fps=effective_fps
        )

    def _find_peaks(self, signal: np.ndarray, min_distance: int = 6) -> List[int]:
        if len(signal) < 3 or float(np.ptp(signal)) < 3.0:
            return []
        prominence_floor = float(np.mean(signal))
        peaks: List[int] = []
        for i in range(1, len(signal) - 1):
            if signal[i] >= signal[i - 1] and signal[i] > signal[i + 1] and signal[i] >= prominence_floor:
                if not peaks or i - peaks[-1] >= min_distance:
                    peaks.append(i)
        return peaks

    def _find_minima(self, signal: np.ndarray, fps: float = 15.0, min_distance: int = 6) -> List[int]:
        if len(signal) < 3 or float(np.ptp(signal)) < 3.0:
            return []
        ceiling = float(np.mean(signal))
        minima: List[int] = []
        for i in range(1, len(signal) - 1):
            if signal[i] <= signal[i - 1] and signal[i] < signal[i + 1] and signal[i] <= ceiling:
                if not minima or i - minima[-1] >= min_distance:
                    minima.append(i)
        return minima

    def _recommendations(self, velocity: float, cadence: float, symmetry: float) -> List[str]:
        recs = []
        if 0 < velocity < 80:
            recs.append(
                "Gait velocity below normal adult range (80-150 cm/s). Consider strength training for lower limb."
            )
        elif velocity > 150:
            recs.append("Gait velocity above typical range. Confirm measurement calibration.")
        if 0 < cadence < 90:
            recs.append(
                f"Cadence {cadence} spm is low (normal: 90-120). Practice metronome-paced walking."
            )
        if symmetry < 0.8:
            recs.append(
                f"Step symmetry {symmetry} — asymmetry detected. Assess for unilateral weakness."
            )
        if not recs:
            recs.append("Gait parameters within expected ranges.")
        return recs

    def export_dataframe(self, video_path: str, sample_fps: int = 15) -> pd.DataFrame:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot read video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_interval = max(1, int(round(fps / max(sample_fps, 1))))
        base_ts = self._last_timestamp_ms + 1
        records, frame_idx = [], 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_interval == 0:
                    time_s = frame_idx / fps
                    frame_ts = base_ts + int(round(time_s * 1000.0))
                    sample = self.analyze_frame(
                        frame, timestamp_ms=frame_ts, time_s=time_s
                    )
                    if sample is not None:
                        lm = sample["landmarks"]
                        records.append(
                            {
                                "frame": frame_idx,
                                "time_s": round(time_s, 3),
                                "hip_flexion": sample["hip_flexion_deg"],
                                "ankle_x": round(float(lm[27]["x"]), 1),
                                "ankle_y": round(float(lm[27]["y"]), 1),
                            }
                        )
                frame_idx += 1
        finally:
            cap.release()
        return pd.DataFrame(records)

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


def analyze_gait_from_video(
    video_path: str, pixel_scale: float = 1.0, model_path: Optional[str] = None
) -> GaitMetrics:
    analyzer = GaitAnalyzer(pixel_scale=pixel_scale, model_path=model_path)
    try:
        return analyzer.analyze_video(video_path)
    finally:
        analyzer.close()
