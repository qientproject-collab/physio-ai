"""Gait analysis using MediaPipe Tasks API (new, mediapipe>=0.10).
Extracts stride, cadence, velocity, and phase symmetry from side-view video or live webcam.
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
    stride_length_cm: Optional[float]
    cadence_steps_per_min: float
    velocity_cm_per_s: Optional[float]
    stance_ratio: float
    step_symmetry: float
    knee_flexion_deg: float
    hip_flexion_deg: float
    recommendations: List[str] = field(default_factory=list)
    phase_durations_s: Dict[str, float] = field(default_factory=dict)
    phase_proportions: Dict[str, float] = field(default_factory=dict)
    phase_symmetry: Dict[str, float] = field(default_factory=dict)
    phase_timeline: List[dict] = field(default_factory=list)


# ─── Gait phase detection (heel_strike → foot_flat → midstance → heel_off → swing) ───
GAIT_PHASES = ("heel_strike", "foot_flat", "midstance", "heel_off")
SWING_PHASE = "swing"
ALL_PHASES = GAIT_PHASES + (SWING_PHASE,)
STANCE_PHASES = frozenset(GAIT_PHASES)
PHASE_LABELS_ID = {
    "heel_strike": "Heel strike (kontak awal)",
    "foot_flat": "Foot flat (loading response)",
    "midstance": "Midstance",
    "heel_off": "Heel off (terminal stance)",
    "swing": "Swing",
}


@dataclass
class GaitPhaseEvent:
    time_s: float
    frame_index: int
    leg: str      # "left" | "right"
    phase: str    # onset fase (heel_strike, foot_flat, midstance, heel_off, swing)


@dataclass
class GaitPhaseReport:
    """Label fase per frame per tungkai + durasi & simetri per fase."""

    times_s: List[float]
    labels_left: List[str]
    labels_right: List[str]
    events: List[GaitPhaseEvent] = field(default_factory=list)
    cycles_left: int = 0
    cycles_right: int = 0
    phase_duration_s: Dict[str, Dict[str, float]] = field(default_factory=dict)  # leg → fase → s
    phase_percent: Dict[str, Dict[str, float]] = field(default_factory=dict)     # leg → fase → % siklus
    phase_symmetry: Dict[str, float] = field(default_factory=dict)              # fase → 0..1
    phase_symmetry_index: Dict[str, float] = field(default_factory=dict)        # fase → SI % (Robinson)
    overall_phase_symmetry: Optional[float] = None
    stance_percent: Dict[str, float] = field(default_factory=dict)              # leg → % stance
    method: str = "heel_toe"                                                    # heel_toe | heel_only
    recommendations: List[str] = field(default_factory=list)

    def timeline(self) -> List[dict]:
        """Baris per frame untuk chart timeline: time_s, left, right."""
        return [
            {"time_s": round(float(t), 3), "left": l, "right": r}
            for t, l, r in zip(self.times_s, self.labels_left, self.labels_right)
        ]

    def phase_table(self) -> List[dict]:
        """Tabel per fase: durasi & % siklus kiri/kanan + simetri."""
        rows = []
        for ph in ALL_PHASES:
            rows.append(
                {
                    "phase": ph,
                    "label": PHASE_LABELS_ID[ph],
                    "left_s": self.phase_duration_s.get("left", {}).get(ph),
                    "right_s": self.phase_duration_s.get("right", {}).get(ph),
                    "left_pct": self.phase_percent.get("left", {}).get(ph),
                    "right_pct": self.phase_percent.get("right", {}).get(ph),
                    "symmetry": self.phase_symmetry.get(ph),
                    "symmetry_index_pct": self.phase_symmetry_index.get(ph),
                }
            )
        return rows


def _smooth3(arr: np.ndarray) -> np.ndarray:
    if len(arr) < 3:
        return arr.astype(float)
    out = np.convolve(arr, np.ones(3) / 3.0, mode="same")
    out[0], out[-1] = arr[0], arr[-1]
    return out


def _normalized_height(signal: np.ndarray, min_range_px: float = 2.0) -> Optional[np.ndarray]:
    """Tinggi ternormalisasi dari tanah (0 = menapak, 1 = puncak swing). y gambar ke bawah."""
    ground = float(np.percentile(signal, 98))
    top = float(np.percentile(signal, 2))
    rng = ground - top
    if rng < min_range_px:
        return None
    return np.clip((ground - signal) / rng, 0.0, 1.0)


def _runs(labels: List[str]) -> List[tuple]:
    """[(label, start, end_exclusive), ...] untuk label berurutan yang sama."""
    runs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((labels[start], start, i))
            start = i
    return runs


class GaitAnalyzer:
    MODEL_PATH = DEFAULT_MODEL_PATH

    def __init__(self, pixel_scale: Optional[float] = None, model_path: Optional[str] = None):
        self.pixel_scale = float(pixel_scale or 0.0)  # 0 = belum dikalibrasi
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
        hip_ankle_px: float, leg_length_cm: float = 0.0, frame_width_px: int = 0
    ) -> float:
        """P2-1: auto-calibration pixel scale dari panjang tungkai yang terdeteksi.

        Panjang tungkai harus diukur per pasien. pixel_scale = panjang_cm / panjang_px.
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
        toe_l, toe_r = pt(31), pt(32)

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
            "toe_l_y": float(toe_l[1]),
            "toe_r_y": float(toe_r[1]),
            "ankle_l_x": float(ankle_l[0]),
            "ankle_r_x": float(ankle_r[0]),
            "step_spread_px": step_spread_px,
            "stride_est_cm": round(stride_est_cm, 1) if scale > 0 else None,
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
            stride_length = cadence = velocity = None  # siklus tidak cukup

        # Compute actual stance ratio from heel-strike to toe-off per leg
        stance_ratio = None  # n/a bila tidak terukur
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
        step_symmetry = None
        if len(heel_strikes) >= 2 and "heel_l_y" in samples[0] and "heel_r_y" in samples[0]:
            hl = np.array([s["heel_l_y"] for s in samples], dtype=float)
            hr = np.array([s["heel_r_y"] for s in samples], dtype=float)
            rom_l = float(np.ptp(hl))
            rom_r = float(np.ptp(hr))
            if rom_l + rom_r > 2.0:
                step_symmetry = float(np.clip(1.0 - abs(rom_l - rom_r) / (rom_l + rom_r), 0.0, 1.0))

        if len(heel_strikes) >= 4 and step_symmetry is not None:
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

        phase_durs_summary: Dict[str, float] = {ph: 0.0 for ph in GAIT_PHASES}
        phase_props_summary: Dict[str, float] = {ph: 0.0 for ph in GAIT_PHASES}
        phase_sym_summary: Dict[str, float] = {ph: 1.0 for ph in GAIT_PHASES}
        phase_tl: List[dict] = []

        if len(samples) >= 5 and all("heel_l_y" in s and "heel_r_y" in s for s in samples):
            phase_rep = self.detect_phases(samples, sample_fps=sample_fps)
            phase_tl = phase_rep.timeline()
            for ph in GAIT_PHASES:
                l_val = phase_rep.phase_duration_s.get("left", {}).get(ph)
                r_val = phase_rep.phase_duration_s.get("right", {}).get(ph)
                vals = [v for v in (l_val, r_val) if v is not None]
                phase_durs_summary[ph] = round(float(np.mean(vals)), 3) if vals else 0.0
                if ph in phase_rep.phase_symmetry:
                    phase_sym_summary[ph] = phase_rep.phase_symmetry[ph]
            total_st = sum(phase_durs_summary.values())
            if total_st > 1e-6:
                phase_props_summary = {
                    ph: round(phase_durs_summary[ph] / total_st, 3) for ph in GAIT_PHASES
                }

        recs = self._recommendations(
            None if velocity is None else round(velocity, 1),
            None if cadence is None else round(cadence, 1),
            None if step_symmetry is None else round(step_symmetry, 2),
            phase_symmetry=phase_sym_summary if len(heel_strikes) >= 4 else None,
        )

        return GaitMetrics(
            stride_length_cm=round(stride_length, 1) if scale > 0 and stride_length is not None else None,
            cadence_steps_per_min=None if cadence is None else round(cadence, 1),
            velocity_cm_per_s=round(velocity, 1) if scale > 0 and velocity is not None else None,
            stance_ratio=None if stance_ratio is None else round(stance_ratio, 2),
            step_symmetry=None if step_symmetry is None else round(step_symmetry, 2),
            knee_flexion_deg=round(knee_flexion, 1),
            hip_flexion_deg=round(hip_flexion, 1),
            recommendations=recs,
            phase_durations_s=phase_durs_summary,
            phase_proportions=phase_props_summary,
            phase_symmetry=phase_sym_summary,
            phase_timeline=phase_tl,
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
            def leg(s, h, k, an):
                p = s.get("landmarks", {})
                if any(p.get(i, {}).get("visibility", 0) < 0.5 for i in (h, k, an)):
                    return None
                d = lambda i, j: np.hypot(p[i]["x"] - p[j]["x"], p[i]["y"] - p[j]["y"])
                return float(d(h, k) + d(k, an))

            sides = [[v for v in (leg(s, *ids) for s in samples) if v] for ids in ((23, 25, 27), (24, 26, 28))]
            best = max(sides, key=len)
            scale = self.estimate_pixel_scale(float(np.median(best)) if best else 0.0, leg_length_cm=leg_length_cm)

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

    def _recommendations(
        self,
        velocity: float,
        cadence: float,
        symmetry: float,
        phase_symmetry: Optional[Dict[str, float]] = None,
    ) -> List[str]:
        if cadence is None:
            return ["Siklus langkah tidak cukup terdeteksi; rekam ulang dari samping."]
        velocity = velocity or 0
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
        if symmetry is not None and symmetry < 0.8:
            recs.append(
                f"Step symmetry {symmetry} — asymmetry detected. Assess for unilateral weakness."
            )
        if phase_symmetry:
            low_phases = [ph for ph in GAIT_PHASES if phase_symmetry.get(ph, 1.0) < 0.75]
            if low_phases:
                recs.append(
                    f"Phase asymmetry detected ({', '.join(low_phases)}). Evaluate stance loading and push-off."
                )
        if not recs:
            recs.append("Gait parameters within expected ranges.")
        return recs

    # ─── Gait phase detection ───
    @staticmethod
    def _leg_raw_labels(
        heel: np.ndarray,
        toe: Optional[np.ndarray],
        contact_threshold: float,
        heel_off_threshold: float,
    ) -> Optional[List[str]]:
        """Label mentah per frame: heel_strike | flat | heel_off | swing. None = tungkai statis."""
        h_heel = _normalized_height(_smooth3(heel))
        if h_heel is None:
            return None
        h_toe = _normalized_height(_smooth3(toe)) if toe is not None else None
        labels: List[str] = []
        if h_toe is not None:
            for hh, ht in zip(h_heel, h_toe):
                heel_on, toe_on = hh <= contact_threshold, ht <= contact_threshold
                if heel_on and toe_on:
                    labels.append("flat")
                elif heel_on:
                    labels.append("heel_strike")   # tumit menapak, jari kaki masih terangkat
                elif toe_on:
                    labels.append("heel_off")      # tumit terangkat, jari kaki menapak (push-off)
                else:
                    labels.append(SWING_PHASE)
        else:
            # Fallback tanpa landmark jari kaki: kontak tumit lebih lebar + tumit mulai naik = heel_off
            eff_contact = max(contact_threshold, 0.32)
            eff_heel_off = max(heel_off_threshold, 0.62)
            prev = SWING_PHASE
            for i, hh in enumerate(h_heel):
                if hh <= eff_contact:
                    lab = "flat"
                elif (
                    hh < eff_heel_off
                    and prev in ("flat", "heel_strike", "heel_off")
                    and (i == 0 or hh >= h_heel[i - 1])
                ):
                    lab = "heel_off"
                else:
                    lab = SWING_PHASE
                labels.append(lab)
                prev = lab
        return labels

    @staticmethod
    def _refine_leg_labels(raw: List[str], contra_raw: Optional[List[str]]) -> List[str]:
        """Rapikan label: heel_strike di awal stance, pecah 'flat' → foot_flat / midstance.

        foot_flat = flat selama double support (tungkai kontralateral masih menapak, loading
        response); midstance = flat setelah kontralateral memasuki swing (single support).
        """
        labels = list(raw)
        n = len(labels)
        for lab, start, end in _runs([("stance" if x != SWING_PHASE else SWING_PHASE) for x in labels]):
            if lab != "stance":
                continue
            # Kontak awal pada awal rekaman atau setelah swing = heel_strike
            if (start == 0 or labels[start - 1] == SWING_PHASE) and labels[start] == "flat":
                if (end - start) >= 3:
                    labels[start] = "heel_strike"
            seen_flat = False
            flat_idx: List[int] = []
            for i in range(start, end):
                if labels[i] == "flat":
                    seen_flat = True
                    flat_idx.append(i)
                elif labels[i] == "heel_strike" and seen_flat:
                    labels[i] = "flat"
                    flat_idx.append(i)
            if not flat_idx:
                continue
            contra_swing = [
                i for i in flat_idx if contra_raw is not None and contra_raw[i] == SWING_PHASE
            ]
            if contra_swing and contra_swing[0] > flat_idx[0]:
                first_single = contra_swing[0]
                for i in flat_idx:
                    labels[i] = "foot_flat" if i < first_single else "midstance"
            elif len(flat_idx) >= 2:
                cut = max(1, int(round(len(flat_idx) / 3.0)))
                for k, i in enumerate(flat_idx):
                    labels[i] = "foot_flat" if k < cut else "midstance"
            else:
                labels[flat_idx[0]] = "midstance"
        assert len(labels) == n
        return labels

    def detect_phases(
        self,
        samples: List[dict],
        sample_fps: float = 30.0,
        contact_threshold: float = 0.2,
        heel_off_threshold: float = 0.5,
    ) -> GaitPhaseReport:
        """Deteksi fase gait per frame per tungkai + durasi & simetri per fase.

        Sinyal: y tumit (29/30) dan y jari kaki (31/32) dari ``analyze_frame``. Tinggi
        dinormalisasi per tungkai (0 = tanah). Bekerja pada side view maupun frontal view
        (gerak vertikal kaki terlihat di kedua bidang). Tanpa data jari kaki → mode
        ``heel_only`` (heel_off diperkirakan dari kenaikan tumit awal).
        """
        if len(samples) < 5:
            raise ValueError("Data gait terlalu sedikit untuk deteksi fase (min 5 frame).")
        if not all("heel_l_y" in s and "heel_r_y" in s for s in samples):
            raise ValueError("Sampel gait butuh heel_l_y & heel_r_y.")

        times = np.array([float(s.get("time_s", i / max(sample_fps, 1.0))) for i, s in enumerate(samples)])
        has_toe = all("toe_l_y" in s and "toe_r_y" in s for s in samples)
        method = "heel_toe" if has_toe else "heel_only"
        sig = {
            leg: (
                np.array([s[f"heel_{k}_y"] for s in samples], dtype=float),
                np.array([s[f"toe_{k}_y"] for s in samples], dtype=float) if has_toe else None,
            )
            for leg, k in (("left", "l"), ("right", "r"))
        }
        raw = {
            leg: self._leg_raw_labels(heel, toe, contact_threshold, heel_off_threshold)
            for leg, (heel, toe) in sig.items()
        }
        n = len(samples)
        labels: Dict[str, List[str]] = {}
        for leg, contra in (("left", "right"), ("right", "left")):
            if raw[leg] is None:
                labels[leg] = ["midstance"] * n  # tungkai statis (menapak terus)
            else:
                labels[leg] = self._refine_leg_labels(raw[leg], raw[contra])

        diffs = np.diff(times)
        default_dt = float(np.median(diffs)) if len(diffs) else 1.0 / max(sample_fps, 1.0)
        frame_dt = np.append(diffs, default_dt)

        events: List[GaitPhaseEvent] = []
        durations: Dict[str, Dict[str, float]] = {}
        percents: Dict[str, Dict[str, float]] = {}
        cycles: Dict[str, int] = {}
        stance_pct: Dict[str, float] = {}
        for leg in ("left", "right"):
            leg_runs = _runs(labels[leg])
            for lab, start, _end in leg_runs:
                if start > 0:
                    events.append(GaitPhaseEvent(round(float(times[start]), 3), start, leg, lab))
            hs = [start for lab, start, _ in leg_runs if lab == "heel_strike"]
            per_cycle_s: List[Dict[str, float]] = []
            per_cycle_pct: List[Dict[str, float]] = []
            for a, b in zip(hs[:-1], hs[1:]):
                cycle_t = float(times[b] - times[a])
                if cycle_t <= 1e-6:
                    continue
                d = {ph: 0.0 for ph in ALL_PHASES}
                for i in range(a, b):
                    d[labels[leg][i]] += float(frame_dt[i])
                per_cycle_s.append(d)
                per_cycle_pct.append({ph: 100.0 * v / cycle_t for ph, v in d.items()})
            cycles[leg] = len(per_cycle_s)
            if per_cycle_s:
                durations[leg] = {
                    ph: round(float(np.mean([c[ph] for c in per_cycle_s])), 3) for ph in ALL_PHASES
                }
                percents[leg] = {
                    ph: round(float(np.mean([c[ph] for c in per_cycle_pct])), 1) for ph in ALL_PHASES
                }
                stance_pct[leg] = round(sum(percents[leg][ph] for ph in GAIT_PHASES), 1)
        events.sort(key=lambda e: (e.frame_index, e.leg))

        symmetry: Dict[str, float] = {}
        sym_index: Dict[str, float] = {}
        if "left" in durations and "right" in durations:
            for ph in ALL_PHASES:
                left_v, right_v = durations["left"][ph], durations["right"][ph]
                total = left_v + right_v
                if total > 1e-6:
                    symmetry[ph] = round(float(np.clip(1.0 - abs(left_v - right_v) / total, 0.0, 1.0)), 2)
                    sym_index[ph] = round(float(abs(left_v - right_v) / (0.5 * total) * 100.0), 1)
        overall = round(float(np.mean(list(symmetry.values()))), 2) if symmetry else None

        report = GaitPhaseReport(
            times_s=[round(float(t), 3) for t in times],
            labels_left=labels["left"],
            labels_right=labels["right"],
            events=events,
            cycles_left=cycles.get("left", 0),
            cycles_right=cycles.get("right", 0),
            phase_duration_s=durations,
            phase_percent=percents,
            phase_symmetry=symmetry,
            phase_symmetry_index=sym_index,
            overall_phase_symmetry=overall,
            stance_percent=stance_pct,
            method=method,
        )
        report.recommendations = self._phase_recommendations(report)
        return report

    @staticmethod
    def _phase_recommendations(rep: GaitPhaseReport) -> List[str]:
        recs: List[str] = []
        if rep.cycles_left == 0 and rep.cycles_right == 0:
            return [
                "Siklus gait belum terdeteksi — rekam minimal 2–3 langkah penuh dengan kaki "
                "(tumit & jari) terlihat jelas."
            ]
        for ph, sym in rep.phase_symmetry.items():
            if sym < 0.8:
                l_s = rep.phase_duration_s["left"][ph]
                r_s = rep.phase_duration_s["right"][ph]
                recs.append(
                    f"Asimetri fase {PHASE_LABELS_ID[ph]}: kiri {l_s:.2f}s vs kanan {r_s:.2f}s "
                    f"(simetri {sym:.2f}). Evaluasi kelemahan/nyeri unilateral."
                )
        leg_id = {"left": "kiri", "right": "kanan"}
        for leg, pct in rep.stance_percent.items():
            if pct > 65.0:
                recs.append(
                    f"Fase stance {leg_id[leg]} memanjang ({pct:.0f}% siklus, normal ±60%) — "
                    "kemungkinan strategi protektif/keseimbangan."
                )
            elif pct < 55.0:
                recs.append(
                    f"Fase stance {leg_id[leg]} memendek ({pct:.0f}% siklus, normal ±60%) — "
                    "curigai nyeri/penghindaran beban pada tungkai ini."
                )
        if rep.method == "heel_toe":
            for leg in ("left", "right"):
                pct = rep.phase_percent.get(leg, {})
                if pct and pct.get("heel_strike", 0.0) == 0.0 and pct.get("heel_off", 0.0) > 0.0:
                    recs.append(
                        f"Heel strike {leg_id[leg]} tidak terdeteksi (kontak awal dengan forefoot / "
                        "foot flat) — evaluasi dorsofleksor ankle (drop foot)."
                    )
        if not recs:
            recs.append("Pola fase gait simetris dan dalam batas wajar.")
        return recs

    def _collect_samples(
        self, video_path: str, sample_fps: int, max_frames: int, pixel_scale: Optional[float] = None
    ) -> tuple:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot read video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_interval = max(1, int(round(fps / max(sample_fps, 1))))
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
                    sample = self.analyze_frame(
                        frame,
                        pixel_scale=pixel_scale,
                        timestamp_ms=base_ts + int(round(time_s * 1000.0)),
                        time_s=time_s,
                    )
                    if sample is not None:
                        sample.pop("landmarks", None)
                        samples.append(sample)
                frame_idx += 1
        finally:
            cap.release()
        return samples, fps / sample_interval

    def analyze_video_phases(
        self, video_path: str, sample_fps: int = 30, max_frames: int = 1500
    ) -> GaitPhaseReport:
        """Deteksi fase gait dari video (fps tinggi disarankan; fase heel strike ±0.1 s)."""
        samples, eff_fps = self._collect_samples(video_path, sample_fps, max_frames)
        if len(samples) < 10:
            raise ValueError("Not enough valid frames. Ensure full gait cycle with feet visible.")
        return self.detect_phases(samples, sample_fps=eff_fps)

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
    video_path: str, pixel_scale: Optional[float] = None, model_path: Optional[str] = None
) -> GaitMetrics:
    analyzer = GaitAnalyzer(pixel_scale=pixel_scale, model_path=model_path)
    try:
        return analyzer.analyze_video(video_path)
    finally:
        analyzer.close()
