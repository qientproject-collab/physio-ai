"""Modul asesmen Range of Motion (ROM) klinis per sendi berbasis JOINTS_25.

Menggunakan definisi anatomi JOINTS_25 dari src.analysis.movement.MovementAnalyzer,
membandingkan ROM terukur terhadap ambang batas klinis per sendi (AAOS, Norkin & White,
PMC11233611, PMC13730411), serta menghasilkan rom_table berstatus 'normal' / 'restricted'
dengan kode warna untuk visualisasi klinis.
"""

import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "aim_physio_mpl"))

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd

from src.analysis.movement import DEFAULT_MODEL_PATH, MovementAnalyzer, _validate_model_path

JOINTS_25: Tuple[str, ...] = MovementAnalyzer.JOINTS_25


@dataclass(frozen=True)
class ClinicalROMThreshold:
    """Ambang batas ROM klinis untuk satu sendi/gerakan."""

    joint: str
    label: str
    min_normal_deg: float
    normal_max_deg: float
    plane: str = "sagittal"
    reference: str = "AAOS / Norkin & White"

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Referensi klinis ROM untuk seluruh 22 sendi aktif di JOINTS_25 (+ 4 alias legacy)
CLINICAL_ROM_THRESHOLDS: Dict[str, ClinicalROMThreshold] = {
    # JOINTS_10
    "shoulder_flex": ClinicalROMThreshold(
        "shoulder_flex", "Fleksi Bahu", 150.0, 180.0, "sagittal", "AAOS / Norkin & White"
    ),
    "elbow_flex": ClinicalROMThreshold(
        "elbow_flex", "Fleksi Siku", 130.0, 150.0, "sagittal", "AAOS / Norkin & White"
    ),
    "hip_flex": ClinicalROMThreshold(
        "hip_flex", "Fleksi Panggul", 100.0, 120.0, "sagittal", "AAOS / Norkin & White"
    ),
    "knee_flex": ClinicalROMThreshold(
        "knee_flex", "Fleksi Lutut", 115.0, 135.0, "sagittal", "AAOS / PMC13730411"
    ),
    "ankle_flex": ClinicalROMThreshold(
        "ankle_flex", "Dorsifleksi Pergelangan Kaki", 15.0, 25.0, "sagittal", "AAOS / Norkin & White"
    ),
    "ankle": ClinicalROMThreshold(
        "ankle", " Pergelangan Kaki (Ankle)", 15.0, 30.0, "sagittal", "AAOS"
    ),
    "heel": ClinicalROMThreshold(
        "heel", "Kalkaneus / Tumit (Heel)", 25.0, 45.0, "sagittal", "Norkin & White"
    ),
    "midfoot": ClinicalROMThreshold(
        "midfoot", "Midfoot / Arkus Kaki", 20.0, 40.0, "sagittal", "Norkin & White"
    ),
    "knee_lateral": ClinicalROMThreshold(
        "knee_lateral", "Lutut Frontal Lateral", 10.0, 25.0, "frontal", "PMC13730411"
    ),
    "knee_medial": ClinicalROMThreshold(
        "knee_medial", "Lutut Frontal Medial", 10.0, 25.0, "frontal", "PMC13730411"
    ),
    # Ekspansi JOINTS_25
    "shoulder_abduction": ClinicalROMThreshold(
        "shoulder_abduction", "Abduksi Bahu", 150.0, 180.0, "frontal", "AAOS / Norkin & White"
    ),
    "elbow_extension": ClinicalROMThreshold(
        "elbow_extension", "Ekstensi Siku (Busur Gerak)", 120.0, 145.0, "sagittal", "AAOS"
    ),
    "hip_extension": ClinicalROMThreshold(
        "hip_extension", "Ekstensi Panggul", 15.0, 30.0, "sagittal", "AAOS / Norkin & White"
    ),
    "knee_extension": ClinicalROMThreshold(
        "knee_extension", "Ekstensi Lutut (Busur Gerak)", 110.0, 135.0, "sagittal", "AAOS / PMC13730411"
    ),
    "ankle_plantarflexion": ClinicalROMThreshold(
        "ankle_plantarflexion", "Plantarfleksi Pergelangan Kaki", 35.0, 50.0, "sagittal", "AAOS"
    ),
    "scapular_retraction": ClinicalROMThreshold(
        "scapular_retraction", "Retraksi Skapula", 25.0, 45.0, "transverse", "Norkin & White"
    ),
    "cervical_flexion": ClinicalROMThreshold(
        "cervical_flexion", "Fleksi Servikal", 35.0, 50.0, "sagittal", "AAOS / PMC11233611"
    ),
    "cervical_extension": ClinicalROMThreshold(
        "cervical_extension", "Ekstensi Servikal", 45.0, 60.0, "sagittal", "AAOS / PMC11233611"
    ),
    "thoracic_flexion": ClinicalROMThreshold(
        "thoracic_flexion", "Fleksi Torakal", 30.0, 45.0, "sagittal", "PMC11233611"
    ),
    "thoracic_extension": ClinicalROMThreshold(
        "thoracic_extension", "Ekstensi Torakal", 15.0, 25.0, "sagittal", "PMC11233611"
    ),
    "lumbar_flexion": ClinicalROMThreshold(
        "lumbar_flexion", "Fleksi Lumbal", 40.0, 60.0, "sagittal", "AAOS / PMC11233611"
    ),
    "lumbar_extension": ClinicalROMThreshold(
        "lumbar_extension", "Ekstensi Lumbal", 15.0, 25.0, "sagittal", "AAOS / PMC11233611"
    ),
    # Alias kompatibilitas sendi dasar MovementAnalyzer
    "knee": ClinicalROMThreshold(
        "knee", "Lutut (Knee)", 115.0, 135.0, "sagittal", "AAOS / PMC13730411"
    ),
    "hip": ClinicalROMThreshold(
        "hip", "Panggul (Hip)", 100.0, 120.0, "sagittal", "AAOS"
    ),
    "elbow": ClinicalROMThreshold(
        "elbow", "Siku (Elbow)", 130.0, 150.0, "sagittal", "AAOS"
    ),
    "shoulder": ClinicalROMThreshold(
        "shoulder", "Bahu (Shoulder)", 150.0, 180.0, "sagittal", "AAOS"
    ),
}


def get_clinical_threshold(joint: str) -> ClinicalROMThreshold:
    """Ambil konfigurasi ambang batas ROM klinis untuk sendi tertentu."""
    if joint in CLINICAL_ROM_THRESHOLDS:
        t = CLINICAL_ROM_THRESHOLDS[joint]
        return ClinicalROMThreshold(
            joint=t.joint,
            label=t.label.strip(),
            min_normal_deg=t.min_normal_deg,
            normal_max_deg=t.normal_max_deg,
            plane=t.plane,
            reference=t.reference,
        )
    if joint in MovementAnalyzer.JOINT_NORMS:
        min_n, max_n = MovementAnalyzer.JOINT_NORMS[joint]
        return ClinicalROMThreshold(
            joint=joint,
            label=joint.replace("_", " ").title(),
            min_normal_deg=float(min_n),
            normal_max_deg=float(max_n),
        )
    raise ValueError(
        f"Sendi '{joint}' tidak didukung. Pilih dari JOINTS_25: {list(JOINTS_25)}"
    )


@dataclass
class JointROMResult:
    """Hasil evaluasi ROM klinis untuk satu sendi."""

    joint: str
    label: str
    side: str
    measured_rom_deg: float
    min_angle_deg: float
    max_angle_deg: float
    threshold_min_deg: float
    normal_max_deg: float
    percent_of_normal: float
    deficit_deg: float
    status: str  # "normal" | "restricted"
    color: str   # "green" | "yellow" | "red"
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ROMAssessmentReport:
    """Laporan asesmen ROM multi-sendi beserta rom_table."""

    results: List[JointROMResult]
    rom_table: List[Dict[str, Any]]
    normal_count: int
    restricted_count: int
    overall_status: str  # "normal" | "restricted"
    recommendations: List[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Konversi rom_table ke pandas DataFrame untuk visualisasi tabel/grafik."""
        if not self.rom_table:
            return pd.DataFrame(
                columns=[
                    "joint",
                    "label",
                    "side",
                    "measured_rom_deg",
                    "min_angle_deg",
                    "max_angle_deg",
                    "threshold_min_deg",
                    "normal_max_deg",
                    "percent_of_normal",
                    "deficit_deg",
                    "status",
                    "color",
                ]
            )
        return pd.DataFrame(self.rom_table)


def assess_joint_rom(
    joint: str,
    measured_rom_deg: float,
    side: str = "left",
    min_angle_deg: Optional[float] = None,
    max_angle_deg: Optional[float] = None,
) -> JointROMResult:
    """Evaluasi satu nilai ROM terukur terhadap threshold klinis sendi (status: normal/restricted)."""
    thresh = get_clinical_threshold(joint)
    rom_val = max(0.0, float(measured_rom_deg))
    min_a = float(min_angle_deg) if min_angle_deg is not None else 0.0
    max_a = float(max_angle_deg) if max_angle_deg is not None else rom_val

    if rom_val >= thresh.min_normal_deg:
        status = "normal"
        color = "green"
        deficit = 0.0
        if rom_val > thresh.normal_max_deg * 1.1:
            rec = (
                f"{thresh.label} ({side}): ROM {rom_val:.1f}° memenuhi dan melampaui referensi "
                f"normal ({thresh.normal_max_deg:.0f}°); evaluasi stabilitas sendi bila ada keluhan."
            )
        else:
            rec = (
                f"{thresh.label} ({side}): ROM {rom_val:.1f}° dalam batas normal "
                f"(target klinis ≥ {thresh.min_normal_deg:.0f}°, referensi {thresh.normal_max_deg:.0f}°)."
            )
    else:
        status = "restricted"
        deficit = thresh.min_normal_deg - rom_val
        color = "yellow" if rom_val >= 0.75 * thresh.min_normal_deg else "red"
        rec = (
            f"{thresh.label} ({side}) terbatas/restricted: ROM {rom_val:.1f}° di bawah ambang "
            f"klinis {thresh.min_normal_deg:.0f}° (defisit {deficit:.1f}°). "
            "Disarankan latihan mobilisasi aktif-asistif dan peregangan bertahap."
        )

    pct = (rom_val / max(thresh.normal_max_deg, 1e-6)) * 100.0
    return JointROMResult(
        joint=joint,
        label=thresh.label,
        side=side,
        measured_rom_deg=round(rom_val, 1),
        min_angle_deg=round(min_a, 1),
        max_angle_deg=round(max_a, 1),
        threshold_min_deg=round(thresh.min_normal_deg, 1),
        normal_max_deg=round(thresh.normal_max_deg, 1),
        percent_of_normal=round(pct, 1),
        deficit_deg=round(deficit, 1),
        status=status,
        color=color,
        recommendation=rec,
    )


def build_rom_table(
    measured_roms: Dict[str, float],
    sides: Optional[Dict[str, str]] = None,
    joints: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Bangun DataFrame rom_table dari mapping {joint: measured_rom_deg}."""
    target_joints = list(joints) if joints is not None else [
        j for j in JOINTS_25 if j in measured_roms
    ]
    if not target_joints and measured_roms:
        target_joints = list(measured_roms.keys())

    rows: List[Dict[str, Any]] = []
    for joint in target_joints:
        if joint not in measured_roms:
            continue
        side = (sides or {}).get(joint, "left")
        res = assess_joint_rom(joint, measured_roms[joint], side=side)
        rows.append(
            {
                "joint": res.joint,
                "label": res.label,
                "side": res.side,
                "measured_rom_deg": res.measured_rom_deg,
                "threshold_min_deg": res.threshold_min_deg,
                "normal_max_deg": res.normal_max_deg,
                "percent_of_normal": res.percent_of_normal,
                "deficit_deg": res.deficit_deg,
                "status": res.status,
                "color": res.color,
            }
        )
    return pd.DataFrame(rows)


class ROMAnalyzer:
    """Analyzer ROM multi-sendi berbasis JOINTS_25 dan MediaPipe PoseLandmarker."""

    MODEL_PATH = DEFAULT_MODEL_PATH
    JOINTS = JOINTS_25

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = _validate_model_path(model_path or self.MODEL_PATH)
        self._landmarker: Optional[vision.PoseLandmarker] = None
        self._last_timestamp_ms: int = 0

    @property
    def landmarker(self) -> vision.PoseLandmarker:
        """Lazy loader PoseLandmarker mode VIDEO."""
        if self._landmarker is None:
            base_options = mp.tasks.BaseOptions(model_asset_path=self.model_path)
            opts = vision.PoseLandmarkerOptions(
                base_options=base_options,
                num_poses=1,
                running_mode=vision.RunningMode.VIDEO,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(opts)
        return self._landmarker

    def _next_timestamp_ms(self, hint_ms: Optional[int] = None) -> int:
        candidate = hint_ms if hint_ms is not None else int(time.monotonic() * 1000)
        ts = max(self._last_timestamp_ms + 1, int(candidate))
        self._last_timestamp_ms = ts
        return ts

    @staticmethod
    def _joint_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """Hitung sudut 3-titik anatomis (proximal - vertex - distal) dalam derajat."""
        a = p1 - p2
        b = p3 - p2
        cos_a = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

    @staticmethod
    def _select_triplet(
        pose_landmarks, joint: str, forced_side: Optional[str] = None
    ) -> Tuple[Tuple[int, int, int], str]:
        """Pilih triplet landmark kiri/kanan berdasarkan visibilitas atau sisi pilihan pengguna."""
        if joint not in MovementAnalyzer.JOINT_SIDES:
            raise ValueError(
                f"Sendi '{joint}' tidak ditemukan di MovementAnalyzer.JOINT_SIDES."
            )
        left_triplet, right_triplet = MovementAnalyzer.JOINT_SIDES[joint]
        if forced_side == "left":
            return left_triplet, "left"
        if forced_side == "right":
            return right_triplet, "right"
        left_vis = sum(float(getattr(pose_landmarks[i], "visibility", 1.0)) for i in left_triplet)
        right_vis = sum(float(getattr(pose_landmarks[i], "visibility", 1.0)) for i in right_triplet)
        if right_vis > left_vis + 0.05:
            return right_triplet, "right"
        return left_triplet, "left"

    def extract_joints_from_landmarks(
        self,
        pose_landmarks,
        w: int,
        h: int,
        joints: Optional[Sequence[str]] = None,
        side: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Ekstrak sudut instan seluruh sendi pilihan (default JOINTS_25) dari 33 landmark."""
        if side not in (None, "left", "right"):
            raise ValueError(f"Sisi '{side}' tidak valid. Pilih None, 'left', atau 'right'.")
        target_joints = list(joints) if joints is not None else list(self.JOINTS)
        joint_obs: Dict[str, Dict[str, Any]] = {}
        for joint in target_joints:
            (a, b, c), chosen_side = self._select_triplet(pose_landmarks, joint, forced_side=side)
            p1 = np.array([pose_landmarks[a].x * w, pose_landmarks[a].y * h], dtype=float)
            p2 = np.array([pose_landmarks[b].x * w, pose_landmarks[b].y * h], dtype=float)
            p3 = np.array([pose_landmarks[c].x * w, pose_landmarks[c].y * h], dtype=float)
            angle = self._joint_angle(p1, p2, p3)
            joint_obs[joint] = {
                "angle": round(float(angle), 1),
                "side": chosen_side,
                "triplet": (a, b, c),
                "points": (
                    (float(p1[0]), float(p1[1])),
                    (float(p2[0]), float(p2[1])),
                    (float(p3[0]), float(p3[1])),
                ),
            }
        return joint_obs

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        joints: Optional[Sequence[str]] = None,
        timestamp_ms: Optional[int] = None,
        side: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Analisis satu frame video/webcam dan hitung sudut seluruh sendi dalam satu inferensi."""
        target_joints = list(joints) if joints is not None else list(self.JOINTS)
        for j in target_joints:
            if j not in MovementAnalyzer.JOINT_SIDES:
                raise ValueError(f"Sendi '{j}' tidak didukung.")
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
        joint_obs = self.extract_joints_from_landmarks(
            lmk, w=w, h=h, joints=target_joints, side=side
        )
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
            "joints": joint_obs,
            "landmarks": landmarks,
        }

    @staticmethod
    def assess_angle_series(
        joint: str, angles: Sequence[float], side: str = "left"
    ) -> JointROMResult:
        """Hitung ROM dari deret waktu sudut satu sendi dan evaluasi status klinisnya."""
        if not angles:
            raise ValueError(f"Data sudut kosong untuk sendi '{joint}'.")
        arr = np.asarray(angles, dtype=float)
        if len(arr) >= 7:
            # Median filter 3-frame untuk meredam spike 1-frame tanpa memangkas puncak gerak nyata
            med = np.copy(arr)
            for idx in range(1, len(arr) - 1):
                med[idx] = float(np.median(arr[idx - 1 : idx + 2]))
            arr = med
        min_a = float(np.min(arr))
        max_a = float(np.max(arr))
        rom_deg = max(0.0, max_a - min_a)
        res = assess_joint_rom(
            joint=joint,
            measured_rom_deg=rom_deg,
            side=side,
            min_angle_deg=min_a,
            max_angle_deg=max_a,
        )
        if rom_deg < 10.0:  # sendi tidak digerakkan: jangan disebut terbatas
            res.status, res.color, res.deficit_deg = "not_assessed", "gray", 0.0
            res.recommendation = f"{res.label} ({side}): gerakan < 10°, tidak dinilai. Ulangi atau ukur manual."
        return res

    def summarize_joint_history(
        self,
        angle_history: Dict[str, Sequence[float]],
        sides: Optional[Dict[str, str]] = None,
        joints: Optional[Sequence[str]] = None,
    ) -> ROMAssessmentReport:
        """Susun ROMAssessmentReport lengkap beserta rom_table dari riwayat sudut per sendi."""
        ordered_joints = (
            list(joints)
            if joints is not None
            else [j for j in self.JOINTS if j in angle_history]
        )
        if not ordered_joints and angle_history:
            ordered_joints = list(angle_history.keys())

        results: List[JointROMResult] = []
        rom_table: List[Dict[str, Any]] = []
        for joint in ordered_joints:
            series = angle_history.get(joint)
            if not series:
                continue
            chosen_side = (sides or {}).get(joint, "left")
            res = self.assess_angle_series(joint, series, side=chosen_side)
            results.append(res)
            rom_table.append(
                {
                    "joint": res.joint,
                    "label": res.label,
                    "side": res.side,
                    "measured_rom_deg": res.measured_rom_deg,
                    "min_angle_deg": res.min_angle_deg,
                    "max_angle_deg": res.max_angle_deg,
                    "threshold_min_deg": res.threshold_min_deg,
                    "normal_max_deg": res.normal_max_deg,
                    "percent_of_normal": res.percent_of_normal,
                    "deficit_deg": res.deficit_deg,
                    "status": res.status,
                    "color": res.color,
                }
            )

        if not results:
            raise ValueError("Tidak ada data sudut sendi yang valid untuk dianalisis.")

        normal_count = sum(1 for r in results if r.status == "normal")
        restricted_count = sum(1 for r in results if r.status == "restricted")
        overall_status = "normal" if restricted_count == 0 else "restricted"
        recs = [r.recommendation for r in results if r.status == "restricted"]
        skipped = [r.recommendation for r in results if r.status == "not_assessed"]
        if skipped:
            recs += skipped
            if not restricted_count:
                overall_status = "not_assessed"
        if not recs:
            recs = [
                "Seluruh sendi yang dievaluasi memiliki ROM dalam batas klinis normal."
            ]

        return ROMAssessmentReport(
            results=results,
            rom_table=rom_table,
            normal_count=normal_count,
            restricted_count=restricted_count,
            overall_status=overall_status,
            recommendations=recs,
        )

    def analyze_video(
        self,
        video_path: str,
        joints: Optional[Sequence[str]] = None,
        sample_fps: int = 5,
        side: Optional[str] = None,
    ) -> ROMAssessmentReport:
        """Analisis ROM multi-sendi (default JOINTS_25) dari file video dalam satu pembacaan."""
        target_joints = list(joints) if joints is not None else list(self.JOINTS)
        for j in target_joints:
            if j not in MovementAnalyzer.JOINT_SIDES:
                raise ValueError(f"Sendi '{j}' tidak didukung.")
        if side not in (None, "left", "right"):
            raise ValueError(f"Sisi '{side}' tidak valid. Pilih None, 'left', atau 'right'.")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Tidak dapat membaca video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_interval = max(1, int(round(fps / max(sample_fps, 1))))
        base_ts = self._last_timestamp_ms + 1

        history: Dict[str, List[float]] = {j: [] for j in target_joints}
        side_votes: Dict[str, List[str]] = {j: [] for j in target_joints}
        frame_idx = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_interval == 0:
                    frame_ts = base_ts + int(round(frame_idx * 1000.0 / fps))
                    obs = self.analyze_frame(
                        frame, joints=target_joints, timestamp_ms=frame_ts, side=side
                    )
                    if obs is not None:
                        for j, jdata in obs["joints"].items():
                            history[j].append(float(jdata["angle"]))
                            side_votes[j].append(str(jdata["side"]))
                frame_idx += 1
        finally:
            cap.release()

        dominant_sides: Dict[str, str] = {}
        for j, votes in side_votes.items():
            if not votes:
                dominant_sides[j] = side or "left"
            else:
                right_cnt = sum(1 for v in votes if v == "right")
                dominant_sides[j] = "right" if right_cnt > len(votes) / 2 else "left"

        for j, votes in side_votes.items():  # jangan campur sudut kiri dan kanan
            history[j] = [a for a, v in zip(history[j], votes) if v == dominant_sides[j]]

        return self.summarize_joint_history(
            history, sides=dominant_sides, joints=target_joints
        )

    def close(self) -> None:
        """Tutup resource MediaPipe PoseLandmarker."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


def analyze_rom_from_video(
    video_path: str,
    joints: Optional[Sequence[str]] = None,
    sample_fps: int = 5,
    side: Optional[str] = None,
    model_path: Optional[str] = None,
) -> ROMAssessmentReport:
    """Fungsi pembantu untuk menjalankan asesmen ROM pada file video."""
    analyzer = ROMAnalyzer(model_path=model_path)
    try:
        return analyzer.analyze_video(
            video_path, joints=joints, sample_fps=sample_fps, side=side
        )
    finally:
        analyzer.close()
