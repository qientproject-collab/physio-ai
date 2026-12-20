"""Analisis postur duduk (sitting ergonomics) menggunakan MediaPipe Pose Landmarker.

Mendeteksi Craniovertebral Angle (CVA < 50° = Forward Head Posture), kemiringan bahu
(shoulder tilt), kemiringan kepala koronal, fleksi lumbal saat duduk, serta estimasi
jarak layar (screen distance proxy). Berjalan 100% lokal dengan pose_landmarker_heavy.task.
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

SIDE_VIEW_RATIO = 0.35
MIN_VISIBILITY = 0.35

# Ambang batas klinis ergonomi duduk (referensi: Yip et al., PubMed 40529117)
CVA_THRESHOLD_DEG = 50.0
SHOULDER_TILT_THRESHOLD_DEG = 5.0
HEAD_TILT_THRESHOLD_DEG = 10.0
LUMBAR_MILD_FLEXION_DEG = 15.0
LUMBAR_EXCESSIVE_FLEXION_DEG = 25.0
LUMBAR_RECLINED_DEG = -15.0
SCREEN_DIST_MIN_CM = 45.0
SCREEN_DIST_MAX_CM = 85.0
AVG_SHOULDER_WIDTH_CM = 38.0
AVG_TORSO_HEIGHT_CM = 45.0
WEBCAM_FOCAL_FACTOR = 0.85


def _validate_model_path(model_path: str) -> str:
    """Validasi keberadaan dan ukuran file model MediaPipe PoseLandmarker."""
    p = Path(model_path)
    if not p.is_file() or p.stat().st_size < 1024:
        raise FileNotFoundError(
            f"Valid MediaPipe PoseLandmarker model not found at '{model_path}'."
        )
    return str(p)


@dataclass
class SeatedReport:
    """Laporan hasil analisis postur duduk dan ergonomi kerja."""

    cva_deg: float
    forward_head: bool
    shoulder_tilt_deg: float
    head_tilt_deg: float
    lumbar_flexion_deg: float
    lumbar_status: str
    screen_distance_cm: float
    screen_distance_status: str
    screen_distance_ratio: float = 0.0
    view_plane: str = "frontal"
    ergonomic_score: float = 100.0
    posture_status: str = "normal"
    recommendations: List[str] = field(default_factory=list)
    raw_landmarks: dict = field(default_factory=dict)


class SeatedPostureAnalyzer:
    """Menganalisis postur duduk dari gambar, webcam live, maupun video menggunakan MediaPipe."""

    MODEL_PATH = DEFAULT_MODEL_PATH

    def __init__(
        self,
        model_path: Optional[str] = None,
        cva_threshold_deg: float = CVA_THRESHOLD_DEG,
    ):
        self.model_path = _validate_model_path(model_path or self.MODEL_PATH)
        self.cva_threshold_deg = float(cva_threshold_deg)
        self._image_landmarker: Optional[vision.PoseLandmarker] = None
        self._video_landmarker: Optional[vision.PoseLandmarker] = None
        self._last_timestamp_ms: int = 0

    @property
    def image_landmarker(self) -> vision.PoseLandmarker:
        """Lazy loader PoseLandmarker untuk mode IMAGE."""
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
        """Lazy loader PoseLandmarker untuk mode VIDEO / webcam."""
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
        """Pastikan timestamp MediaPipe VIDEO selalu naik secara monotonik."""
        candidate = hint_ms if hint_ms is not None else int(time.monotonic() * 1000)
        ts = max(self._last_timestamp_ms + 1, int(candidate))
        self._last_timestamp_ms = ts
        return ts

    def analyze_image(self, image_bgr: np.ndarray) -> SeatedReport:
        """Analisis satu gambar statis postur duduk; raise ValueError bila tidak valid."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Gambar kosong atau tidak valid.")
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self.image_landmarker.detect(mp_image)
        if not result.pose_landmarks:
            raise ValueError("Subjek tidak terdeteksi pada gambar.")

        return self._compute_report(result.pose_landmarks[0], w, h)

    def analyze_frame(
        self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None
    ) -> Optional[SeatedReport]:
        """Analisis satu frame webcam/video secara streaming; return None jika subjek belum terlihat."""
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

    def analyze_video_timeline(
        self, video_path: str, sample_fps: int = 5, max_frames: int = 300
    ) -> List[SeatedReport]:
        """Ekstrak daftar SeatedReport per frame tersampel dari file video."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Tidak dapat membaca video: {video_path}")

        reports: List[SeatedReport] = []
        frame_idx = 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_interval = max(1, int(round(fps / max(sample_fps, 1))))
        base_ts = self._last_timestamp_ms + 1

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_interval == 0 and len(reports) < max_frames:
                    frame_ts = base_ts + int(round(frame_idx * 1000.0 / fps))
                    rep = self.analyze_frame(frame, timestamp_ms=frame_ts)
                    if rep is not None:
                        reports.append(rep)
                frame_idx += 1
        finally:
            cap.release()

        return reports

    def summarize_reports(self, reports: List[SeatedReport]) -> SeatedReport:
        """Ringkas kumpulan SeatedReport dari sesi video atau webcam menjadi satu laporan."""
        if not reports:
            raise ValueError("Tidak ada frame postur duduk yang terdeteksi dalam sesi/video.")

        cva_mean = float(np.mean([r.cva_deg for r in reports]))
        shoulder_mean = float(np.mean([r.shoulder_tilt_deg for r in reports]))
        head_mean = float(np.mean([r.head_tilt_deg for r in reports]))
        lumbar_mean = float(np.mean([r.lumbar_flexion_deg for r in reports]))
        dist_mean = float(np.mean([r.screen_distance_cm for r in reports]))
        ratio_mean = float(np.mean([r.screen_distance_ratio for r in reports]))
        score_mean = float(np.mean([r.ergonomic_score for r in reports]))

        side_votes = sum(1 for r in reports if r.view_plane == "side")
        view_plane = "side" if side_votes > len(reports) / 2 else "frontal"

        not_assessed_votes = sum(1 for r in reports if r.lumbar_status == "not_assessed")
        hips_visible = not_assessed_votes <= len(reports) / 2

        forward_head = bool(cva_mean < self.cva_threshold_deg)
        lumbar_status = self._classify_lumbar(lumbar_mean, hips_visible=hips_visible)
        dist_status = self._classify_screen_distance(dist_mean)
        posture_status = self._classify_posture_status(
            forward_head=forward_head,
            shoulder_tilt=shoulder_mean,
            lumbar_status=lumbar_status,
            dist_status=dist_status,
        )
        recs = self._generate_recommendations(
            cva_deg=round(cva_mean, 1),
            forward_head=forward_head,
            shoulder_tilt=round(shoulder_mean, 1),
            head_tilt=round(head_mean, 1),
            lumbar_flexion=round(lumbar_mean, 1),
            lumbar_status=lumbar_status,
            screen_distance_cm=round(dist_mean, 1),
            screen_distance_status=dist_status,
        )

        return SeatedReport(
            cva_deg=round(cva_mean, 1),
            forward_head=forward_head,
            shoulder_tilt_deg=round(shoulder_mean, 1),
            head_tilt_deg=round(head_mean, 1),
            lumbar_flexion_deg=round(lumbar_mean, 1),
            lumbar_status=lumbar_status,
            screen_distance_cm=round(dist_mean, 1),
            screen_distance_status=dist_status,
            screen_distance_ratio=round(ratio_mean, 3),
            view_plane=view_plane,
            ergonomic_score=round(score_mean, 1),
            posture_status=posture_status,
            recommendations=recs,
            raw_landmarks=reports[-1].raw_landmarks,
        )

    def analyze_video(
        self, video_path: str, sample_fps: int = 5, max_frames: int = 300
    ) -> SeatedReport:
        """Analisis video postur duduk dan kembalikan ringkasan SeatedReport."""
        reports = self.analyze_video_timeline(
            video_path, sample_fps=sample_fps, max_frames=max_frames
        )
        return self.summarize_reports(reports)

    def _compute_report(self, pose_landmarks, w: int, h: int) -> SeatedReport:
        """Hitung CVA, shoulder tilt, lumbar flexion, dan screen distance proxy dari 33 landmark."""
        lm = self._extract_landmarks(pose_landmarks, w, h)

        NOSE, LEFT_EAR, RIGHT_EAR = 0, 7, 8
        LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
        LEFT_HIP, RIGHT_HIP = 23, 24

        shoulder_l = np.array([lm[LEFT_SHOULDER]["x"], lm[LEFT_SHOULDER]["y"]], dtype=float)
        shoulder_r = np.array([lm[RIGHT_SHOULDER]["x"], lm[RIGHT_SHOULDER]["y"]], dtype=float)
        mid_shoulder = (shoulder_l + shoulder_r) / 2.0
        shoulder_width = float(np.linalg.norm(shoulder_l - shoulder_r))

        nose = np.array([lm[NOSE]["x"], lm[NOSE]["y"]], dtype=float)
        ear_l = np.array([lm[LEFT_EAR]["x"], lm[LEFT_EAR]["y"]], dtype=float)
        ear_r = np.array([lm[RIGHT_EAR]["x"], lm[RIGHT_EAR]["y"]], dtype=float)
        mid_ear = (ear_l + ear_r) / 2.0

        hips_visible = (
            lm[LEFT_HIP]["visibility"] >= MIN_VISIBILITY
            and lm[RIGHT_HIP]["visibility"] >= MIN_VISIBILITY
        )
        hip_l = np.array([lm[LEFT_HIP]["x"], lm[LEFT_HIP]["y"]], dtype=float)
        hip_r = np.array([lm[RIGHT_HIP]["x"], lm[RIGHT_HIP]["y"]], dtype=float)
        mid_hip = (hip_l + hip_r) / 2.0

        if hips_visible:
            torso_len = max(float(np.linalg.norm(mid_shoulder - mid_hip)), 1e-6)
            view_plane = "side" if shoulder_width < SIDE_VIEW_RATIO * torso_len else "frontal"
        else:
            head_neck_len = max(float(mid_shoulder[1] - mid_ear[1]), 1.0)
            view_plane = "side" if shoulder_width < 0.65 * head_neck_len else "frontal"

        # 1. Shoulder tilt & coronal head tilt
        shoulder_tilt = self._angle_to_horizontal(shoulder_l, shoulder_r) if view_plane == "frontal" else 0.0
        head_tilt = self._coronal_head_tilt(ear_l, ear_r) if view_plane == "frontal" else 0.0

        # 2. Craniovertebral Angle (CVA) & Forward Head Posture (< 50°)
        cva_deg = self._compute_cva(
            lm=lm,
            view_plane=view_plane,
            mid_shoulder=mid_shoulder,
            shoulder_width=shoulder_width,
            nose=nose,
            ear_l=ear_l,
            ear_r=ear_r,
            w=w,
        )
        forward_head = bool(cva_deg < self.cva_threshold_deg)

        # 3. Lumbar flexion saat duduk
        lumbar_flexion = self._compute_lumbar_flexion(
            lm=lm,
            view_plane=view_plane,
            hips_visible=hips_visible,
            mid_shoulder=mid_shoulder,
            mid_hip=mid_hip,
            shoulder_width=shoulder_width,
            nose=nose,
            w=w,
        )
        lumbar_status = self._classify_lumbar(lumbar_flexion, hips_visible=hips_visible)

        # 4. Screen distance proxy (estimasi jarak mata/bahu ke kamera/layar dalam cm)
        screen_distance_cm, screen_distance_ratio = self._compute_screen_distance_proxy(
            view_plane=view_plane,
            hips_visible=hips_visible,
            shoulder_width=shoulder_width,
            mid_shoulder=mid_shoulder,
            mid_hip=mid_hip,
            mid_ear=mid_ear,
            w=w,
            h=h,
        )
        screen_distance_status = self._classify_screen_distance(screen_distance_cm)

        # 5. Skor ergonomi & status keseluruhan
        ergonomic_score = self._compute_ergonomic_score(
            cva_deg=cva_deg,
            forward_head=forward_head,
            shoulder_tilt=shoulder_tilt,
            head_tilt=head_tilt,
            lumbar_status=lumbar_status,
            screen_distance_status=screen_distance_status,
        )
        posture_status = self._classify_posture_status(
            forward_head=forward_head,
            shoulder_tilt=shoulder_tilt,
            lumbar_status=lumbar_status,
            dist_status=screen_distance_status,
        )

        cva_r = round(float(cva_deg), 1)
        sh_r = round(float(shoulder_tilt), 1)
        hd_r = round(float(head_tilt), 1)
        lum_r = round(float(lumbar_flexion), 1)
        dist_r = round(float(screen_distance_cm), 1)

        recommendations = self._generate_recommendations(
            cva_deg=cva_r,
            forward_head=forward_head,
            shoulder_tilt=sh_r,
            head_tilt=hd_r,
            lumbar_flexion=lum_r,
            lumbar_status=lumbar_status,
            screen_distance_cm=dist_r,
            screen_distance_status=screen_distance_status,
        )

        return SeatedReport(
            cva_deg=cva_r,
            forward_head=forward_head,
            shoulder_tilt_deg=sh_r,
            head_tilt_deg=hd_r,
            lumbar_flexion_deg=lum_r,
            lumbar_status=lumbar_status,
            screen_distance_cm=dist_r,
            screen_distance_status=screen_distance_status,
            screen_distance_ratio=round(float(screen_distance_ratio), 3),
            view_plane=view_plane,
            ergonomic_score=ergonomic_score,
            posture_status=posture_status,
            recommendations=recommendations,
            raw_landmarks=lm,
        )

    def _compute_cva(
        self,
        *,
        lm: dict,
        view_plane: str,
        mid_shoulder: np.ndarray,
        shoulder_width: float,
        nose: np.ndarray,
        ear_l: np.ndarray,
        ear_r: np.ndarray,
        w: int,
    ) -> float:
        """Hitung Craniovertebral Angle (CVA) pada bidang sagital (side) atau proxy 3D/2D (frontal)."""
        if view_plane == "side":
            ear = ear_l if lm[7]["visibility"] >= lm[8]["visibility"] else ear_r
            facing = 1.0 if (nose[0] - mid_shoulder[0]) >= 0 else -1.0
            dx_forward = float((ear[0] - mid_shoulder[0]) * facing)
            dy_up = float(mid_shoulder[1] - ear[1])
            if dy_up <= 0.0:
                return 0.0
            if dx_forward <= 0.0:
                return 90.0
            angle = float(np.degrees(np.arctan2(dy_up, dx_forward)))
            return float(np.clip(angle, 0.0, 90.0))

        # Frontal view: kombinasikan proyeksi kedalaman z (ear maju terhadap bahu) & kompresi leher 2D
        mid_ear = (ear_l + ear_r) / 2.0
        dy_up = float(mid_shoulder[1] - mid_ear[1])
        if dy_up <= 0.0:
            return 0.0

        mid_shoulder_z = (lm[11]["z"] + lm[12]["z"]) / 2.0
        mid_ear_z = (lm[7]["z"] + lm[8]["z"]) / 2.0
        dz_forward_px = max(0.0, float((mid_shoulder_z - mid_ear_z) * w))

        expected_neck_h = 0.42 * max(shoulder_width, 1.0)
        if dy_up < expected_neck_h:
            foreshortening_px = float(np.sqrt(max(0.0, expected_neck_h ** 2 - dy_up ** 2)))
        else:
            foreshortening_px = 0.0

        baseline_px = 0.40 * dy_up
        anterior_px = baseline_px + 1.5 * dz_forward_px + foreshortening_px
        angle = float(np.degrees(np.arctan2(dy_up, max(anterior_px, 1e-6))))
        return float(np.clip(angle, 0.0, 90.0))

    def _compute_lumbar_flexion(
        self,
        *,
        lm: dict,
        view_plane: str,
        hips_visible: bool,
        mid_shoulder: np.ndarray,
        mid_hip: np.ndarray,
        shoulder_width: float,
        nose: np.ndarray,
        w: int,
    ) -> float:
        """Hitung sudut fleksi lumbal/trunk terhadap sumbu vertikal saat duduk."""
        if not hips_visible:
            return 0.0

        spinal_vec = mid_shoulder - mid_hip
        dy_torso = float(mid_hip[1] - mid_shoulder[1])
        if dy_torso <= 1e-3:
            return 45.0

        if view_plane == "side":
            facing = 1.0 if (nose[0] - mid_shoulder[0]) >= 0 else -1.0
            return float(np.degrees(np.arctan2(spinal_vec[0] * facing, dy_torso)))

        # Frontal view: deteksi bungkuk ke depan dari perbedaan depth z bahu-pinggul atau foreshortening
        mid_shoulder_z = (lm[11]["z"] + lm[12]["z"]) / 2.0
        mid_hip_z = (lm[23]["z"] + lm[24]["z"]) / 2.0
        dz_trunk_px = float((mid_hip_z - mid_shoulder_z) * w)
        if abs(dz_trunk_px) >= 1.0:
            return float(np.degrees(np.arctan2(dz_trunk_px, dy_torso)))

        expected_torso_h = 0.92 * max(shoulder_width, 1.0)
        if dy_torso < expected_torso_h:
            return float(np.degrees(np.arccos(np.clip(dy_torso / expected_torso_h, 0.0, 1.0))))
        return 0.0

    def _compute_screen_distance_proxy(
        self,
        *,
        view_plane: str,
        hips_visible: bool,
        shoulder_width: float,
        mid_shoulder: np.ndarray,
        mid_hip: np.ndarray,
        mid_ear: np.ndarray,
        w: int,
        h: int,
    ) -> tuple[float, float]:
        """Estimasi jarak subjek ke layar/kamera (cm) menggunakan model pinhole & proporsi anatomi."""
        focal_px = WEBCAM_FOCAL_FACTOR * max(float(w), 1.0)
        if view_plane == "frontal" and shoulder_width > 1.0:
            ref_cm = AVG_SHOULDER_WIDTH_CM
            ref_px = shoulder_width
            ratio = shoulder_width / max(float(w), 1.0)
        else:
            if hips_visible:
                ref_px = max(float(np.linalg.norm(mid_shoulder - mid_hip)), 1.0)
            else:
                ref_px = max(float(mid_shoulder[1] - mid_ear[1]) * 1.8, 1.0)
            ref_cm = AVG_TORSO_HEIGHT_CM
            ratio = ref_px / max(float(h), 1.0)

        dist_cm = float(np.clip((ref_cm * focal_px) / max(ref_px, 1.0), 15.0, 300.0))
        return dist_cm, ratio

    @staticmethod
    def _classify_lumbar(lumbar_flexion_deg: float, hips_visible: bool = True) -> str:
        """Klasifikasikan status fleksi lumbal saat duduk."""
        if not hips_visible:
            return "not_assessed"
        if lumbar_flexion_deg > LUMBAR_EXCESSIVE_FLEXION_DEG:
            return "excessive_flexion"
        if lumbar_flexion_deg > LUMBAR_MILD_FLEXION_DEG:
            return "mild_flexion"
        if lumbar_flexion_deg < LUMBAR_RECLINED_DEG:
            return "reclined_slouch"
        return "normal"

    @staticmethod
    def _classify_screen_distance(screen_distance_cm: float) -> str:
        """Klasifikasikan jarak layar ergonomis (optimal: 45–85 cm)."""
        if screen_distance_cm < SCREEN_DIST_MIN_CM:
            return "too_close"
        if screen_distance_cm <= SCREEN_DIST_MAX_CM:
            return "optimal"
        return "too_far"

    @staticmethod
    def _classify_posture_status(
        *,
        forward_head: bool,
        shoulder_tilt: float,
        lumbar_status: str,
        dist_status: str,
    ) -> str:
        """Tentukan status postur duduk keseluruhan."""
        if (
            forward_head
            or abs(shoulder_tilt) > SHOULDER_TILT_THRESHOLD_DEG
            or lumbar_status not in ("normal", "not_assessed")
            or dist_status == "too_close"
        ):
            return "needs_correction"
        return "normal"

    def _compute_ergonomic_score(
        self,
        *,
        cva_deg: float,
        forward_head: bool,
        shoulder_tilt: float,
        head_tilt: float,
        lumbar_status: str,
        screen_distance_status: str,
    ) -> float:
        """Hitung skor ergonomi duduk (0–100)."""
        penalty = 0.0
        if forward_head:
            penalty += min(35.0, (self.cva_threshold_deg - cva_deg) * 1.5 + 10.0)
        if abs(shoulder_tilt) > SHOULDER_TILT_THRESHOLD_DEG:
            penalty += min(20.0, (abs(shoulder_tilt) - SHOULDER_TILT_THRESHOLD_DEG) * 2.0)
        if abs(head_tilt) > HEAD_TILT_THRESHOLD_DEG:
            penalty += min(15.0, (abs(head_tilt) - HEAD_TILT_THRESHOLD_DEG) * 1.5)
        if lumbar_status == "excessive_flexion":
            penalty += 30.0
        elif lumbar_status in ("mild_flexion", "reclined_slouch"):
            penalty += 15.0
        if screen_distance_status == "too_close":
            penalty += 15.0
        elif screen_distance_status == "too_far":
            penalty += 5.0
        return round(max(0.0, 100.0 - penalty), 1)

    @staticmethod
    def _extract_landmarks(pose_landmarks, w: int, h: int) -> dict:
        """Konversi landmark ternormalisasi MediaPipe ke koordinat piksel."""
        lm = {}
        for i, lmk in enumerate(pose_landmarks):
            lm[i] = {
                "x": float(lmk.x * w),
                "y": float(lmk.y * h),
                "z": float(getattr(lmk, "z", 0.0)),
                "visibility": float(getattr(lmk, "visibility", 1.0)),
            }
        return lm

    @staticmethod
    def _angle_to_horizontal(p_left: np.ndarray, p_right: np.ndarray) -> float:
        """Sudut kemiringan garis kiri-kanan terhadap horizontal (>0° = sisi kiri lebih rendah)."""
        dx = abs(float(p_left[0] - p_right[0]))
        dy = float(p_left[1] - p_right[1])
        return float(np.degrees(np.arctan2(dy, max(dx, 1e-6))))

    @staticmethod
    def _coronal_head_tilt(ear_l: np.ndarray, ear_r: np.ndarray) -> float:
        """Sudut kemiringan kepala pada bidang koronal menggunakan garis antar-telinga."""
        ear_vec = ear_r - ear_l
        if float(np.linalg.norm(ear_vec)) < 1e-6:
            return 0.0
        return float(np.degrees(np.arctan2(ear_vec[1], max(abs(float(ear_vec[0])), 1e-6))))

    def _generate_recommendations(
        self,
        *,
        cva_deg: float,
        forward_head: bool,
        shoulder_tilt: float,
        head_tilt: float,
        lumbar_flexion: float,
        lumbar_status: str,
        screen_distance_cm: float,
        screen_distance_status: str,
    ) -> List[str]:
        """Susun rekomendasi klinis & koreksi ergonomi kerja dalam Bahasa Indonesia."""
        recs: List[str] = []
        if forward_head:
            recs.append(
                f"Forward head posture terdeteksi (CVA {cva_deg}° < {self.cva_threshold_deg:.0f}°). "
                "Lakukan latihan chin tuck 3x10 repetisi dan sejajarkan bagian atas monitor dengan tinggi mata."
            )
        if abs(shoulder_tilt) > SHOULDER_TILT_THRESHOLD_DEG:
            lower_side = "kiri" if shoulder_tilt > 0 else "kanan"
            recs.append(
                f"Kemiringan bahu {abs(shoulder_tilt):.1f}° (bahu {lower_side} lebih rendah). "
                "Seimbangkan tinggi sandaran lengan kursi dan latih retraksi skapula."
            )
        if abs(head_tilt) > HEAD_TILT_THRESHOLD_DEG:
            recs.append(
                f"Kemiringan kepala lateral {abs(head_tilt):.1f}°. "
                "Posisikan layar tepat di tengah hadapan wajah dan lakukan peregangan upper trapezius."
            )
        if lumbar_status == "excessive_flexion":
            recs.append(
                f"Fleksi lumbal berlebih ({lumbar_flexion:.1f}°). "
                "Gunakan penyangga lumbal (lumbar roll) dan duduk bertumpu pada tulang duduk."
            )
        elif lumbar_status == "mild_flexion":
            recs.append(
                f"Fleksi lumbal ringan ({lumbar_flexion:.1f}°). "
                "Dekatkan kursi ke meja kerja agar punggung bawah tetap tertopang."
            )
        elif lumbar_status == "reclined_slouch":
            recs.append(
                f"Postur duduk terlalu bersandar/merosot ({lumbar_flexion:.1f}°). "
                "Atur kemiringan sandaran kursi pada rentang ergonomis 100°–110°."
            )
        elif lumbar_status == "not_assessed":
            recs.append(
                "Pinggul belum terlihat di frame kamera; mundurkan kamera sedikit bila ingin mengevaluasi fleksi lumbal."
            )

        if screen_distance_status == "too_close":
            recs.append(
                f"Jarak layar terlalu dekat (estimasi {screen_distance_cm:.0f} cm). "
                "Mundurkan posisi duduk atau layar hingga jarak ergonomis 50–75 cm (sekitar satu lengan)."
            )
        elif screen_distance_status == "too_far":
            recs.append(
                f"Jarak ke kamera/layar cukup jauh (estimasi {screen_distance_cm:.0f} cm). "
                "Pastikan teks layar terbaca tanpa harus memajukan kepala."
            )

        if not recs or (len(recs) == 1 and lumbar_status == "not_assessed"):
            recs.insert(
                0,
                "Postur duduk dalam rentang ergonomis baik. Lakukan micro-break peregangan setiap 30–45 menit.",
            )
        return recs

    def close(self) -> None:
        """Tutup resource MediaPipe PoseLandmarker."""
        if self._image_landmarker is not None:
            self._image_landmarker.close()
            self._image_landmarker = None
        if self._video_landmarker is not None:
            self._video_landmarker.close()
            self._video_landmarker = None


def analyze_sitting_from_image(
    image_path: str, model_path: Optional[str] = None
) -> SeatedReport:
    """Fungsi pembantu untuk menganalisis postur duduk dari path file gambar."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Tidak dapat membaca gambar: {image_path}")
    analyzer = SeatedPostureAnalyzer(model_path=model_path)
    try:
        return analyzer.analyze_image(image)
    finally:
        analyzer.close()


def analyze_sitting_from_video(
    video_path: str, sample_fps: int = 5, model_path: Optional[str] = None
) -> SeatedReport:
    """Fungsi pembantu untuk menganalisis postur duduk dari path file video."""
    analyzer = SeatedPostureAnalyzer(model_path=model_path)
    try:
        return analyzer.analyze_video(video_path, sample_fps=sample_fps)
    finally:
        analyzer.close()
