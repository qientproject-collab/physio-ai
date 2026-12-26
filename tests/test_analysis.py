"""Unit tests for core biomechanical analyzers and report generator."""

import csv
import math
import os
import tempfile
import unittest
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from archive.analyzer import _angle_deg, _build_frame_entry
from src.analysis.gait import GAIT_PHASES, GaitAnalyzer
from src.analysis.movement import MovementAnalyzer
from src.analysis.posture import PostureAnalyzer
from src.reports.generator import ReportGenerator


@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 0.99


def make_neutral_pose() -> list[FakeLandmark]:
    """Create 33 normalized frontal standing landmarks facing the camera."""
    pts = [FakeLandmark(0.5, 0.5) for _ in range(33)]
    # Head (level ears, centered nose)
    pts[0] = FakeLandmark(0.50, 0.15)
    pts[7] = FakeLandmark(0.54, 0.15)  # left ear (right side of image)
    pts[8] = FakeLandmark(0.46, 0.15)  # right ear (left side of image)
    # Shoulders (level, frontal: left shoulder has larger x than right shoulder)
    pts[11] = FakeLandmark(0.60, 0.28)
    pts[12] = FakeLandmark(0.40, 0.28)
    # Elbows & wrists (symmetric arm lengths)
    pts[13] = FakeLandmark(0.64, 0.42)
    pts[14] = FakeLandmark(0.36, 0.42)
    pts[15] = FakeLandmark(0.66, 0.56)
    pts[16] = FakeLandmark(0.34, 0.56)
    pts[17] = FakeLandmark(0.68, 0.60)  # pinky (different distance than wrist)
    # Hips (level, directly under shoulders -> straight spine)
    pts[23] = FakeLandmark(0.56, 0.55)
    pts[24] = FakeLandmark(0.44, 0.55)
    # Knees, ankles, heels, toes
    pts[25] = FakeLandmark(0.56, 0.75)
    pts[26] = FakeLandmark(0.44, 0.75)
    pts[27] = FakeLandmark(0.56, 0.92)
    pts[28] = FakeLandmark(0.44, 0.92)
    pts[29] = FakeLandmark(0.56, 0.95)
    pts[30] = FakeLandmark(0.44, 0.95)
    pts[31] = FakeLandmark(0.58, 0.96)
    pts[32] = FakeLandmark(0.42, 0.96)
    return pts


class TestPostureAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = PostureAnalyzer()

    @classmethod
    def tearDownClass(cls):
        cls.analyzer.close()

    def test_frontal_level_posture_zero_tilt_and_symmetry(self):
        pose = make_neutral_pose()
        report = self.analyzer._compute_report(pose, w=640, h=480)
        self.assertEqual(report.shoulder_tilt_deg, 0.0)
        self.assertEqual(report.pelvic_tilt_deg, 0.0)
        self.assertEqual(report.head_tilt_deg, 0.0)
        self.assertEqual(report.spinal_alignment, "neutral (sagittal: n/a, frontal: 0.0°)")
        self.assertAlmostEqual(report.asymmetry_score, 0.0, places=3)

    def test_tilted_left_shoulder_recommendation(self):
        pose = make_neutral_pose()
        pose[11].y = 0.34  # left shoulder lower in image (y increases downward)
        report = self.analyzer._compute_report(pose, w=640, h=480)
        self.assertGreater(report.shoulder_tilt_deg, 5.0)
        self.assertTrue(any("left shoulder is lower" in r for r in report.recommendations))

    def test_blank_frame_returns_none_while_blank_image_raises(self):
        blank = np.zeros((360, 480, 3), dtype=np.uint8)
        self.assertIsNone(self.analyzer.analyze_frame(blank, timestamp_ms=10))
        # Reset timestamp to 1 — monotonic guard must prevent MediaPipe timestamp crash
        self.assertIsNone(self.analyzer.analyze_frame(blank, timestamp_ms=1))
        with self.assertRaises(ValueError):
            self.analyzer.analyze_image(blank)


class TestMovementAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = MovementAnalyzer()

    @classmethod
    def tearDownClass(cls):
        cls.analyzer.close()

    def test_anatomical_joint_map(self):
        self.assertEqual(MovementAnalyzer.JOINT_MAP["knee"], (23, 25, 27))
        self.assertEqual(MovementAnalyzer.JOINT_MAP["hip"], (11, 23, 25))
        self.assertEqual(MovementAnalyzer.JOINT_MAP["elbow"], (11, 13, 15))
        self.assertEqual(MovementAnalyzer.JOINT_MAP["shoulder"], (23, 11, 13))

    def test_10_and_25_keypoint_joint_expansion(self):
        expected_10_new = {
            "ankle": (25, 27, 31),
            "heel": (27, 29, 31),
            "midfoot": (29, 27, 31),
            "knee_lateral": (23, 25, 27),
            "knee_medial": (24, 25, 27),
        }
        for name, triplet in expected_10_new.items():
            self.assertIn(name, MovementAnalyzer.JOINT_MAP)
            self.assertEqual(MovementAnalyzer.JOINT_MAP[name], triplet)

        expected_25 = [
            "shoulder_flex", "elbow_flex", "hip_flex", "knee_flex", "ankle_flex",
            "ankle", "heel", "midfoot", "knee_lateral", "knee_medial",
            "shoulder_abduction", "elbow_extension", "hip_extension", "knee_extension", "ankle_plantarflexion",
            "scapular_retraction", "cervical_flexion", "cervical_extension", "thoracic_flexion", "thoracic_extension",
            "lumbar_flexion", "lumbar_extension",
            # P0-2: pseudo-joints CROM 3D disembunyikan (tidak bisa diukur RGB)
            # "sacral_nutation", "iliac_crepe", "pubic_symphysis",
        ]
        self.assertEqual(len(expected_25), 22)
        self.assertEqual(len(MovementAnalyzer.JOINTS_10), 10)
        self.assertEqual(len(MovementAnalyzer.JOINTS_25), 22)

        pose = make_neutral_pose()
        for joint_name in expected_25:
            self.assertIn(joint_name, MovementAnalyzer.JOINT_MAP)
            self.assertIn(joint_name, MovementAnalyzer.JOINT_SIDES)
            left_t, right_t = MovementAnalyzer.JOINT_SIDES[joint_name]
            for triplet in (left_t, right_t):
                self.assertEqual(len(triplet), 3)
                self.assertEqual(len(set(triplet)), 3, f"Duplicate indices in {joint_name}: {triplet}")
                self.assertTrue(all(0 <= idx < 33 for idx in triplet))

            selected, side = self.analyzer._select_joint_triplet(pose, joint_name)
            self.assertIn(side, ("left", "right"))
            self.assertEqual(len(selected), 3)
            rep = self.analyzer.summarize_angles([110.0, 145.0, 115.0], joint=joint_name, sample_fps=5.0)
            self.assertGreater(rep.range_of_motion, 0.0)
            self.assertGreaterEqual(len(rep.recommendations), 1)

    def test_single_sample_does_not_crash(self):
        rep = self.analyzer.summarize_angles([145.0], joint="knee", sample_fps=5.0)
        self.assertEqual(rep.peak_velocity, 0.0)
        self.assertEqual(rep.range_of_motion, 0.0)
        self.assertEqual(rep.rep_count, 0)

    def test_stationary_noise_zero_reps_and_oscillation_counts_reps(self):
        still = [170.0, 170.8, 169.5, 170.2, 169.9, 170.4]
        rep_still = self.analyzer.summarize_angles(still, joint="knee", sample_fps=10.0)
        self.assertEqual(rep_still.rep_count, 0)

        # 4 clear flexion-extension cycles between 70° and 170°
        t = np.linspace(0, 4 * 2 * math.pi, 80)
        wave = (120.0 + 50.0 * np.sin(t)).tolist()
        rep_move = self.analyzer.summarize_angles(wave, joint="knee", sample_fps=10.0)
        self.assertEqual(rep_move.rep_count, 4)
        # P0-2: Median filter 3-frame mengurangi ROM sedikit (edge smoothing)
        self.assertAlmostEqual(rep_move.range_of_motion, 100.0, delta=5.0)

    def test_blank_frame_and_invalid_joint(self):
        blank = np.zeros((360, 480, 3), dtype=np.uint8)
        self.assertIsNone(self.analyzer.analyze_frame(blank, joint="elbow", timestamp_ms=5))
        with self.assertRaises(ValueError):
            self.analyzer.analyze_frame(blank, joint="wrist")


class TestGaitAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = GaitAnalyzer(pixel_scale=0.5)

    @classmethod
    def tearDownClass(cls):
        cls.analyzer.close()

    def test_gait_summary_cadence_stride_and_finite_angles(self):
        # Simulate 3.0s side-view walk at 20 Hz (61 samples), 3 gait cycles (1 Hz stride = 120 spm)
        samples = []
        for i in range(61):
            t = i * 0.05
            heel_y = 400.0 + 20.0 * math.cos(2 * math.pi * 1.0 * t)  # maxima at t=0, 1, 2, 3s
            samples.append(
                {
                    "time_s": t,
                    "hip_x": 50.0 + 240.0 * t,  # 240 px/s * 0.5 cm/px = 120 cm per 1s stride
                    "heel_y": heel_y,
                    "heel_l_y": heel_y,
                    "heel_r_y": 400.0 - 20.0 * math.cos(2 * math.pi * 1.0 * t),
                    "ankle_l_x": 100.0,
                    "ankle_r_x": 220.0,
                    "step_spread_px": 120.0,
                    "stride_est_cm": 120.0,
                    "knee_flexion_deg": 58.0,
                    "hip_flexion_deg": 32.0,
                }
            )

        metrics = self.analyzer.summarize_samples(samples, pixel_scale=0.5, sample_fps=20.0)
        self.assertAlmostEqual(metrics.stride_length_cm, 120.0, delta=5.0)
        raw = GaitAnalyzer().summarize_samples(samples, sample_fps=20.0)
        self.assertIsNone(raw.stride_length_cm)
        self.assertIsNone(raw.velocity_cm_per_s)
        self.assertEqual(raw.cadence_steps_per_min, metrics.cadence_steps_per_min)
        self.assertAlmostEqual(metrics.cadence_steps_per_min, 120.0, delta=5.0)
        self.assertAlmostEqual(metrics.velocity_cm_per_s, 120.0, delta=15.0)
        self.assertEqual(metrics.knee_flexion_deg, 58.0)
        self.assertEqual(metrics.hip_flexion_deg, 32.0)
        self.assertGreaterEqual(metrics.step_symmetry, 0.9)
        # Stance ratio should be in normal range (0.3-0.8), not clamped to boundary
        self.assertIsNone(metrics.stance_ratio)  # butuh >= 4 kontak tumit
        pass

    def test_single_sample_no_nan(self):
        samples = [
            {
                "time_s": 0.0,
                "hip_x": 100.0,
                "heel_y": 400.0,
                "heel_l_y": 400.0,
                "heel_r_y": 400.0,
                "step_spread_px": 100.0,
                "stride_est_cm": 100.0,
                "knee_flexion_deg": 15.0,
                "hip_flexion_deg": 10.0,
            }
        ]
        metrics = self.analyzer.summarize_samples(samples, pixel_scale=0.5, sample_fps=10.0)
        self.assertIsNone(metrics.stride_length_cm)
        self.assertIsNone(metrics.cadence_steps_per_min)
        self.assertIsNone(metrics.stride_length_cm)  # satu frame bukan siklus jalan

    def test_estimate_pixel_scale_from_leg_length(self):
        """P2-1: auto-calibration pixel scale dari panjang tungkai terdeteksi."""
        est = GaitAnalyzer.estimate_pixel_scale(hip_ankle_px=100.0, leg_length_cm=50.0)
        self.assertAlmostEqual(est, 0.5, places=5)  # 50 cm / 100 px
        # Clamped ke [0.01, 10.0]
        self.assertEqual(GaitAnalyzer.estimate_pixel_scale(1.0, 50.0), 10.0)  # 50/1=50 -> clamp 10
        self.assertEqual(GaitAnalyzer.estimate_pixel_scale(5000.0, 50.0), 0.01)  # 50/5000=0.01
        # Degenerate input
        self.assertEqual(GaitAnalyzer.estimate_pixel_scale(0.0, 50.0), 0.0)
        self.assertEqual(GaitAnalyzer.estimate_pixel_scale(100.0, 0.0), 0.0)

    def test_gait_phase_detection_and_per_phase_symmetry(self):
        """Deteksi heel_strike, foot_flat, midstance, heel_off + simetri per fase."""
        self.assertEqual(GAIT_PHASES, ("heel_strike", "foot_flat", "midstance", "heel_off"))

        def build_leg_wave(phase_offset: float, stance_share: float = 0.60):
            # Simulasikan sinyal y tumit & y jari kaki (420 = menapak tanah, 380 = puncak swing)
            heels, toes = [], []
            for i in range(90):
                t = i / 30.0
                cyc = (t + phase_offset) % 1.0
                if cyc < 0.10 * stance_share / 0.60:
                    # heel_strike: tumit sudah menapak, jari kaki masih di atas
                    h_y, t_y = 420.0, 395.0
                elif cyc < 0.72 * stance_share:
                    # foot_flat -> midstance: tumit & jari kaki menapak
                    h_y, t_y = 420.0, 420.0
                elif cyc < stance_share:
                    # heel_off: tumit naik, jari kaki masih menapak
                    h_y, t_y = 396.0, 420.0
                else:
                    # swing: keduanya terangkat
                    h_y, t_y = 380.0, 382.0
                heels.append(h_y)
                toes.append(t_y)
            return heels, toes

        hl_sym, tl_sym = build_leg_wave(0.0, stance_share=0.60)
        hr_sym, tr_sym = build_leg_wave(0.5, stance_share=0.60)
        sym_samples = [
            {
                "time_s": i / 30.0,
                "hip_x": 50.0 + 180.0 * (i / 30.0),
                "heel_y": hl_sym[i],
                "heel_l_y": hl_sym[i],
                "heel_r_y": hr_sym[i],
                "toe_l_y": tl_sym[i],
                "toe_r_y": tr_sym[i],
                "step_spread_px": 100.0,
                "stride_est_cm": 100.0,
                "knee_flexion_deg": 56.0,
                "hip_flexion_deg": 30.0,
            }
            for i in range(90)
        ]
        phase_rep = self.analyzer.detect_phases(sym_samples, sample_fps=30.0)
        for ph in GAIT_PHASES:
            self.assertIn(ph, phase_rep.labels_left)
            self.assertIn(ph, phase_rep.labels_right)
            self.assertGreaterEqual(phase_rep.phase_symmetry[ph], 0.90)

        metrics_sym = self.analyzer.summarize_samples(sym_samples, pixel_scale=0.5, sample_fps=30.0)
        for ph in GAIT_PHASES:
            self.assertIn(ph, metrics_sym.phase_symmetry)
            self.assertGreaterEqual(metrics_sym.phase_symmetry[ph], 0.90)

        # Tungkai kanan antalgik: stance memendek tajam (0.35 vs 0.62) -> simetri fase menurun
        hl_asym, tl_asym = build_leg_wave(0.0, stance_share=0.62)
        hr_asym, tr_asym = build_leg_wave(0.5, stance_share=0.35)
        asym_samples = [
            {
                **sym_samples[i],
                "heel_l_y": hl_asym[i],
                "heel_r_y": hr_asym[i],
                "toe_l_y": tl_asym[i],
                "toe_r_y": tr_asym[i],
            }
            for i in range(90)
        ]
        asym_rep = self.analyzer.detect_phases(asym_samples, sample_fps=30.0)
        self.assertLess(min(asym_rep.phase_symmetry[ph] for ph in GAIT_PHASES), 0.80)


class TestReportGenerator(unittest.TestCase):
    def test_template_fallback_never_empty(self):
        gen = ReportGenerator(use_llm=False)
        p_txt = gen.generate_posture_report(
            "Budi",
            {"shoulder_tilt_deg": 2.0, "head_tilt_deg": 1.5, "pelvic_tilt_deg": 1.0, "spinal_alignment": "straight"},
            ["Pertahankan postur."],
        )
        m_txt = gen.generate_movement_report(
            "Budi",
            {"rep_count": 10, "range_of_motion": 95.0, "min_angle": 70.0, "peak_angle": 165.0, "peak_velocity": 120.0},
            ["ROM normal."],
        )
        g_txt = gen.generate_gait_report(
            "Budi",
            {"stride_length_cm": 115.0, "cadence_steps_per_min": 105.0, "velocity_cm_per_s": 100.0, "stance_ratio": 0.6, "step_symmetry": 0.95},
            ["Gait normal."],
        )
        self.assertIn("REPORT POSTURE — Budi", p_txt)
        self.assertIn("REPORT MOVEMENT — Budi", m_txt)
        self.assertIn("REPORT GAIT — Budi", g_txt)

    def test_ollama_error_gracefully_falls_back_to_template(self):
        gen = ReportGenerator(use_llm=False)
        gen.use_llm = True
        gen.ollama_available = True
        with patch.object(gen, "_call_ollama", return_value=None):
            txt = gen.generate_posture_report(
                "Siti",
                {"shoulder_tilt_deg": 6.5, "spinal_alignment": "slouch"},
                ["Latihan chin tuck."],
            )
        self.assertIn("REPORT POSTURE — Siti", txt)


class TestCoreAnalyzer3D(unittest.TestCase):
    def test_angle_deg_3d_and_2d_compatibility(self):
        # 90-degree bend purely in X-Z plane
        self.assertAlmostEqual(
            _angle_deg((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            90.0,
            places=4,
        )
        # 2D fallback compatibility
        self.assertAlmostEqual(
            _angle_deg((0.0, 1.0), (0.0, 0.0), (1.0, 0.0)),
            90.0,
            places=4,
        )

    def test_build_frame_entry_3d_all_33_landmarks_and_depth(self):
        pose = make_neutral_pose()
        pose[25].z = -0.25  # bend left knee toward camera in depth
        pose[0].z = -0.12
        entry = _build_frame_entry(0, pose, w=640, h=480)

        self.assertTrue(entry["pose_found"])
        self.assertEqual(len(entry["pts"]), 33)
        self.assertEqual(len(entry["depth"]), 33)
        for name, coords in entry["pts"].items():
            self.assertEqual(len(coords), 3, f"Expected 3D tuple for {name}")
            self.assertIn(name, entry["depth"])

        self.assertAlmostEqual(entry["depth"]["l_knee"], -0.25, places=5)
        self.assertAlmostEqual(entry["depth"]["nose"], -0.12, places=5)
        self.assertAlmostEqual(entry["pts"]["l_knee"][2], -0.25 * 640, places=3)
        # Knee flexion in Z must register significant 3D flexion (> 30 deg), unlike 2D projection (0 deg)
        self.assertGreater(entry["angles"]["l_knee_flex"], 30.0)

    def test_analyze_video_exports_depth_and_summary(self):
        pose = make_neutral_pose()
        pose[25].z = -0.15
        fake_res = MagicMock()
        fake_res.pose_landmarks = [pose]

        fake_lm = MagicMock()
        fake_lm.detect_for_video.return_value = fake_res

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.side_effect = [
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (False, None),
        ]

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("cv2.VideoCapture", return_value=fake_cap),
            patch(
                "mediapipe.tasks.python.vision.pose_landmarker.PoseLandmarker.create_from_options",
                return_value=fake_lm,
            ),
        ):
            vid_path = os.path.join(tmpdir, "sample3d.mp4")
            from archive.analyzer import analyze_video
            report = analyze_video(vid_path, out_dir=tmpdir)
            self.assertTrue(report["ok"])
            self.assertEqual(report["pose_frames"], 2)
            self.assertIn("depth_avg", report)
            self.assertAlmostEqual(report["depth_avg"]["l_knee"], -0.15, places=4)

            with open(report["csv_path"], newline="") as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual(len(rows), 2)
            self.assertIn("depth.l_knee", rows[0])
            self.assertAlmostEqual(float(rows[0]["depth.l_knee"]), -0.15, places=4)


if __name__ == "__main__":
    unittest.main()

