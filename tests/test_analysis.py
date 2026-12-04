"""Unit tests for core biomechanical analyzers and report generator."""

import math
import unittest
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from src.analysis.gait import GaitAnalyzer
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
        self.assertEqual(report.spinal_alignment, "neutral (sagittal: 0.0°, frontal: 0.0°)")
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
        self.assertAlmostEqual(rep_move.range_of_motion, 100.0, delta=1.5)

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
        self.assertAlmostEqual(metrics.cadence_steps_per_min, 120.0, delta=5.0)
        self.assertAlmostEqual(metrics.velocity_cm_per_s, 120.0, delta=15.0)
        self.assertEqual(metrics.knee_flexion_deg, 58.0)
        self.assertEqual(metrics.hip_flexion_deg, 32.0)
        self.assertGreaterEqual(metrics.step_symmetry, 0.9)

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
        self.assertFalse(math.isnan(metrics.stride_length_cm))
        self.assertFalse(math.isnan(metrics.cadence_steps_per_min))
        self.assertEqual(metrics.stride_length_cm, 100.0)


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


if __name__ == "__main__":
    unittest.main()
