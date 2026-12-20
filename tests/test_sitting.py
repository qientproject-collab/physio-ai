"""Unit dan integration tests untuk modul postur duduk (src/analysis/sitting.py) & tab Sitting Posture."""

import os
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from streamlit.testing.v1 import AppTest

from src import dashboard
from src.analysis.sitting import (
    CVA_THRESHOLD_DEG,
    SeatedPostureAnalyzer,
    SeatedReport,
    analyze_sitting_from_video,
)

DASHBOARD_PATH = str(Path(__file__).resolve().parent.parent / "src" / "dashboard.py")


@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 0.99


def make_frontal_seated_pose(
    *,
    shoulder_span: float = 0.48,
    ear_z: float = 0.0,
    shoulder_z: float = 0.0,
    hip_z: float = 0.0,
    left_shoulder_dy: float = 0.0,
    ear_y: float = 0.16,
    hips_visible: bool = True,
) -> list[FakeLandmark]:
    """Buat 33 landmark duduk menghadap webcam (frontal view)."""
    pts = [FakeLandmark(0.5, 0.5) for _ in range(33)]
    half_sh = shoulder_span / 2.0
    pts[0] = FakeLandmark(0.50, ear_y + 0.02, z=ear_z - 0.02)
    pts[7] = FakeLandmark(0.50 + 0.06, ear_y, z=ear_z)
    pts[8] = FakeLandmark(0.50 - 0.06, ear_y, z=ear_z)
    pts[11] = FakeLandmark(0.50 + half_sh, 0.36 + left_shoulder_dy, z=shoulder_z)
    pts[12] = FakeLandmark(0.50 - half_sh, 0.36, z=shoulder_z)
    pts[13] = FakeLandmark(0.50 + half_sh + 0.04, 0.56, z=shoulder_z)
    pts[14] = FakeLandmark(0.50 - half_sh - 0.04, 0.56, z=shoulder_z)
    pts[15] = FakeLandmark(0.50 + half_sh + 0.02, 0.72, z=shoulder_z - 0.05)
    pts[16] = FakeLandmark(0.50 - half_sh - 0.02, 0.72, z=shoulder_z - 0.05)
    hip_vis = 0.95 if hips_visible else 0.10
    pts[23] = FakeLandmark(0.58, 0.84, z=hip_z, visibility=hip_vis)
    pts[24] = FakeLandmark(0.42, 0.84, z=hip_z, visibility=hip_vis)
    return pts


def make_side_seated_pose(
    *,
    ear_dx_forward: float = 0.03,
    ear_dy_up: float = 0.16,
    shoulder_dx_from_hip: float = 0.0,
) -> list[FakeLandmark]:
    """Buat 33 landmark duduk tampak samping menghadap ke kanan gambar (side view)."""
    pts = [FakeLandmark(0.5, 0.5) for _ in range(33)]
    hip_x, hip_y = 0.45, 0.72
    sh_x = hip_x + shoulder_dx_from_hip
    sh_y = 0.38
    pts[23] = FakeLandmark(hip_x, hip_y)
    pts[24] = FakeLandmark(hip_x - 0.01, hip_y, visibility=0.6)
    pts[11] = FakeLandmark(sh_x, sh_y)
    pts[12] = FakeLandmark(sh_x - 0.01, sh_y, visibility=0.6)
    pts[7] = FakeLandmark(sh_x + ear_dx_forward, sh_y - ear_dy_up, visibility=0.99)
    pts[8] = FakeLandmark(sh_x + ear_dx_forward, sh_y - ear_dy_up, visibility=0.50)
    pts[0] = FakeLandmark(sh_x + ear_dx_forward + 0.08, sh_y - ear_dy_up + 0.02)
    # Posisi paha horizontal duduk
    pts[25] = FakeLandmark(hip_x + 0.22, hip_y + 0.02)
    pts[26] = FakeLandmark(hip_x + 0.21, hip_y + 0.02)
    return pts


class TestSeatedPostureAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = SeatedPostureAnalyzer()

    @classmethod
    def tearDownClass(cls):
        cls.analyzer.close()

    def test_side_view_upright_cva_normal_and_no_forward_head(self):
        pose = make_side_seated_pose(ear_dx_forward=0.03, ear_dy_up=0.18, shoulder_dx_from_hip=0.0)
        rep = self.analyzer._compute_report(pose, w=640, h=480)
        self.assertEqual(rep.view_plane, "side")
        self.assertGreaterEqual(rep.cva_deg, CVA_THRESHOLD_DEG)
        self.assertFalse(rep.forward_head)
        self.assertEqual(rep.lumbar_status, "normal")
        self.assertAlmostEqual(rep.lumbar_flexion_deg, 0.0, delta=1.0)

    def test_side_view_forward_head_cva_below_50_detected(self):
        # Telinga jauh maju terhadap bahu: dx = 0.18*640 = 115.2, dy = 0.12*480 = 57.6 -> CVA ~ 26.6° < 50°
        pose = make_side_seated_pose(ear_dx_forward=0.18, ear_dy_up=0.12)
        rep = self.analyzer._compute_report(pose, w=640, h=480)
        self.assertEqual(rep.view_plane, "side")
        self.assertLess(rep.cva_deg, 50.0)
        self.assertTrue(rep.forward_head)
        self.assertEqual(rep.posture_status, "needs_correction")
        self.assertTrue(any("Forward head posture" in r for r in rep.recommendations))

    def test_cva_threshold_boundary_around_50_degrees(self):
        # w=640, h=480. Pilih dy_px = 100 -> ear_dy_up = 100/480.
        # Untuk CVA ~ 54° (>50°): dx_px = 100 / tan(54°) = 72.65 -> ear_dx = 72.65/640
        pose_ok = make_side_seated_pose(ear_dx_forward=72.65 / 640.0, ear_dy_up=100.0 / 480.0)
        rep_ok = self.analyzer._compute_report(pose_ok, w=640, h=480)
        self.assertGreater(rep_ok.cva_deg, 50.0)
        self.assertFalse(rep_ok.forward_head)

        # Untuk CVA ~ 44° (<50°): dx_px = 100 / tan(44°) = 103.55 -> ear_dx = 103.55/640
        pose_fhp = make_side_seated_pose(ear_dx_forward=103.55 / 640.0, ear_dy_up=100.0 / 480.0)
        rep_fhp = self.analyzer._compute_report(pose_fhp, w=640, h=480)
        self.assertLess(rep_fhp.cva_deg, 50.0)
        self.assertTrue(rep_fhp.forward_head)

    def test_frontal_forward_head_and_shoulder_tilt_and_lumbar_flexion(self):
        # Kepala maju mendekati webcam (ear_z negatif) + bahu kiri turun + bahu bungkuk ke depan (shoulder_z < hip_z)
        pose = make_frontal_seated_pose(
            shoulder_span=0.50,
            ear_z=-0.22,
            shoulder_z=-0.12,
            hip_z=0.05,
            left_shoulder_dy=0.07,
        )
        rep = self.analyzer._compute_report(pose, w=640, h=480)
        self.assertEqual(rep.view_plane, "frontal")
        self.assertTrue(rep.forward_head)
        self.assertLess(rep.cva_deg, 50.0)
        self.assertGreater(rep.shoulder_tilt_deg, 5.0)
        self.assertGreater(rep.lumbar_flexion_deg, 15.0)
        self.assertIn(rep.lumbar_status, ("mild_flexion", "excessive_flexion"))
        self.assertLess(rep.ergonomic_score, 70.0)

    def test_side_view_lumbar_flexion_and_reclined_slouch(self):
        pose_flex = make_side_seated_pose(shoulder_dx_from_hip=0.18)
        rep_flex = self.analyzer._compute_report(pose_flex, w=640, h=480)
        self.assertGreater(rep_flex.lumbar_flexion_deg, 25.0)
        self.assertEqual(rep_flex.lumbar_status, "excessive_flexion")

        pose_recline = make_side_seated_pose(shoulder_dx_from_hip=-0.14)
        rep_recline = self.analyzer._compute_report(pose_recline, w=640, h=480)
        self.assertLess(rep_recline.lumbar_flexion_deg, -15.0)
        self.assertEqual(rep_recline.lumbar_status, "reclined_slouch")

    def test_screen_distance_proxy_too_close_optimal_and_far(self):
        rep_close = self.analyzer._compute_report(
            make_frontal_seated_pose(shoulder_span=0.85), w=640, h=480
        )
        rep_opt = self.analyzer._compute_report(
            make_frontal_seated_pose(shoulder_span=0.50), w=640, h=480
        )
        rep_far = self.analyzer._compute_report(
            make_frontal_seated_pose(shoulder_span=0.20), w=640, h=480
        )
        self.assertEqual(rep_close.screen_distance_status, "too_close")
        self.assertLess(rep_close.screen_distance_cm, 45.0)
        self.assertEqual(rep_opt.screen_distance_status, "optimal")
        self.assertTrue(45.0 <= rep_opt.screen_distance_cm <= 85.0)
        self.assertEqual(rep_far.screen_distance_status, "too_far")
        self.assertGreater(rep_far.screen_distance_cm, 85.0)

    def test_hidden_hips_closeup_webcam_gracefully_handled(self):
        pose = make_frontal_seated_pose(hips_visible=False)
        rep = self.analyzer._compute_report(pose, w=640, h=480)
        self.assertEqual(rep.lumbar_status, "not_assessed")
        self.assertEqual(rep.lumbar_flexion_deg, 0.0)

    def test_blank_frame_and_video_aggregation(self):
        blank = np.zeros((360, 480, 3), dtype=np.uint8)
        self.assertIsNone(self.analyzer.analyze_frame(blank, timestamp_ms=20))
        self.assertIsNone(self.analyzer.analyze_frame(blank, timestamp_ms=5))
        with self.assertRaises(ValueError):
            self.analyzer.analyze_image(blank)

        pose_fhp = make_side_seated_pose(ear_dx_forward=0.18, ear_dy_up=0.12)
        fake_res = MagicMock()
        fake_res.pose_landmarks = [pose_fhp]
        fake_lm = MagicMock()
        fake_lm.detect_for_video.return_value = fake_res

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.return_value = 10.0
        fake_cap.read.side_effect = [
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (False, None),
        ]

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("cv2.VideoCapture", return_value=fake_cap),
            patch(
                "mediapipe.tasks.python.vision.PoseLandmarker.create_from_options",
                return_value=fake_lm,
            ),
        ):
            vid_path = os.path.join(tmpdir, "seated.mp4")
            summary = analyze_sitting_from_video(vid_path, sample_fps=5)
            self.assertIsInstance(summary, SeatedReport)
            self.assertTrue(summary.forward_head)
            self.assertLess(summary.cva_deg, 50.0)


class TestSittingDashboardIntegration(unittest.TestCase):
    def test_process_sitting_webcam_step_and_apptest_tab(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        lm = {
            i: {"x": 220.0 + (i % 4) * 25.0, "y": 100.0 + i * 7.0, "z": 0.0, "visibility": 0.95}
            for i in range(33)
        }
        fake_rep = SeatedReport(
            cva_deg=43.5,
            forward_head=True,
            shoulder_tilt_deg=6.2,
            head_tilt_deg=3.0,
            lumbar_flexion_deg=22.0,
            lumbar_status="mild_flexion",
            screen_distance_cm=41.0,
            screen_distance_status="too_close",
            screen_distance_ratio=0.65,
            view_plane="frontal",
            ergonomic_score=48.0,
            posture_status="needs_correction",
            recommendations=["Forward head posture terdeteksi."],
            raw_landmarks=lm,
        )
        mock_analyzer = MagicMock()
        mock_analyzer.analyze_frame.return_value = fake_rep

        hist = []
        vis, hist, state = dashboard.process_sitting_webcam_step(
            frame, mock_analyzer, hist, run_inference=True, timestamp_ms=1000
        )
        self.assertTrue(state["detected"])
        self.assertEqual(len(hist), 1)
        self.assertEqual(vis.shape, (480, 640, 3))

        # Throttled frame tidak memanggil analyze_frame ulang
        _, hist, state2 = dashboard.process_sitting_webcam_step(
            frame, mock_analyzer, hist, state, run_inference=False, timestamp_ms=1040
        )
        self.assertEqual(mock_analyzer.analyze_frame.call_count, 1)
        self.assertTrue(state2["detected"])

        class FiniteCap:
            def __init__(self):
                self.n = 3

            def isOpened(self):
                return self.n > 0

            def set(self, *_):
                return True

            def read(self):
                if self.n <= 0:
                    return False, None
                self.n -= 1
                return True, np.full((480, 640, 3), 100, dtype=np.uint8)

            def release(self):
                self.n = 0

        with (
            patch("cv2.VideoCapture", side_effect=lambda *a, **kw: FiniteCap()),
            patch("src.analysis.sitting.SeatedPostureAnalyzer.analyze_frame", return_value=fake_rep),
        ):
            at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
            self.assertEqual(len(at.exception), 0)
            at.segmented_control(key="sit_input_mode").set_value("Webcam Live Duduk").run()
            self.assertEqual(len(at.exception), 0)
            at.button(key="sit_wc_start").click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertGreaterEqual(len(at.session_state["sit_history"]), 1)
            metric_values = [m.value for m in at.metric]
            self.assertIn("43.5°", metric_values)


if __name__ == "__main__":
    unittest.main()
