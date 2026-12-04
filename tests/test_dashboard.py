"""Unit and Streamlit AppTest integration tests for src/dashboard.py."""

import csv
import io
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from streamlit.testing.v1 import AppTest

from src import dashboard
from src.analysis.gait import GaitMetrics
from src.analysis.movement import MovementReport
from src.analysis.posture import PostureReport

DASHBOARD_PATH = str(Path(__file__).resolve().parent.parent / "src" / "dashboard.py")


class FakeCapture:
    """Deterministic finite VideoCapture mock for headless Streamlit webcam tests."""

    def __init__(self, frames: int = 4, opened: bool = True):
        self._remaining = frames
        self._opened = opened

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def read(self):
        if not self._opened or self._remaining <= 0:
            return False, None
        self._remaining -= 1
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        return True, frame

    def release(self):
        self._opened = False


def sample_landmarks() -> dict:
    return {
        i: {"x": 200.0 + (i % 5) * 20.0, "y": 100.0 + i * 8.0, "visibility": 0.95}
        for i in range(33)
    }


class TestDashboardHelpers(unittest.TestCase):
    def test_frame_throttler_gates_inference_and_ui(self):
        throttler = dashboard.FrameThrottler(
            target_fps=20, inference_interval_ms=200, ui_interval_ms=300
        )
        self.assertTrue(throttler.should_infer(now=1.0))
        self.assertFalse(throttler.should_infer(now=1.10))
        self.assertTrue(throttler.should_infer(now=1.21))

        self.assertTrue(throttler.should_update_ui(now=1.0))
        self.assertFalse(throttler.should_update_ui(now=1.20))
        self.assertTrue(throttler.should_update_ui(now=1.31))

    def test_resize_frame_downscales_hd_frames(self):
        hd = np.zeros((1080, 1920, 3), dtype=np.uint8)
        resized = dashboard.resize_frame(hd, max_width=640)
        self.assertEqual(resized.shape, (360, 640, 3))

    def test_gdrive_id_and_extension_sniffing(self):
        self.assertEqual(
            dashboard.extract_gdrive_id("https://drive.google.com/file/d/1AbC_99-xyz/view?usp=sharing"),
            "1AbC_99-xyz",
        )
        self.assertEqual(
            dashboard.extract_gdrive_id("https://drive.google.com/open?id=fileId123&authuser=0"),
            "fileId123",
        )
        self.assertEqual(dashboard.sniff_media_extension(b"\xff\xd8\xff\xe0", "gdrive_view"), ".jpg")
        self.assertEqual(dashboard.sniff_media_extension(b"\x89PNG\r\n\x1a\n", ""), ".png")
        self.assertEqual(dashboard.sniff_media_extension(b"\x00\x00\x00\x18ftypmp42", ""), ".mp4")

    def test_gdrive_ssrf_guard_rejects_non_gdrive_hosts(self):
        """P1-3: extract_gdrive_id hanya terima host drive.google.com (blokir SSRF)."""
        # Valid GDrive tetap diekstrak
        self.assertEqual(
            dashboard.extract_gdrive_id("https://www.drive.google.com/file/d/abc-1/view"),
            "abc-1",
        )
        # Attack vector SSRF — semua harus None
        self.assertIsNone(dashboard.extract_gdrive_id("http://localhost:9999/d/ATTACK"))
        self.assertIsNone(dashboard.extract_gdrive_id("https://192.168.18.192/d/ABC"))
        self.assertIsNone(dashboard.extract_gdrive_id("http://10.0.0.1/d/ABC"))
        self.assertIsNone(dashboard.extract_gdrive_id("https://evil.com/d/ABC"))
        self.assertIsNone(dashboard.extract_gdrive_id("https://drive.google.com.evil.com/d/ABC"))
        self.assertIsNone(dashboard.extract_gdrive_id(""))
        self.assertIsNone(dashboard.extract_gdrive_id("not-a-url"))

    def test_process_webcam_step_all_modes_and_history_cap(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        lm = sample_landmarks()

        # 1. Posture mode
        posture_mock = MagicMock()
        posture_mock.analyze_frame.return_value = PostureReport(
            shoulder_tilt_deg=1.5,
            head_tilt_deg=2.0,
            pelvic_tilt_deg=0.8,
            spinal_alignment="straight",
            asymmetry_score=0.02,
            recommendations=["Posture normal."],
            raw_landmarks=lm,
        )
        hist = []
        vis, hist, state = dashboard.process_webcam_step(
            frame, "Posture", posture_mock, hist, run_inference=True, timestamp_ms=1000
        )
        self.assertTrue(state["detected"])
        self.assertIsNone(state["error"])
        self.assertEqual(len(hist), 1)
        self.assertEqual(vis.shape, (480, 640, 3))

        # Non-inference throttled step reuses previous state without calling analyzer again
        vis2, hist, state2 = dashboard.process_webcam_step(
            frame, "Posture", posture_mock, hist, state, run_inference=False, timestamp_ms=1050
        )
        self.assertEqual(posture_mock.analyze_frame.call_count, 1)
        self.assertTrue(state2["detected"])

        # 2. Movement mode
        movement_mock = MagicMock()
        movement_mock.analyze_frame.return_value = {
            "angle": 112.5,
            "joint": "knee",
            "side": "left",
            "points": ((300.0, 200.0), (300.0, 300.0), (300.0, 400.0)),
            "landmarks": lm,
        }
        movement_mock.summarize_angles.return_value = MovementReport(
            joint_angles=[112.5],
            rep_count=2,
            peak_velocity=85.0,
            range_of_motion=65.0,
            peak_angle=145.0,
            min_angle=80.0,
            recommendations=["ROM good."],
        )
        m_hist = [{"time_s": float(i), "joint": "knee", "side": "left", "angle": 100.0} for i in range(10)]
        _, m_hist, m_state = dashboard.process_webcam_step(
            frame,
            "Movement",
            movement_mock,
            m_hist,
            run_inference=True,
            joint="knee",
            timestamp_ms=12000,
            max_history=5,
        )
        self.assertTrue(m_state["detected"])
        self.assertEqual(len(m_hist), 5)  # bounded history enforced
        self.assertEqual(m_state["summary"]["rep_count"], 2)

        # 3. Gait mode
        gait_mock = MagicMock()
        gait_mock.analyze_frame.return_value = {
            "time_s": 1.0,
            "hip_x": 320.0,
            "heel_y": 420.0,
            "heel_l_y": 420.0,
            "heel_r_y": 410.0,
            "ankle_l_x": 280.0,
            "ankle_r_x": 360.0,
            "step_spread_px": 80.0,
            "stride_est_cm": 80.0,
            "knee_flexion_deg": 55.0,
            "hip_flexion_deg": 28.0,
            "landmarks": lm,
        }
        gait_mock.summarize_samples.return_value = GaitMetrics(
            stride_length_cm=110.0,
            cadence_steps_per_min=104.0,
            velocity_cm_per_s=95.3,
            stance_ratio=0.6,
            step_symmetry=0.94,
            knee_flexion_deg=55.0,
            hip_flexion_deg=28.0,
            recommendations=["Gait normal."],
        )
        g_hist = []
        _, g_hist, g_state = dashboard.process_webcam_step(
            frame, "Gait", gait_mock, g_hist, run_inference=True, scale=0.5, timestamp_ms=1000
        )
        self.assertTrue(g_state["detected"])
        self.assertEqual(g_state["summary"]["stride_length_cm"], 110.0)

    def test_analysis_to_csv_posture_movement_gait_and_history(self):
        # 1) Posture summary CSV
        p_csv = dashboard.analysis_to_csv(
            "posture",
            {
                "shoulder_tilt_deg": 1.5,
                "head_tilt_deg": 2.0,
                "pelvic_tilt_deg": 0.8,
                "spinal_alignment": "neutral",
                "recommendations": ["Maintain posture.", "Chin tucks."],
            },
        )
        p_rows = list(csv.DictReader(io.StringIO(p_csv)))
        self.assertEqual(len(p_rows), 1)
        self.assertEqual(p_rows[0]["analysis_type"], "posture")
        self.assertEqual(float(p_rows[0]["shoulder_tilt_deg"]), 1.5)
        self.assertIn("Maintain posture.; Chin tucks.", p_rows[0]["recommendations"])

        # 2) Movement time-series CSV
        m_csv = dashboard.analysis_to_csv(
            "movement",
            {
                "joint_angles": [90.0, 120.5, 150.0],
                "rep_count": 1,
                "peak_velocity": 95.0,
                "range_of_motion": 60.0,
                "peak_angle": 150.0,
                "min_angle": 90.0,
                "recommendations": ["ROM normal."],
            },
        )
        m_rows = list(csv.DictReader(io.StringIO(m_csv)))
        self.assertEqual(len(m_rows), 3)
        self.assertEqual(float(m_rows[1]["angle_deg"]), 120.5)
        self.assertEqual(int(m_rows[0]["rep_count"]), 1)

        # 3) Gait summary CSV + Live history CSV
        g_csv = dashboard.analysis_to_csv(
            "gait",
            {
                "stride_length_cm": 115.0,
                "cadence_steps_per_min": 108.0,
                "velocity_cm_per_s": 103.5,
                "recommendations": ["Gait normal."],
            },
            history=[
                {"time_s": 0.5, "stride_est_cm": 112.0, "landmarks": {0: {"x": 1}}},
                {"time_s": 1.0, "stride_est_cm": 118.0, "landmarks": {0: {"x": 2}}},
            ],
        )
        g_rows = list(csv.DictReader(io.StringIO(g_csv)))
        self.assertEqual(len(g_rows), 2)
        self.assertNotIn("landmarks", g_rows[0])
        self.assertEqual(float(g_rows[1]["stride_est_cm"]), 118.0)
        self.assertEqual(float(g_rows[0]["cadence_steps_per_min"]), 108.0)


class TestDashboardStreamlitApp(unittest.TestCase):
    """Headless Streamlit AppTest verifying Webcam Live (Posture/Movement/Gait) runs error-free."""

    def test_webcam_live_posture_movement_and_gait_no_errors(self):
        lm = sample_landmarks()
        fake_posture = PostureReport(
            shoulder_tilt_deg=1.2,
            head_tilt_deg=1.8,
            pelvic_tilt_deg=0.5,
            spinal_alignment="straight",
            asymmetry_score=0.01,
            scoliosis_index=0.35,
            scoliosis_status="normal",
            recommendations=["Posture within normal range."],
            raw_landmarks=lm,
        )
        fake_movement_obs = {
            "angle": 120.0,
            "joint": "elbow",
            "side": "left",
            "triplet": (11, 13, 15),
            "points": ((200.0, 150.0), (220.0, 220.0), (240.0, 290.0)),
            "landmarks": lm,
        }
        fake_gait_obs = {
            "time_s": 1.0,
            "hip_x": 300.0,
            "heel_y": 410.0,
            "heel_l_y": 410.0,
            "heel_r_y": 405.0,
            "ankle_l_x": 270.0,
            "ankle_r_x": 350.0,
            "step_spread_px": 80.0,
            "stride_est_cm": 80.0,
            "knee_flexion_deg": 52.0,
            "hip_flexion_deg": 29.0,
            "landmarks": lm,
        }

        with (
            patch("cv2.VideoCapture", side_effect=lambda *a, **kw: FakeCapture(frames=4)),
            patch("src.analysis.posture.PostureAnalyzer.analyze_frame", return_value=fake_posture),
            patch("src.analysis.movement.MovementAnalyzer.analyze_frame", return_value=fake_movement_obs),
            patch("src.analysis.gait.GaitAnalyzer.analyze_frame", return_value=fake_gait_obs),
        ):
            at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20)
            at.run()
            self.assertEqual(len(at.exception), 0)

            # Switch to Webcam Live
            at.radio[0].set_value("📷 Webcam Live").run()
            self.assertEqual(len(at.exception), 0)

            # 1) Posture Live Mode
            at.radio[1].set_value("Posture").run()
            start_btn = [b for b in at.button if "Start" in b.label][0]
            start_btn.click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertGreaterEqual(len(at.session_state["wc_results"]), 1)

            # Generate AI report directly from Webcam Live results (template fallback)
            at.sidebar.toggle[0].set_value(False).run()
            gen_btns = [b for b in at.button if "Generate AI Report" in b.label]
            self.assertEqual(len(gen_btns), 1)
            gen_btns[0].click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertTrue(any("REPORT POSTURE" in ta.value for ta in at.text_area))

            # 2) Movement Live Mode (with joint change to elbow and new 25-keypoint joint)
            at.radio[1].set_value("Movement").run()
            self.assertEqual(len(at.exception), 0)
            joint_sb = [sb for sb in at.selectbox if "Joint" in sb.label][0]
            joint_sb.set_value("cervical_flexion").run()
            self.assertEqual(len(at.exception), 0)
            joint_sb = [sb for sb in at.selectbox if "Joint" in sb.label][0]
            joint_sb.set_value("elbow").run()
            start_btn = [b for b in at.button if "Start" in b.label][0]
            start_btn.click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertGreaterEqual(len(at.session_state["wc_results"]), 1)
            self.assertTrue(any("Download CSV" in b.label for b in at.get("download_button")))

            # 3) Gait Live Mode (with custom pixel scale)
            at.radio[1].set_value("Gait").run()
            self.assertEqual(len(at.exception), 0)
            at.number_input[0].set_value(0.6).run()
            start_btn = [b for b in at.button if "Start" in b.label][0]
            start_btn.click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertGreaterEqual(len(at.session_state["wc_results"]), 1)

    def test_webcam_unavailable_handles_gracefully(self):
        with patch("cv2.VideoCapture", return_value=FakeCapture(opened=False)):
            at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20)
            at.run()
            at.radio[0].set_value("📷 Webcam Live").run()
            start_btn = [b for b in at.button if "Start" in b.label][0]
            start_btn.click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertFalse(at.session_state["wc_running"])
            self.assertTrue(any("Webcam tidak dapat dibuka" in e.value for e in at.error))

    def test_webcam_live_empty_frames_all_modes_no_crash(self):
        with (
            patch("cv2.VideoCapture", side_effect=lambda *a, **kw: FakeCapture(frames=3)),
            patch("src.analysis.posture.PostureAnalyzer.analyze_frame", return_value=None),
            patch("src.analysis.movement.MovementAnalyzer.analyze_frame", return_value=None),
            patch("src.analysis.gait.GaitAnalyzer.analyze_frame", return_value=None),
        ):
            at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20)
            at.run()
            at.radio[0].set_value("📷 Webcam Live").run()
            for mode in ("Posture", "Movement", "Gait"):
                at.radio[1].set_value(mode).run()
                start_btn = [b for b in at.button if "Start" in b.label][0]
                start_btn.click().run()
                self.assertEqual(len(at.exception), 0)

    def test_detect_and_analyze_uses_cache(self):
        dashboard.analyze_media_cached.clear()
        fake_res = {"type": "posture", "duration": 0.0, "data": {"spinal_alignment": "straight"}, "error": None}
        with patch("src.dashboard._run_media_analysis", return_value=fake_res) as mock_run:
            r1 = dashboard.detect_and_analyze("/tmp/fake.jpg", file_hash="hash_abc")
            r2 = dashboard.detect_and_analyze("/tmp/fake.jpg", file_hash="hash_abc")
            self.assertEqual(r1, fake_res)
            self.assertEqual(r2, fake_res)
            self.assertEqual(mock_run.call_count, 1)

    def test_upload_gdrive_csv_download_button_rendered(self):
        at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20)
        at.run()
        self.assertEqual(len(at.exception), 0)

        for rtype, sample_data in (
            (
                "posture",
                {
                    "shoulder_tilt_deg": 1.2,
                    "head_tilt_deg": 1.5,
                    "pelvic_tilt_deg": 0.6,
                    "spinal_alignment": "neutral",
                    "recommendations": ["Posture normal."],
                },
            ),
            (
                "movement",
                {
                    "joint_angles": [100.0, 130.0, 105.0],
                    "rep_count": 1,
                    "peak_velocity": 80.0,
                    "range_of_motion": 30.0,
                    "peak_angle": 130.0,
                    "min_angle": 100.0,
                    "recommendations": ["ROM normal."],
                },
            ),
            (
                "gait",
                {
                    "stride_length_cm": 118.0,
                    "cadence_steps_per_min": 110.0,
                    "velocity_cm_per_s": 108.2,
                    "stance_ratio": 0.61,
                    "step_symmetry": 0.96,
                    "knee_flexion_deg": 57.0,
                    "hip_flexion_deg": 30.0,
                    "recommendations": ["Gait normal."],
                },
            ),
        ):
            at.session_state["last_analysis"] = {
                "cache_key": f"test:{rtype}",
                "filename": f"sample_{rtype}.mp4",
                "result": {
                    "type": rtype,
                    "duration": 10.0,
                    "data": sample_data,
                    "error": None,
                },
            }
            at.run()
            self.assertEqual(len(at.exception), 0)
            dl_btns = at.get("download_button")
            self.assertTrue(
                any("Download CSV" in b.label for b in dl_btns),
                f"CSV download button missing for {rtype}",
            )


if __name__ == "__main__":
    unittest.main()
