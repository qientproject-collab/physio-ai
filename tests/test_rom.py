"""Unit dan integration tests untuk modul asesmen ROM (src/analysis/rom.py) & tab ROM Assessment."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.analysis.movement import MovementAnalyzer
from src.analysis.rom import (
    CLINICAL_ROM_THRESHOLDS,
    JOINTS_25,
    JointROMResult,
    ROMAnalyzer,
    ROMAssessmentReport,
    analyze_rom_from_video,
    assess_joint_rom,
    build_rom_table,
    get_clinical_threshold,
)
from tests.test_analysis import make_neutral_pose

DASHBOARD_PATH = str(Path(__file__).resolve().parent.parent / "src" / "dashboard.py")


class TestROMAssessmentModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = ROMAnalyzer()

    @classmethod
    def tearDownClass(cls):
        cls.analyzer.close()

    def test_joints_25_matches_movement_analyzer_and_has_clinical_thresholds(self):
        self.assertEqual(JOINTS_25, MovementAnalyzer.JOINTS_25)
        self.assertEqual(len(JOINTS_25), 22)

        for joint in JOINTS_25:
            self.assertIn(joint, CLINICAL_ROM_THRESHOLDS)
            thresh = get_clinical_threshold(joint)
            self.assertEqual(thresh.joint, joint)
            self.assertGreater(thresh.min_normal_deg, 0.0)
            self.assertGreaterEqual(thresh.normal_max_deg, thresh.min_normal_deg)
            # Mendukung akses atribut maupun dictionary style
            self.assertEqual(thresh["min_normal_deg"], thresh.min_normal_deg)
            self.assertTrue(bool(thresh.label))

    def test_assess_joint_rom_normal_vs_restricted_across_all_joints_25(self):
        for joint in JOINTS_25:
            th = get_clinical_threshold(joint)
            res_norm = assess_joint_rom(joint, th.min_normal_deg + 5.0, side="left")
            self.assertIsInstance(res_norm, JointROMResult)
            self.assertEqual(res_norm.status, "normal")
            self.assertEqual(res_norm.color, "green")
            self.assertEqual(res_norm.deficit_deg, 0.0)

            res_mild = assess_joint_rom(joint, th.min_normal_deg * 0.85, side="right")
            self.assertEqual(res_mild.status, "restricted")
            self.assertEqual(res_mild.color, "yellow")
            self.assertGreater(res_mild.deficit_deg, 0.0)

            res_severe = assess_joint_rom(joint, th.min_normal_deg * 0.50, side="right")
            self.assertEqual(res_severe.status, "restricted")
            self.assertEqual(res_severe.color, "red")
            self.assertGreater(res_severe.deficit_deg, res_mild.deficit_deg)

    def test_build_rom_table_dataframe_schema_and_status(self):
        measured = {
            "shoulder_flex": 165.0,   # >= 150 -> normal
            "elbow_flex": 95.0,       # < 130 -> restricted
            "knee_flex": 130.0,       # >= 115 -> normal
            "cervical_flexion": 22.0, # < 35 -> restricted
        }
        df = build_rom_table(measured, sides={"elbow_flex": "right"})
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 4)
        status_map = dict(zip(df["joint"], df["status"]))
        self.assertEqual(status_map["shoulder_flex"], "normal")
        self.assertEqual(status_map["elbow_flex"], "restricted")
        self.assertEqual(status_map["knee_flex"], "normal")
        self.assertEqual(status_map["cervical_flexion"], "restricted")

    def test_extract_joints_and_summarize_history(self):
        pose = make_neutral_pose()
        obs = self.analyzer.extract_joints_from_landmarks(pose, w=640, h=480)
        self.assertEqual(set(obs.keys()), set(JOINTS_25))
        for j, info in obs.items():
            self.assertIn("angle", info)
            self.assertIn(info["side"], ("left", "right"))
            self.assertEqual(len(info["triplet"]), 3)

        obs_right = self.analyzer.extract_joints_from_landmarks(
            pose, w=640, h=480, joints=["knee_flex", "hip_flex"], side="right"
        )
        self.assertEqual(obs_right["knee_flex"]["side"], "right")

        history = {
            "knee_flex": [45.0, 90.0, 170.0, 60.0],     # ROM 125° >= 115° -> normal
            "shoulder_flex": [60.0, 110.0, 140.0, 80.0], # ROM 80° < 150° -> restricted
        }
        report = self.analyzer.summarize_joint_history(history)
        self.assertIsInstance(report, ROMAssessmentReport)
        self.assertEqual(report.normal_count, 1)
        self.assertEqual(report.restricted_count, 1)
        self.assertEqual(report.overall_status, "restricted")
        df_rep = report.to_dataframe()
        self.assertEqual(len(df_rep), 2)
        self.assertEqual(set(df_rep["status"]), {"normal", "restricted"})

    def test_invalid_joint_and_blank_frame_and_video(self):
        blank = np.zeros((360, 480, 3), dtype=np.uint8)
        self.assertIsNone(self.analyzer.analyze_frame(blank, joints=["knee_flex"], timestamp_ms=10))
        with self.assertRaises(ValueError):
            get_clinical_threshold("unknown_joint_xyz")
        with self.assertRaises(ValueError):
            self.analyzer.analyze_frame(blank, joints=["unknown_joint_xyz"])

        pose_ext = make_neutral_pose()
        pose_flex = make_neutral_pose()
        # Tekuk lutut kiri (23-25-27) secara tajam pada frame kedua
        pose_flex[25].x = 0.72
        pose_flex[25].y = 0.72
        pose_flex[27].x = 0.50
        pose_flex[27].y = 0.74

        res1 = MagicMock()
        res1.pose_landmarks = [pose_ext]
        res2 = MagicMock()
        res2.pose_landmarks = [pose_flex]
        fake_lm = MagicMock()
        fake_lm.detect_for_video.side_effect = [res1, res2, res1]

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.return_value = 5.0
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
            vid_path = os.path.join(tmpdir, "rom_clip.mp4")
            rep = analyze_rom_from_video(vid_path, joints=["knee_flex"], sample_fps=5)
            self.assertEqual(len(rep.rom_table), 1)
            self.assertEqual(rep.rom_table[0]["joint"], "knee_flex")
            self.assertIn(rep.rom_table[0]["status"], ("normal", "restricted"))


class TestROMDashboardTab(unittest.TestCase):
    def test_rom_tab_calculator_and_status_transition(self):
        at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
        self.assertEqual(len(at.exception), 0)

        # Pindah ke mode kalkulator ROM klinis di tab ROM Assessment
        at.segmented_control(key="rom_input_mode").set_value("Kalkulator / Input ROM Klinis").run()
        self.assertEqual(len(at.exception), 0)

        self.assertGreaterEqual(len(at.dataframe), 1)
        rom_df = next(
            df_el.value for df_el in at.dataframe if "measured_rom_deg" in df_el.value.columns
        )
        self.assertGreaterEqual(len(rom_df), 5)
        self.assertTrue((rom_df["status"] == "normal").all())

        # Turunkan slider knee_flex di bawah ambang klinis 115° -> harus berubah menjadi restricted
        at.slider(key="rom_manual_slider_knee_flex").set_value(70.0).run()
        self.assertEqual(len(at.exception), 0)
        rom_df_after = next(
            df_el.value for df_el in at.dataframe if "measured_rom_deg" in df_el.value.columns
        )
        knee_row = rom_df_after[rom_df_after["joint"] == "knee_flex"].iloc[0]
        self.assertEqual(knee_row["status"], "restricted")
        self.assertGreaterEqual(len(at.echarts_chart), 1)


if __name__ == "__main__":
    unittest.main()
