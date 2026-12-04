"""Tests: L/R labels, thin skeleton, dynamic trunk curve, plane-aware alignment, camera sources."""

import unittest

import numpy as np

from src import dashboard
from src.analysis.posture import PostureAnalyzer, compute_trunk_curve
from tests.test_analysis import FakeLandmark, make_neutral_pose


def lm_dict(pose, w=640, h=480):
    return {
        i: {"x": p.x * w, "y": p.y * h, "z": 0.0, "visibility": p.visibility}
        for i, p in enumerate(pose)
    }


class TestTrunkCurve(unittest.TestCase):
    def test_straight_body_gives_vertical_curve(self):
        tc = compute_trunk_curve(lm_dict(make_neutral_pose()))
        xs = [x for x, _ in tc["curve"]]
        self.assertLessEqual(max(xs) - min(xs), 1)
        self.assertAlmostEqual(tc["lean_deg"], 0.0, places=1)

    def test_curve_follows_head_shift(self):
        pose = make_neutral_pose()
        for i in (0, 7, 8):  # head shifted right
            pose[i].x += 0.12
        tc = compute_trunk_curve(lm_dict(pose))
        xs = [x for x, _ in tc["curve"]]
        self.assertGreater(max(xs) - min(xs), 20)  # no longer a static vertical line
        self.assertGreater(tc["curve"][0][0], tc["curve"][-1][0])  # top bends toward the head

    def test_curve_passes_through_neck(self):
        tc = compute_trunk_curve(lm_dict(make_neutral_pose()))
        mid = tc["curve"][len(tc["curve"]) // 2]
        self.assertLess(abs(mid[0] - tc["neck"][0]), 25)

    def test_hidden_hips_returns_none(self):
        pose = make_neutral_pose()
        pose[23].visibility = pose[24].visibility = 0.1
        self.assertIsNone(compute_trunk_curve(lm_dict(pose)))


class TestPlaneAwareAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = PostureAnalyzer()

    @classmethod
    def tearDownClass(cls):
        cls.analyzer.close()

    def test_lateral_lean_not_reported_as_flexion(self):
        pose = make_neutral_pose()
        for i in (0, 7, 8, 11, 12, 13, 14):
            pose[i].x += 0.08  # shoulders/head shifted right of hips (frontal view)
        rep = self.analyzer._compute_report(pose, 640, 480)
        self.assertIn("lateral", rep.spinal_alignment)
        self.assertNotIn("flexion", rep.spinal_alignment.split("(")[0])

    def test_side_view_flexion_and_extension(self):
        def side_pose(shoulder_dx):
            pose = make_neutral_pose()
            pose[11] = FakeLandmark(0.50 + shoulder_dx, 0.28)
            pose[12] = FakeLandmark(0.49 + shoulder_dx, 0.28)
            pose[23] = FakeLandmark(0.50, 0.55)
            pose[24] = FakeLandmark(0.49, 0.55)
            pose[0] = FakeLandmark(0.60 + shoulder_dx, 0.15)  # nose points to image-right
            return pose

        flex = self.analyzer._compute_report(side_pose(0.10), 640, 480)
        ext = self.analyzer._compute_report(side_pose(-0.10), 640, 480)
        self.assertTrue(flex.spinal_alignment.startswith("flexion"))
        self.assertTrue(ext.spinal_alignment.startswith("extension"))
        self.assertEqual(flex.scoliosis_status, "not_assessed")


class TestOverlay(unittest.TestCase):
    def _draw(self, width=640):
        h = int(width * 0.75)
        frame = np.full((h, width, 3), 40, dtype=np.uint8)
        dashboard.draw_pose_skeleton(frame, lm_dict(make_neutral_pose(), width, h))
        return frame

    def test_labels_are_l_r_ascii(self):
        import inspect

        src = inspect.getsource(dashboard.draw_pose_skeleton)
        self.assertNotIn("KIRI", src)
        self.assertNotIn("KANAN", src)
        self.assertNotIn("°", src)
        # L/R labels live in the _draw_pair_lr helper now; assert it is wired in
        self.assertIn("_draw_pair_lr", src)
        pair_src = inspect.getsource(dashboard._draw_pair_lr)
        self.assertIn('"L"', pair_src)
        self.assertIn('"R"', pair_src)

    def test_plumb_line_visible_white_pixels(self):
        frame = self._draw()
        white = np.all(frame > 200, axis=2).sum()
        self.assertGreater(white, 30)

    def test_skeleton_is_thin_at_640(self):
        frame = np.full((480, 640, 3), 40, dtype=np.uint8)
        lm = lm_dict(make_neutral_pose())
        for i in (7, 8, 0):  # keep only the limb under test: draw a lone arm segment
            lm[i]["visibility"] = 0.0
        dashboard.draw_pose_skeleton(frame, lm)
        # Forearm 13->15 is purely skeleton green; sample its horizontal cross-section
        x13, y13 = lm[13]["x"], lm[13]["y"]
        x15, y15 = lm[15]["x"], lm[15]["y"]
        ym, xm = int((y13 + y15) / 2), int((x13 + x15) / 2)
        row = frame[ym, xm - 6 : xm + 7]
        greenish = np.sum((row[:, 1] > 150) & (row[:, 0] < 140))
        self.assertLessEqual(greenish, 3)


class TestCameraSources(unittest.TestCase):
    def test_validate_stream_url(self):
        self.assertEqual(dashboard.validate_stream_url(" rtsp://10.0.0.5:8554/live "), "rtsp://10.0.0.5:8554/live")
        self.assertIsNotNone(dashboard.validate_stream_url("http://10.0.0.5:8080/video"))
        for bad in ("", "file:///etc/passwd", "/dev/video0", "concat:a|b", "ftp://x/y"):
            self.assertIsNone(dashboard.validate_stream_url(bad))

    def test_rotate_frame(self):
        f = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertEqual(dashboard.rotate_frame(f, 0).shape[:2], (480, 640))
        self.assertEqual(dashboard.rotate_frame(f, 90).shape[:2], (640, 480))
        self.assertEqual(dashboard.rotate_frame(f, 180).shape[:2], (480, 640))
        self.assertEqual(dashboard.rotate_frame(f, 270).shape[:2], (640, 480))


if __name__ == "__main__":
    unittest.main()
