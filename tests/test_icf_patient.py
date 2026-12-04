"""P3 tests: ICF mapping + PatientIdentity + report with ICF & identity."""

import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.icf import map_to_icf, icf_to_report_lines, icf_summary_label, ICFMapping
from src.patient import PatientIdentity
from src.reports.generator import ReportGenerator


class TestICFMapping(unittest.TestCase):
    def test_normal_gait_returns_empty(self):
        data = {
            "velocity_cm_per_s": 120.0,
            "cadence_steps_per_min": 100.0,
            "step_symmetry": 0.95,
            "stance_ratio": 0.6,
            "knee_flexion_deg": 60.0,
            "hip_flexion_deg": 35.0,
        }
        self.assertEqual(map_to_icf("gait", data), [])

    def test_low_velocity_triggers_d450(self):
        data = {"velocity_cm_per_s": 50.0, "cadence_steps_per_min": 100.0}
        mappings = map_to_icf("gait", data)
        domains = [m.domain for m in mappings]
        self.assertIn("d450", domains)
        d450 = next(m for m in mappings if m.domain == "d450")
        self.assertEqual(d450.level, 3)
        self.assertIn("d450", d450.code)
        self.assertTrue(d450.recommendations)

    def test_low_cadence_triggers_b730(self):
        data = {"cadence_steps_per_min": 70.0}
        mappings = map_to_icf("gait", data)
        domains = [m.domain for m in mappings]
        self.assertIn("b730", domains)

    def test_asymmetric_step_triggers_b730(self):
        data = {"step_symmetry": 0.55}
        mappings = map_to_icf("gait", data)
        b730 = [m for m in mappings if m.domain == "b730"]
        self.assertTrue(b730)
        self.assertEqual(b730[0].level, 2)  # < 0.6 → level 2 (severe)

    def test_high_shoulder_tilt_triggers_b145(self):
        data = {"shoulder_tilt_deg": 12.0}
        mappings = map_to_icf("posture", data)
        domains = [m.domain for m in mappings]
        self.assertIn("b145", domains)

    def test_high_scoliosis_triggers_b125(self):
        data = {"scoliosis_index": 15.0}
        mappings = map_to_icf("posture", data)
        domains = [m.domain for m in mappings]
        self.assertIn("b125", domains)
        m125 = next(m for m in mappings if m.domain == "b125")
        self.assertEqual(m125.level, 3)  # 15° → mild

    def test_low_rom_triggers_b710(self):
        data = {"range_of_motion": 30.0}
        mappings = map_to_icf("movement", data)
        domains = [m.domain for m in mappings]
        self.assertIn("b710", domains)

    def test_icf_to_report_lines_normal(self):
        lines = icf_to_report_lines([])
        self.assertEqual(len(lines), 1)
        self.assertIn("tidak ada batasan" , lines[0].lower())

    def test_icf_to_report_lines_populated(self):
        m = ICFMapping(
            domain="d450", code="d450.0 Walking", descriptor="Walking",
            level=3, justification="velocity=50", recommendations=["metronome"],
        )
        lines = icf_to_report_lines([m])
        self.assertIn("d450", lines[1])
        self.assertIn("Level 3/4", lines[1])

    def test_icf_summary_label(self):
        self.assertIn("normal", icf_summary_label([]))
        m = ICFMapping("d450", "d450.0", "x", 3, "y")
        self.assertIn("1 domain", icf_summary_label([m]))


class TestPatientIdentity(unittest.TestCase):
    def test_report_block(self):
        p = PatientIdentity(
            name="Budi", age=45, gender="male",
            height_cm=170.0, weight_kg=70.0,
            diagnosis="Low back pain", comorbidities="DM type 2",
            pain_vas=5, pain_location="lumbal",
        )
        block = p.to_report_block()
        self.assertIn("Budi", block)
        self.assertIn("45", block)
        self.assertIn("Low back pain", block)
        self.assertIn("DM type 2", block)
        self.assertIn("5/10", block)

    def test_to_dict_roundtrip(self):
        p = PatientIdentity(name="X", age=30)
        d = p.to_dict()
        p2 = PatientIdentity(**d)
        self.assertEqual(p2.name, "X")
        self.assertEqual(p2.age, 30)


class TestReportWithICF(unittest.TestCase):
    def test_gait_report_includes_icf_and_identity(self):
        gen = ReportGenerator(use_llm=False)
        p = PatientIdentity(name="Test", age=50, diagnosis="Gait asymmetry")
        data = {
            "velocity_cm_per_s": 60.0,
            "cadence_steps_per_min": 80.0,
            "step_symmetry": 0.7,
            "stance_ratio": 0.55,
            "knee_flexion_deg": 40.0,
            "hip_flexion_deg": 20.0,
            "recommendations": ["Cadence rendah"],
        }
        report = gen.generate_gait_report("Test", data, data["recommendations"], patient=p)
        # Identitas ada
        self.assertIn("IDENTITAS PASIEN", report)
        self.assertIn("Test", report)
        self.assertIn("50 tahun", report)
        self.assertIn("Gait asymmetry", report)
        # ICF ada
        self.assertIn("ICF MAPPING", report)
        self.assertIn("d450", report)
        self.assertIn("b730", report)
        # Disclaimer ada
        self.assertIn("BUKAN DIAGNOSIS", report)

    def test_normal_posture_report_no_icf_trigger(self):
        gen = ReportGenerator(use_llm=False)
        p = PatientIdentity(name="Normal")
        data = {
            "shoulder_tilt_deg": 2.0,
            "head_tilt_deg": 1.0,
            "pelvic_tilt_deg": 1.0,
            "spinal_alignment": "straight",
            "scoliosis_index": 3.0,
            "asymmetry_score": 0.1,
            "recommendations": [],
        }
        report = gen.generate_posture_report("Normal", data, [], patient=p)
        self.assertIn("IDENTITAS PASIEN", report)
        # ICF normal → "tidak ada batasan"
        self.assertIn("tidak ada batasan", report.lower())


class TestGoniometer(unittest.TestCase):
    """P3: Goniometer statis input manual + cross-check."""

    def test_cross_check_valid(self):
        from src.goniometer import cross_check
        cc = cross_check(ai_rom_deg=70, goni_deg=75, joint="knee")
        self.assertTrue(cc["valid"])
        self.assertEqual(cc["diff_deg"], 5.0)
        self.assertEqual(cc["ai_deg"], 70.0)

    def test_cross_check_invalid_large_diff(self):
        from src.goniometer import cross_check
        cc = cross_check(ai_rom_deg=50, goni_deg=80, joint="knee")
        self.assertFalse(cc["valid"])
        self.assertEqual(cc["diff_deg"], 30.0)

    def test_cross_check_below_normal(self):
        from src.goniometer import cross_check
        cc = cross_check(ai_rom_deg=40, goni_deg=45, joint="knee")
        self.assertIn("di bawah", cc["ai_status"])

    def test_goni_session(self):
        from src.goniometer import GoniometerSession
        s = GoniometerSession()
        s.add("knee", "flexion", 80, "left")
        s.add("shoulder", "abduction", 160, "right")
        d = s.to_dict()
        self.assertEqual(len(d["entries"]), 2)
        self.assertEqual(d["entries"][0]["joint"], "knee")

    def test_goni_report_lines(self):
        from src.goniometer import GoniometerSession, goni_report_lines
        s = GoniometerSession()
        s.add("knee", "flexion", 80, "unilateral")
        lines = goni_report_lines(s, ai_results={"knee": {"rom_deg": 78}})
        self.assertIn("GONIOMETER", lines[0])
        self.assertTrue(any("80" in l for l in lines))


if __name__ == "__main__":
    unittest.main()
