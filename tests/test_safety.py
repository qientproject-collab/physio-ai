"""Yang tidak terukur harus n/a, bukan angka atau label "normal"."""
from src.analysis.gait import GaitAnalyzer
from src.analysis.rom import ROMAnalyzer


def test_standing_still_is_not_a_gait_result():
    still = [dict(time_s=i / 15, hip_x=500, heel_y=900, heel_l_y=900, heel_r_y=900,
                  step_spread_px=5, knee_flexion_deg=2, hip_flexion_deg=2) for i in range(45)]
    g = GaitAnalyzer.__new__(GaitAnalyzer)
    g.pixel_scale = 0.2
    m = g.summarize_samples(still, sample_fps=15)
    assert (m.cadence_steps_per_min, m.velocity_cm_per_s, m.stance_ratio, m.step_symmetry) == (None,) * 4


def test_unmoved_joint_is_not_restricted():
    res = ROMAnalyzer.assess_angle_series("knee_flex", [175, 176, 175, 174])
    assert res.status == "not_assessed"
