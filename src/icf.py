"""P3: ICF (International Classification of Functioning, Disability and Health)
mapping dari metrik fisioterapi ke domain ICF.

ICF domain yang dipetakan:
  b125 — Body structure integrity
  b145 — Musculoskeletal system
  b710 — Joint mobility
  b730 — Motor control
  b760 — Energy generation / metabolism
  d450 — Walking
  d455 — Moving body
  e530 — Instruction
  e580 — Professional healthcare services

Setiap mapping mengembalikan list {domain, code, descriptor, level, justification}.
Level: 0=full limitation, 1=severe, 2=moderate, 3=mild, 4=no problem (WHO ICF qualifier set).
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ICFMapping:
    domain: str          # e.g. "d450"
    code: str           # e.g. "d450 walking"
    descriptor: str     # human-readable
    level: int          # 0-4 WHO qualifier
    justification: str # metrik apa yang memicu
    recommendations: List[str] = field(default_factory=list)


# ── Lookup metrik → ICF domain ──────────────────────────────────────────
# Format: (metrik_key, threshold, direction, icf_domain, icf_code, descriptor)

_ICF_RULES = [
    # Gait
    ("velocity_cm_per_s", 80.0, "below", "d450", "d450.0 Walking",
     "Walking (mobility) — kecepatan jalan di bawah rentang normal dewasa (80-150 cm/s)."),
    ("velocity_cm_per_s", 150.0, "above", "d450", "d450.0 Walking",
     "Walking — kecepatan di atas rentang; verifikasi kalibrasi."),
    ("cadence_steps_per_min", 90.0, "below", "b730", "b730 Motor control",
     "Motor control — cadence rendah (<90 spm), indikasikan gangguan ritme / kontrol langkah."),
    ("cadence_steps_per_min", 120.0, "above", "b730", "b730 Motor control",
     "Motor control — cadence tinggi; pastikan bukan langkah cepat abnormal."),
    ("step_symmetry", 0.8, "below", "b730", "b730 Motor control",
     "Motor control — asimetri langkah signifikan; evaluasi kelemahan unilateral."),
    ("stance_ratio", 0.6, "below", "d450", "d450.0 Walking",
     "Walking — rasio stance < 0.6 (normal 0.6); swing phase terlalu panjang."),
    ("knee_flexion_deg", 30.0, "below", "b710", "b710.2 Joint mobility of lower limbs",
     "ROM lutut saat gait < 30°; indikasikan batasan fleksibilitas."),
    ("hip_flexion_deg", 25.0, "below", "b710", "b710.1 Joint mobility of upper limbs / trunk",
     "ROM panggul saat gait < 25°; indikasikan batasan fleksi panggul."),

    # Posture
    ("shoulder_tilt_deg", 5.0, "above", "b145", "b145 Musculoskeletal functioning",
     "Kemiringan bahu > 5°; ketegangan / asimetri otot bahu."),
    ("head_tilt_deg", 10.0, "above", "b145", "b145 Musculoskeletal functioning",
     "Kemiringan kepala > 10°; indikasikan forward head / koreksi postural."),
    ("pelvic_tilt_deg", 5.0, "above", "b145", "b145 Musculoskeletal functioning",
     "Kemiringan panggul > 5°; evaluasi postur panggul (anterior/posterior tilt)."),
    ("scoliosis_index", 10.0, "above", "b125", "b125 Musculoskeletal body structure",
     "Trunk lean frontal > 10°; skrining skoliosis / asimetri trunk."),

    # Movement
    ("range_of_motion", 50.0, "below", "b710", "b710.0 Joint mobility",
     "ROM < 50°; batasan pergerakan sendi signifikan."),
    ("peak_velocity", 60.0, "below", "b730", "b730 Motor control",
     "Kecepatan sudut puncak < 60°/s; indikasikan kelemahan / kontrol gerak."),
    ("rep_count", 10, "below", "b760", "b760 Energy generation and metabolism",
     "Jumlah rep < 10; indikasikan kelelahan / kelemahan otot."),
]


def map_to_icf(report_type: str, data: dict) -> List[ICFMapping]:
    """Petakan hasil analisis ke domain ICF.

    Args:
        report_type: "posture" | "movement" | "gait"
        data: dict metrik (hasil from analysis module)
    Returns:
        List[ICFMapping] — kosong jika semua metrik normal.
    """
    mappings: List[ICFMapping] = []
    if report_type == "gait" and "cadence_steps_per_min" in data and data["cadence_steps_per_min"] is None:
        return mappings  # siklus jalan tidak terukur
    for key, threshold, direction, domain, code, desc in _ICF_RULES:
        val = data.get(key)
        if val is None:
            continue
        try:
            val_f = float(val)
        except (TypeError, ValueError):
            continue
        triggered = False
        if direction == "below" and val_f < threshold:
            triggered = True
            # WHO qualifier: semakin jauh dari threshold → semakin rendah level
            if key == "step_symmetry":
                level = 3 if val_f >= 0.6 else 2
            elif key == "rep_count":
                level = 3 if val_f >= 5 else 2
            else:
                level = 3  # mild
        elif direction == "above" and val_f > threshold:
            triggered = True
            if key == "scoliosis_index":
                level = 2 if val_f > 20 else 3
            elif key in ("shoulder_tilt_deg", "head_tilt_deg", "pelvic_tilt_deg"):
                level = 3 if val_f < threshold * 2 else 2
            else:
                level = 3
        else:
            continue
        if triggered:
            recs = _recommend_for(domain, key, val_f)
            mappings.append(ICFMapping(
                domain=domain,
                code=code,
                descriptor=desc,
                level=level,
                justification=f"{key} = {val_f} (threshold: {direction} {threshold})",
                recommendations=recs,
            ))
    return mappings


def _recommend_for(domain: str, key: str, val: float) -> List[str]:
    """Rekomendasi spesifik berdasarkan domain ICF + metrik."""
    RECS = {
        "d450": [
            "Latihan gait: jalan dengan metronome 90-110 spm, 10 menit/hari.",
            "Latihan kekuatan tungkai: squat 3x12, step-up 3x10 per sisi.",
            "Jika asimetri > 0.2: latihan unilateral (single-leg squat, lunge) fokus sisi lemah.",
        ],
        "b730": [
            "Latihan kontrol gerak: balance single-leg stand 30 detik, 3x2.",
            "Reactive agility: figure-8 walk, 5 m x 3 set.",
        ],
        "b710": [
            "Latihan mobilisasi: manual therapy + stretching target joint.",
            "ROM progression: aktif-assisited → aktif, target +10° per minggu.",
        ],
        "b145": [
            "Latihan postural: scapular retraction, chin tucks, thoracic extension.",
            "Ergonomi: evaluasi posture kerja, jeda 30 menit untuk peregangan.",
        ],
        "b125": [
            "Rujuk ke ortopedi jika trunk lean > 20° untuk evaluasi skoliosis.",
            "Latihan peregangan paravertebralis + abdominal bracing.",
        ],
        "b760": [
            "Progresikan volume latihan bertahap +10% per minggu.",
            "Lakukan latihan setelah warm-up (5-10 menit), hindari latihan saat kelelahan.",
        ],
    }
    return RECS.get(domain, ["Konsultasikan fisioterapis untuk protokol spesifik."])


def icf_to_report_lines(mappings: List[ICFMapping]) -> List[str]:
    """Konversi list ICFMapping ke baris report .txt."""
    if not mappings:
        return ["ICF MAPPING: Tidak ada batasan fungsional terdeteksi dari metrik yang terukur."]
    lines = ["ICF MAPPING:"]
    for m in mappings:
        lines.append(f"  [{m.code}] Level {m.level}/4 (WHO qualifier)")
        lines.append(f"    {m.descriptor}")
        lines.append(f"    Basis: {m.justification}")
        for r in m.recommendations:
            lines.append(f"    → {r}")
    return lines


def icf_summary_label(mappings: List[ICFMapping]) -> str:
    """Label singkat untuk dashboard: 'Normal' / '1 domain terdampak' / dll."""
    if not mappings:
        return "Tidak ada temuan (normal hanya untuk metrik terukur)"
    domains = sorted({m.domain for m in mappings})
    if len(domains) == 1:
        return f"1 domain ICF terdampak: {domains[0]}"
    return f"{len(domains)} domain ICF terdampak: {', '.join(domains)}"
