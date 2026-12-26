"""AI report generation using free local LLM via Ollama.
No API key required. Falls back to template-based report if Ollama unavailable.
P3: + ICF mapping + identitas pasien di report.
"""

from typing import List, Optional
import requests
from src.icf import map_to_icf, icf_to_report_lines, icf_summary_label
from src.patient import PatientIdentity
from src.goniometer import GoniometerSession, GoniometerEntry, cross_check

# P0-4: Safety disclaimer - wajib di semua output
SAFETY_DISCLAIMER = """
⚠️ PENTING: Hasil ini bersifat SKRINING & EDUKASI, BUKAN DIAGNOSIS KLINIS.
Konsultasikan fisioterapis/ahli untuk evaluasi & penanganan.
"""


def _unit(value, unit):
    return "n/a (tidak terukur/belum dikalibrasi)" if value is None else f"{value} {unit}"


class ReportGenerator:
    """Generates therapy reports from analysis results using Ollama or template fallback."""

    OLLAMA_BASE_URL = "http://localhost:11434"
    OLLAMA_URL = f"{OLLAMA_BASE_URL}/api/generate"
    OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
    OLLAMA_MODEL = "llama3"

    def __init__(self, use_llm: bool = True, model: Optional[str] = None):
        self.use_llm = use_llm
        if model:
            self.OLLAMA_MODEL = model
        self.ollama_available = self._check_ollama() if use_llm else False

    def _check_ollama(self) -> bool:
        """Fast non-blocking check via /api/tags to verify server & model availability."""
        try:
            resp = requests.get(self.OLLAMA_TAGS_URL, timeout=1.5)
            if resp.status_code != 200:
                return False
            models = resp.json().get("models", [])
            names = [m.get("name", "") for m in models if isinstance(m, dict)]
            target = self.OLLAMA_MODEL.split(":")[0]
            return any(n == self.OLLAMA_MODEL or n.startswith(f"{target}:") for n in names)
        except Exception:
            return False

    def generate_posture_report(
        self,
        patient_name: str,
        report_data: dict,
        recommendations: List[str],
        patient: Optional[PatientIdentity] = None,
        goni_entries: Optional[List[dict]] = None,
    ) -> str:
        """Generate posture report with ICF mapping + patient identity + goniometer cross-check."""
        patient = patient or PatientIdentity(name=patient_name)
        icf_map = map_to_icf("posture", report_data)
        if self.use_llm and self.ollama_available:
            prompt = self._posture_prompt(patient, report_data, recommendations, icf_map)
            llm_text = self._call_ollama(prompt)
            if llm_text:
                return self._assemble_report("posture", patient, report_data, recommendations, icf_map, llm_body=llm_text, goni_entries=goni_entries)
        return self._assemble_report("posture", patient, report_data, recommendations, icf_map, llm_body=None, goni_entries=goni_entries)

    def generate_gait_report(
        self,
        patient_name: str,
        gait_data: dict,
        recommendations: List[str],
        patient: Optional[PatientIdentity] = None,
        goni_entries: Optional[List[dict]] = None,
    ) -> str:
        patient = patient or PatientIdentity(name=patient_name)
        icf_map = map_to_icf("gait", gait_data)
        if self.use_llm and self.ollama_available:
            prompt = self._gait_prompt(patient, gait_data, recommendations, icf_map)
            llm_text = self._call_ollama(prompt)
            if llm_text:
                return self._assemble_report("gait", patient, gait_data, recommendations, icf_map, llm_body=llm_text, goni_entries=goni_entries)
        return self._assemble_report("gait", patient, gait_data, recommendations, icf_map, llm_body=None, goni_entries=goni_entries)

    def generate_movement_report(
        self,
        patient_name: str,
        movement_data: dict,
        recommendations: List[str],
        patient: Optional[PatientIdentity] = None,
        goni_entries: Optional[List[dict]] = None,
    ) -> str:
        patient = patient or PatientIdentity(name=patient_name)
        icf_map = map_to_icf("movement", movement_data)
        if self.use_llm and self.ollama_available:
            prompt = self._movement_prompt(patient, movement_data, recommendations, icf_map)
            llm_text = self._call_ollama(prompt)
            if llm_text:
                return self._assemble_report("movement", patient, movement_data, recommendations, icf_map, llm_body=llm_text, goni_entries=goni_entries)
        return self._assemble_report("movement", patient, movement_data, recommendations, icf_map, llm_body=None, goni_entries=goni_entries)

    def _assemble_report(
        self,
        report_type: str,
        patient: PatientIdentity,
        data: dict,
        recs: List[str],
        icf_map,
        llm_body: Optional[str] = None,
        goni_entries: Optional[List[dict]] = None,
    ) -> str:
        """Susun report lengkap: identitas + metrik + goniometer + ICF + rekomendasi + disclaimer."""
        lines: List[str] = []
        # Identitas
        lines.append(patient.to_report_block())
        lines.append("")
        # Header
        title = {"posture": "POSTURE", "gait": "GAIT", "movement": "MOVEMENT"}.get(report_type, report_type.upper())
        lines.append(f"REPORT {title} — {patient.name or 'Tanpa Nama'}")
        lines.append("=" * 40)
        # Body: LLM atau template
        if llm_body:
            lines.append(llm_body.strip())
        else:
            lines.extend(self._metric_lines(report_type, data))
        # Goniometer cross-check
        if goni_entries:
            lines.extend(self._goni_block(report_type, data, goni_entries))
        # ICF mapping
        lines.append("")
        lines.extend(icf_to_report_lines(icf_map))
        # Rekomendasi
        lines.append("")
        lines.append("REKOMENDASI TINDAK LANJUT:")
        if recs:
            lines.extend(f"• {r}" for r in recs)
        else:
            lines.append("• Metrik dalam rentang normal — pertahankan aktivitas rutin.")
        # Disclaimer
        lines.append("")
        lines.append(SAFETY_DISCLAIMER.strip())
        return "\n".join(lines)

    def _goni_block(self, report_type: str, data: dict, goni_entries: List[dict]) -> List[str]:
        """Blok goniometer + cross-check di report."""
        from src.goniometer import cross_check
        lines = [""]
        lines.append("GONIOMETER STATIS:")
        for g in goni_entries:
            lines.append(f"  • {g['joint']} {g['movement']} ({g.get('side','unilateral')}): {g.get('measured_deg',0)}°")
        # Cross-check
        if report_type == "movement":
            ai_rom = float(data.get("range_of_motion", 0))
            ai_joint = str(data.get("joint", "knee"))
            g = next((x for x in goni_entries if x.get("joint") == ai_joint), None)
            if g and ai_rom > 0:
                cc = cross_check(ai_rom, float(g.get("measured_deg", 0)), joint=ai_joint)
                icon = "✅" if cc["valid"] else "⚠️"
                lines.append(
                    f"  {icon} Cross-check {ai_joint}: AI={cc['ai_deg']}°  Goni={cc['goni_deg']}°  "
                    f"Selisih={cc['diff_deg']}° ({cc['diff_pct']}%)"
                )
                if cc["note"]:
                    lines.append(f"     → {cc['note']}")
        elif report_type == "gait":
            for jn in ["knee", "hip"]:
                ai_val = float(data.get(f"{jn}_flexion_deg", 0))
                g = next((x for x in goni_entries if x.get("joint") == jn and x.get("movement") == "flexion"), None)
                if ai_val > 0 and g:
                    cc = cross_check(ai_val, float(g.get("measured_deg", 0)), joint=jn)
                    icon = "✅" if cc["valid"] else "⚠️"
                    lines.append(f"  {icon} Cross-check {jn} flexion: AI={cc['ai_deg']}°  Goni={cc['goni_deg']}°  Selisih={cc['diff_deg']}°")
        return lines

    def _metric_lines(self, report_type: str, data: dict) -> List[str]:
        """Baris metrik per tipe report."""
        if report_type == "posture":
            return [
                f"Kemiringan bahu: {_unit(data.get('shoulder_tilt_deg'), '°')}",
                f"Kemiringan kepala: {_unit(data.get('head_tilt_deg'), '°')}",
                f"Kemiringan panggul: {_unit(data.get('pelvic_tilt_deg'), '°')}",
                f"Alignment tulang belakang: {data.get('spinal_alignment', 'unknown')}",
                f"Trunk Lean (Frontal): {_unit(data.get('scoliosis_index'), '°')} ({data.get('scoliosis_status', 'normal')})",
                f"Skor asimetri: {data.get('asymmetry_score') if data.get('asymmetry_score') is not None else 'n/a'}",
            ]
        if report_type == "gait":
            return [
                f"Stride length: {_unit(data.get('stride_length_cm'), 'cm')}",
                f"Cadence: {data.get('cadence_steps_per_min') if data.get('cadence_steps_per_min') is not None else 'n/a'} langkah/menit",
                f"Kecepatan: {_unit(data.get('velocity_cm_per_s'), 'cm/detik')}",
                f"Rasio stance: {data.get('stance_ratio') if data.get('stance_ratio') is not None else 'n/a'}",
                f"Simetri langkah: {data.get('step_symmetry') if data.get('step_symmetry') is not None else 'n/a'}",
                f"Fleksi lutut puncak: {data.get('knee_flexion_deg', 0)}°",
                f"Fleksi pinggul puncak: {data.get('hip_flexion_deg', 0)}°",
            ]
        return [
            f"Jumlah repetisi: {data.get('rep_count', 0)}",
            f"Range of Motion (ROM): {data.get('range_of_motion', 0)}°",
            f"Sudut minimum - puncak: {data.get('min_angle', 0)}° – {data.get('peak_angle', 0)}°",
            f"Kecepatan sudut puncak: {data.get('peak_velocity', 0)}°/detik",
        ]

    def _call_ollama(self, prompt: str) -> Optional[str]:
        try:
            resp = requests.post(
                self.OLLAMA_URL,
                json={
                    "model": self.OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.3, "num_predict": 800},
                },
                timeout=45,
            )
            if resp.status_code == 200:
                data = resp.json()
                text = data.get("response", "").strip()
                if text:
                    return text
        except Exception:
            pass
        return None

    def _posture_prompt(self, patient: "PatientIdentity", data: dict, recs: List[str], icf_map) -> str:
        icf_block = "\n".join(icf_to_report_lines(icf_map)) if icf_map else "ICF: semua normal"
        patient_block = patient.to_report_block()
        return f"""You are a physiotherapist writing a posture assessment report.
{patient_block}

Findings:
- Shoulder tilt: {_unit(data.get('shoulder_tilt_deg'), '°')} (positive = left shoulder lower)
- Head tilt: {_unit(data.get('head_tilt_deg'), '°')}
- Pelvic tilt: {_unit(data.get('pelvic_tilt_deg'), '°')}
- Spinal alignment: {data.get('spinal_alignment', 'unknown')}
- Trunk Lean (Frontal): {_unit(data.get('scoliosis_index'), '°')} ({data.get('scoliosis_status', 'normal')})
- Asymmetry: {data.get('asymmetry_score') if data.get('asymmetry_score') is not None else 'n/a'}

ICF mapping:
{icf_block}

Key issues: {', '.join(recs) if recs else 'None - posture within normal range'}

Write a 150-200 word professional posture report in Indonesian.
Structure: 
1. Ringkasan (2-3 kalimat)
2. Temuan utama (bullet points, referensi ICF domain)
3. Rekomendasi latihan spesifik + tindak lanjut

Be clinically specific. Reference joint angles and body planes (sagittal, frontal, transverse).
Mention ICF domains (b145, d450, dll) yang terdampak.

⚠️ PENTING: Tambahkan disclaimer di akhir report:
"Hasil ini bersifat skrining & edukasi, BUKAN diagnosis klinis. Konsultasikan fisioterapis/ahli untuk evaluasi & penanganan."
"""

    def _gait_prompt(self, patient: "PatientIdentity", data: dict, recs: List[str], icf_map) -> str:
        icf_block = "\n".join(icf_to_report_lines(icf_map)) if icf_map else "ICF: semua normal"
        patient_block = patient.to_report_block()
        return f"""You are a physiotherapist writing a gait analysis report.
{patient_block}

Findings:
- Stride length: {_unit(data.get('stride_length_cm'), 'cm')}
- Cadence: {data.get('cadence_steps_per_min') if data.get('cadence_steps_per_min') is not None else 'n/a'} steps/min
- Velocity: {_unit(data.get('velocity_cm_per_s'), 'cm/s')}
- Stance ratio: {data.get('stance_ratio') if data.get('stance_ratio') is not None else 'n/a'} (normal: 0.60)
- Step symmetry: {data.get('step_symmetry') if data.get('step_symmetry') is not None else 'n/a'} (1.0 = perfect symmetry)
- Peak knee flexion: {data.get('knee_flexion_deg', 0)}°
- Peak hip flexion: {data.get('hip_flexion_deg', 0)}°

ICF mapping:
{icf_block}

Key issues: {', '.join(recs) if recs else 'None - gait pattern normal'}

Write a 150-200 word professional gait report in Indonesian.
Structure:
1. Ringkasan pola jalan
2. Temuan biomekanik (referensikan angka + ICF domain)
3. Rekomendasi latihan dan koreksi + tindak lanjut
Use clinical gait terminology. Reference phase (stance/swing) when appropriate.
Mention ICF domains (d450, b730, b710) yang terdampak.

⚠️ PENTING: Tambahkan disclaimer di akhir report:
"Hasil ini bersifat skrining & edukasi, BUKAN diagnosis klinis. Konsultasikan fisioterapis/ahli untuk evaluasi & penanganan."
"""

    def _movement_prompt(self, patient: "PatientIdentity", data: dict, recs: List[str], icf_map) -> str:
        icf_block = "\n".join(icf_to_report_lines(icf_map)) if icf_map else "ICF: semua normal"
        patient_block = patient.to_report_block()
        return f"""You are a physiotherapist writing a movement assessment report.
{patient_block}

Findings:
- Repetitions: {data.get('rep_count', 0)}
- Range of motion: {data.get('range_of_motion', 0)}°
- Peak angular velocity: {data.get('peak_velocity', 0)}°/s
- Peak joint angle: {data.get('peak_angle', 0)}°

ICF mapping:
{icf_block}

Key issues: {', '.join(recs) if recs else 'None - movement quality good'}

Write a 100-150 word movement report in Indonesian.
Structure:
1. Ringkasan kualitas gerakan
2. Temuan ROM dan kecepatan + ICF domain
3. Rekomendasi perbaikan + tindak lanjut
Reference specific joints and movement planes.
Mention ICF domains (b710, b730, b760) yang terdampak.

⚠️ PENTING: Tambahkan disclaimer di akhir report:
"Hasil ini bersifat skrining & edukasi, BUKAN diagnosis klinis. Konsultasikan fisioterapis/ahli untuk evaluasi & penanganan."
"""

# Template lama digantikan oleh _assemble_report + _metric_lines (P3)
