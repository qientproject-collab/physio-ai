"""AI report generation using free local LLM via Ollama.
No API key required. Falls back to template-based report if Ollama unavailable.
"""

from typing import List, Optional
import requests

# P0-4: Safety disclaimer - wajib di semua output
SAFETY_DISCLAIMER = """
⚠️ PENTING: Hasil ini bersifat SKRINING & EDUKASI, BUKAN DIAGNOSIS KLINIS.
Konsultasikan fisioterapis/ahli untuk evaluasi & penanganan.
"""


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
        self, patient_name: str, report_data: dict, recommendations: List[str]
    ) -> str:
        """Generate posture report with automatic template fallback."""
        if self.use_llm and self.ollama_available:
            prompt = self._posture_prompt(patient_name, report_data, recommendations)
            llm_text = self._call_ollama(prompt)
            if llm_text:
                # P0-4: Tambah disclaimer di akhir LLM output
                return llm_text + SAFETY_DISCLAIMER
        return self._posture_template(patient_name, report_data, recommendations) + SAFETY_DISCLAIMER

    def generate_gait_report(
        self, patient_name: str, gait_data: dict, recommendations: List[str]
    ) -> str:
        if self.use_llm and self.ollama_available:
            prompt = self._gait_prompt(patient_name, gait_data, recommendations)
            llm_text = self._call_ollama(prompt)
            if llm_text:
                # P0-4: Tambah disclaimer di akhir LLM output
                return llm_text + SAFETY_DISCLAIMER
        return self._gait_template(patient_name, gait_data, recommendations) + SAFETY_DISCLAIMER

    def generate_movement_report(
        self, patient_name: str, movement_data: dict, recommendations: List[str]
    ) -> str:
        if self.use_llm and self.ollama_available:
            prompt = self._movement_prompt(patient_name, movement_data, recommendations)
            llm_text = self._call_ollama(prompt)
            if llm_text:
                # P0-4: Tambah disclaimer di akhir LLM output
                return llm_text + SAFETY_DISCLAIMER
        return self._movement_template(patient_name, movement_data, recommendations) + SAFETY_DISCLAIMER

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

    def _posture_prompt(self, name: str, data: dict, recs: List[str]) -> str:
        return f"""You are a physiotherapist writing a posture assessment report.
Patient: {name}
Findings:
- Shoulder tilt: {data.get('shoulder_tilt_deg', 0)}° ({'left' if data.get('shoulder_tilt_deg', 0) > 0 else 'right'} shoulder lower)
- Head tilt: {data.get('head_tilt_deg', 0)}°
- Pelvic tilt: {data.get('pelvic_tilt_deg', 0)}°
- Spinal alignment: {data.get('spinal_alignment', 'unknown')}
- Trunk Lean (Frontal): {data.get('scoliosis_index', 0)}° ({data.get('scoliosis_status', 'normal')})
- Asymmetry: {data.get('asymmetry_score', 0)}

Key issues: {', '.join(recs) if recs else 'None - posture within normal range'}

Write a 150-200 word professional posture report in Indonesian.
Structure: 
1. Ringkasan (2-3 kalimat)
2. Temuan utama (bullet points)
3. Rekomendasi latihan spesifik
Be clinically specific. Reference joint angles and body planes (sagittal, frontal, transverse).

⚠️ PENTING: Tambahkan disclaimer di akhir report:
"Hasil ini bersifat skrining & edukasi, BUKAN diagnosis klinis. Konsultasikan fisioterapis/ahli untuk evaluasi & penanganan."
"""

    def _gait_prompt(self, name: str, data: dict, recs: List[str]) -> str:
        return f"""You are a physiotherapist writing a gait analysis report.
Patient: {name}
Findings:
- Stride length: {data.get('stride_length_cm', 0)} cm
- Cadence: {data.get('cadence_steps_per_min', 0)} steps/min
- Velocity: {data.get('velocity_cm_per_s', 0)} cm/s
- Stance ratio: {data.get('stance_ratio', 0)} (normal: 0.60)
- Step symmetry: {data.get('step_symmetry', 0)} (1.0 = perfect symmetry)
- Peak knee flexion: {data.get('knee_flexion_deg', 0)}°
- Peak hip flexion: {data.get('hip_flexion_deg', 0)}°

Key issues: {', '.join(recs) if recs else 'None - gait pattern normal'}

Write a 150-200 word professional gait report in Indonesian.
Structure:
1. Ringkasan pola jalan
2. Temuan biomekanik (referensikan angka)
3. Rekomendasi latihan dan koreksi
Use clinical gait terminology. Reference phase (stance/swing) when appropriate.

⚠️ PENTING: Tambahkan disclaimer di akhir report:
"Hasil ini bersifat skrining & edukasi, BUKAN diagnosis klinis. Konsultasikan fisioterapis/ahli untuk evaluasi & penanganan."
"""

    def _movement_prompt(self, name: str, data: dict, recs: List[str]) -> str:
        return f"""You are a physiotherapist writing a movement assessment report.
Patient: {name}
Findings:
- Repetitions: {data.get('rep_count', 0)}
- Range of motion: {data.get('range_of_motion', 0)}°
- Peak angular velocity: {data.get('peak_velocity', 0)}°/s
- Peak joint angle: {data.get('peak_angle', 0)}°

Key issues: {', '.join(recs) if recs else 'None - movement quality good'}

Write a 100-150 word movement report in Indonesian.
Structure:
1. Ringkasan kualitas gerakan
2. Temuan ROM dan kecepatan
3. Rekomendasi perbaikan
Reference specific joints and movement planes.

⚠️ PENTING: Tambahkan disclaimer di akhir report:
"Hasil ini bersifat skrining & edukasi, BUKAN diagnosis klinis. Konsultasikan fisioterapis/ahli untuk evaluasi & penanganan."
"""

    def _posture_template(self, name: str, data: dict, recs: List[str]) -> str:
        lines = [
            f"REPORT POSTURE — {name}",
            "=" * 40,
            f"Kemiringan bahu: {data.get('shoulder_tilt_deg', 0)}°",
            f"Kemiringan kepala: {data.get('head_tilt_deg', 0)}°",
            f"Kemiringan panggul: {data.get('pelvic_tilt_deg', 0)}°",
            f"Alignment tulang belakang: {data.get('spinal_alignment', 'unknown')}",
            f"Trunk Lean (Frontal): {data.get('scoliosis_index', 0)}° ({data.get('scoliosis_status', 'normal')})",
            f"Skor asimetri: {data.get('asymmetry_score', 0)}",
            "",
            "REKOMENDASI:",
            *[f"• {r}" for r in recs],
            "",
            SAFETY_DISCLAIMER,
        ]
        return "\n".join(lines)

    def _gait_template(self, name: str, data: dict, recs: List[str]) -> str:
        lines = [
            f"REPORT GAIT — {name}",
            "=" * 40,
            f"Stride length: {data.get('stride_length_cm', 0)} cm",
            f"Cadence: {data.get('cadence_steps_per_min', 0)} langkah/menit",
            f"Kecepatan: {data.get('velocity_cm_per_s', 0)} cm/detik",
            f"Rasio stance: {data.get('stance_ratio', 0)}",
            f"Simetri langkah: {data.get('step_symmetry', 0)}",
            f"Fleksi lutut puncak: {data.get('knee_flexion_deg', 0)}°",
            f"Fleksi pinggul puncak: {data.get('hip_flexion_deg', 0)}°",
            "",
            "REKOMENDASI:",
            *[f"• {r}" for r in recs],
            "",
            SAFETY_DISCLAIMER,
        ]
        return "\n".join(lines)

    def _movement_template(self, name: str, data: dict, recs: List[str]) -> str:
        lines = [
            f"REPORT MOVEMENT — {name}",
            "=" * 40,
            f"Jumlah repetisi: {data.get('rep_count', 0)}",
            f"Range of Motion (ROM): {data.get('range_of_motion', 0)}°",
            f"Sudut minimum - puncak: {data.get('min_angle', 0)}° – {data.get('peak_angle', 0)}°",
            f"Kecepatan sudut puncak: {data.get('peak_velocity', 0)}°/detik",
            "",
            "REKOMENDASI:",
            *[f"• {r}" for r in recs],
            "",
            SAFETY_DISCLAIMER,
        ]
        return "\n".join(lines)
