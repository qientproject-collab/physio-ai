"""P3: Identitas pasien + riwayat untuk report & follow-up.

Disimpan di st.session_state (streamlit) atau dataclass standalone (CLI/test).
"""

from dataclasses import dataclass, field, asdict
from typing import Optional
import json
import os
from datetime import datetime


@dataclass
class PatientIdentity:
    # Identitas dasar
    name: str = ""
    age: Optional[int] = None
    gender: str = "other"          # "male" | "female" | "other"
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None

    # Riwayat klinis (opsional, isian)
    diagnosis: str = ""           # diagnosis utama / keluhan
    comorbidities: str = ""       # comorbiditas (DM, HT, dll)
    pain_vas: Optional[int] = None  # Visual Analog Scale 0-10
    pain_location: str = ""       # lokasi nyeri

    # Metadata
    recorded_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    session_id: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def to_report_block(self) -> str:
        """Blok teks untuk header report .txt."""
        lines = ["IDENTITAS PASIEN", "=" * 40]
        lines.append(f"Nama:      {self.name or '-'}")
        if self.age is not None:
            lines.append(f"Usia:      {self.age} tahun")
        lines.append(f"Gender:    {self.gender}")
        if self.height_cm:
            lines.append(f"Tinggi:    {self.height_cm} cm")
        if self.weight_kg:
            lines.append(f"Berat:     {self.weight_kg} kg")
        if self.diagnosis:
            lines.append(f"Keluhan:   {self.diagnosis}")
        if self.comorbidities:
            lines.append(f"Comorbid:  {self.comorbidities}")
        if self.pain_vas is not None:
            lines.append(f"Nyeri VAS: {self.pain_vas}/10 ({self.pain_location or 'loka tidak diketahui'})")
        lines.append(f"Waktu:     {self.recorded_at}")
        if self.session_id:
            lines.append(f"Sesi:      {self.session_id}")
        return "\n".join(lines)


# ── Persistensi ringan (opsional) ─────────────────────────────────────
# Simpan di JSON per pasien; sync via rclone/Drive.

def save_patient(patient: PatientIdentity, base_dir: Optional[str] = None) -> str:
    """Simpan identitas pasien ke JSON. Return path file."""
    if base_dir is None:
        base_dir = os.path.expanduser("~/.physio_ai_patients")
    os.makedirs(base_dir, exist_ok=True)
    safe_name = "".join(c for c in patient.name if c.isalnum() or c in " -_").strip() or "untitled"
    path = os.path.join(base_dir, f"{safe_name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(patient.to_dict(), f, ensure_ascii=False, indent=2)
    return path


def load_patient(name: str, base_dir: Optional[str] = None) -> Optional[PatientIdentity]:
    """Muat identitas pasien dari JSON. Return None jika tidak ada."""
    if base_dir is None:
        base_dir = os.path.expanduser("~/.physio_ai_patients")
    safe_name = "".join(c for c in name if c.isalnum() or c in " -_").strip()
    path = os.path.join(base_dir, f"{safe_name}.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return PatientIdentity(**{k: v for k, v in data.items() if k in PatientIdentity.__dataclass_fields__})
