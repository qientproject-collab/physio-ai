"""P3: Goniometer statis input manual + cross-check vs AI pose estimation.

Goniometer = busur derajat fisik. Fisioterapis ukur ROM manual,
input ke form, dashboard bandingkan vs hasil AI (MediaPipe).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ROM normal referensi (derajat) per joint — untuk validasi
ROM_NORMAL: Dict[str, Dict[str, float]] = {
    "shoulder": {"flexion": 180, "abduction": 180, "internal_rotation": 90, "external_rotation": 90},
    "elbow":    {"flexion": 150, "extension": 0},
    "wrist":    {"flexion": 80, "extension": 70, "radial_deviation": 20},
    "hip":      {"flexion": 120, "abduction": 45, "internal_rotation": 45, "external_rotation": 45},
    "knee":     {"flexion": 135, "extension": 0},
    "ankle":    {"dorsiflexion": 20, "plantarflexion": 45},
    "neck":     {"flexion": 45, "extension": 60, "lateral_flexion": 45, "rotation": 80},
}


@dataclass
class GoniometerEntry:
    joint: str              # "knee", "shoulder", dll
    movement: str           # "flexion", "extension", "abduction", dll
    measured_deg: float     # hasil ukur goniometer
    side: str = "unilateral"  # "left" | "right" | "unilateral"
    notes: str = ""

    def to_dict(self) -> dict:
        return {"joint": self.joint, "movement": self.movement,
                "measured_deg": self.measured_deg, "side": self.side, "notes": self.notes}


@dataclass
class GoniometerSession:
    entries: List[GoniometerEntry] = field(default_factory=list)

    def add(self, joint: str, movement: str, measured_deg: float, side: str = "unilateral", notes: str = "") -> None:
        self.entries.append(GoniometerEntry(joint, movement, measured_deg, side, notes))

    def to_dict(self) -> dict:
        return {"entries": [e.to_dict() for e in self.entries]}


def cross_check(ai_rom_deg: float, goni_deg: float, joint: str = "knee") -> Dict:
    """Bandingkan ROM AI vs goniometer statis.

    Args:
        ai_rom_deg: ROM dari AI pose estimation (°)
        goni_deg: ROM dari goniometer statis (°)
        joint: joint untuk referensi ROM normal
    Returns:
        {
            "ai_deg": float,
            "goni_deg": float,
            "diff_deg": float,
            "diff_pct": float,          # % selisih dari goni
            "normal_ref": float|None,   # ROM normal referensi
            "ai_status": str,            # "dalam rentang" | "di bawah" | "di atas"
            "goni_status": str,
            "valid": bool,              # True jika selisih < 10°
            "note": str,
        }
    """
    diff = abs(ai_rom_deg - goni_deg)
    diff_pct = (diff / goni_deg * 100.0) if goni_deg > 0 else 0.0
    normal_ref = ROM_NORMAL.get(joint, {}).get("flexion")  # default: flexion

    def status(deg: float) -> str:
        if normal_ref is None:
            return "tidak ada referensi"
        if deg < normal_ref * 0.8:
            return "di bawah normal"
        if deg > normal_ref * 1.1:
            return "di atas normal"
        return "dalam rentang normal"

    valid = diff < 10.0  # threshold validasi: selisih < 10° = konsisten
    note = ""
    if not valid:
        note = (f"Selisih {diff:.1f}° (AI vs goniometer) — periksa posisi kamera / "
                f"kalibrasi, atau goniometer tidak sejajar sumbu rotasi.")
    elif normal_ref is not None:
        if ai_rom_deg < normal_ref * 0.8:
            note = f"ROM terukur di bawah referensi normal ({normal_ref}°) — indikasikan batasan gerak."
        elif ai_rom_deg > normal_ref * 1.1:
            note = f"ROM terukur di atas referensi normal ({normal_ref}°) — periksa hipermobilitas."

    return {
        "ai_deg": round(ai_rom_deg, 1),
        "goni_deg": round(goni_deg, 1),
        "diff_deg": round(diff, 1),
        "diff_pct": round(diff_pct, 1),
        "normal_ref": normal_ref,
        "ai_status": status(ai_rom_deg),
        "goni_status": status(goni_deg),
        "valid": valid,
        "note": note,
    }


def goni_report_lines(session: GoniometerSession, ai_results: Optional[Dict] = None) -> List[str]:
    """Blok teks untuk report .txt.

    ai_results: {joint: {"rom_deg": float, "source": str}} — hasil AI per joint
    """
    lines = ["GONIOMETER STATIS"]
    lines.append("=" * 40)
    if not session.entries:
        lines.append("(tidak ada input)")
        return lines
    for e in session.entries:
        lines.append(f"• {e.joint} {e.movement} ({e.side}): {e.measured_deg}°")
        if e.notes:
            lines.append(f"  Catatan: {e.notes}")

    # Cross-check
    if ai_results:
        lines.append("")
        lines.append("CROSS-CHECK AI vs GONIOMETER:")
        for e in session.entries:
            ai_rom = ai_results.get(e.joint, {}).get("rom_deg")
            if ai_rom is None:
                continue
            cc = cross_check(ai_rom, e.measured_deg, joint=e.joint)
            icon = "✅" if cc["valid"] else "⚠️"
            lines.append(
                f"  {icon} {e.joint}: AI={cc['ai_deg']}°  Goni={cc['goni_deg']}°  "
                f"Selisih={cc['diff_deg']}° ({cc['diff_pct']}%)"
            )
            if cc["note"]:
                lines.append(f"     → {cc['note']}")
    return lines
