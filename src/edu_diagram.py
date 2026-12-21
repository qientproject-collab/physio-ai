"""AI Edukasi Diagram — generate gambar diagram neuro/anatomi dari deskripsi.

Pola dari RE medicalillustration.app (docs/RE_neuro_diagram_generator.md):
  6-field prompt builder → image-gen backend → show/download gambar.

Backend: 9Router OpenAI-compatible /v1/images/generations.
Model default: openrouter/google/gemini-3.1-flash-image
  (override via env: NINEROUTER_IMAGE_MODEL, NINEROUTER_URL, NINEROUTER_KEY,
   atau 9router sqlite fallback: ~/.9router/db/data.sqlite).

No new dependency — uses `requests` (already in requirements.txt).
"""

from __future__ import annotations

import base64
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

# ─── Defaults ────────────────────────────────────────────────────────────────
NINEROUTER_URL = os.environ.get("NINEROUTER_URL", "http://127.0.0.1:20128")
NINEROUTER_KEY = os.environ.get("NINEROUTER_KEY", "")
NINEROUTER_IMAGE_MODEL = os.environ.get(
    "NINEROUTER_IMAGE_MODEL",
    "openrouter/google/gemini-3.1-flash-image",
)

# 9router sqlite fallback key lookup
_SQLITE_KEY_PATH = Path.home() / ".9router" / "db" / "data.sqlite"

# ─── Safety disclaimer (P0-4, wajib di semua output) ────────────────────────
SAFETY_DISCLAIMER = """
⚠️ PENTING: Diagram ini bersifat EDUKASI & SKRINING, BUKAN DIAGNOSIS KLINIS.
Verifikasi dengan sumber anatomi klinis sebelum digunakan untuk penanganan pasien.
"""

# ─── 6-Field Prompt Recipe (dari RE §4.1) ──────────────────────────────────
FIELDS = [
    {
        "key": "region",
        "label": "Wilayah / Struktur",
        "placeholder": "mis. tulang belakang lumbal, plexus brakhialis, saraf peroneal…",
    },
    {
        "key": "view",
        "label": "View / Posisi Anatomi",
        "placeholder": "sagital / koronal / aksial / penampang / lateral / medial",
    },
    {
        "key": "lateralization",
        "label": "Lateralisasi",
        "placeholder": "kiri / kanan / bilateral / tidak relevan",
    },
    {
        "key": "structures",
        "label": "Struktur untuk Dilabeli",
        "placeholder": "mis. korpus vertebra L1-L5, discus intervertebralis, foramen spinal…",
    },
    {
        "key": "clinical",
        "label": "Level Klinis / Korelasi Gejala (opsional)",
        "placeholder": "mis. lesi discus L3-L4, arah konduksi, korelasi dengan sindrom kauda equina…",
    },
    {
        "key": "detail_tier",
        "label": "Detail Tier",
        "placeholder": "sederhana (edukasi pasien) / detail (plat spesialis)",
    },
]


def build_prompt(fields: Dict[str, Any]) -> str:
    """Build the image prompt from 6-field dict.

    Returns a well-structured anatomy illustration prompt.
    """
    region = fields.get("region", "").strip()
    view = fields.get("view", "").strip()
    lat = fields.get("lateralization", "").strip()
    structures = fields.get("structures", "").strip()
    clinical = fields.get("clinical", "").strip()
    tier = fields.get("detail_tier", "").strip() or "sederhana"

    parts: List[str] = []
    parts.append(
        f"Professional clinical anatomy teaching illustration of {region or 'the specified structure'}."
    )
    if view:
        parts.append(f"{view.title()} anatomical view, medical vector illustration style, clean labels.")
    if lat and lat.lower() not in ("tidak relevan", "n/a", "bilateral" if False else "n/a"):
        parts.append(f"Lateralization: {lat}.")
    elif lat.lower() == "bilateral":
        parts.append("Bilateral anatomy shown.")
    if structures:
        parts.append(f"Label the following structures: {structures}.")
    if clinical:
        parts.append(f"Clinical correlation: {clinical}.")
    if "sederhana" in tier.lower():
        parts.append("Simplified patient-education figure, minimal detail, clear color coding.")
    elif "spesialis" in tier.lower() or "detail" in tier.lower():
        parts.append("Detailed specialist plate with high anatomical accuracy and multiple annotations.")
    parts.append("White or neutral background, flat vector medical illustration, no photorealism.")

    return ". ".join(p for p in parts if p)


# ─── Image generation client ────────────────────────────────────────────────

def _resolve_key() -> str:
    """Return a valid 9Router API key, falling back to sqlite lookup."""
    if NINEROUTER_KEY:
        return NINEROUTER_KEY
    if _SQLITE_KEY_PATH.exists():
        try:
            conn = sqlite3.connect(str(_SQLITE_KEY_PATH))
            row = conn.execute(
                "SELECT key FROM apiKeys WHERE isActive=1 LIMIT 1"
            ).fetchone()
            conn.close()
            if row:
                return row[0]
        except Exception:
            pass
    return ""


def generate_diagram(
    fields: Dict[str, Any],
    model: Optional[str] = None,
    size: str = "1024x1024",
    timeout_s: int = 240,
) -> Dict[str, Any]:
    """Generate a diagram image.

    Returns:
        {"ok": bool, "image_bytes": Optional[bytes], "model": str,
         "error": Optional[str], "prompt": str}
    """
    model = model or NINEROUTER_IMAGE_MODEL
    key = _resolve_key()
    if not key:
        return {
            "ok": False,
            "image_bytes": None,
            "model": model,
            "error": "Tidak ada API key 9Router. Set NINEROUTER_KEY atau periksa ~/.9router/db/data.sqlite",
            "prompt": build_prompt(fields),
        }

    prompt = build_prompt(fields)
    url = f"{NINEROUTER_URL}/v1/images/generations"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body: Dict[str, Any] = {"model": model, "prompt": prompt}
    if size:
        body["size"] = size

    try:
        resp = requests.post(url, headers=headers, json=body, timeout=timeout_s)
        data = resp.json()
    except Exception as e:
        return {
            "ok": False, "image_bytes": None, "model": model,
            "error": f"Request error: {e}", "prompt": prompt,
        }

    if resp.status_code != 200:
        err = (data.get("error") or {}).get("message", str(data.get("error")))
        return {
            "ok": False, "image_bytes": None, "model": model,
            "error": f"HTTP {resp.status_code}: {err}", "prompt": prompt,
        }

    # Handle both b64_json and url response shapes
    items = data.get("data") or []
    for item in items:
        b64 = item.get("b64_json")
        img_url = item.get("url")
        if b64:
            return {
                "ok": True,
                "image_bytes": base64.b64decode(b64),
                "model": model,
                "error": None,
                "prompt": prompt,
            }
        if img_url:
            try:
                r2 = requests.get(img_url, timeout=60)
                return {
                    "ok": True,
                    "image_bytes": r2.content,
                    "model": model,
                    "error": None,
                    "prompt": prompt,
                    "image_url": img_url,
                }
            except Exception as e:
                return {
                    "ok": False, "image_bytes": None, "model": model,
                    "error": f"Gagal download {img_url}: {e}", "prompt": prompt,
                }
    return {
        "ok": False, "image_bytes": None, "model": model,
        "error": "Model tidak mengembalikan gambar (response kosong)", "prompt": prompt,
    }


# ─── Presets (seed physio-education templates) ─────────────────────────────

PRESETS: List[Dict[str, Any]] = [
    {
        "title": "Tulang Belakang Lumbal (Sagital)",
        "fields": {
            "region": "tulang belakang lumbal",
            "view": "sagital",
            "lateralization": "tidak relevan",
            "structures": "korpus vertebra L1-L5, discus intervertebralis, foramen spinal, ligamentum flavum",
            "clinical": "lesi discus L3-L4 dengan penekanan saraf lumbal",
            "detail_tier": "sederhana",
        },
    },
    {
        "title": "Plexus Brakhialis (Koronal)",
        "fields": {
            "region": "plexus brakhialis",
            "view": "koronal",
            "lateralization": "kanan",
            "structures": "cabang trunkus superior/medial/inferior, C5-T1, dermatome overlay",
            "clinical": "sindrom plexus brakhialis atas (Erb-Duchenne)",
            "detail_tier": "detail",
        },
    },
    {
        "title": "Saraf Peroneal (Lateral)",
        "fields": {
            "region": "saraf peroneal (fibular common)",
            "view": "lateral",
            "lateralization": "kiri",
            "structures": "kepala fibula, divisi peroneal superficial/deep, otot peroneus longus/brevis",
            "clinical": "lesi kompresi pada kepala fibula (foot drop)",
            "detail_tier": "sederhana",
        },
    },
    {
        "title": "Traktus Medula Spinalis (Penampang)",
        "fields": {
            "region": "medula spinalis, penampang transversal",
            "view": "penampang",
            "lateralization": "bilateral",
            "structures": "traktus kuneiformis, spinothalamicus, kortikospinal, substansi abu-abu, kolom dorsalis",
            "clinical": "sindrom Brown-Sequard, traktus yang terpengaruh",
            "detail_tier": "detail",
        },
    },
    {
        "title": "Saraf Kranial (Sagital)",
        "fields": {
            "region": "saraf kranial, batang otak",
            "view": "sagital",
            "lateralization": "bilateral",
            "structures": "CN III, IV, VI, VII, VIII — inti batang otak dan keluaran",
            "clinical": "sindrom saraf kranial umum (CN VII Bell's palsy)",
            "detail_tier": "detail",
        },
    },
]


# ─── Self-check ─────────────────────────────────────────────────────────────

def _self_check() -> None:
    f = PRESETS[0]["fields"]
    p = build_prompt(f)
    assert "tulang belakang lumbal" in p.lower()
    assert "sagital" in p.lower()
    assert "korpus vertebra" in p.lower()
    print(f"build_prompt OK ({len(p)} chars): {p[:120]}...")

    # generate_diagram must return dict with expected keys
    res = generate_diagram(f, model="test/nonexistent", timeout_s=5)
    assert set(res.keys()) >= {"ok", "image_bytes", "model", "error", "prompt"}, f"missing keys: {res.keys()}"
    print(f"generate_diagram shape OK (ok={res['ok']}, error={str(res['error'])[:60]})")

    # presets count
    assert len(PRESETS) >= 3
    print(f"PRESETS OK ({len(PRESETS)} presets)")


if __name__ == "__main__":
    _self_check()
