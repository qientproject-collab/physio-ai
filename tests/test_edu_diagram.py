"""Tests for edu_diagram prompt builder and generate shape."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.edu_diagram import (
    FIELDS,
    PRESETS,
    build_prompt,
    generate_diagram,
)


def test_fields_shape():
    assert len(FIELDS) == 6
    keys = [f["key"] for f in FIELDS]
    assert keys == ["region", "view", "lateralization", "structures", "clinical", "detail_tier"]
    for f in FIELDS:
        assert "label" in f and "placeholder" in f


def test_presets_count():
    assert len(PRESETS) >= 3
    for p in PRESETS:
        assert "title" in p and "fields" in p


def test_build_prompt_contains_fields():
    p = build_prompt(PRESETS[0]["fields"])
    low = p.lower()
    assert "tulang belakang lumbal" in low
    assert "sagital" in low
    assert "korpus vertebra" in low


def test_build_prompt_empty_fields_no_crash():
    p = build_prompt({k: "" for k in ["region", "view", "lateralization", "structures", "clinical", "detail_tier"]})
    assert isinstance(p, str)
    assert len(p) > 0  # still has default tier + style


def test_generate_diagram_shape_no_key():
    """With no API key, generate_diagram returns structured failure without exception."""
    res = generate_diagram(PRESETS[0]["fields"], model="test/fake-model", timeout_s=3)
    assert isinstance(res, dict)
    assert set(res.keys()) >= {"ok", "image_bytes", "model", "error", "prompt"}
    assert res["ok"] is False
    assert res["image_bytes"] is None
    assert isinstance(res["error"], str)


def test_generate_diagram_no_key_has_message():
    res = generate_diagram(PRESETS[0]["fields"], model="test/fake", timeout_s=3)
    # should have a non-empty error string when no key
    assert res["error"] and len(res["error"]) > 5
