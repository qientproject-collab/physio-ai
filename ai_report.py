"""ai_report.py — Send key frames to 9router vision model for AI physio assessment.
Uses 9router at 127.0.0.1:20128 with model nvidia/nemotron-3.5-super-vl:free (free tier).
"""
import os, base64, json, urllib.request, urllib.error

NINEROUTER_URL = os.environ.get("NINEROUTER_URL", "http://127.0.0.1:20128")
NINEROUTER_KEY = os.environ.get("NINEROUTER_KEY", "")
VISION_MODEL   = os.environ.get("PHYSIO_VISION_MODEL", "openrouter/nvidia/nemotron-3.5-super-vl:free")

def _get_key():
    global NINEROUTER_KEY
    if NINEROUTER_KEY: return NINEROUTER_KEY
    try:
        import sqlite3
        db = os.path.expanduser("~/.9router/db/data.sqlite")
        NINEROUTER_KEY = sqlite3.connect(db).execute(
            "SELECT key FROM apiKeys WHERE isActive=1 LIMIT 1").fetchone()[0]
    except Exception:
        raise RuntimeError("NINEROUTER_KEY not set and ~/.9router/db/data.sqlite not found")
    return NINEROUTER_KEY

def img_to_b64(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def physio_assessment(frames_b64, subject_age=None, subject_side=None, condition_hint=""):
    key = _get_key()
    prompt_text = (
        "You are an AI physiotherapist. Analyze the attached frames of a person's movement "
        "(posture/gait/ROM). Report: 1) Posture deviations, 2) Gait pattern abnormalities, "
        "3) ROM limitations vs normal, 4) Recommended exercises. "
        f"Context: age={subject_age or 'unknown'}, affected_side={subject_side or 'both'}, "
        f"known_condition={condition_hint or 'screening only'}. "
        "Respond in structured JSON: {posture:[...], gait:[...], rom:[...], exercises:[...], "
        "confidence: 0-1}."
    )
    content = []
    for b64 in frames_b64[:4]:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
        })
    content.append({"type": "text", "text": prompt_text})

    payload = {
        "model": VISION_MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 2000,
        "temperature": 0.3,
    }
    url = f"{NINEROUTER_URL}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read())
            return result["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        return json.dumps({"error": f"HTTP {e.code}", "detail": e.read().decode()[:500]})

def key_frames_from_video(video_path, n=4):
    import cv2
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release(); return []
    idxs = [int(i * (total-1) / max(n-1,1)) for i in range(n)]
    b64s = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            ok2, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            b64s.append(base64.b64encode(buf.tobytes()).decode())
    cap.release()
    return b64s

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        vid = sys.argv[1]
        b64s = key_frames_from_video(vid)
        print(f"Extracted {len(b64s)} key frames from {vid}")
        if b64s:
            result = physio_assessment(b64s)
            print(result)
    else:
        print("Usage: python ai_report.py <video.mp4>")
