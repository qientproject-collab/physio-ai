"""app.py — AI'm Physio: FastAPI web app.
Upload mp4 or use webcam → analyze → AI report.
"""
import os, json, tempfile, shutil, base64
from pathlib import Path
import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
import analyzer, ai_report

app = FastAPI(title="AI'm Physio", version="1.0")
OUT_DIR = Path(os.path.expanduser("~/physio-ai/data/results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

@app.post("/analyze/video")
async def analyze_video(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".mp4", ".mov", ".avi")):
        raise HTTPException(400, "Only mp4/mov/avi supported")
    
    # Save to persistent location (not temp) so /ai_assess can find it
    safe_name = os.path.basename(file.filename)  # Prevent path traversal
    video_path = OUT_DIR / f"{safe_name}"
    
    with open(video_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    try:
        report = analyzer.analyze_video(str(video_path), out_dir=str(OUT_DIR))
        return JSONResponse(report)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

@app.post("/ai_assess/{video_name}")
async def ai_assess(video_name: str, age: int = None, side: str = None,
                    condition: str = ""):
    # Sanitize input to prevent path traversal
    safe_name = os.path.basename(video_name)
    vid_path = OUT_DIR / f"{safe_name}.mp4"
    if not vid_path.exists():
        # Try without .mp4 extension
        vid_path = OUT_DIR / safe_name
    if not vid_path.exists():
        raise HTTPException(404, f"Video {safe_name} not found")
    b64s = ai_report.key_frames_from_video(str(vid_path), n=4)
    if not b64s:
        raise HTTPException(500, "No frames extracted")
    result = ai_report.physio_assessment(b64s, subject_age=age,
                                          subject_side=side, condition_hint=condition)
    try:
        parsed = json.loads(result)
    except json.JSONDecodeError:
        parsed = {"raw": result}
    return parsed

@app.get("/webcam/status")
async def webcam_status():
    return {"ok": True, "note": "Webcam live not implemented yet — use mp4 upload for now"}

app.mount("/static", StaticFiles(directory=os.path.expanduser("~/physio-ai/static")), name="static")

@app.get("/", response_class=HTMLResponse)
async def index():
    return open(os.path.expanduser("~/physio-ai/templates/index.html")).read()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8899)
