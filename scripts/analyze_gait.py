#!/usr/bin/env python3
"""
analyze_gait.py - Ekstrak landmark pose dari video gait/ROM dengan MediaPipe Tasks API (mediapipe >= 0.10).
Input : video di data/raw/*.mp4
Output: data/results/<nama>_landmarks.csv + preview overlay
Usage : source venv/bin/activate && python scripts/analyze_gait.py [--video PATH]
"""
import argparse
import csv
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "aim_physio_mpl"))

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

NOSE = 0
L_EAR, R_EAR = 7, 8
L_SHO, R_SHO = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

MODEL_PATH = str(
    Path(__file__).resolve().parent.parent / "models" / "mediapipe" / "pose_landmarker_heavy.task"
)


def angle_at(b, c, a):
    bx, by = b[0], b[1]
    cx, cy = c[0], c[1]
    ax, ay = a[0], a[1]
    vx1, vy1 = bx - cx, by - cy
    vx2, vy2 = ax - cx, ay - cy
    dot = vx1 * vx2 + vy1 * vy2
    nrm = math.sqrt(vx1**2 + vy1**2) * math.sqrt(vx2**2 + vy2**2)
    if nrm == 0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / nrm))))


def process(video_path, out_csv, out_preview):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Video tidak bisa dibuka: {video_path}", file=sys.stderr)
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    rows = []
    frame_idx = 0
    preview_saved = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            H, W = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(frame_idx, int(round(frame_idx * 1000.0 / fps)))
            res = landmarker.detect_for_video(mp_image, ts_ms + 1)
            if res.pose_landmarks:
                lm = res.pose_landmarks[0]
                indices = [NOSE, L_EAR, R_EAR, L_SHO, R_SHO, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE]
                p = {i: (lm[i].x * W, lm[i].y * H) for i in indices}
                lk = angle_at(p[L_HIP], p[L_KNEE], p[L_ANKLE])
                rk = angle_at(p[R_HIP], p[R_KNEE], p[R_ANKLE])
                lh = angle_at(p[L_SHO], p[L_HIP], p[L_KNEE])
                rh = angle_at(p[R_SHO], p[R_HIP], p[R_KNEE])
                tl = 0.0
                mid_hip_x = (p[L_HIP][0] + p[R_HIP][0]) / 2
                if p[NOSE][1] < p[L_HIP][1]:
                    tl = (p[NOSE][0] - mid_hip_x) / (p[L_HIP][1] - p[NOSE][1] + 1e-6)
                rows.append([frame_idx, round(lk, 2), round(rk, 2), round(lh, 2), round(rh, 2), round(tl, 3)])
                if not preview_saved:
                    for pt in p.values():
                        cv2.circle(frame, (int(pt[0]), int(pt[1])), 4, (0, 255, 0), -1)
                    cv2.putText(
                        frame,
                        f"L_knee:{lk:.1f} R_knee:{rk:.1f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )
                    cv2.imwrite(out_preview, frame)
                    preview_saved = True
            frame_idx += 1
    finally:
        cap.release()
        landmarker.close()

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "left_knee_deg", "right_knee_deg", "left_hip_deg", "right_hip_deg", "trunk_lean"])
        w.writerows(rows)
    print(f"[OK] {len(rows)} frame -> {out_csv}")
    return len(rows) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--out")
    a = ap.parse_args()
    base = str(Path(__file__).resolve().parent.parent)
    raw = a.video
    if not raw:
        rawdir = os.path.join(base, "data", "raw")
        vids = (
            [os.path.join(rawdir, f) for f in os.listdir(rawdir) if f.lower().endswith((".mp4", ".mov"))]
            if os.path.isdir(rawdir)
            else []
        )
        raw = vids[0] if vids else None
    if not raw or not os.path.exists(raw):
        print("[ERROR] Tidak ada video. Salin video ke ~/physio-ai/data/raw/ lalu jalankan ulang.")
        sys.exit(1)
    outdir = a.out or os.path.join(base, "data", "results")
    os.makedirs(outdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(raw))[0]
    process(raw, os.path.join(outdir, f"{name}_landmarks.csv"), os.path.join(outdir, f"{name}_preview.png"))


if __name__ == "__main__":
    main()
