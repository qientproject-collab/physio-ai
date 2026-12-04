"""analyzer.py — Core analysis engine for AI'm Physio.
MediaPipe pose → joint angles → compare with normal ROM reference.
"""
import os, csv, json, math, numpy as np
import mediapipe as mp, cv2

# Normal ROM reference (degrees) — adult, standing
NORMAL = {
    "neck_flex":       {"min": 0,  "max": 45},
    "shoulder_flex":   {"min": 0,  "max": 180},
    "elbow_flex":      {"min": 0,  "max": 150},
    "wrist_flex":      {"min": 0,  "max": 80},
    "hip_flex":        {"min": 0,  "max": 120},
    "knee_flex":       {"min": 0,  "max": 150},
    "ankle_dorsiflex": {"min": 0,  "max": 20},
}

def _angle_deg(p1, p2, p3):
    """Angle at p2 formed by p1-p2-p3, in degrees. p1,p2,p3 = (x,y)."""
    ax,ay = p1[0]-p2[0], p1[1]-p2[1]
    bx,by = p3[0]-p2[0], p3[1]-p2[1]
    dot = ax*bx + ay*by
    nrm = math.sqrt(ax**2+ay**2) * math.sqrt(bx**2+by**2)
    if nrm < 1e-6: return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, dot/nrm))))

def extract_landmarks(video_path):
    """Return list of per-frame dicts with key landmarks + computed joint angles.
    Uses MediaPipe tasks PoseLandmarker API (mediapipe >= 0.10)."""
    from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarker, PoseLandmarkerOptions
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video not found: {video_path}")
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "models", "mediapipe", "pose_landmarker_heavy.task")
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionTaskRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5)
    pose_lm = PoseLandmarker.create_from_options(options)
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = pose_lm.detect_for_video(mp_image, timestamp_ms=idx * 33)
        entry = {"frame": idx, "pose_found": False}
        if res.pose_landmarks:
            lm = res.pose_landmarks[0]
            def pt(i): return (lm[i].x * w, lm[i].y * h)
            entry["pose_found"] = True
            entry["pts"] = {
                "nose":       pt(0),
                "l_shoulder": pt(11), "r_shoulder": pt(12),
                "l_elbow":    pt(13), "r_elbow":    pt(14),
                "l_wrist":    pt(15), "r_wrist":    pt(16),
                "l_hip":      pt(23), "r_hip":      pt(24),
                "l_knee":     pt(25), "r_knee":     pt(26),
                "l_ankle":    pt(27), "r_ankle":    pt(28),
                "l_heel":     pt(29), "r_heel":     pt(30),
            }
            p = entry["pts"]
            # Convert to clinical flexion angles (0° = full extension, 180° = full flexion)
            entry["angles"] = {
                "l_shoulder_flex": 180.0 - _angle_deg(p["l_hip"], p["l_shoulder"], p["l_elbow"]),
                "r_shoulder_flex": 180.0 - _angle_deg(p["r_hip"], p["r_shoulder"], p["r_elbow"]),
                "l_elbow_flex":    180.0 - _angle_deg(p["l_shoulder"], p["l_elbow"], p["l_wrist"]),
                "r_elbow_flex":    180.0 - _angle_deg(p["r_shoulder"], p["r_elbow"], p["r_wrist"]),
                "l_hip_flex":      180.0 - _angle_deg(p["l_shoulder"], p["l_hip"], p["l_knee"]),
                "r_hip_flex":      180.0 - _angle_deg(p["r_shoulder"], p["r_hip"], p["r_knee"]),
                "l_knee_flex":     180.0 - _angle_deg(p["l_hip"], p["l_knee"], p["l_ankle"]),
                "r_knee_flex":     180.0 - _angle_deg(p["r_hip"], p["r_knee"], p["r_ankle"]),
                "l_ankle_dflex":   180.0 - _angle_deg(p["l_knee"], p["l_ankle"], p["l_heel"]),
                "r_ankle_dflex":   180.0 - _angle_deg(p["r_knee"], p["r_ankle"], p["r_heel"]),
            }
            entry["asymmetry"] = {
                "knee_flex_l_r": abs(entry["angles"]["l_knee_flex"] - entry["angles"]["r_knee_flex"]),
                "hip_flex_l_r":  abs(entry["angles"]["l_hip_flex"]  - entry["angles"]["r_hip_flex"]),
            }
        frames.append(entry)
        idx += 1
    cap.release()
    pose_lm.close()
    return frames

def summarize(frames):
    """Aggregate per-joint ROM + flag deviations from NORMAL."""
    pose_frames = [f for f in frames if f.get("pose_found")]
    if not pose_frames:
        return {"ok": False, "error": "No pose detected in any frame. Check video quality."}
    report = {"ok": True, "total_frames": len(frames), "pose_frames": len(pose_frames),
              "joints": {}, "asymmetry_avg": {}}
    for joint_key in ["l_knee_flex","r_knee_flex","l_hip_flex","r_hip_flex",
                       "l_elbow_flex","r_elbow_flex","l_shoulder_flex","r_shoulder_flex",
                       "l_ankle_dflex","r_ankle_dflex"]:
        vals = [f["angles"][joint_key] for f in pose_frames]
        report["joints"][joint_key] = {
            "min": round(min(vals),1), "max": round(max(vals),1),
            "mean": round(np.mean(vals),1), "std": round(np.std(vals),1),
        }
    for ak in ["knee_flex_l_r","hip_flex_l_r"]:
        vals = [f["asymmetry"][ak] for f in pose_frames]
        report["asymmetry_avg"][ak] = round(np.mean(vals),1)
    report["deviations"] = []
    for jk, jstats in report["joints"].items():
        norm_key = {"knee_flex":"knee_flex","hip_flex":"hip_flex",
                     "elbow_flex":"elbow_flex","shoulder_flex":"shoulder_flex",
                     "ankle_dflex":"ankle_dorsiflex"}.get(
                         jk.split("_",1)[1] if jk.startswith(("l_","r_")) else jk, None)
        if norm_key and norm_key in NORMAL:
            n = NORMAL[norm_key]
            if jstats["max"] > n["max"]:
                report["deviations"].append({"joint": jk, "type":"exceeds_normal_max",
                    "value": jstats["max"], "normal_max": n["max"]})
            if jstats["min"] < n["min"]:
                report["deviations"].append({"joint": jk, "type":"below_normal_min",
                    "value": jstats["min"], "normal_min": n["min"]})
    return report

def analyze_video(video_path, out_dir=None):
    """Full pipeline: extract → summarize. Save CSV + JSON report."""
    frames = extract_landmarks(video_path)
    report = summarize(frames)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(video_path))[0]
        csv_path = os.path.join(out_dir, f"{base}_landmarks.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame","pose_found"] +
                       [f"angles.{k}" for k in
                        ["l_knee_flex","r_knee_flex","l_hip_flex","r_hip_flex",
                         "l_elbow_flex","r_elbow_flex","l_shoulder_flex","r_shoulder_flex",
                         "l_ankle_dflex","r_ankle_dflex"]] +
                       ["asym.knee_flex_l_r","asym.hip_flex_l_r"])
            for fr in frames:
                row = [fr["frame"], fr["pose_found"]]
                if fr.get("pose_found"):
                    row += [fr["angles"][k] for k in
                            ["l_knee_flex","r_knee_flex","l_hip_flex","r_hip_flex",
                             "l_elbow_flex","r_elbow_flex","l_shoulder_flex","r_shoulder_flex",
                             "l_ankle_dflex","r_ankle_dflex"]]
                    row += [fr["asymmetry"]["knee_flex_l_r"], fr["asymmetry"]["hip_flex_l_r"]]
                w.writerow(row)
        json_path = os.path.join(out_dir, f"{base}_report.json")
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        report["csv_path"] = csv_path
        report["json_path"] = json_path
    return report
