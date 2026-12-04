"""analyzer.py — Core analysis engine for AI'm Physio.
MediaPipe pose (3D: x, y, z + depth) → joint angles → compare with normal ROM reference.
"""
import os, csv, json, math, tempfile, numpy as np

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "aim_physio_mpl"))

import mediapipe as mp, cv2

# All 33 MediaPipe Pose landmarks
LANDMARK_NAMES = {
    0: "nose",
    1: "l_eye_inner",
    2: "l_eye",
    3: "l_eye_outer",
    4: "r_eye_inner",
    5: "r_eye",
    6: "r_eye_outer",
    7: "l_ear",
    8: "r_ear",
    9: "l_mouth",
    10: "r_mouth",
    11: "l_shoulder",
    12: "r_shoulder",
    13: "l_elbow",
    14: "r_elbow",
    15: "l_wrist",
    16: "r_wrist",
    17: "l_pinky",
    18: "r_pinky",
    19: "l_index",
    20: "r_index",
    21: "l_thumb",
    22: "r_thumb",
    23: "l_hip",
    24: "r_hip",
    25: "l_knee",
    26: "r_knee",
    27: "l_ankle",
    28: "r_ankle",
    29: "l_heel",
    30: "r_heel",
    31: "l_foot_index",
    32: "r_foot_index",
}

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

ANGLE_KEYS = [
    "l_knee_flex", "r_knee_flex", "l_hip_flex", "r_hip_flex",
    "l_elbow_flex", "r_elbow_flex", "l_shoulder_flex", "r_shoulder_flex",
    "l_ankle_dflex", "r_ankle_dflex",
]

def _angle_deg(p1, p2, p3):
    """Angle at p2 formed by p1-p2-p3, in degrees. Supports 3D (x,y,z) and 2D (x,y)."""
    ax, ay = p1[0] - p2[0], p1[1] - p2[1]
    bx, by = p3[0] - p2[0], p3[1] - p2[1]
    az = (p1[2] - p2[2]) if len(p1) > 2 and len(p2) > 2 else 0.0
    bz = (p3[2] - p2[2]) if len(p3) > 2 and len(p2) > 2 else 0.0
    dot = ax * bx + ay * by + az * bz
    nrm = math.sqrt(ax**2 + ay**2 + az**2) * math.sqrt(bx**2 + by**2 + bz**2)
    if nrm < 1e-6:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / nrm))))

def _build_frame_entry(idx, lm, w, h):
    """Build per-frame 3D skeleton entry with (x, y, z) coordinates and depth."""
    entry = {"frame": idx, "pose_found": False}
    if not lm:
        return entry

    def pt(i):
        z_val = float(getattr(lm[i], "z", 0.0))
        return (float(lm[i].x * w), float(lm[i].y * h), float(z_val * w))

    entry["pose_found"] = True
    entry["pts"] = {name: pt(i) for i, name in LANDMARK_NAMES.items()}
    entry["depth"] = {
        name: float(getattr(lm[i], "z", 0.0))
        for i, name in LANDMARK_NAMES.items()
    }
    p = entry["pts"]
    # Convert to clinical flexion angles (0° = full extension, 180° = full flexion) in 3D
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
    return entry

def extract_landmarks(video_path):
    """Return list of per-frame dicts with 3D landmarks, depth, and computed joint angles.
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
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = pose_lm.detect_for_video(mp_image, timestamp_ms=idx * 33)
            lm = res.pose_landmarks[0] if res.pose_landmarks else None
            frames.append(_build_frame_entry(idx, lm, w, h))
            idx += 1
    finally:
        cap.release()
        pose_lm.close()
    return frames

def summarize(frames):
    """Aggregate per-joint ROM + depth + flag deviations from NORMAL."""
    pose_frames = [f for f in frames if f.get("pose_found")]
    if not pose_frames:
        return {"ok": False, "error": "No pose detected in any frame. Check video quality."}
    report = {"ok": True, "total_frames": len(frames), "pose_frames": len(pose_frames),
              "joints": {}, "asymmetry_avg": {}, "depth_avg": {}}
    for joint_key in ANGLE_KEYS:
        vals = [f["angles"][joint_key] for f in pose_frames]
        report["joints"][joint_key] = {
            "min": round(min(vals), 1), "max": round(max(vals), 1),
            "mean": round(float(np.mean(vals)), 1), "std": round(float(np.std(vals)), 1),
        }
    for ak in ["knee_flex_l_r", "hip_flex_l_r"]:
        vals = [f["asymmetry"][ak] for f in pose_frames]
        report["asymmetry_avg"][ak] = round(float(np.mean(vals)), 1)
    depth_frames = [f["depth"] for f in pose_frames if "depth" in f]
    if depth_frames:
        for dk in depth_frames[0]:
            dvals = [df[dk] for df in depth_frames if dk in df]
            if dvals:
                report["depth_avg"][dk] = round(float(np.mean(dvals)), 4)
    report["deviations"] = []
    for jk, jstats in report["joints"].items():
        norm_key = {"knee_flex": "knee_flex", "hip_flex": "hip_flex",
                    "elbow_flex": "elbow_flex", "shoulder_flex": "shoulder_flex",
                    "ankle_dflex": "ankle_dorsiflex"}.get(
                        jk.split("_", 1)[1] if jk.startswith(("l_", "r_")) else jk, None)
        if norm_key and norm_key in NORMAL:
            n = NORMAL[norm_key]
            if jstats["max"] > n["max"]:
                report["deviations"].append({"joint": jk, "type": "exceeds_normal_max",
                    "value": jstats["max"], "normal_max": n["max"]})
            if jstats["min"] < n["min"]:
                report["deviations"].append({"joint": jk, "type": "below_normal_min",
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
        depth_keys = list(LANDMARK_NAMES.values())
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "pose_found"] +
                       [f"angles.{k}" for k in ANGLE_KEYS] +
                       ["asym.knee_flex_l_r", "asym.hip_flex_l_r"] +
                       [f"depth.{k}" for k in depth_keys])
            for fr in frames:
                row = [fr["frame"], fr["pose_found"]]
                if fr.get("pose_found"):
                    row += [fr["angles"][k] for k in ANGLE_KEYS]
                    row += [fr["asymmetry"]["knee_flex_l_r"], fr["asymmetry"]["hip_flex_l_r"]]
                    row += [fr.get("depth", {}).get(k, 0.0) for k in depth_keys]
                w.writerow(row)
        json_path = os.path.join(out_dir, f"{base}_report.json")
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        report["csv_path"] = csv_path
        report["json_path"] = json_path
    return report
