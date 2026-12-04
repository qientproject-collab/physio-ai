"""drive_bridge.py — Hybrid Drive ↔ M4 pipeline.
Armbian (rclone Drive) ↔ M4 (MediaPipe analysis) via SCP.

Flow:
  1. Armbian: download video from rclone mount
  2. M4: analyze with MediaPipe + 9router AI
  3. Armbian: upload results back to Drive

M4 side: this script (runs on M4, pulls from Armbian via SCP)
Armbian side: run drive_bridge_armbian.py
"""
import os, sys, json, subprocess, shutil, time, argparse
from pathlib import Path

# M4 paths
M4_WORK = Path(os.path.expanduser("~/physio-ai/data/work"))
M4_RESULTS = Path(os.path.expanduser("~/physio-ai/data/results"))

# Armbian paths
ARM_HOST = "agent@192.168.18.192"
ARM_DRIVE = "/mnt/fahmi.nurqolbi_google_drive_1793978083"
ARM_VIDEO_SRC = "Galery/Folder tanpa nama"  # default video source folder
ARM_WORK = "/tmp/physio_bridge"  # temp on Armbian

def scp_pull(remote_video, local_path):
    """Download video from Armbian Drive → M4 local."""
    remote = f"{ARM_HOST}:{ARM_DRIVE}/{ARM_VIDEO_SRC}/{remote_video}"
    M4_WORK.mkdir(parents=True, exist_ok=True)
    local = M4_WORK / remote_video
    cmd = ["scp", remote, str(local)]
    print(f"Pull: {remote_video}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        print(f"  FAIL: {result.stderr.strip()}")
        return False
    print(f"  OK: {local} ({local.stat().st_size/1024/1024:.1f} MB)")
    return True

def scp_push(local_results, remote_dir):
    """Push results from M4 → Armbian Drive."""
    for f in local_results:
        remote = f"{ARM_HOST}:{ARM_DRIVE}/PhysioAI/results/{f.name}"
        M4_RESULTS.mkdir(parents=True, exist_ok=True)
        cmd = ["scp", str(f), remote]
        print(f"Push: {f.name} → Drive")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            print(f"  FAIL: {result.stderr.strip()}")
        else:
            print(f"  OK")

def analyze_local(video_name):
    """Run MediaPipe analysis on local video."""
    import analyzer
    video_path = M4_WORK / video_name
    M4_RESULTS.mkdir(parents=True, exist_ok=True)
    report = analyzer.analyze_video(str(video_path), out_dir=str(M4_RESULTS))
    return report

def ai_assess_local(video_name, age=None, side=None, condition=""):
    """Run 9router AI assessment on local video."""
    import ai_report
    video_path = M4_WORK / video_name
    b64s = ai_report.key_frames_from_video(str(video_path), n=4)
    if not b64s:
        print("  No frames, skip AI")
        return None
    result = ai_report.physio_assessment(b64s, subject_age=age,
                                         subject_side=side, condition_hint=condition)
    try:
        parsed = json.loads(result)
        out = M4_RESULTS / f"{os.path.splitext(video_name)[0]}_ai.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(parsed, f, indent=2, ensure_ascii=False)
        print(f"  AI: {out}")
        return parsed
    except json.JSONDecodeError:
        print(f"  Raw: {result[:200]}")
        return result

def list_remote_videos():
    """List videos on Armbian Drive via SCP."""
    cmd = f'ssh {ARM_HOST} "ls {ARM_DRIVE}/{ARM_VIDEO_SRC}/*.mp4 2>/dev/null"'
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        return []
    return [line.split("/")[-1] for line in result.stdout.strip().split("\n") if line.strip()]

def main():
    p = argparse.ArgumentParser(description="Drive Bridge (M4 side)")
    p.add_argument("--list", action="store_true", help="List videos on Armbian Drive")
    p.add_argument("--video", type=str, help="Video filename to analyze")
    p.add_argument("--all", action="store_true", help="Analyze all videos")
    p.add_argument("--ai", action="store_true", help="Run 9router AI assessment")
    p.add_argument("--age", type=int, default=None)
    p.add_argument("--side", type=str, default=None)
    p.add_argument("--condition", type=str, default="")
    p.add_argument("--no-push", action="store_true", help="Skip pushing results to Drive")
    args = p.parse_args()

    if args.list:
        vids = list_remote_videos()
        print(f"Found {len(vids)} videos on Armbian Drive ({ARM_DRIVE}/{ARM_VIDEO_SRC}):")
        for v in vids:
            print(f"  - {v}")
        return

    if not args.video and not args.all:
        print(__doc__)
        print("Usage:")
        print("  python drive_bridge.py --list")
        print("  python drive_bridge.py --video VID_xxx.mp4 [--ai --age 45]")
        print("  python drive_bridge.py --all [--ai]")
        sys.exit(1)

    videos = [args.video] if args.video else list_remote_videos()
    if not videos:
        print("No videos found or specified.")
        sys.exit(1)

    for v in videos:
        print(f"\n=== {v} ===")
        if not scp_pull(v, None):
            print("Skip: pull failed")
            continue
        report = analyze_local(v)
        print(f"  MediaPipe: {'OK' if report.get('ok') else 'FAIL: ' + str(report.get('error'))}")
        if args.ai:
            ai_assess_local(v, age=args.age, side=args.side, condition=args.condition)
        if not args.no_push:
            result_files = list(M4_RESULTS.glob(f"*_{os.path.splitext(v)[0]}*"))
            scp_push(result_files, "PhysioAI/results")

if __name__ == "__main__":
    main()

