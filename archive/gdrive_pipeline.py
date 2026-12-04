"""gdrive_pipeline.py v2 — Direct Drive access via Samba mount on M4.
Drive mount: ~/gmnt/gdrive/fahmi.nurqolbi_google_drive_1793978083/
Read/write direct, no rclone needed.
"""
import os, sys, json, argparse

# M4 Drive paths (Samba mount from Armbian)
DRIVE_ROOT = os.path.expanduser("~/gmnt/gdrive/fahmi.nurqolbi_google_drive_1793978083")
VIDEO_FOLDER = os.path.join(DRIVE_ROOT, "PhysioAI", "videos")
RESULTS_FOLDER = os.path.join(DRIVE_ROOT, "PhysioAI", "results")

def ensure_dirs():
    os.makedirs(VIDEO_FOLDER, exist_ok=True)
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    print(f"Drive root:     {DRIVE_ROOT}")
    print(f"Video folder:   {VIDEO_FOLDER}")
    print(f"Results folder: {RESULTS_FOLDER}")

def drive_accessible():
    return os.path.isdir(DRIVE_ROOT)

def list_videos():
    videos = []
    if not os.path.isdir(VIDEO_FOLDER):
        return videos
    for f in sorted(os.listdir(VIDEO_FOLDER)):
        if f.lower().endswith((".mp4", ".mov", ".avi")):
            videos.append(os.path.join(VIDEO_FOLDER, f))
    return videos

def analyze_one(video_path, out_dir=RESULTS_FOLDER):
    import analyzer
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n=== Analyzing: {os.path.basename(video_path)} ===")
    report = analyzer.analyze_video(video_path, out_dir=out_dir)
    if report.get("ok"):
        base = os.path.splitext(os.path.basename(video_path))[0]
        print(f"  CSV:  {os.path.join(out_dir, base+'_landmarks.csv')}")
        print(f"  JSON: {os.path.join(out_dir, base+'_report.json')}")
        print(f"  Joints: {list(report.get('joints',{}).keys())}")
        print(f"  Deviations: {len(report.get('deviations',[]))}")
    else:
        print(f"  ERROR: {report.get('error')}")
    return report

def ai_assess(video_path, age=None, side=None, condition=""):
    import ai_report
    b64s = ai_report.key_frames_from_video(video_path, n=4)
    if not b64s:
        print("  No frames extracted, skipping AI assessment")
        return None
    result = ai_report.physio_assessment(b64s, subject_age=age,
                                         subject_side=side, condition_hint=condition)
    try:
        parsed = json.loads(result)
        base = os.path.splitext(os.path.basename(video_path))[0]
        os.makedirs(RESULTS_FOLDER, exist_ok=True)
        ai_path = os.path.join(RESULTS_FOLDER, f"{base}_ai.json")
        with open(ai_path, "w") as f:
            json.dump(parsed, f, indent=2, ensure_ascii=False)
        print(f"  AI report: {ai_path}")
        return parsed
    except json.JSONDecodeError:
        print(f"  Raw AI: {result[:300]}")
        return result

def main():
    p = argparse.ArgumentParser(description="PhysioAI Google Drive pipeline (M4 Samba mount)")
    p.add_argument("--list", action="store_true")
    p.add_argument("--video", type=str)
    p.add_argument("--all", action="store_true")
    p.add_argument("--ai", action="store_true")
    p.add_argument("--age", type=int, default=None)
    p.add_argument("--side", type=str, default=None)
    p.add_argument("--condition", type=str, default="")
    args = p.parse_args()

    if not drive_accessible():
        print(f"Drive not accessible: {DRIVE_ROOT}")
        print("Check: ~/gmnt/gdrive mount is active (SMB from Armbian 192.168.18.192)")
        sys.exit(1)

    ensure_dirs()

    if args.list:
        vids = list_videos()
        print(f"Found {len(vids)} videos in {VIDEO_FOLDER}:")
        for v in vids: print(f"  - {os.path.basename(v)}")
        return

    if args.all:
        vids = list_videos()
        if not vids:
            print(f"No videos. Upload .mp4 to: {VIDEO_FOLDER}")
            return
        for v in vids:
            analyze_one(v)
            if args.ai: ai_assess(v, age=args.age, side=args.side, condition=args.condition)
        return

    if args.video:
        vpath = os.path.join(VIDEO_FOLDER, args.video)
        if not os.path.exists(vpath):
            print(f"Not found: {vpath}")
            print("Available:")
            for v in list_videos(): print(f"  - {os.path.basename(v)}")
            sys.exit(1)
        analyze_one(vpath)
        if args.ai: ai_assess(vpath, age=args.age, side=args.side, condition=args.condition)
        return

    print(__doc__)
    print("Usage:")
    print("  python gdrive_pipeline.py --list")
    print("  python gdrive_pipeline.py --video pasien1.mp4 [--ai --age 45 --side kiri]")
    print("  python gdrive_pipeline.py --all [--ai]")

if __name__ == "__main__":
    main()
