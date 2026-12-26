"""AI'm Physio — CLI entry point.
Usage:
  python -m src.cli analyze-posture image.jpg
  python -m src.cli analyze-gait video.mp4
  python -m src.cli analyze-movement video.mp4 --joint knee
  python -m src.cli webcam
"""

import argparse
import sys
import time
from dataclasses import asdict
from json import dumps


def cmd_analyze_posture(args):
    from .analysis.posture import analyze_posture_from_image

    report = analyze_posture_from_image(args.image)
    report_dict = asdict(report)
    if not args.landmarks:
        report_dict.pop("raw_landmarks", None)
    print(dumps(report_dict, indent=2, default=str))


def cmd_analyze_gait(args):
    from .analysis.gait import analyze_gait_from_video

    metrics = analyze_gait_from_video(args.video, pixel_scale=args.scale)
    print(dumps(asdict(metrics), indent=2, default=str))


def cmd_analyze_movement(args):
    from .analysis.movement import analyze_movement_from_video

    report = analyze_movement_from_video(args.video, joint=args.joint)
    print(dumps(asdict(report), indent=2, default=str))


def cmd_webcam(args):
    import cv2
    from .analysis.posture import PostureAnalyzer

    print("Opening webcam... (press 'q' or Ctrl+C to stop)")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Error: Cannot open webcam. Check camera permissions.", file=sys.stderr)
        sys.exit(1)

    analyzer = PostureAnalyzer()
    last_infer = 0.0
    last_report = None

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            now = time.monotonic()
            if now - last_infer >= 0.15:
                last_infer = now
                last_report = analyzer.analyze_frame(frame, timestamp_ms=int(now * 1000))

            if last_report is not None:
                text = (
                    f"Shoulder: {last_report.shoulder_tilt_deg} deg  "
                    f"Head: {last_report.head_tilt_deg} deg  "
                    f"Spine: {last_report.spinal_alignment}"
                )
                color = (0, 255, 0)
            else:
                text = "Waiting for full-body subject..."
                color = (0, 200, 255)

            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.imshow("AI'm Physio — Posture", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        analyzer.close()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        prog="aim-physio",
        description="AI'm Physio — free AI posture/gait/movement analysis",
    )
    sub = parser.add_subparsers(dest="command")

    # posture
    p = sub.add_parser("analyze-posture", help="Analyze posture from image")
    p.add_argument("image", type=str, help="Path to image file")
    p.add_argument("--landmarks", action="store_true", help="Include raw landmarks in output")
    p.set_defaults(func=cmd_analyze_posture)

    # gait
    g = sub.add_parser("analyze-gait", help="Analyze gait from video")
    g.add_argument("video", type=str, help="Path to video file")
    g.add_argument("--scale", type=float, default=None, help="cm per piksel; kosong = jarak tidak dihitung")
    g.set_defaults(func=cmd_analyze_gait)

    # movement
    from .analysis.movement import MovementAnalyzer

    m = sub.add_parser("analyze-movement", help="Analyze joint movement from video")
    m.add_argument("video", type=str, help="Path to video file")
    m.add_argument(
        "--joint",
        type=str,
        default="knee",
        choices=list(MovementAnalyzer.JOINT_MAP.keys()),
    )
    m.set_defaults(func=cmd_analyze_movement)

    # webcam
    w = sub.add_parser("webcam", help="Live webcam posture analysis")
    w.add_argument("--camera", type=int, default=0, help="Camera device index")
    w.set_defaults(func=cmd_webcam)

    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(1)
    args.func(args)


if __name__ == "__main__":
    main()
