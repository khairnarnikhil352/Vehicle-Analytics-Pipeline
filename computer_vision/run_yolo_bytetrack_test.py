"""Milestone 3 test script: YOLO + ByteTrack + color estimation + line crossing on traffic.mp4."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import cv2

try:
    from .line_counter import LineCounter, load_line_config
    from .vehicle_color import VehicleColorClassifier
    from .yolo_tracker import (
        DEFAULT_IMGSZ,
        DEFAULT_MODEL_NAME,
        DEFAULT_TRACKER_CONFIG,
        YoloByteTrackDetector,
        process_analytics_frame,
    )
except ImportError:
    from line_counter import LineCounter, load_line_config
    from vehicle_color import VehicleColorClassifier
    from yolo_tracker import (
        DEFAULT_IMGSZ,
        DEFAULT_MODEL_NAME,
        DEFAULT_TRACKER_CONFIG,
        YoloByteTrackDetector,
        process_analytics_frame,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "traffic.mp4"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "traffic_yolo_bytetrack_linecrossing.mp4"
DEFAULT_LINE_CONFIG = Path(__file__).resolve().parent / "configs" / "line_config.json"
WINDOW_NAME = "YOLO + ByteTrack + Color + Line Crossing"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Milestone 1 video test."""
    parser = argparse.ArgumentParser(
        description="Run Ultralytics YOLO + ByteTrack vehicle detection on a video file."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"Input video path (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Annotated output video path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"Pretrained YOLO model name or path (default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument(
        "--tracker",
        default=DEFAULT_TRACKER_CONFIG,
        help=f"Ultralytics tracker config (default: {DEFAULT_TRACKER_CONFIG})",
    )
    parser.add_argument(
        "--line-config",
        type=Path,
        default=DEFAULT_LINE_CONFIG,
        help=f"Virtual line-crossing JSON config (default: {DEFAULT_LINE_CONFIG})",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"YOLO inference image size (default: {DEFAULT_IMGSZ})",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device, e.g. 'cpu' (default: cpu)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable live OpenCV display window while still writing output video.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process.",
    )
    return parser.parse_args()


def _setup_preview_window(frame_width: int, frame_height: int) -> None:
    """Create a resizable OpenCV window scaled to fit standard laptop screens."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    max_display_height = 860
    if frame_height > max_display_height:
        scale = max_display_height / float(frame_height)
        cv2.resizeWindow(
            WINDOW_NAME,
            max(1, int(round(frame_width * scale))),
            max_display_height,
        )
    else:
        cv2.resizeWindow(WINDOW_NAME, frame_width, frame_height)


def run_video_test(args: argparse.Namespace) -> int:
    """Read input video, run YOLO + ByteTrack, display preview, and write annotated output."""
    if not args.source.is_file():
        sys.stderr.write(f"Input video not found: {args.source}\n")
        return 1

    try:
        line_config = load_line_config(args.line_config)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"Failed to load line config: {exc}\n")
        return 1

    line_counter = LineCounter(line_config)
    color_classifier = VehicleColorClassifier()

    try:
        detector = YoloByteTrackDetector(
            model_path=args.model,
            tracker_config=args.tracker,
            conf_threshold=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            color_classifier=color_classifier,
        )
    except (RuntimeError, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1

    print(f"Loaded model '{args.model}' on device='{args.device}'.")
    print(f"Resolved vehicle classes: {detector.vehicle_class_map}")

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        sys.stderr.write(f"Failed to open input video: {args.source}\n")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.output), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        sys.stderr.write(f"Failed to open VideoWriter for output: {args.output}\n")
        return 1

    if not args.no_display:
        _setup_preview_window(width, height)

    frames_processed = 0
    seen_track_ids: set[int] = set()
    crossing_events: list[dict[str, int | str]] = []
    start_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frames_processed += 1
            annotated, detections, events = process_analytics_frame(
                frame=frame,
                detector=detector,
                line_counter=line_counter,
                frame_num=frames_processed,
                seen_track_ids=seen_track_ids,
            )
            for event in events:
                payload = event.to_dict()
                crossing_events.append(payload)
                print(json.dumps(payload), flush=True)

            writer.write(annotated)

            if not args.no_display:
                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("Stopped early by user keypress.")
                    break

            if frames_processed % 30 == 0 or frames_processed == total_frames:
                print(
                    f"Processed frame {frames_processed}/{total_frames or '?'} | "
                    f"active_detections={len(detections)} | unique_track_ids={len(seen_track_ids)}"
                )

            if args.max_frames is not None and frames_processed >= args.max_frames:
                break
    finally:
        cap.release()
        writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - start_time, 1e-6)
    proc_fps = frames_processed / elapsed
    proc_ms = (elapsed / frames_processed) * 1000.0 if frames_processed > 0 else 0.0
    infer_sec = max(detector.total_inference_sec, 1e-6) if detector.frames_tracked > 0 else 0.0
    infer_fps = (detector.frames_tracked / infer_sec) if detector.frames_tracked > 0 else 0.0
    infer_ms = (detector.total_inference_sec / detector.frames_tracked) * 1000.0 if detector.frames_tracked > 0 else 0.0
    cached_colors = color_classifier.get_cached_colors()
    color_summary = dict(Counter(cached_colors.values()))
    print(
        f"Done. Processed {frames_processed} frame(s) | "
        f"Source FPS: {fps:.2f} | "
        f"Inference FPS: {infer_fps:.2f} ({infer_ms:.1f} ms/frame) | "
        f"Processing FPS: {proc_fps:.2f} ({proc_ms:.1f} ms/frame) | "
        f"Processing duration: {elapsed:.2f}s. "
        f"Unique track IDs observed: {len(seen_track_ids)}. "
        f"Line crossings: IN={line_counter.in_count}, OUT={line_counter.out_count}, "
        f"TOTAL={len(crossing_events)} (suppressed_duplicates={line_counter.suppressed_duplicates}). "
        f"Estimated color counts (cached track IDs): {color_summary}. "
        f"Annotated video saved to: {args.output}"
    )
    return 0


def main() -> int:
    return run_video_test(parse_args())


if __name__ == "__main__":
    sys.exit(main())
