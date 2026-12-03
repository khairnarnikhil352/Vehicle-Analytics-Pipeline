"""RTSP live vehicle analytics runner using YOLO11n + ByteTrack + HSV color + line crossing.

For finite single-pass RTSP publishing with MediaMTX + FFmpeg (without -stream_loop -1):
    ffmpeg -re -i traffic.mp4 -c:v libx264 -preset veryfast -tune zerolatency \
        -pix_fmt yuv420p -g 25 -f rtsp rtsp://localhost:8554/traffic
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np

try:
    from .db_writer import DatabaseConfig, VehicleEventWriter, load_dotenv_if_present
    from .line_counter import LineCounter, load_line_config
    from .live_frame_store import DEFAULT_LIVE_FRAME_DIR, LiveFrameStore
    from .vehicle_color import VehicleColorClassifier
    from .yolo_tracker import (
        DEFAULT_IMGSZ,
        DEFAULT_MODEL_NAME,
        DEFAULT_TRACKER_CONFIG,
        YoloByteTrackDetector,
        process_analytics_frame,
    )
except ImportError:
    from db_writer import DatabaseConfig, VehicleEventWriter, load_dotenv_if_present
    from line_counter import LineCounter, load_line_config
    from live_frame_store import DEFAULT_LIVE_FRAME_DIR, LiveFrameStore
    from vehicle_color import VehicleColorClassifier
    from yolo_tracker import (
        DEFAULT_IMGSZ,
        DEFAULT_MODEL_NAME,
        DEFAULT_TRACKER_CONFIG,
        YoloByteTrackDetector,
        process_analytics_frame,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RTSP_URL = "rtsp://localhost:8554/traffic"
DEFAULT_LINE_CONFIG = Path(__file__).resolve().parent / "configs" / "line_config.json"
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
WINDOW_NAME = "Live RTSP Vehicle Analytics (YOLO + ByteTrack)"

_SINGLE_PASS_EPILOG = (
    "Single-pass FFmpeg publish example (no -stream_loop -1):\n"
    "  ffmpeg -re -i traffic.mp4 -c:v libx264 -preset veryfast -tune zerolatency "
    "-pix_fmt yuv420p -g 25 -f rtsp rtsp://localhost:8554/traffic"
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for live RTSP vehicle analytics."""
    parser = argparse.ArgumentParser(
        description="Run live RTSP vehicle detection, ByteTrack tracking, HSV color estimation, and line counting.",
        epilog=_SINGLE_PASS_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--rtsp-url",
        default=DEFAULT_RTSP_URL,
        help=f"Input RTSP stream URL (default: {DEFAULT_RTSP_URL})",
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
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45)",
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
        "--output",
        type=Path,
        default=None,
        help="Optional output MP4 path to record annotated live frames.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable live OpenCV display window.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process before exiting.",
    )
    parser.add_argument(
        "--finite",
        dest="finite",
        action="store_true",
        default=True,
        help="Stop cleanly on finite stream end-of-file without restarting (default: enabled).",
    )
    parser.add_argument(
        "--continuous",
        dest="finite",
        action="store_false",
        help="Reconnect after stream drops for continuous live cameras.",
    )
    parser.add_argument(
        "--empty-read-tolerance",
        type=int,
        default=3,
        help="Consecutive failed reads tolerated on transient H.264 hiccups before stopping/reconnecting (default: 3)",
    )
    parser.add_argument(
        "--drop-stale-frames",
        action="store_true",
        help="Use a 1-frame latest-frame reader thread to avoid live latency buildup on slow CPUs.",
    )
    parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=2.0,
        help="Seconds to wait before reconnecting after an RTSP disconnect (default: 2.0)",
    )
    parser.add_argument(
        "--max-reconnects",
        type=int,
        default=5,
        help="Maximum consecutive reconnect attempts in continuous/startup mode (0 for unlimited, default: 5)",
    )
    parser.add_argument(
        "--enable-db",
        action="store_true",
        help="Persist line-crossing events to PostgreSQL via VehicleEventWriter.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help=f"Path to .env file for PostgreSQL settings (default: {DEFAULT_ENV_FILE})",
    )
    parser.add_argument(
        "--publish-stream",
        dest="publish_stream",
        action="store_true",
        default=True,
        help="Publish latest annotated JPEG frames for the FastAPI MJPEG stream (default: enabled).",
    )
    parser.add_argument(
        "--no-publish-stream",
        dest="publish_stream",
        action="store_false",
        help="Disable publishing live annotated JPEG frames.",
    )
    parser.add_argument(
        "--live-frame-dir",
        type=Path,
        default=DEFAULT_LIVE_FRAME_DIR,
        help=f"Directory for shared live JPEG frames (default: {DEFAULT_LIVE_FRAME_DIR})",
    )
    return parser.parse_args()


def _compute_display_size(
    frame_width: int,
    frame_height: int,
    max_width: int = 1280,
    max_height: int = 720,
) -> tuple[int, int]:
    """Compute a stable aspect-ratio-preserving window size capped for desktop displays."""
    if frame_width <= 0 or frame_height <= 0:
        return (1024, 576)
    scale = min(1.0, max_width / float(frame_width), max_height / float(frame_height))
    return (
        max(1, int(round(frame_width * scale))),
        max(1, int(round(frame_height * scale))),
    )


def _setup_preview_window(frame_width: int, frame_height: int) -> tuple[int, int]:
    """Create a resizable OpenCV window locked to a stable aspect-preserving size."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    disp_w, disp_h = _compute_display_size(frame_width, frame_height)
    cv2.resizeWindow(WINDOW_NAME, disp_w, disp_h)
    return disp_w, disp_h


def _is_valid_bgr_frame(frame: object) -> bool:
    """Return True if frame is a non-empty 3-channel BGR numpy image."""
    return (
        isinstance(frame, np.ndarray)
        and frame.ndim == 3
        and frame.shape[0] > 0
        and frame.shape[1] > 0
        and frame.shape[2] >= 3
        and frame.size > 0
    )


def detect_stream_loop(prev_pts_msec: float, curr_pts_msec: float) -> bool:
    """Detect whether stream timestamps jumped backwards, indicating an external video loop."""
    if prev_pts_msec > 2000.0 and curr_pts_msec >= 0.0:
        return (curr_pts_msec + 1000.0) < prev_pts_msec
    return False


def classify_stream_end(
    frames_processed: int,
    expected_frames: int,
    is_opened: bool,
    finite_mode: bool,
) -> str:
    """Distinguish clean end-of-file ('eof') from unexpected disconnection ('disconnected')."""
    if expected_frames > 0 and frames_processed >= expected_frames:
        return "eof"
    if frames_processed > 0 and (finite_mode or not is_opened):
        return "eof"
    return "disconnected"


class _BoundedFrameGrabber:
    """Reads frames in a background thread keeping only the latest frame (queue size = 1)."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._latest_pts_msec: float = -1.0
        self._eof = False
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or not _is_valid_bgr_frame(frame):
                with self._lock:
                    self._eof = True
                break
            pts = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or -1.0)
            with self._lock:
                self._latest_frame = frame
                self._latest_pts_msec = pts

    def read_latest(self, timeout: float = 1.0) -> tuple[bool, np.ndarray | None, float]:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            with self._lock:
                if self._latest_frame is not None:
                    frame = self._latest_frame
                    pts = self._latest_pts_msec
                    self._latest_frame = None
                    return True, frame, pts
                if self._eof:
                    return False, None, -1.0
            time.sleep(0.005)
        with self._lock:
            return (False, None, -1.0) if self._eof else (False, None, -2.0)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


def _open_rtsp_capture(rtsp_url: str) -> cv2.VideoCapture:
    """Open an RTSP stream with TCP transport preference and bounded low-latency buffering."""
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000",
    )
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(rtsp_url)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def run_live_analytics(args: argparse.Namespace) -> int:
    """Connect to an RTSP/video stream, run YOLO + ByteTrack + color + line crossing, and display/record."""
    try:
        line_config = load_line_config(args.line_config)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"Failed to load line config: {exc}\n")
        return 1

    db_writer: VehicleEventWriter | None = None
    if args.enable_db:
        load_dotenv_if_present(args.env_file)
        try:
            db_config = DatabaseConfig.from_env()
            db_writer = VehicleEventWriter(db_config)
            db_writer.start()
        except (ValueError, RuntimeError) as exc:
            sys.stderr.write(f"Failed to initialize PostgreSQL writer: {exc}\n")
            return 1

    line_counter = LineCounter(line_config)
    color_classifier = VehicleColorClassifier()

    try:
        detector = YoloByteTrackDetector(
            model_path=args.model,
            tracker_config=args.tracker,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            color_classifier=color_classifier,
        )
    except (RuntimeError, ValueError) as exc:
        if db_writer is not None:
            db_writer.close()
        sys.stderr.write(f"{exc}\n")
        return 1

    print(
        f"Loaded model '{args.model}' on device='{args.device}' "
        f"(imgsz={args.imgsz}, finite={args.finite}, drop_stale_frames={args.drop_stale_frames})."
    )
    print(f"Resolved vehicle classes: {detector.vehicle_class_map}")
    print(f"Connecting to stream: {args.rtsp_url}")

    cap = _open_rtsp_capture(args.rtsp_url)
    if not cap.isOpened():
        if db_writer is not None:
            db_writer.close()
        sys.stderr.write(f"Failed to open stream: {args.rtsp_url}\n")
        return 1

    grabber: _BoundedFrameGrabber | None = None
    if args.drop_stale_frames:
        grabber = _BoundedFrameGrabber(cap)
        grabber.start()

    frame_store: LiveFrameStore | None = None
    if getattr(args, "publish_stream", True):
        frame_store = LiveFrameStore(frame_dir=getattr(args, "live_frame_dir", None))
        frame_store.mark_started()

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if source_fps <= 0.0 or source_fps > 120.0:
        source_fps = 25.0
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    writer: cv2.VideoWriter | None = None
    window_initialized = False
    frames_processed = 0
    consecutive_empty_reads = 0
    reconnect_attempts = 0
    last_pts_msec = -1.0
    seen_track_ids: set[int] = set()
    crossing_events: list[dict[str, int | str]] = []
    last_processed_reset_id: str | None = None
    start_time = time.perf_counter()
    exit_code = 0

    try:
        while True:
            if grabber is not None:
                ok, frame, curr_pts_msec = grabber.read_latest(timeout=1.0)
            else:
                ok, frame = cap.read()
                curr_pts_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or -1.0) if ok else -1.0

            if not ok or not _is_valid_bgr_frame(frame):
                consecutive_empty_reads += 1
                is_opened = cap.isOpened()

                if (
                    is_opened
                    and frames_processed > 0
                    and consecutive_empty_reads < max(1, args.empty_read_tolerance)
                    and (expected_frames <= 0 or frames_processed < expected_frames)
                ):
                    continue

                end_reason = classify_stream_end(
                    frames_processed=frames_processed,
                    expected_frames=expected_frames,
                    is_opened=is_opened,
                    finite_mode=args.finite,
                )
                if end_reason == "eof":
                    print("End of finite stream reached; stopping cleanly without restarting.")
                    break

                if args.max_reconnects > 0 and reconnect_attempts >= args.max_reconnects:
                    sys.stderr.write(
                        f"Stream disconnected and unreachable after {reconnect_attempts} reconnect attempt(s).\n"
                    )
                    if frames_processed == 0:
                        exit_code = 1
                    break

                reconnect_attempts += 1
                print(
                    f"Stream disconnected; attempting reconnect ({reconnect_attempts}) in "
                    f"{args.reconnect_delay:.1f}s (preserving existing counters)..."
                )
                if grabber is not None:
                    grabber.stop()
                    grabber = None
                cap.release()
                time.sleep(max(0.1, float(args.reconnect_delay)))
                cap = _open_rtsp_capture(args.rtsp_url)
                if cap.isOpened() and args.drop_stale_frames:
                    grabber = _BoundedFrameGrabber(cap)
                    grabber.start()
                consecutive_empty_reads = 0
                continue

            consecutive_empty_reads = 0
            reconnect_attempts = 0

            if detect_stream_loop(last_pts_msec, curr_pts_msec):
                print(
                    f"Detected stream timestamp loop ({last_pts_msec:.0f}ms -> {curr_pts_msec:.0f}ms); "
                    "stopping single-pass playback cleanly without replaying or resetting counters."
                )
                break
            if curr_pts_msec >= 0.0:
                last_pts_msec = curr_pts_msec

            assert frame is not None
            frames_processed += 1

            if not args.no_display and not window_initialized:
                height, width = frame.shape[:2]
                _setup_preview_window(width, height)
                window_initialized = True

            if args.output is not None and writer is None:
                height, width = frame.shape[:2]
                args.output.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(args.output), fourcc, source_fps, (width, height))
                if not writer.isOpened():
                    sys.stderr.write(f"Failed to open VideoWriter for output: {args.output}\n")
                    exit_code = 1
                    break

            if frame_store is not None:
                pending_reset_id = frame_store.consume_reset_request(last_processed_reset_id)
                if pending_reset_id is not None:
                    last_processed_reset_id = pending_reset_id
                    line_counter.reset_counts()
                    crossing_events.clear()
                    time.sleep(0.002)
                    reset_ts = datetime.now(timezone.utc).isoformat()
                    time.sleep(0.002)
                    frame_store.record_counter_reset(pending_reset_id, reset_ts)
                    print(
                        f"Counters reset to IN=0 OUT=0 TOTAL=0 (reset_id={pending_reset_id}).",
                        flush=True,
                    )

            annotated, detections, events = process_analytics_frame(
                frame=frame,
                detector=detector,
                line_counter=line_counter,
                frame_num=frames_processed,
                seen_track_ids=seen_track_ids,
            )

            if frame_store is not None:
                frame_store.publish_frame(
                    annotated,
                    frame_id=frames_processed,
                    in_count=line_counter.in_count,
                    out_count=line_counter.out_count,
                )

            for event in events:
                payload = event.to_dict()
                crossing_events.append(payload)
                print(json.dumps(payload), flush=True)
                if db_writer is not None:
                    db_writer.enqueue(event)

            if writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("Stopped by user keypress.")
                    break

            if frames_processed % 30 == 0:
                print(
                    f"Live frame {frames_processed} | active_detections={len(detections)} | "
                    f"unique_track_ids={len(seen_track_ids)} | "
                    f"IN={line_counter.in_count} OUT={line_counter.out_count}"
                )

            if args.max_frames is not None and frames_processed >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("Interrupted by user, stopping live analytics.")
    finally:
        if frame_store is not None:
            frame_store.mark_stopped()
        if grabber is not None:
            grabber.stop()
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display and window_initialized:
            cv2.destroyAllWindows()
        if db_writer is not None:
            db_writer.close()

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
        f"Source FPS: {source_fps:.2f} | "
        f"Inference FPS: {infer_fps:.2f} ({infer_ms:.1f} ms/frame) | "
        f"Processing FPS: {proc_fps:.2f} ({proc_ms:.1f} ms/frame) | "
        f"Processing duration: {elapsed:.2f}s. "
        f"Unique track IDs observed: {len(seen_track_ids)}. "
        f"Line crossings: IN={line_counter.in_count}, OUT={line_counter.out_count}, "
        f"TOTAL={len(crossing_events)} (suppressed_duplicates={line_counter.suppressed_duplicates}). "
        f"Estimated color counts (cached track IDs): {color_summary}."
    )
    return exit_code


def main() -> int:
    return run_live_analytics(parse_args())


if __name__ == "__main__":
    sys.exit(main())
