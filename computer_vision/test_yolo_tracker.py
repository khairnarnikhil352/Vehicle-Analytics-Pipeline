"""Unit tests for YOLO tracker formatting, overlap-free label placement, and frame pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from line_counter import LineConfig, LineCounter
import run_live_analytics
from yolo_tracker import (
    TrackedVehicle,
    _choose_label_rect,
    _rect_intersection_area,
    draw_tracked_vehicles,
    format_confidence_percentage,
    format_vehicle_label_lines,
    get_line_overlay_rect,
    process_analytics_frame,
)


class _StubDetector:
    """Minimal detector stub returning pre-canned detections per call."""

    def __init__(self, frames_detections: list[list[TrackedVehicle]]) -> None:
        self._frames = list(frames_detections)
        self._idx = 0

    def track_frame(self, _frame: np.ndarray) -> list[TrackedVehicle]:
        if self._idx >= len(self._frames):
            return []
        dets = self._frames[self._idx]
        self._idx += 1
        return dets


class TestYoloTrackerHelpers(unittest.TestCase):
    def test_format_confidence_percentage(self) -> None:
        self.assertEqual(format_confidence_percentage(0.964), "96.4%")
        self.assertEqual(format_confidence_percentage(0.0), "0.0%")
        self.assertEqual(format_confidence_percentage(1.0), "100.0%")
        self.assertEqual(format_confidence_percentage(-0.5), "0.0%")
        self.assertEqual(format_confidence_percentage(1.5), "100.0%")
        self.assertEqual(format_confidence_percentage(float("nan")), "0.0%")
        self.assertEqual(format_confidence_percentage(float("inf")), "0.0%")

    def test_format_vehicle_label_lines(self) -> None:
        det = TrackedVehicle(
            track_id=12,
            class_id=2,
            class_name="car",
            confidence=0.964,
            bbox_xyxy=(10.0, 20.0, 100.0, 120.0),
            color="Silver",
            color_confidence=0.842,
        )
        lines = format_vehicle_label_lines(det)
        self.assertEqual(lines[0], "ID:12 Car | Detection: 96.4%")
        self.assertEqual(lines[1], "Color: Silver (84.2% est.)")

        untracked = TrackedVehicle(
            track_id=None,
            class_id=7,
            class_name="truck",
            confidence=0.75,
            bbox_xyxy=(10.0, 20.0, 100.0, 120.0),
        )
        self.assertTrue(format_vehicle_label_lines(untracked)[0].startswith("ID:? Truck"))

    def test_label_placement_avoids_overlap_and_stays_in_bounds(self) -> None:
        frame_w, frame_h = 640, 360
        hud_rect = get_line_overlay_rect((frame_h, frame_w, 3), 3, 2)
        occupied: list[tuple[int, int, int, int]] = [hud_rect]

        # Three crowded vehicles near each other and near the top-left HUD.
        boxes = [
            (20, 25, 130, 110),
            (35, 35, 145, 120),
            (150, 40, 260, 125),
        ]
        placed: list[tuple[int, int, int, int]] = []
        for idx, bbox in enumerate(boxes):
            other_boxes = [b for j, b in enumerate(boxes) if j != idx]
            rect = _choose_label_rect(
                bbox=bbox,
                label_w=150,
                label_h=45,
                frame_w=frame_w,
                frame_h=frame_h,
                occupied_rects=occupied,
                other_vehicle_rects=other_boxes,
                gap=4,
            )
            lx1, ly1, lx2, ly2 = rect
            self.assertGreaterEqual(lx1, 0)
            self.assertGreaterEqual(ly1, 0)
            self.assertLessEqual(lx2, frame_w)
            self.assertLessEqual(ly2, frame_h)
            for prev in occupied:
                self.assertEqual(_rect_intersection_area(rect, prev), 0)
            occupied.append(rect)
            placed.append(rect)

        self.assertEqual(len(placed), 3)

    def test_draw_tracked_vehicles_and_process_analytics_frame(self) -> None:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        line_cfg = LineConfig(x1=50.0, y1=180.0, x2=590.0, y2=180.0)
        counter = LineCounter(line_cfg)

        det_f1 = TrackedVehicle(
            track_id=5,
            class_id=2,
            class_name="car",
            confidence=0.964,
            bbox_xyxy=(250.0, 190.0, 350.0, 270.0),
            color="Blue",
            color_confidence=0.88,
        )
        det_f2 = TrackedVehicle(
            track_id=5,
            class_id=2,
            class_name="car",
            confidence=0.952,
            bbox_xyxy=(250.0, 100.0, 350.0, 170.0),
            color="Blue",
            color_confidence=0.88,
        )
        stub = _StubDetector([[det_f1], [det_f2]])
        seen_ids: set[int] = set()

        ann1, dets1, events1 = process_analytics_frame(frame, stub, counter, 1, seen_ids)  # type: ignore[arg-type]
        self.assertEqual(ann1.shape, frame.shape)
        self.assertEqual(len(dets1), 1)
        self.assertEqual(events1, [])
        self.assertEqual(seen_ids, {5})

        ann2, dets2, events2 = process_analytics_frame(frame, stub, counter, 2, seen_ids)  # type: ignore[arg-type]
        self.assertEqual(ann2.shape, frame.shape)
        self.assertEqual(len(dets2), 1)
        self.assertEqual(len(events2), 1)
        self.assertEqual(events2[0].direction, "IN")
        self.assertEqual((counter.in_count, counter.out_count), (1, 0))

        # Smoke test empty detections rendering.
        empty_drawn = draw_tracked_vehicles(frame, [])
        self.assertEqual(empty_drawn.shape, frame.shape)


class _FakeFiniteCapture:
    """Simulated RTSP capture yielding N finite frames then EOF without looping."""

    def __init__(self, num_frames: int, fps: float = 25.0) -> None:
        self.num_frames = num_frames
        self.fps = fps
        self.idx = 0
        self.opened = True

    def isOpened(self) -> bool:
        return self.opened

    def set(self, _prop: int, _val: float) -> bool:
        return True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self.num_frames)
        if prop == cv2.CAP_PROP_POS_MSEC:
            return (self.idx / self.fps) * 1000.0
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.idx >= self.num_frames:
            self.opened = False
            return False, None
        self.idx += 1
        return True, np.zeros((360, 640, 3), dtype=np.uint8)

    def release(self) -> None:
        self.opened = False


class _FakeDetectorForLive:
    """Stub YoloByteTrackDetector tracking crossing trajectory without loading weights."""

    def __init__(self, **_kwargs) -> None:
        self.vehicle_class_map = {2: "car"}
        self.total_inference_sec = 0.05
        self.frames_tracked = 0

    def track_frame(self, _frame: np.ndarray) -> list[TrackedVehicle]:
        self.frames_tracked += 1
        cy = 150.0 + (self.frames_tracked * 20.0)
        return [
            TrackedVehicle(
                track_id=1,
                class_id=2,
                class_name="car",
                confidence=0.92,
                bbox_xyxy=(280.0, cy - 20.0, 360.0, cy + 20.0),
                color="Blue",
                color_confidence=0.85,
            )
        ]


class TestLiveAnalyticsPlayback(unittest.TestCase):
    def test_detect_stream_loop_and_classify_stream_end(self) -> None:
        self.assertFalse(run_live_analytics.detect_stream_loop(1000.0, 1040.0))
        self.assertFalse(run_live_analytics.detect_stream_loop(500.0, 0.0))
        self.assertTrue(run_live_analytics.detect_stream_loop(10000.0, 200.0))

        self.assertEqual(
            run_live_analytics.classify_stream_end(660, 660, is_opened=True, finite_mode=False),
            "eof",
        )
        self.assertEqual(
            run_live_analytics.classify_stream_end(120, 0, is_opened=False, finite_mode=True),
            "eof",
        )
        self.assertEqual(
            run_live_analytics.classify_stream_end(0, 0, is_opened=False, finite_mode=True),
            "disconnected",
        )
        self.assertEqual(
            run_live_analytics.classify_stream_end(120, 0, is_opened=True, finite_mode=False),
            "disconnected",
        )

    def test_compute_display_size_preserves_aspect_ratio(self) -> None:
        self.assertEqual(run_live_analytics._compute_display_size(1024, 576), (1024, 576))
        self.assertEqual(run_live_analytics._compute_display_size(1920, 1080, 1280, 720), (1280, 720))

    def test_single_pass_finite_playback_stops_without_restarting(self) -> None:
        fake_cap = _FakeFiniteCapture(num_frames=5)
        args = types.SimpleNamespace(
            rtsp_url="rtsp://localhost:8554/traffic",
            model="yolo11n.pt",
            tracker="bytetrack.yaml",
            line_config=Path(__file__).resolve().parent / "configs" / "line_config.json",
            conf=0.25,
            iou=0.45,
            imgsz=480,
            device="cpu",
            output=None,
            no_display=True,
            max_frames=None,
            finite=True,
            empty_read_tolerance=3,
            drop_stale_frames=False,
            reconnect_delay=0.1,
            max_reconnects=3,
            enable_db=False,
            env_file=Path(".env"),
        )

        with (
            patch.object(run_live_analytics, "_open_rtsp_capture", return_value=fake_cap) as open_mock,
            patch.object(run_live_analytics, "YoloByteTrackDetector", _FakeDetectorForLive),
        ):
            rc = run_live_analytics.run_live_analytics(args)

        self.assertEqual(rc, 0)
        # Single-pass playback opens the stream once and exits cleanly at EOF without looping.
        self.assertEqual(open_mock.call_count, 1)
        self.assertEqual(fake_cap.idx, 5)


if __name__ == "__main__":
    unittest.main()
