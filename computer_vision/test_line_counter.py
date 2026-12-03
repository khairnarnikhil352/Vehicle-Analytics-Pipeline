"""Unit tests for Milestone 3 vehicle line-crossing detection and duplicate prevention."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from line_counter import LineConfig, LineCounter, load_line_config


def _bbox_around(cx: float, cy: float, half_w: float = 40.0, half_h: float = 30.0) -> tuple[float, float, float, float]:
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


class TestLineCounter(unittest.TestCase):
    def setUp(self) -> None:
        self.config = LineConfig(
            x1=200.0,
            y1=500.0,
            x2=1000.0,
            y2=500.0,
            positive_to_negative="IN",
            negative_to_positive="OUT",
        )
        self.counter = LineCounter(self.config, min_line_distance_px=3.0)

    def test_in_crossing_event_fields_and_json(self) -> None:
        # Below line (y > 500 -> positive side) moving above line (y < 500 -> negative side) => IN
        self.assertIsNone(
            self.counter.update_xyxy(1, _bbox_around(500.0, 540.0), 1, "car", "White")
        )
        event = self.counter.update_xyxy(1, _bbox_around(500.0, 460.0), 2, "car", "White")
        self.assertIsNotNone(event)
        assert event is not None

        payload = event.to_dict()
        self.assertEqual(payload["vehicle_id"], 1)
        self.assertEqual(payload["vehicle_label"], "car")
        self.assertEqual(payload["vehicle_color"], "White")
        self.assertEqual(payload["direction"], "IN")
        self.assertIsInstance(payload["timestamp"], str)
        self.assertTrue(json.dumps(payload))
        self.assertEqual((self.counter.in_count, self.counter.out_count), (1, 0))

    def test_out_crossing(self) -> None:
        # Above line (y < 500 -> negative side) moving below line (y > 500 -> positive side) => OUT
        self.assertIsNone(
            self.counter.update_xyxy(2, _bbox_around(600.0, 450.0), 1, "truck", "Blue")
        )
        event = self.counter.update_xyxy(2, _bbox_around(600.0, 550.0), 2, "truck", "Blue")
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.direction, "OUT")
        self.assertEqual(event.vehicle_id, 2)
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 1))

    def test_duplicate_crossing_prevented_across_frames_and_jitter(self) -> None:
        self.assertIsNone(
            self.counter.update_xyxy(7, _bbox_around(450.0, 460.0), 1, "bus", "Yellow")
        )
        first = self.counter.update_xyxy(7, _bbox_around(450.0, 530.0), 2, "bus", "Yellow")
        self.assertIsNotNone(first)

        # Repeated frames and bbox oscillation back across the line must NOT recount ID 7.
        for frame_num, cy in enumerate((532.0, 495.0, 505.0, 460.0, 540.0), start=3):
            self.assertIsNone(
                self.counter.update_xyxy(7, _bbox_around(450.0, cy), frame_num, "bus", "Yellow")
            )

        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 1))

    def test_small_movements_and_boundary_jitter_do_not_trigger(self) -> None:
        # Approach line, jitter inside the +/- 3px boundary deadband, then return to same side.
        self.assertIsNone(
            self.counter.update_xyxy(10, _bbox_around(500.0, 480.0), 1, "car", "Grey")
        )
        for frame_num, cy in enumerate((498.5, 501.5, 499.0, 502.0, 498.0, 485.0), start=2):
            self.assertIsNone(
                self.counter.update_xyxy(10, _bbox_around(500.0, cy), frame_num, "car", "Grey")
            )
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 0))

    def test_crossing_outside_finite_segment_is_ignored(self) -> None:
        # Line segment spans x=[200, 1000]; vehicle crosses at x=120 and x=1150 (outside).
        self.assertIsNone(
            self.counter.update_xyxy(20, _bbox_around(120.0, 450.0), 1, "car", "Red")
        )
        self.assertIsNone(
            self.counter.update_xyxy(20, _bbox_around(120.0, 550.0), 2, "car", "Red")
        )
        self.assertIsNone(
            self.counter.update_xyxy(21, _bbox_around(1150.0, 550.0), 3, "motorcycle", "Black")
        )
        self.assertIsNone(
            self.counter.update_xyxy(21, _bbox_around(1150.0, 450.0), 4, "motorcycle", "Black")
        )
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 0))

    def test_invalid_track_ids_and_invalid_bboxes_are_ignored(self) -> None:
        for invalid_id in (None, -1, -99, True, False, "bad"):
            self.assertIsNone(
                self.counter.update_xyxy(invalid_id, _bbox_around(500.0, 450.0), 1, "car", "White")  # type: ignore[arg-type]
            )
            self.assertIsNone(
                self.counter.update_xyxy(invalid_id, _bbox_around(500.0, 550.0), 2, "car", "White")  # type: ignore[arg-type]
            )

        invalid_boxes = (
            (500.0, 450.0, 500.0, 500.0),  # zero width
            (500.0, 500.0, 540.0, 480.0),  # y2 < y1
            (float("nan"), 450.0, 540.0, 500.0),
            (100.0, 200.0, 300.0),  # wrong tuple length
        )
        for frame_num, box in enumerate(invalid_boxes, start=1):
            self.assertIsNone(self.counter.update_xyxy(99, box, frame_num, "car", "Silver"))

        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 0))

    def test_load_existing_line_config_file(self) -> None:
        config_path = Path(__file__).resolve().parent / "configs" / "line_config.json"
        cfg = load_line_config(config_path)
        self.assertGreater(cfg.x2, cfg.x1)
        self.assertIn(cfg.positive_to_negative, {"IN", "OUT"})
        self.assertIn(cfg.negative_to_positive, {"IN", "OUT"})

    def test_temporary_missing_detections_do_not_duplicate_or_drop_crossing(self) -> None:
        # Frame 1 above line; occluded/missing frames 2..31; reappears below line on frame 32.
        self.assertIsNone(
            self.counter.update_xyxy(33, _bbox_around(500.0, 460.0), 1, "car", "White")
        )
        self.counter.prune_stale_tracks(31)
        event = self.counter.update_xyxy(33, _bbox_around(500.0, 540.0), 32, "car", "White")
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.direction, "OUT")
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 1))

        # Subsequent detections for same ID must not duplicate.
        self.assertIsNone(
            self.counter.update_xyxy(33, _bbox_around(500.0, 450.0), 35, "car", "White")
        )
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 1))

    def test_duplicate_id_switch_near_crossing_is_suppressed(self) -> None:
        self.assertIsNone(
            self.counter.update_xyxy(10, _bbox_around(500.0, 470.0), 1, "car", "Blue")
        )
        first = self.counter.update_xyxy(10, _bbox_around(500.0, 530.0), 2, "car", "Blue")
        self.assertIsNotNone(first)
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 1))

        # Simulated ByteTrack ID switch to ID 11 at nearly identical position within cooldown.
        self.assertIsNone(
            self.counter.update_xyxy(11, _bbox_around(504.0, 480.0), 3, "car", "Blue")
        )
        suppressed = self.counter.update_xyxy(11, _bbox_around(505.0, 520.0), 4, "car", "Blue")
        self.assertIsNone(suppressed)
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 1))
        self.assertEqual(self.counter.suppressed_duplicates, 1)

        # Distinct vehicle at a different lane/time still counts normally.
        self.assertIsNone(
            self.counter.update_xyxy(12, _bbox_around(700.0, 470.0), 5, "car", "Red")
        )
        second = self.counter.update_xyxy(12, _bbox_around(700.0, 530.0), 6, "car", "Red")
        self.assertIsNotNone(second)
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 2))

    def test_touching_or_hovering_near_line_does_not_count(self) -> None:
        # Bbox bottom edge extends across y=500, but center stays above line / inside deadband.
        for frame_num, cy in enumerate((475.0, 485.0, 498.0, 499.0, 485.0), start=1):
            self.assertIsNone(
                self.counter.update_xyxy(44, _bbox_around(500.0, cy, half_h=30.0), frame_num, "car", "Grey")
            )
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 0))

    def test_crossing_logs_track_id_centers_and_direction(self) -> None:
        self.counter.update_xyxy(77, _bbox_around(500.0, 540.0), 1, "car", "White")
        with self.assertLogs("line_counter", level="INFO") as logs:
            event = self.counter.update_xyxy(77, _bbox_around(500.0, 460.0), 2, "car", "White")
        self.assertIsNotNone(event)
        joined = "\n".join(logs.output)
        self.assertIn("track_id=77", joined)
        self.assertIn("prev_center=(500.0, 540.0)", joined)
        self.assertIn("curr_center=(500.0, 460.0)", joined)
        self.assertIn("direction=IN", joined)

    def test_reset_counts_zeroes_counts_and_preserves_active_tracks(self) -> None:
        # Vehicle 1 crosses IN; Vehicle 2 is tracked below the line before reset.
        self.counter.update_xyxy(1, _bbox_around(500.0, 540.0), 1, "car", "White")
        self.assertIsNotNone(
            self.counter.update_xyxy(1, _bbox_around(500.0, 460.0), 2, "car", "White")
        )
        self.counter.update_xyxy(2, _bbox_around(600.0, 540.0), 2, "car", "Blue")
        self.assertEqual((self.counter.in_count, self.counter.out_count), (1, 0))

        self.counter.reset_counts()
        self.assertEqual((self.counter.in_count, self.counter.out_count), (0, 0))

        # Already-counted Vehicle 1 jittering back does not recount.
        self.assertIsNone(
            self.counter.update_xyxy(1, _bbox_around(500.0, 540.0), 3, "car", "White")
        )
        # Active Vehicle 2 preserves its prior position and counts cleanly after reset.
        ev2 = self.counter.update_xyxy(2, _bbox_around(600.0, 460.0), 3, "car", "Blue")
        self.assertIsNotNone(ev2)
        self.assertEqual((self.counter.in_count, self.counter.out_count), (1, 0))


if __name__ == "__main__":
    unittest.main()
