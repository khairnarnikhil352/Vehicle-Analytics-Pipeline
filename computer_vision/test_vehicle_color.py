"""Unit tests for vehicle color estimation and tracking ID caching."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vehicle_color import (
    ColorEstimate,
    VehicleColorClassifier,
    estimate_color_with_confidence,
    extract_central_vehicle_roi,
)


def _make_framed_vehicle_patch(body_bgr: tuple[int, int, int]) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Create a synthetic asphalt background with a vehicle crop containing road margins."""
    frame = np.full((240, 320, 3), (45, 45, 45), dtype=np.uint8)
    # Vehicle bounding box: (60, 40) to (220, 180)
    # Outer edges keep dark road/shadow pixels; central body has the target BGR color.
    frame[75:155, 90:190] = body_bgr
    return frame, (60.0, 40.0, 220.0, 180.0)


class TestVehicleColorClassifier(unittest.TestCase):
    def setUp(self) -> None:
        self.classifier = VehicleColorClassifier()

    def test_invalid_and_small_crops_return_unknown(self) -> None:
        valid_frame = np.full((100, 100, 3), 255, dtype=np.uint8)

        self.assertEqual(self.classifier.classify_vehicle(None, (0, 0, 50, 50)), "Unknown")  # type: ignore[arg-type]
        self.assertEqual(self.classifier.classify_vehicle(np.empty((0, 0, 3), dtype=np.uint8), (0, 0, 50, 50)), "Unknown")
        self.assertEqual(self.classifier.classify_vehicle(valid_frame, (50, 50, 20, 20)), "Unknown")
        self.assertEqual(self.classifier.classify_vehicle(valid_frame, (200, 200, 250, 250)), "Unknown")
        self.assertEqual(self.classifier.classify_vehicle(valid_frame, (10, 10, 16, 16)), "Unknown")
        self.assertEqual(self.classifier.classify_vehicle(valid_frame, (10, 10, float("nan"), 60)), "Unknown")
        self.assertIsNone(extract_central_vehicle_roi(valid_frame, (0, 0, 8, 8)))

    def test_representative_color_samples(self) -> None:
        samples = {
            "White": (240, 240, 240),
            "Black": (20, 20, 20),
            "Grey": (100, 100, 100),
            "Silver": (175, 175, 175),
            "Red": (30, 30, 210),
            "Blue": (210, 80, 30),
            "Green": (40, 175, 40),
            "Yellow": (30, 215, 225),
            "Brown": (35, 70, 115),
        }

        for expected_color, bgr in samples.items():
            frame, bbox = _make_framed_vehicle_patch(bgr)
            predicted = self.classifier.classify_vehicle(frame, bbox)
            self.assertEqual(
                predicted,
                expected_color,
                msg=f"Expected {expected_color} for BGR {bgr}, got {predicted}",
            )

    def test_track_id_caches_first_non_unknown_color(self) -> None:
        small_frame = np.full((240, 320, 3), 50, dtype=np.uint8)
        # Tiny invalid crop first -> returns Unknown and should NOT cache Unknown.
        self.assertEqual(
            self.classifier.classify_vehicle(small_frame, (10, 10, 15, 15), track_id=42),
            "Unknown",
        )
        self.assertNotIn(42, self.classifier.get_cached_colors())

        # Valid blue vehicle crop -> caches Blue for track_id=42.
        blue_frame, bbox = _make_framed_vehicle_patch((210, 80, 30))
        self.assertEqual(
            self.classifier.classify_vehicle(blue_frame, bbox, track_id=42),
            "Blue",
        )
        self.assertEqual(self.classifier.get_cached_colors()[42], "Blue")

        # Subsequent call with a different frame color still returns cached Blue without re-classifying.
        red_frame, bbox = _make_framed_vehicle_patch((30, 30, 210))
        self.assertEqual(
            self.classifier.classify_vehicle(red_frame, bbox, track_id=42),
            "Blue",
        )

    def test_invalid_roi_returns_zero_confidence(self) -> None:
        empty_est = estimate_color_with_confidence(np.empty((0, 0, 3), dtype=np.uint8))
        self.assertEqual(empty_est, ColorEstimate(color="Unknown", confidence=0.0))
        self.assertEqual(empty_est.confidence_pct, 0.0)

        small_est = self.classifier.classify_vehicle_with_confidence(
            np.full((100, 100, 3), 200, dtype=np.uint8), (10.0, 10.0, 15.0, 15.0)
        )
        self.assertEqual(small_est.color, "Unknown")
        self.assertEqual(small_est.confidence, 0.0)

    def test_uniform_vs_ambiguous_color_confidence(self) -> None:
        # Uniform pure Blue ROI -> high heuristic confidence.
        blue_roi = np.full((60, 60, 3), (210, 80, 30), dtype=np.uint8)
        uniform_est = estimate_color_with_confidence(blue_roi)
        self.assertEqual(uniform_est.color, "Blue")
        self.assertGreaterEqual(uniform_est.confidence, 0.9)
        self.assertLessEqual(uniform_est.confidence, 1.0)
        self.assertGreaterEqual(uniform_est.confidence_pct, 90.0)

        # Ambiguous 50/50 Red/Blue split ROI -> lower heuristic confidence.
        split_roi = np.zeros((60, 60, 3), dtype=np.uint8)
        split_roi[:, :30] = (210, 80, 30)  # Blue
        split_roi[:, 30:] = (30, 30, 210)  # Red
        split_est = estimate_color_with_confidence(split_roi)
        self.assertIn(split_est.color, {"Blue", "Red"})
        self.assertGreater(split_est.confidence, 0.0)
        self.assertLess(split_est.confidence, 0.6)
        self.assertLess(split_est.confidence, uniform_est.confidence)

        # Mixed achromatic shades -> lower confidence than pure White.
        pure_white = estimate_color_with_confidence(np.full((60, 60, 3), 240, dtype=np.uint8))
        mixed_achromatic = np.full((60, 60, 3), 240, dtype=np.uint8)
        mixed_achromatic[:, 20:40] = 170  # Silver
        mixed_achromatic[:, 40:] = 100  # Grey
        mixed_est = estimate_color_with_confidence(mixed_achromatic)
        self.assertGreater(pure_white.confidence, mixed_est.confidence)

    def test_small_roi_has_lower_confidence_than_large_roi(self) -> None:
        tiny_roi = np.full((6, 6, 3), (210, 80, 30), dtype=np.uint8)
        large_roi = np.full((40, 40, 3), (210, 80, 30), dtype=np.uint8)
        tiny_est = estimate_color_with_confidence(tiny_roi)
        large_est = estimate_color_with_confidence(large_roi)
        self.assertEqual(tiny_est.color, "Blue")
        self.assertEqual(large_est.color, "Blue")
        self.assertLess(tiny_est.confidence, large_est.confidence)

    def test_track_id_caches_color_and_confidence(self) -> None:
        blue_frame, bbox = _make_framed_vehicle_patch((210, 80, 30))
        first = self.classifier.classify_vehicle_with_confidence(blue_frame, bbox, track_id=99)
        self.assertEqual(first.color, "Blue")
        self.assertGreater(first.confidence, 0.9)

        cached = self.classifier.get_cached_estimates()
        self.assertIn(99, cached)
        self.assertEqual(cached[99], first)

        # Different frame later still returns cached estimate for track_id=99.
        red_frame, bbox = _make_framed_vehicle_patch((30, 30, 210))
        second = self.classifier.classify_vehicle_with_confidence(red_frame, bbox, track_id=99)
        self.assertEqual(second, first)

    def test_insufficient_confidence_returns_unknown(self) -> None:
        # 4-way evenly scattered color mix yields low heuristic confidence -> Unknown.
        noisy_roi = np.zeros((60, 60, 3), dtype=np.uint8)
        noisy_roi[:30, :30] = (210, 80, 30)   # Blue
        noisy_roi[:30, 30:] = (30, 30, 210)   # Red
        noisy_roi[30:, :30] = (40, 175, 40)   # Green
        noisy_roi[30:, 30:] = (30, 215, 225)  # Yellow
        est = estimate_color_with_confidence(noisy_roi, min_confidence=0.30)
        self.assertEqual(est.color, "Unknown")
        self.assertLess(est.confidence, 0.30)

    def test_noisy_single_frame_does_not_lock_or_override_cached_color(self) -> None:
        # Medium-confidence noisy Red/Blue split (~40% confidence < 0.70 lock threshold).
        noisy_frame = np.full((240, 320, 3), (45, 45, 45), dtype=np.uint8)
        noisy_frame[75:155, 90:140] = (30, 30, 210)   # Red left half
        noisy_frame[75:155, 140:190] = (210, 80, 30)  # Blue right half
        bbox = (60.0, 40.0, 220.0, 180.0)

        first = self.classifier.classify_vehicle_with_confidence(noisy_frame, bbox, track_id=55)
        self.assertLess(first.confidence, 0.70)
        # Single medium-confidence frame must NOT lock the color yet.
        self.assertNotIn(55, self.classifier.get_cached_colors())

        # Two consistent medium-confidence White/Silver frames (~50%) lock White cleanly.
        mostly_white = np.full((240, 320, 3), (45, 45, 45), dtype=np.uint8)
        mostly_white[75:155, 90:155] = (240, 240, 240)  # White majority
        mostly_white[75:155, 155:190] = (170, 170, 170)  # Silver minority
        self.classifier.classify_vehicle_with_confidence(mostly_white, bbox, track_id=55)
        locked = self.classifier.classify_vehicle_with_confidence(mostly_white, bbox, track_id=55)
        self.assertEqual(locked.color, "White")
        self.assertEqual(self.classifier.get_cached_colors()[55], "White")

        # Subsequent noisy frame cannot change locked color.
        after_noise = self.classifier.classify_vehicle_with_confidence(noisy_frame, bbox, track_id=55)
        self.assertEqual(after_noise.color, "White")


if __name__ == "__main__":
    unittest.main()
