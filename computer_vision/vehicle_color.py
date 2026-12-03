"""Milestone 2: Heuristic HSV vehicle body color estimation using OpenCV and NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

SUPPORTED_COLORS: tuple[str, ...] = (
    "White",
    "Black",
    "Grey",
    "Silver",
    "Red",
    "Blue",
    "Green",
    "Yellow",
    "Brown",
    "Unknown",
)


@dataclass(frozen=True)
class ColorEstimate:
    """Estimated vehicle body color paired with an HSV heuristic confidence score.

    Note: ``confidence`` is a heuristic score in ``[0.0, 1.0]`` derived from HSV
    pixel dominance, within-regime purity, margin over the runner-up bucket, and
    ROI sample size. It is NOT a scientifically validated accuracy score.
    """

    color: str
    confidence: float

    @property
    def confidence_pct(self) -> float:
        """Heuristic confidence expressed as a percentage in ``[0.0, 100.0]``."""
        return round(max(0.0, min(1.0, float(self.confidence))) * 100.0, 1)


def extract_central_vehicle_roi(
    frame: np.ndarray,
    bbox_xyxy: Sequence[float],
    min_crop_size: int = 12,
) -> np.ndarray | None:
    """Extract a central sub-region of a vehicle bounding box to reduce road/background noise.

    Returns None when the frame or bounding box is invalid, empty, or too small.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
        return None

    frame_h, frame_w = frame.shape[:2]
    if frame_h <= 0 or frame_w <= 0 or len(bbox_xyxy) != 4:
        return None

    raw_x1, raw_y1, raw_x2, raw_y2 = (float(v) for v in bbox_xyxy)
    if not np.isfinite([raw_x1, raw_y1, raw_x2, raw_y2]).all():
        return None

    x1 = max(0, min(frame_w, int(round(raw_x1))))
    y1 = max(0, min(frame_h, int(round(raw_y1))))
    x2 = max(0, min(frame_w, int(round(raw_x2))))
    y2 = max(0, min(frame_h, int(round(raw_y2))))

    crop_w = x2 - x1
    crop_h = y2 - y1
    if crop_w < min_crop_size or crop_h < min_crop_size:
        return None

    # Focus on the central vehicle body area (avoiding roof/windshield glare, wheels, and lane asphalt).
    roi_x1 = x1 + int(round(crop_w * 0.25))
    roi_x2 = x1 + int(round(crop_w * 0.75))
    roi_y1 = y1 + int(round(crop_h * 0.34))
    roi_y2 = y1 + int(round(crop_h * 0.76))

    if roi_x2 <= roi_x1 or roi_y2 <= roi_y1:
        return None

    roi = frame[roi_y1:roi_y2, roi_x1:roi_x2, :3]
    if roi.size == 0 or roi.shape[0] < 4 or roi.shape[1] < 4:
        return None

    return roi


def _compute_hsv_heuristic_confidence(
    winner_count: int,
    total_pixels: int,
    regime_counts: dict[str, int],
    regime_total: int,
) -> float:
    """Compute a bounded [0.0, 1.0] heuristic confidence from HSV bucket counts.

    Heuristic components (NOT a scientifically validated accuracy score):
    1. ``winner_share`` (weight 0.50): fraction of all ROI pixels in the winning bucket.
    2. ``regime_purity`` (weight 0.30): winning share within the selected regime
       (chromatic hues or achromatic shades).
    3. ``runner_up_margin`` (weight 0.20): relative lead over the second-largest
       bucket in the selected regime, ``(winner - runner_up) / winner``.
    4. ``roi_size_factor``: scales down small ROIs (< 400 px) smoothly from 0.75 to 1.0.
    """
    if total_pixels <= 0 or winner_count <= 0 or regime_total <= 0:
        return 0.0

    winner_share = winner_count / float(total_pixels)
    regime_purity = winner_count / float(regime_total)
    sorted_counts = sorted(regime_counts.values(), reverse=True)
    runner_up_count = sorted_counts[1] if len(sorted_counts) > 1 else 0
    runner_up_margin = (winner_count - runner_up_count) / float(winner_count)

    roi_size_factor = 0.75 + 0.25 * min(1.0, total_pixels / 400.0)
    raw_score = (0.50 * winner_share) + (0.30 * regime_purity) + (0.20 * runner_up_margin)
    return max(0.0, min(1.0, float(raw_score * roi_size_factor)))


def estimate_color_with_confidence(
    roi_bgr: np.ndarray,
    min_confidence: float = 0.30,
) -> ColorEstimate:
    """Estimate dominant visible color and heuristic HSV confidence from a BGR ROI.

    Note: The returned confidence is a deterministic pixel-distribution heuristic,
    not a calibrated probability or scientifically validated accuracy metric.
    Returns ``Unknown`` when confidence falls below ``min_confidence``.
    """
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3 or roi_bgr.shape[2] < 3:
        return ColorEstimate(color="Unknown", confidence=0.0)

    hsv = cv2.cvtColor(roi_bgr[:, :, :3], cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.int32)
    s = hsv[:, :, 1].astype(np.int32)
    v = hsv[:, :, 2].astype(np.int32)

    total_pixels = int(h.size)
    if total_pixels == 0:
        return ColorEstimate(color="Unknown", confidence=0.0)

    # Achromatic pixels: low saturation (expanded slightly to ignore cool sky/asphalt tint) or dark brightness.
    achromatic = (s < 55) | (v < 35)
    black_mask = achromatic & (v < 55)
    grey_mask = achromatic & (v >= 55) & (v < 140)
    silver_mask = achromatic & (v >= 140) & (v < 200)
    white_mask = achromatic & (v >= 200)

    # Chromatic pixels: non-achromatic pixels grouped by OpenCV HSV hue (0..179).
    chromatic = ~achromatic
    brown_mask = chromatic & (
        ((h >= 5) & (h <= 24) & (v < 165))
        | ((h >= 8) & (h <= 22) & (s < 160) & (v < 185))
    )
    yellow_mask = chromatic & (~brown_mask) & (h >= 19) & (h <= 35) & (v >= 110)
    green_mask = chromatic & (~brown_mask) & (h >= 36) & (h <= 85)
    blue_mask = chromatic & (h >= 86) & (h <= 145)
    red_mask = chromatic & (~brown_mask) & ((h <= 18) | (h >= 146))

    chromatic_counts = {
        "Red": int(np.count_nonzero(red_mask)),
        "Blue": int(np.count_nonzero(blue_mask)),
        "Green": int(np.count_nonzero(green_mask)),
        "Yellow": int(np.count_nonzero(yellow_mask)),
        "Brown": int(np.count_nonzero(brown_mask)),
    }
    achromatic_counts = {
        "White": int(np.count_nonzero(white_mask)),
        "Black": int(np.count_nonzero(black_mask)),
        "Grey": int(np.count_nonzero(grey_mask)),
        "Silver": int(np.count_nonzero(silver_mask)),
    }

    best_chromatic, best_chromatic_count = max(chromatic_counts.items(), key=lambda kv: kv[1])
    total_chromatic = sum(chromatic_counts.values())
    best_achromatic, best_achromatic_count = max(achromatic_counts.items(), key=lambda kv: kv[1])
    total_achromatic = sum(achromatic_counts.values())

    # If a noticeable share of the vehicle body has clear paint hue, prefer the
    # dominant chromatic color so dark glass/trim does not override painted bodies.
    if total_chromatic / total_pixels >= 0.25 and best_chromatic_count / total_pixels >= 0.18:
        confidence = _compute_hsv_heuristic_confidence(
            best_chromatic_count, total_pixels, chromatic_counts, total_chromatic
        )
        color = best_chromatic if confidence >= min_confidence else "Unknown"
        return ColorEstimate(color=color, confidence=confidence)

    if best_achromatic_count > 0:
        confidence = _compute_hsv_heuristic_confidence(
            best_achromatic_count, total_pixels, achromatic_counts, total_achromatic
        )
        color = best_achromatic if confidence >= min_confidence else "Unknown"
        return ColorEstimate(color=color, confidence=confidence)

    if best_chromatic_count > 0:
        confidence = _compute_hsv_heuristic_confidence(
            best_chromatic_count, total_pixels, chromatic_counts, total_chromatic
        )
        color = best_chromatic if confidence >= min_confidence else "Unknown"
        return ColorEstimate(color=color, confidence=confidence)

    return ColorEstimate(color="Unknown", confidence=0.0)


def estimate_color_from_roi(roi_bgr: np.ndarray) -> str:
    """Estimate dominant visible color label from a BGR vehicle ROI."""
    return estimate_color_with_confidence(roi_bgr).color


class VehicleColorClassifier:
    """Estimates vehicle body colors + heuristic confidences and caches stable per-track results."""

    def __init__(
        self,
        min_crop_size: int = 12,
        min_display_confidence: float = 0.30,
        min_lock_confidence: float = 0.70,
        min_votes_to_lock: int = 2,
    ) -> None:
        self.min_crop_size = min_crop_size
        self.min_display_confidence = max(0.0, min(1.0, float(min_display_confidence)))
        self.min_lock_confidence = max(self.min_display_confidence, min(1.0, float(min_lock_confidence)))
        self.min_votes_to_lock = max(1, int(min_votes_to_lock))
        self._track_estimates: dict[int, ColorEstimate] = {}
        self._track_votes: dict[int, dict[str, list[float]]] = {}

    def classify_vehicle_with_confidence(
        self,
        frame: np.ndarray,
        bbox_xyxy: Sequence[float],
        track_id: int | None = None,
    ) -> ColorEstimate:
        """Return locked ColorEstimate for track_id, or vote/estimate from the central ROI."""
        if track_id is not None and track_id in self._track_estimates:
            return self._track_estimates[track_id]

        roi = extract_central_vehicle_roi(frame, bbox_xyxy, min_crop_size=self.min_crop_size)
        if roi is None:
            return ColorEstimate(color="Unknown", confidence=0.0)

        estimate = estimate_color_with_confidence(roi, min_confidence=self.min_display_confidence)
        if estimate.color == "Unknown":
            return estimate

        if track_id is None:
            return estimate

        # High-confidence crop locks immediately; noisy/borderline frames must accumulate
        # consistent votes so a single noisy frame does not lock an incorrect color.
        if estimate.confidence >= self.min_lock_confidence:
            self._track_estimates[track_id] = estimate
            self._track_votes.pop(track_id, None)
            return estimate

        votes = self._track_votes.setdefault(track_id, {})
        votes.setdefault(estimate.color, []).append(estimate.confidence)

        best_color, best_scores = max(
            votes.items(), key=lambda kv: (sum(kv[1]), len(kv[1]))
        )
        avg_confidence = sum(best_scores) / len(best_scores)
        stable_estimate = ColorEstimate(color=best_color, confidence=avg_confidence)

        if len(best_scores) >= self.min_votes_to_lock:
            self._track_estimates[track_id] = stable_estimate
            self._track_votes.pop(track_id, None)

        return stable_estimate

    def classify_vehicle(
        self,
        frame: np.ndarray,
        bbox_xyxy: Sequence[float],
        track_id: int | None = None,
    ) -> str:
        """Return cached color for track_id if known, otherwise estimate from the crop."""
        return self.classify_vehicle_with_confidence(
            frame, bbox_xyxy, track_id=track_id
        ).color

    def get_cached_colors(self) -> dict[int, str]:
        """Return a shallow copy of cached track_id -> color mappings."""
        return {track_id: estimate.color for track_id, estimate in self._track_estimates.items()}

    def get_cached_estimates(self) -> dict[int, ColorEstimate]:
        """Return a shallow copy of cached track_id -> ColorEstimate mappings."""
        return dict(self._track_estimates)
