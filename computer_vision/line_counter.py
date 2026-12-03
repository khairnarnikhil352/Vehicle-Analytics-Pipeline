"""Vehicle line-crossing detection and duplicate-safe counting for YOLO + ByteTrack."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)
_EPSILON = 1e-6


@dataclass(frozen=True)
class LineConfig:
    """Virtual counting line segment and direction mapping."""

    x1: float
    y1: float
    x2: float
    y2: float
    positive_to_negative: str = "IN"
    negative_to_positive: str = "OUT"


@dataclass(frozen=True)
class CrossingEvent:
    """Line-crossing event emitted when a tracked vehicle crosses the boundary."""

    vehicle_id: int
    vehicle_label: str
    vehicle_color: str
    timestamp: str
    direction: str

    def to_dict(self) -> dict[str, int | str]:
        """Serialize the crossing event to a plain dictionary."""
        return asdict(self)


@dataclass
class _TrackState:
    last_confirmed_point: tuple[float, float]
    last_confirmed_side: float
    last_seen_frame: int
    hit_count: int = 1


def load_line_config(config_path: str | Path) -> LineConfig:
    """Load and validate line-crossing coordinates and direction mapping from JSON."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Line configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    line_raw = raw.get("line")
    if not isinstance(line_raw, dict):
        raise ValueError(f"Invalid line_config.json: missing 'line' object in {config_path}")

    try:
        x1 = float(line_raw["x1"])
        y1 = float(line_raw["y1"])
        x2 = float(line_raw["x2"])
        y2 = float(line_raw["y2"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid line coordinates in {config_path}") from exc

    if not all(math.isfinite(val) for val in (x1, y1, x2, y2)):
        raise ValueError("Line coordinates must be finite numbers.")

    if x1 == x2 and y1 == y2:
        raise ValueError("Line endpoints (x1, y1) and (x2, y2) must not be identical.")

    mapping = raw.get("direction_mapping", {})
    pos_to_neg = str(mapping.get("positive_to_negative", "IN")).upper()
    neg_to_pos = str(mapping.get("negative_to_positive", "OUT")).upper()

    if pos_to_neg not in {"IN", "OUT"} or neg_to_pos not in {"IN", "OUT"}:
        raise ValueError("direction_mapping values must be 'IN' or 'OUT'.")
    if pos_to_neg == neg_to_pos:
        raise ValueError("direction_mapping must map the two sides to distinct directions.")

    return LineConfig(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        positive_to_negative=pos_to_neg,
        negative_to_positive=neg_to_pos,
    )


def _cross_product(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _is_valid_track_id(vehicle_id: object) -> bool:
    """Return True if vehicle_id is a valid non-negative integer tracker ID."""
    if vehicle_id is None or isinstance(vehicle_id, bool):
        return False
    try:
        numeric = int(vehicle_id)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return numeric >= 0


def _validate_bbox_xyxy(bbox_xyxy: Sequence[float]) -> tuple[float, float, float, float] | None:
    """Validate and unpack (x1, y1, x2, y2); return None if malformed or empty."""
    if len(bbox_xyxy) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    except (TypeError, ValueError):
        return None

    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


class LineCounter:
    """Tracks ByteTrack vehicle centers across frames and counts finite line crossings once."""

    def __init__(
        self,
        config: LineConfig,
        max_missing_frames: int = 150,
        min_line_distance_px: float = 3.0,
        min_track_hits: int = 2,
        duplicate_cooldown_frames: int = 8,
        duplicate_radius_px: float = 25.0,
    ) -> None:
        self.config = config
        self.max_missing_frames = max_missing_frames
        self.min_line_distance_px = max(0.0, float(min_line_distance_px))
        self.min_track_hits = max(1, int(min_track_hits))
        self.duplicate_cooldown_frames = max(0, int(duplicate_cooldown_frames))
        self.duplicate_radius_px = max(0.0, float(duplicate_radius_px))
        self._line_length = math.hypot(config.x2 - config.x1, config.y2 - config.y1)
        self._track_states: dict[int, _TrackState] = {}
        self._counted_ids: set[int] = set()
        self._recent_crossings: list[tuple[int, tuple[float, float], str]] = []
        self.in_count = 0
        self.out_count = 0
        self.suppressed_duplicates = 0

    @staticmethod
    def bbox_center_xyxy(bbox_xyxy: Sequence[float]) -> tuple[float, float] | None:
        """Compute the center point (cx, cy) of an (x1, y1, x2, y2) bounding box."""
        validated = _validate_bbox_xyxy(bbox_xyxy)
        if validated is None:
            return None
        x1, y1, x2, y2 = validated
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _signed_side(self, px: float, py: float) -> float:
        """Signed 2D cross product indicating which side of line A->B point P lies on."""
        return _cross_product(
            self.config.x2 - self.config.x1,
            self.config.y2 - self.config.y1,
            px - self.config.x1,
            py - self.config.y1,
        )

    def _perpendicular_distance(self, signed_side: float) -> float:
        """Return perpendicular distance from a point to the line in pixels."""
        return abs(signed_side) / self._line_length

    def _intersects_counting_segment(
        self, prev_pt: tuple[float, float], curr_pt: tuple[float, float]
    ) -> bool:
        """Verify that movement segment prev_pt->curr_pt intersects the finite segment A->B.

        Caller has already verified prev_pt and curr_pt lie on strictly opposite sides
        of the infinite line through A->B.
        """
        px, py = prev_pt
        qx, qy = curr_pt
        dx, dy = qx - px, qy - py

        side_a = _cross_product(dx, dy, self.config.x1 - px, self.config.y1 - py)
        side_b = _cross_product(dx, dy, self.config.x2 - px, self.config.y2 - py)
        return (side_a >= -_EPSILON and side_b <= _EPSILON) or (
            side_a <= _EPSILON and side_b >= -_EPSILON
        )

    def _crossing_intersection_point(
        self,
        prev_pt: tuple[float, float],
        curr_pt: tuple[float, float],
        prev_side: float,
        curr_side: float,
    ) -> tuple[float, float]:
        """Interpolate the point along prev_pt->curr_pt where it crosses the counting line."""
        denom = abs(prev_side) + abs(curr_side)
        if denom <= _EPSILON:
            return curr_pt
        t = abs(prev_side) / denom
        return (
            prev_pt[0] + t * (curr_pt[0] - prev_pt[0]),
            prev_pt[1] + t * (curr_pt[1] - prev_pt[1]),
        )

    def _is_recent_duplicate_crossing(
        self,
        frame_num: int,
        crossing_pt: tuple[float, float],
        direction: str,
    ) -> bool:
        """Return True if another track crossed the same spot/direction within cooldown."""
        if self.duplicate_cooldown_frames <= 0 or self.duplicate_radius_px <= 0.0:
            return False

        self._recent_crossings = [
            entry
            for entry in self._recent_crossings
            if frame_num - entry[0] <= self.duplicate_cooldown_frames
        ]
        for recent_frame, recent_pt, recent_dir in self._recent_crossings:
            if recent_dir != direction:
                continue
            if frame_num - recent_frame <= self.duplicate_cooldown_frames:
                if math.hypot(crossing_pt[0] - recent_pt[0], crossing_pt[1] - recent_pt[1]) <= self.duplicate_radius_px:
                    return True
        return False

    def update_xyxy(
        self,
        vehicle_id: int | None,
        bbox_xyxy: Sequence[float],
        frame_num: int,
        vehicle_label: str,
        vehicle_color: str,
    ) -> CrossingEvent | None:
        """Update tracked vehicle position from YOLO bbox_xyxy and return CrossingEvent if crossed."""
        if not _is_valid_track_id(vehicle_id):
            return None

        curr_pt = self.bbox_center_xyxy(bbox_xyxy)
        if curr_pt is None:
            return None

        track_id = int(vehicle_id)  # type: ignore[arg-type]
        curr_side = self._signed_side(curr_pt[0], curr_pt[1])
        dist_px = self._perpendicular_distance(curr_side)

        state = self._track_states.get(track_id)

        # Ignore points inside the narrow deadband around the line so minor
        # bounding-box jitter on the boundary does not cause false crossings.
        if abs(curr_side) <= _EPSILON or dist_px < self.min_line_distance_px:
            if state is not None:
                state.last_seen_frame = frame_num
                state.hit_count += 1
            return None

        if state is None:
            self._track_states[track_id] = _TrackState(
                last_confirmed_point=curr_pt,
                last_confirmed_side=curr_side,
                last_seen_frame=frame_num,
                hit_count=1,
            )
            return None

        prev_pt = state.last_confirmed_point
        prev_side = state.last_confirmed_side
        state.last_confirmed_point = curr_pt
        state.last_confirmed_side = curr_side
        state.last_seen_frame = frame_num
        state.hit_count += 1

        if state.hit_count < self.min_track_hits:
            return None

        if track_id in self._counted_ids:
            return None

        if prev_side * curr_side < 0 and self._intersects_counting_segment(prev_pt, curr_pt):
            direction = (
                self.config.positive_to_negative
                if prev_side > 0 and curr_side < 0
                else self.config.negative_to_positive
            )
            crossing_pt = self._crossing_intersection_point(prev_pt, curr_pt, prev_side, curr_side)
            if self._is_recent_duplicate_crossing(frame_num, crossing_pt, direction):
                self._counted_ids.add(track_id)
                self.suppressed_duplicates += 1
                logger.info(
                    "Suppressed duplicate crossing (possible tracker ID switch): "
                    "track_id=%d prev_center=(%.1f, %.1f) curr_center=(%.1f, %.1f) "
                    "direction=%s frame=%d",
                    track_id,
                    prev_pt[0],
                    prev_pt[1],
                    curr_pt[0],
                    curr_pt[1],
                    direction,
                    frame_num,
                )
                return None

            self._counted_ids.add(track_id)
            self._recent_crossings.append((frame_num, crossing_pt, direction))
            if direction == "IN":
                self.in_count += 1
            else:
                self.out_count += 1

            logger.info(
                "Line crossing: track_id=%d prev_center=(%.1f, %.1f) "
                "curr_center=(%.1f, %.1f) direction=%s frame=%d IN=%d OUT=%d",
                track_id,
                prev_pt[0],
                prev_pt[1],
                curr_pt[0],
                curr_pt[1],
                direction,
                frame_num,
                self.in_count,
                self.out_count,
            )

            return CrossingEvent(
                vehicle_id=track_id,
                vehicle_label=vehicle_label,
                vehicle_color=vehicle_color,
                timestamp=datetime.now(timezone.utc).isoformat(),
                direction=direction,
            )

        return None

    def update_track(
        self,
        vehicle_id: int | None,
        left: float,
        top: float,
        width: float,
        height: float,
        frame_num: int,
        vehicle_label: str,
        vehicle_color: str,
    ) -> CrossingEvent | None:
        """Backward-compatible wrapper converting (left, top, width, height) to xyxy."""
        return self.update_xyxy(
            vehicle_id=vehicle_id,
            bbox_xyxy=(left, top, left + width, top + height),
            frame_num=frame_num,
            vehicle_label=vehicle_label,
            vehicle_color=vehicle_color,
        )

    def prune_stale_tracks(self, current_frame: int) -> None:
        """Remove inactive tracker positions older than max_missing_frames."""
        stale_ids = [
            track_id
            for track_id, state in self._track_states.items()
            if current_frame - state.last_seen_frame > self.max_missing_frames
        ]
        for track_id in stale_ids:
            del self._track_states[track_id]

    def reset_counts(self) -> None:
        """Reset IN/OUT counters to zero while preserving active tracks and counted IDs."""
        self.in_count = 0
        self.out_count = 0
        self.suppressed_duplicates = 0
        self._recent_crossings.clear()
        logger.info(
            "LineCounter counts reset to IN=0 OUT=0 TOTAL=0 (active tracks preserved=%d).",
            len(self._track_states),
        )
