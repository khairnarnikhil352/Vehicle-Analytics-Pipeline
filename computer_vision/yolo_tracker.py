"""Milestone 1 & 2: Ultralytics YOLO vehicle detection + ByteTrack tracking + color estimation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

try:
    from .line_counter import CrossingEvent, LineConfig, LineCounter
    from .vehicle_color import VehicleColorClassifier
except ImportError:
    from line_counter import CrossingEvent, LineConfig, LineCounter
    from vehicle_color import VehicleColorClassifier

DEFAULT_VEHICLE_CLASSES: tuple[str, ...] = ("car", "motorcycle", "bus", "truck")
DEFAULT_MODEL_NAME = "yolo11n.pt"
_CUSTOM_TRACKER_PATH = Path(__file__).resolve().parent / "configs" / "bytetrack_vehicles.yaml"
DEFAULT_TRACKER_CONFIG = (
    str(_CUSTOM_TRACKER_PATH) if _CUSTOM_TRACKER_PATH.is_file() else "bytetrack.yaml"
)
DEFAULT_IMGSZ = 480

_CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "car": (0, 200, 0),
    "motorcycle": (255, 165, 0),
    "bus": (0, 140, 255),
    "truck": (200, 80, 255),
}


@dataclass(frozen=True)
class TrackedVehicle:
    """Single tracked vehicle detection from YOLO + ByteTrack."""

    track_id: int | None
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    color: str = "Unknown"
    color_confidence: float = 0.0


def resolve_vehicle_class_ids(
    model_names: Mapping[int, str] | Sequence[str],
    target_classes: Iterable[str] = DEFAULT_VEHICLE_CLASSES,
) -> dict[int, str]:
    """Resolve target vehicle class names to integer IDs from the model's actual class map."""
    normalized_targets = {name.strip().lower(): name.strip().lower() for name in target_classes}

    if isinstance(model_names, Mapping):
        items = model_names.items()
    else:
        items = enumerate(model_names)

    resolved: dict[int, str] = {}
    for raw_id, raw_name in items:
        normalized_name = str(raw_name).strip().lower()
        if normalized_name in normalized_targets:
            resolved[int(raw_id)] = normalized_targets[normalized_name]

    if not resolved:
        available = [str(name) for _, name in (model_names.items() if isinstance(model_names, Mapping) else enumerate(model_names))]
        raise ValueError(
            f"None of the target vehicle classes {tuple(target_classes)} were found in model names: {available}"
        )

    return resolved


def _ensure_writable_yolo_config_dir() -> None:
    """Ensure YOLO_CONFIG_DIR points to a writable directory to avoid settings PermissionError."""
    if os.environ.get("YOLO_CONFIG_DIR"):
        return

    appdata = os.environ.get("APPDATA") or str(Path.home())
    default_dir = Path(appdata) / "Ultralytics"
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
        probe = default_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError:
        fallback_dir = Path(tempfile.gettempdir()) / "ultralytics_cfg"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(fallback_dir)


def _import_ultralytics():
    """Import Ultralytics YOLO and ByteTrack solver dependency with clear diagnostics."""
    _ensure_writable_yolo_config_dir()
    try:
        import lap  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "ByteTrack linear assignment solver ('lap' / 'lapx') is not installed. "
            "Install dependencies with: pip install -r computer_vision/requirements.txt"
        ) from exc

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. "
            "Install dependencies with: pip install -r computer_vision/requirements.txt"
        ) from exc

    return YOLO


class YoloByteTrackDetector:
    """Detects and tracks vehicles (car, motorcycle, bus, truck) using YOLO + ByteTrack."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_NAME,
        tracker_config: str = DEFAULT_TRACKER_CONFIG,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = DEFAULT_IMGSZ,
        device: str = "cpu",
        target_classes: tuple[str, ...] = DEFAULT_VEHICLE_CLASSES,
        color_classifier: VehicleColorClassifier | None = None,
    ) -> None:
        YOLO = _import_ultralytics()
        self.model_path = model_path
        self.tracker_config = tracker_config
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device
        self.color_classifier = color_classifier
        self.last_inference_sec = 0.0
        self.total_inference_sec = 0.0
        self.frames_tracked = 0

        self.model = YOLO(model_path)
        self.vehicle_class_map = resolve_vehicle_class_ids(self.model.names, target_classes)
        self.vehicle_class_ids = sorted(self.vehicle_class_map.keys())

    def track_frame(self, frame: np.ndarray) -> list[TrackedVehicle]:
        """Run YOLO detection and ByteTrack on a single BGR video frame."""
        t0 = time.perf_counter()
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            classes=self.vehicle_class_ids,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        elapsed = max(0.0, time.perf_counter() - t0)
        self.last_inference_sec = elapsed
        self.total_inference_sec += elapsed
        self.frames_tracked += 1

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        id_list = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(xyxy_list)

        detections: list[TrackedVehicle] = []
        for bbox, raw_cls, raw_conf, raw_id in zip(xyxy_list, cls_list, conf_list, id_list):
            class_id = int(raw_cls)
            class_name = self.vehicle_class_map.get(class_id)
            if class_name is None:
                continue

            track_id = int(raw_id) if raw_id is not None else None
            bbox_xyxy = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            if self.color_classifier is not None:
                if hasattr(self.color_classifier, "classify_vehicle_with_confidence"):
                    color_est = self.color_classifier.classify_vehicle_with_confidence(
                        frame, bbox_xyxy, track_id=track_id
                    )
                    vehicle_color = color_est.color
                    color_confidence = color_est.confidence
                else:
                    vehicle_color = self.color_classifier.classify_vehicle(
                        frame, bbox_xyxy, track_id=track_id
                    )
                    color_confidence = 0.0
            else:
                vehicle_color = "Unknown"
                color_confidence = 0.0

            detections.append(
                TrackedVehicle(
                    track_id=track_id,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(raw_conf),
                    bbox_xyxy=bbox_xyxy,
                    color=vehicle_color,
                    color_confidence=float(color_confidence),
                )
            )

        return detections


def format_confidence_percentage(score: float) -> str:
    """Format a [0.0, 1.0] confidence score as a percentage string (e.g. '96.4%')."""
    try:
        numeric = float(score)
    except (TypeError, ValueError):
        return "0.0%"
    if not math.isfinite(numeric):
        return "0.0%"
    clamped = max(0.0, min(1.0, numeric))
    return f"{clamped * 100.0:.1f}%"


def format_vehicle_label_lines(det: TrackedVehicle) -> tuple[str, str]:
    """Build compact multi-line label text showing ID, class, detection %, and color + heuristic %."""
    id_label = f"ID:{det.track_id}" if det.track_id is not None else "ID:?"
    class_label = det.class_name.strip().capitalize() if det.class_name else "Vehicle"
    det_pct = format_confidence_percentage(det.confidence)
    color_pct = format_confidence_percentage(det.color_confidence)
    return (
        f"{id_label} {class_label} | Detection: {det_pct}",
        f"Color: {det.color} ({color_pct} est.)",
    )


def _rect_intersection_area(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> int:
    """Return intersection area in pixels between two (x1, y1, x2, y2) rectangles."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _clamp_label_rect(
    x: int, y: int, label_w: int, label_h: int, frame_w: int, frame_h: int
) -> tuple[int, int, int, int]:
    """Clamp a label rectangle of size (label_w, label_h) inside the frame bounds."""
    max_x = max(0, frame_w - label_w)
    max_y = max(0, frame_h - label_h)
    cx = max(0, min(max_x, x))
    cy = max(0, min(max_y, y))
    return (cx, cy, min(frame_w, cx + label_w), min(frame_h, cy + label_h))


def _choose_label_rect(
    bbox: tuple[int, int, int, int],
    label_w: int,
    label_h: int,
    frame_w: int,
    frame_h: int,
    occupied_rects: Sequence[tuple[int, int, int, int]],
    other_vehicle_rects: Sequence[tuple[int, int, int, int]],
    gap: int,
) -> tuple[int, int, int, int]:
    """Select a label rectangle near bbox minimizing overlap with other labels and boxes."""
    x1, y1, x2, y2 = bbox
    ideal_x = max(0, min(max(0, frame_w - label_w), x1))
    ideal_y = max(0, min(max(0, frame_h - label_h), y1 - label_h - gap))

    candidates: list[tuple[int, int]] = [
        (x1, y1 - label_h - gap),
        (x2 - label_w, y1 - label_h - gap),
        (x1, y2 + gap),
        (x2 - label_w, y2 + gap),
        (x2 + gap, y1),
        (x1 - label_w - gap, y1),
        (x1 + gap, y1 + gap),
        (x1 + gap, y2 - label_h - gap),
    ]

    step_y = label_h + gap
    step_x = max(24, label_w // 2)
    for k in (1, 2, 3):
        candidates.append((x1, y1 - gap - (k + 1) * step_y))
        candidates.append((x1, y2 + gap + k * step_y))
        candidates.append((x1 + k * step_x, y1 - label_h - gap))
        candidates.append((x1 - k * step_x, y1 - label_h - gap))
        candidates.append((x1 + k * step_x, y2 + gap))
        candidates.append((x1 - k * step_x, y2 + gap))

    best_rect = _clamp_label_rect(ideal_x, ideal_y, label_w, label_h, frame_w, frame_h)
    best_score: tuple[int, float] | None = None
    seen_rects: set[tuple[int, int, int, int]] = set()

    def _evaluate(candidates_iter: Iterable[tuple[int, int]]) -> None:
        nonlocal best_rect, best_score
        for cx, cy in candidates_iter:
            rect = _clamp_label_rect(cx, cy, label_w, label_h, frame_w, frame_h)
            if rect in seen_rects:
                continue
            seen_rects.add(rect)

            label_overlap = sum(_rect_intersection_area(rect, occ) for occ in occupied_rects)
            vehicle_overlap = sum(_rect_intersection_area(rect, vbox) for vbox in other_vehicle_rects)
            dist = math.hypot(rect[0] - ideal_x, rect[1] - ideal_y)
            score = (label_overlap, dist + 0.03 * vehicle_overlap)

            if best_score is None or score < best_score:
                best_score = score
                best_rect = rect
                if label_overlap == 0 and vehicle_overlap == 0 and dist == 0.0:
                    return

    _evaluate(candidates)

    # If all immediate candidates overlap another label in a dense scene, scan a wider grid.
    if best_score is not None and best_score[0] > 0:
        grid_candidates: list[tuple[int, int]] = []
        grid_step_x = max(20, label_w // 2)
        grid_step_y = max(14, label_h + gap)
        for dy in range(-5, 6):
            for dx in range(-4, 5):
                if dx == 0 and dy == 0:
                    continue
                grid_candidates.append((ideal_x + dx * grid_step_x, ideal_y + dy * grid_step_y))
        grid_candidates.sort(key=lambda pt: math.hypot(pt[0] - ideal_x, pt[1] - ideal_y))
        _evaluate(grid_candidates)

    return best_rect


def _compute_overlay_layout(frame_shape: Sequence[int]) -> tuple[float, float, int, int, int]:
    """Compute responsive scale, font_scale, text_thickness, pad, and margin for overlays."""
    height, width = int(frame_shape[0]), int(frame_shape[1])
    scale_factor = max(width, height) / 1280.0
    font_scale = round(max(0.48, min(1.0, 0.80 * scale_factor)), 2)
    text_thickness = max(1, int(round(1.8 * scale_factor)))
    pad = max(6, int(round(8 * scale_factor)))
    margin = max(10, int(round(16 * scale_factor)))
    return scale_factor, font_scale, text_thickness, pad, margin


def get_line_overlay_rect(
    frame_shape: Sequence[int],
    in_count: int,
    out_count: int,
) -> tuple[int, int, int, int]:
    """Return the bounding rectangle (x1, y1, x2, y2) occupied by the IN/OUT/TOTAL HUD."""
    height, width = int(frame_shape[0]), int(frame_shape[1])
    _, font_scale, text_thickness, pad, margin = _compute_overlay_layout(frame_shape)
    summary_text = f"IN: {in_count}  OUT: {out_count}  TOTAL: {in_count + out_count}"
    (text_w, text_h), baseline = cv2.getTextSize(
        summary_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
    )
    box_x2 = min(width, margin + text_w + 2 * pad)
    box_y2 = min(height, margin + text_h + baseline + 2 * pad)
    return (margin, margin, box_x2, box_y2)


def draw_tracked_vehicles(
    frame: np.ndarray,
    detections: Sequence[TrackedVehicle],
    reserved_rects: Sequence[tuple[int, int, int, int]] = (),
) -> np.ndarray:
    """Draw bounding boxes and non-overlapping multi-line labels onto a frame."""
    annotated = frame.copy()
    if not detections:
        return annotated

    height, width = annotated.shape[:2]
    scale_factor = max(width, height) / 1280.0
    box_thickness = max(2, int(round(2 * scale_factor)))
    font_scale = round(max(0.32, min(0.80, 0.54 * scale_factor)), 2)
    text_thickness = max(1, int(round(1.2 * scale_factor)))
    pad = max(3, int(round(4 * scale_factor)))
    line_gap = max(2, int(round(3 * scale_factor)))
    box_gap = max(3, int(round(4 * scale_factor)))
    accent_w = max(2, int(round(3 * scale_factor)))

    clamped_boxes: list[tuple[int, int, int, int]] = []
    for det in detections:
        x1, y1, x2, y2 = (int(round(coord)) for coord in det.bbox_xyxy)
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(x1 + 1, min(width, x2))
        y2 = max(y1 + 1, min(height, y2))
        clamped_boxes.append((x1, y1, x2, y2))

    # Draw bounding boxes first so label cards always sit cleanly above box borders.
    for det, (x1, y1, x2, y2) in zip(detections, clamped_boxes):
        color = _CLASS_COLORS_BGR.get(det.class_name, (0, 255, 255))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness)

    # Sort deterministically by (top, left, track_id) for stable label placement.
    order = sorted(
        range(len(detections)),
        key=lambda idx: (
            clamped_boxes[idx][1],
            clamped_boxes[idx][0],
            detections[idx].track_id if detections[idx].track_id is not None else -1,
        ),
    )

    occupied_rects: list[tuple[int, int, int, int]] = list(reserved_rects)

    for idx in order:
        det = detections[idx]
        bbox = clamped_boxes[idx]
        x1, y1, x2, y2 = bbox
        color = _CLASS_COLORS_BGR.get(det.class_name, (0, 255, 255))
        lines = format_vehicle_label_lines(det)

        line_metrics = [
            cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
            for line in lines
        ]
        max_text_w = max(size[0][0] for size in line_metrics)
        line_heights = [size[0][1] + size[1] for size in line_metrics]

        label_w = min(width, accent_w + max_text_w + 2 * pad)
        label_h = min(height, sum(line_heights) + line_gap * (len(lines) - 1) + 2 * pad)

        other_boxes = [clamped_boxes[j] for j in range(len(clamped_boxes)) if j != idx]
        lx1, ly1, lx2, ly2 = _choose_label_rect(
            bbox=bbox,
            label_w=label_w,
            label_h=label_h,
            frame_w=width,
            frame_h=height,
            occupied_rects=occupied_rects,
            other_vehicle_rects=other_boxes,
            gap=box_gap,
        )
        occupied_rects.append((lx1, ly1, lx2, ly2))

        # Draw subtle connector line if the label had to be shifted far from its vehicle box.
        label_cx = (lx1 + lx2) // 2
        label_cy = (ly1 + ly2) // 2
        box_cx = (x1 + x2) // 2
        box_cy = y1
        if math.hypot(label_cx - box_cx, label_cy - box_cy) > label_h + 24:
            cv2.line(annotated, (label_cx, ly2 if ly2 < y1 else ly1), (box_cx, box_cy), color, 1, cv2.LINE_AA)

        # Translucent dark card with a class-colored left accent stripe for high contrast.
        roi = annotated[ly1:ly2, lx1:lx2]
        if roi.size > 0:
            dark_bg = np.full_like(roi, (18, 18, 22))
            cv2.addWeighted(dark_bg, 0.78, roi, 0.22, 0.0, dst=roi)
        cv2.rectangle(annotated, (lx1, ly1), (lx2 - 1, ly2 - 1), color, 1)
        cv2.rectangle(
            annotated,
            (lx1, ly1),
            (min(lx2, lx1 + accent_w), ly2),
            color,
            cv2.FILLED,
        )

        cursor_y = ly1 + pad
        text_x = lx1 + accent_w + pad
        for line, ((_tw, th), baseline) in zip(lines, line_metrics):
            text_y = min(ly2 - baseline - 1, cursor_y + th)
            cv2.putText(
                annotated,
                line,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                text_thickness,
                cv2.LINE_AA,
            )
            cursor_y += th + baseline + line_gap

    return annotated


def draw_line_overlay(
    frame: np.ndarray,
    line_config: LineConfig,
    in_count: int,
    out_count: int,
) -> np.ndarray:
    """Draw the configured counting line and live IN/OUT totals onto a frame."""
    scale_factor, font_scale, text_thickness, pad, margin = _compute_overlay_layout(frame.shape)
    line_thickness = max(2, int(round(2.5 * scale_factor)))

    p1 = (int(round(line_config.x1)), int(round(line_config.y1)))
    p2 = (int(round(line_config.x2)), int(round(line_config.y2)))

    cv2.line(frame, p1, p2, (0, 60, 255), line_thickness)
    cv2.circle(frame, p1, max(4, line_thickness + 2), (0, 255, 255), cv2.FILLED)
    cv2.circle(frame, p2, max(4, line_thickness + 2), (0, 255, 255), cv2.FILLED)

    summary_text = f"IN: {in_count}  OUT: {out_count}  TOTAL: {in_count + out_count}"
    (_text_w, _text_h), baseline = cv2.getTextSize(
        summary_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
    )
    box_x1, box_y1, box_x2, box_y2 = get_line_overlay_rect(frame.shape, in_count, out_count)

    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), (20, 20, 20), cv2.FILLED)
    cv2.putText(
        frame,
        summary_text,
        (box_x1 + pad, box_y2 - baseline - pad),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA,
    )

    return frame


def process_analytics_frame(
    frame: np.ndarray,
    detector: YoloByteTrackDetector,
    line_counter: LineCounter,
    frame_num: int,
    seen_track_ids: set[int] | None = None,
) -> tuple[np.ndarray, list[TrackedVehicle], list[CrossingEvent]]:
    """Run tracking, color estimation, line counting, and overlay rendering for one frame."""
    detections = detector.track_frame(frame)
    events: list[CrossingEvent] = []

    for det in detections:
        if seen_track_ids is not None and det.track_id is not None:
            seen_track_ids.add(det.track_id)

        event = line_counter.update_xyxy(
            vehicle_id=det.track_id,
            bbox_xyxy=det.bbox_xyxy,
            frame_num=frame_num,
            vehicle_label=det.class_name,
            vehicle_color=det.color,
        )
        if event is not None:
            events.append(event)

    line_counter.prune_stale_tracks(frame_num)

    hud_rect = get_line_overlay_rect(
        frame.shape, line_counter.in_count, line_counter.out_count
    )
    annotated = draw_tracked_vehicles(
        frame,
        detections,
        reserved_rects=(hud_rect,),
    )
    annotated = draw_line_overlay(
        annotated,
        line_counter.config,
        line_counter.in_count,
        line_counter.out_count,
    )
    return annotated, detections, events
