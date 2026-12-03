"""Minimal read-only FastAPI backend for querying public.vehicle_events."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import logging
from pathlib import Path
import sys
import time
from typing import Any, AsyncIterator, Iterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from computer_vision.db_writer import DatabaseConfig, _import_psycopg, load_dotenv_if_present
from computer_vision.live_frame_store import DEFAULT_STALE_AFTER_SEC, LiveFrameStore

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Vehicle Analytics API",
    description="Read-only API serving vehicle line-crossing analytics from PostgreSQL.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@contextmanager
def _db_cursor() -> Iterator[Any]:
    """Open a short-lived read-only PostgreSQL cursor using .env and db_writer config."""
    load_dotenv_if_present(DEFAULT_ENV_FILE)
    try:
        config = DatabaseConfig.from_env()
        psycopg = _import_psycopg()
    except (ValueError, RuntimeError) as exc:
        logger.error("Database configuration/driver error: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Database configuration or driver is unavailable.",
        ) from exc

    try:
        conn = psycopg.connect(**config.connection_kwargs())
    except Exception as exc:
        logger.error("Failed to connect to PostgreSQL (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Unable to connect to PostgreSQL database.",
        ) from exc

    try:
        with conn:
            with conn.cursor() as cur:
                yield cur
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("PostgreSQL query failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Database query failed.",
        ) from exc
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _serialize_timestamp(value: Any) -> str:
    """Convert a database timestamp value into an ISO 8601 string."""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


@app.get("/api/health")
def get_health() -> dict[str, str]:
    """Verify PostgreSQL connectivity with SELECT 1."""
    with _db_cursor() as cur:
        cur.execute("SELECT 1;")
        row = cur.fetchone()
    if not row or row[0] != 1:
        raise HTTPException(status_code=503, detail="Database health check failed.")
    return {"status": "ok", "database": "connected"}


@app.get("/api/summary")
def get_summary() -> dict[str, Any]:
    """Return IN, OUT, total counts, and class/color breakdowns since the most recent reset."""
    store = _get_live_frame_store()
    reset_since = store.read_reset_since()
    where_clause = "WHERE timestamp >= %s" if reset_since else ""
    params: tuple[Any, ...] = (reset_since,) if reset_since else ()

    with _db_cursor() as cur:
        cur.execute(
            f"""
            SELECT
                COUNT(*) FILTER (WHERE direction = 'IN') AS in_count,
                COUNT(*) FILTER (WHERE direction = 'OUT') AS out_count,
                COUNT(*) AS total_count
            FROM public.vehicle_events
            {where_clause};
            """,
            params,
        )
        in_count, out_count, total_count = cur.fetchone()

        cur.execute(
            f"""
            SELECT vehicle_label, COUNT(*)
            FROM public.vehicle_events
            {where_clause}
            GROUP BY vehicle_label
            ORDER BY COUNT(*) DESC, vehicle_label ASC;
            """,
            params,
        )
        class_rows = cur.fetchall()

        cur.execute(
            f"""
            SELECT vehicle_color, COUNT(*)
            FROM public.vehicle_events
            {where_clause}
            GROUP BY vehicle_color
            ORDER BY COUNT(*) DESC, vehicle_color ASC;
            """,
            params,
        )
        color_rows = cur.fetchall()

    return {
        "in_count": int(in_count or 0),
        "out_count": int(out_count or 0),
        "total_count": int(total_count or 0),
        "by_class": {str(label): int(count) for label, count in class_rows},
        "by_color": {str(color): int(count) for color, count in color_rows},
        "reset_at": reset_since,
    }


@app.get("/api/events")
def get_events(
    limit: int = Query(default=50, ge=1, le=200),
    direction: str | None = Query(default=None),
    color: str | None = Query(default=None),
    label: str | None = Query(default=None),
) -> dict[str, Any]:
    """Return latest vehicle events filtered optionally by direction, color, and label."""
    clauses: list[str] = []
    params: list[Any] = []

    if direction is not None and direction.strip():
        normalized_dir = direction.strip().upper()
        if normalized_dir not in {"IN", "OUT"}:
            raise HTTPException(
                status_code=400,
                detail="Invalid 'direction' filter. Expected 'IN' or 'OUT'.",
            )
        clauses.append("direction = %s")
        params.append(normalized_dir)

    if color is not None and color.strip():
        clauses.append("LOWER(vehicle_color) = LOWER(%s)")
        params.append(color.strip())

    if label is not None and label.strip():
        clauses.append("LOWER(vehicle_label) = LOWER(%s)")
        params.append(label.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT id, vehicle_id, vehicle_label, vehicle_color, timestamp, direction
        FROM public.vehicle_events
        {where_sql}
        ORDER BY timestamp DESC, id DESC
        LIMIT %s;
    """
    params.append(limit)

    with _db_cursor() as cur:
        cur.execute(query, tuple(params))
        rows = cur.fetchall()

    events = [
        {
            "id": int(row_id),
            "vehicle_id": int(vehicle_id),
            "vehicle_label": str(vehicle_label),
            "vehicle_color": str(vehicle_color),
            "timestamp": _serialize_timestamp(ts),
            "direction": str(ev_direction),
        }
        for row_id, vehicle_id, vehicle_label, vehicle_color, ts, ev_direction in rows
    ]
    return {
        "count": len(events),
        "limit": limit,
        "events": events,
    }


def _get_live_frame_store() -> LiveFrameStore:
    """Create a LiveFrameStore bound to the configured shared live frame directory."""
    return LiveFrameStore()


def _format_mjpeg_chunk(jpeg_bytes: bytes) -> bytes:
    """Wrap one JPEG frame into a multipart/x-mixed-replace MJPEG chunk."""
    header = (
        "--frame\r\n"
        "Content-Type: image/jpeg\r\n"
        f"Content-Length: {len(jpeg_bytes)}\r\n\r\n"
    ).encode("ascii")
    return header + jpeg_bytes + b"\r\n"


async def _mjpeg_frame_generator(
    store: LiveFrameStore,
    initial_frame_id: int,
    initial_jpeg: bytes,
    poll_interval_sec: float = 0.03,
    stale_after_sec: float = DEFAULT_STALE_AFTER_SEC,
    max_frames: int | None = None,
) -> AsyncIterator[bytes]:
    """Yield multipart MJPEG chunks as new YOLO-annotated frames arrive."""
    yield _format_mjpeg_chunk(initial_jpeg)
    sent_count = 1
    last_frame_id = initial_frame_id

    if max_frames is not None and sent_count >= max_frames:
        return

    while True:
        await asyncio.sleep(poll_interval_sec)
        status, jpeg_bytes = store.read_latest_frame(stale_after_sec=stale_after_sec)
        if not status.live or jpeg_bytes is None:
            break
        if status.frame_id != last_frame_id:
            last_frame_id = status.frame_id
            yield _format_mjpeg_chunk(jpeg_bytes)
            sent_count += 1
            if max_frames is not None and sent_count >= max_frames:
                break


@app.get("/api/video/status")
def get_video_status() -> dict[str, Any]:
    """Return live YOLO-processed stream status without presenting stale frames as live."""
    store = _get_live_frame_store()
    return store.read_status(stale_after_sec=DEFAULT_STALE_AFTER_SEC).to_dict()


@app.get("/api/video/stream")
async def stream_live_video() -> StreamingResponse:
    """Stream the latest YOLO + ByteTrack annotated frames over multipart MJPEG."""
    store = _get_live_frame_store()
    status, initial_jpeg = store.read_latest_frame(stale_after_sec=DEFAULT_STALE_AFTER_SEC)
    if not status.live or initial_jpeg is None:
        raise HTTPException(
            status_code=503,
            detail="Live YOLO video stream is not active.",
        )

    return StreamingResponse(
        _mjpeg_frame_generator(
            store=store,
            initial_frame_id=status.frame_id,
            initial_jpeg=initial_jpeg,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.post("/api/counters/reset")
async def reset_counters() -> dict[str, Any]:
    """Request the active live analytics process to reset IN/OUT/TOTAL counters to 0."""
    store = _get_live_frame_store()
    status = store.read_status(stale_after_sec=DEFAULT_STALE_AFTER_SEC)
    if not status.live:
        raise HTTPException(
            status_code=409,
            detail="Live analytics is not running; counters cannot be reset while the live session is stopped.",
        )

    request_id = store.request_counter_reset()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        current = store.read_status(stale_after_sec=DEFAULT_STALE_AFTER_SEC)
        if current.last_reset_id == request_id:
            return {
                "status": "reset",
                "message": "Vehicle counters reset to 0.",
                "reset_id": request_id,
                "reset_at": current.reset_at,
                "in_count": 0,
                "out_count": 0,
                "total_count": 0,
            }
        if not current.active:
            raise HTTPException(
                status_code=409,
                detail="Live analytics stopped before completing the counter reset.",
            )
        await asyncio.sleep(0.03)

    raise HTTPException(
        status_code=504,
        detail="Timed out waiting for the live analytics process to acknowledge the counter reset.",
    )
