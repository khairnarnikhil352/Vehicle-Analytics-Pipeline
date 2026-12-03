"""Phase 3: Asynchronous PostgreSQL writer for DeepStream vehicle line-crossing events."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any

try:
    from .line_counter import CrossingEvent
except ImportError:
    from line_counter import CrossingEvent

logger = logging.getLogger(__name__)

_STOP_SENTINEL = object()
_INSERT_EVENT_SQL = """
INSERT INTO vehicle_events (vehicle_id, vehicle_label, vehicle_color, timestamp, direction)
VALUES (%s, %s, %s, %s, %s);
"""


def load_dotenv_if_present(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file without overriding existing env vars."""
    if not env_path.is_file():
        return

    with env_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)


@dataclass(frozen=True)
class DatabaseConfig:
    """PostgreSQL connection settings read from environment variables."""

    host: str
    port: int
    dbname: str
    user: str
    password: str

    @classmethod
    def from_env(cls) -> DatabaseConfig:
        """Build and validate DatabaseConfig from environment variables."""
        host = os.environ.get("POSTGRES_HOST", "localhost").strip() or "localhost"
        port_raw = os.environ.get("POSTGRES_PORT", "5432").strip() or "5432"
        dbname = os.environ.get("POSTGRES_DB", "").strip()
        user = os.environ.get("POSTGRES_USER", "").strip()
        password = os.environ.get("POSTGRES_PASSWORD", "").strip()

        missing = [
            name
            for name, val in (
                ("POSTGRES_DB", dbname),
                ("POSTGRES_USER", user),
                ("POSTGRES_PASSWORD", password),
            )
            if not val
        ]
        if missing:
            raise ValueError(
                "Missing required PostgreSQL environment variable(s): "
                f"{', '.join(missing)}. Set them in your shell or .env file (see .env.example)."
            )

        try:
            port = int(port_raw)
        except ValueError as exc:
            raise ValueError(f"POSTGRES_PORT must be an integer, got: {port_raw!r}") from exc

        if not (1 <= port <= 65535):
            raise ValueError(f"POSTGRES_PORT must be between 1 and 65535, got: {port}")

        return cls(host=host, port=port, dbname=dbname, user=user, password=password)

    def connection_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments for psycopg.connect()."""
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.dbname,
            "user": self.user,
            "password": self.password,
            "connect_timeout": 5,
        }


def _import_psycopg():
    """Import psycopg lazily and raise a clear error if not installed."""
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL driver 'psycopg' is not installed. "
            "Install it with: pip install -r computer_vision/requirements.txt"
        ) from exc
    return psycopg


class VehicleEventWriter:
    """Non-blocking background worker that writes CrossingEvent records to PostgreSQL."""

    def __init__(
        self,
        config: DatabaseConfig,
        max_queue_size: int = 1000,
        reconnect_delay_sec: float = 2.0,
    ) -> None:
        self.config = config
        self.reconnect_delay_sec = reconnect_delay_sec
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_queue_size)
        self._conn: Any = None
        self._psycopg: Any = None
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def _connect(self) -> bool:
        """Establish a PostgreSQL connection; return True on success, False on failure."""
        if self._psycopg is None:
            self._psycopg = _import_psycopg()

        try:
            self._conn = self._psycopg.connect(**self.config.connection_kwargs())
            return True
        except Exception as exc:
            logger.error(
                "PostgreSQL connection failed (%s:%s/%s): %s",
                self.config.host,
                self.config.port,
                self.config.dbname,
                exc,
            )
            self._conn = None
            return False

    def _close_connection(self) -> None:
        """Close the active PostgreSQL connection if open."""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception as exc:
                logger.warning("Error closing PostgreSQL connection: %s", exc)
            finally:
                self._conn = None

    def start(self) -> None:
        """Verify driver availability, attempt initial DB connection, and start worker thread."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return

            self._psycopg = _import_psycopg()
            self._stop_event.clear()
            self._connect()

            self._worker = threading.Thread(
                target=self._worker_loop,
                name="pg-vehicle-event-writer",
                daemon=True,
            )
            self._worker.start()

    def enqueue(self, event: CrossingEvent) -> bool:
        """Queue a line-crossing event without blocking the DeepStream pad probe."""
        if self._stop_event.is_set():
            logger.warning(
                "Cannot enqueue crossing event for vehicle_id=%s: writer is stopped.",
                event.vehicle_id,
            )
            return False

        try:
            self._queue.put_nowait(event)
            return True
        except queue.Full:
            logger.error(
                "Database event queue is full; dropping crossing event for vehicle_id=%s.",
                event.vehicle_id,
            )
            return False

    def _write_event(self, event: CrossingEvent) -> bool:
        """Insert a single CrossingEvent into vehicle_events, reconnecting once if needed."""
        for attempt in range(2):
            if self._conn is None or getattr(self._conn, "closed", False):
                if not self._connect():
                    if attempt == 0 and not self._stop_event.is_set():
                        time.sleep(self.reconnect_delay_sec)
                    continue

            try:
                with self._conn.cursor() as cur:
                    cur.execute(
                        _INSERT_EVENT_SQL,
                        (
                            int(event.vehicle_id),
                            str(event.vehicle_label),
                            str(event.vehicle_color),
                            event.timestamp,
                            str(event.direction),
                        ),
                    )
                self._conn.commit()
                return True
            except Exception as exc:
                logger.error(
                    "Failed to insert crossing event (vehicle_id=%s, attempt=%d): %s",
                    event.vehicle_id,
                    attempt + 1,
                    exc,
                )
                try:
                    if self._conn is not None and not getattr(self._conn, "closed", False):
                        self._conn.rollback()
                except Exception:
                    pass
                self._close_connection()
                if attempt == 0 and not self._stop_event.is_set():
                    time.sleep(self.reconnect_delay_sec)

        return False

    def _worker_loop(self) -> None:
        """Drain queued crossing events and write them to PostgreSQL until stopped."""
        while True:
            item = self._queue.get()
            try:
                if item is _STOP_SENTINEL:
                    break
                if isinstance(item, CrossingEvent):
                    self._write_event(item)
            finally:
                self._queue.task_done()

        self._close_connection()

    def close(self, timeout: float = 5.0) -> None:
        """Flush queued crossing events, stop the background worker, and close DB connection."""
        with self._lock:
            self._stop_event.set()
            worker = self._worker
            if worker is None:
                self._close_connection()
                return

            try:
                self._queue.put(_STOP_SENTINEL, timeout=1.0)
            except queue.Full:
                logger.warning("Timed out pushing stop sentinel to database writer queue.")

            worker.join(timeout=timeout)
            if worker.is_alive():
                logger.warning("Database writer thread did not finish within %.1fs.", timeout)
            self._worker = None
            self._close_connection()


def check_database_setup(env_path: Path) -> int:
    """Verify PostgreSQL connectivity and confirm the vehicle_events table exists."""
    load_dotenv_if_present(env_path)
    try:
        config = DatabaseConfig.from_env()
        psycopg = _import_psycopg()
    except (ValueError, RuntimeError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1

    try:
        with psycopg.connect(**config.connection_kwargs()) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('public.vehicle_events');")
                table_name = cur.fetchone()[0]
                if table_name is None:
                    sys.stderr.write(
                        "Connected to PostgreSQL, but table 'vehicle_events' does not exist. "
                        "Apply database/schema.sql first.\n"
                    )
                    return 1
                cur.execute("SELECT COUNT(*) FROM vehicle_events;")
                total = cur.fetchone()[0]
        print(
            f"PostgreSQL connection OK ({config.host}:{config.port}/{config.dbname}). "
            f"Table 'vehicle_events' exists with {total} row(s)."
        )
        return 0
    except Exception as exc:
        sys.stderr.write(
            f"PostgreSQL connection failed ({config.host}:{config.port}/{config.dbname}): {exc}\n"
        )
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify PostgreSQL configuration and vehicle_events table for Phase 3."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify PostgreSQL connection and check that vehicle_events exists.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(__file__).resolve().parent.parent / ".env",
        help="Path to .env file (default: project root .env)",
    )
    args = parser.parse_args()

    if args.check:
        return check_database_setup(args.env_file)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
