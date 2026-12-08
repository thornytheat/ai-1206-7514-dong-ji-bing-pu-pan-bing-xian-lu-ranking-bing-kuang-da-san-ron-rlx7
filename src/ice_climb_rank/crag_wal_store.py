from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class WalStoreStatus:
    db_path: str
    degraded: bool
    fallback_reason: str | None
    journal_mode: str


class CragWalStore:
    """Thread-safe SQLite WAL store for crag policies and ranking journal entries."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._requested_path = str(db_path) if db_path is not None else ":memory:"
        self._degraded = False
        self._fallback_reason: str | None = None
        self._journal_mode = "memory"
        self._conn = self._open_connection(self._requested_path)
        self._init_schema()

    def _open_connection(self, requested: str) -> sqlite3.Connection:
        if requested == ":memory:":
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            self._journal_mode = "memory"
            return conn
        target = Path(requested)
        try:
            if target.exists() and target.is_dir():
                raise IsADirectoryError(f"DB path points to directory: {target}")
            for ancestor in target.parents:
                if ancestor.exists() and not ancestor.is_dir():
                    raise NotADirectoryError(f"Parent path blocked by regular file: {ancestor}")
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), check_same_thread=False, timeout=5.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            self._journal_mode = str(row[0]).lower() if row else "wal"
            return conn
        except (OSError, sqlite3.Error) as exc:
            self._degraded = True
            self._fallback_reason = f"DB_PATH_UNWRITABLE: {type(exc).__name__}"
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            self._journal_mode = "memory"
            return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS crag_policy_versions (
                    version INTEGER PRIMARY KEY,
                    policy_name TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    published_by TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS crag_active_state (
                    slot_id INTEGER PRIMARY KEY CHECK (slot_id = 1),
                    active_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS crag_invalidation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    targets_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS icefall_journal_entries (
                    seq_no INTEGER PRIMARY KEY,
                    entry_id TEXT NOT NULL UNIQUE,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ice_booking_orders (
                    order_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL UNIQUE,
                    team_id TEXT NOT NULL,
                    confirmation_no TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    cohort_id TEXT,
                    cohort_expected INTEGER,
                    slot_start_utc TEXT NOT NULL,
                    slot_end_utc TEXT NOT NULL,
                    depart_by_utc TEXT NOT NULL,
                    decision_due_utc TEXT NOT NULL,
                    assigned_pitch_id TEXT,
                    candidates_json TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    submitted_at_utc TEXT NOT NULL,
                    decided_at_utc TEXT,
                    updated_at_utc TEXT NOT NULL,
                    seq_no INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ice_booking_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )

    @property
    def status(self) -> WalStoreStatus:
        return WalStoreStatus(
            db_path=self._requested_path,
            degraded=self._degraded,
            fallback_reason=self._fallback_reason,
            journal_mode=self._journal_mode,
        )

    def run_immediate(self, fn: Any) -> Any:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                result = fn(self._conn)
                self._conn.execute("COMMIT;")
                return result
            except Exception:
                try:
                    self._conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise

    def fetch_one(self, query: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(query, params).fetchone()
            return dict(row) if row is not None else None

    def fetch_all(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def record_invalidation(self, version: int, config_hash: str, targets: list[str], created_at_utc: str) -> None:
        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO crag_invalidation_events (version, config_hash, targets_json, created_at_utc)
                VALUES (?, ?, ?, ?)
                """,
                (version, config_hash, json.dumps(targets, ensure_ascii=False), created_at_utc),
            )

        self.run_immediate(_write)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
