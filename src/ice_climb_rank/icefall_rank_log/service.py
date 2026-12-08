from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..crag_wal_store import CragWalStore
from .contracts import (
    ChainVerificationReport,
    GENESIS_HASH,
    JournalExportResult,
    RankJournalEntry,
)


def compute_entry_hash(
    seq_no: int,
    entry_id: str,
    prev_hash: str,
    config_hash: str,
    policy_version: int,
    payload: dict[str, Any],
    created_at_utc: str,
) -> str:
    canonical = json.dumps(
        {
            "seq_no": seq_no,
            "entry_id": entry_id,
            "prev_hash": prev_hash,
            "config_hash": config_hash,
            "policy_version": policy_version,
            "payload": payload,
            "created_at_utc": created_at_utc,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IcefallRankLogService:
    """Tamper-evident SHA-256 hash-chained ranking journal with atomic JSON export."""

    def __init__(
        self,
        store: CragWalStore | None = None,
        config_hash: str = "default-policy-v1",
    ) -> None:
        self._store = store or CragWalStore(":memory:")
        self._config_hash = config_hash
        self._query_cache: dict[str, list[RankJournalEntry]] = {}
        self._invalidation_count = 0

    @property
    def config_hash(self) -> str:
        return self._config_hash

    def invalidate_cache(self, new_config_hash: str) -> int:
        cleared = len(self._query_cache)
        self._query_cache.clear()
        self._config_hash = new_config_hash
        self._invalidation_count += 1
        return cleared

    def cache_stats(self) -> dict[str, Any]:
        return {
            "config_hash": self._config_hash,
            "entries": len(self._query_cache),
            "invalidation_count": self._invalidation_count,
        }

    def append_decision(
        self,
        guide_id: str,
        policy_version: int,
        config_hash: str,
        top_pitch_ids: list[str],
        excluded_pitch_ids: list[str],
        metadata: dict[str, Any] | None = None,
    ) -> RankJournalEntry:
        created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        payload: dict[str, Any] = {
            "guide_id": guide_id,
            "top_pitch_ids": list(top_pitch_ids),
            "excluded_pitch_ids": list(excluded_pitch_ids),
            "metadata": metadata or {},
        }

        def _insert(conn: sqlite3.Connection) -> RankJournalEntry:
            last = conn.execute(
                "SELECT seq_no, entry_hash FROM icefall_journal_entries ORDER BY seq_no DESC LIMIT 1"
            ).fetchone()
            seq_no = (int(last["seq_no"]) + 1) if last is not None else 1
            prev_hash = str(last["entry_hash"]) if last is not None else GENESIS_HASH
            entry_id = f"IRL-{seq_no:06d}"
            entry_hash = compute_entry_hash(
                seq_no=seq_no,
                entry_id=entry_id,
                prev_hash=prev_hash,
                config_hash=config_hash,
                policy_version=int(policy_version),
                payload=payload,
                created_at_utc=created_at,
            )
            conn.execute(
                """
                INSERT INTO icefall_journal_entries (
                    seq_no, entry_id, prev_hash, entry_hash,
                    config_hash, policy_version, payload_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seq_no,
                    entry_id,
                    prev_hash,
                    entry_hash,
                    config_hash,
                    int(policy_version),
                    json.dumps(payload, sort_keys=True, ensure_ascii=False),
                    created_at,
                ),
            )
            return RankJournalEntry(
                seq_no=seq_no,
                entry_id=entry_id,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
                config_hash=config_hash,
                policy_version=int(policy_version),
                payload=payload,
                created_at_utc=created_at,
            )

        entry = self._store.run_immediate(_insert)
        self._query_cache.clear()
        return entry

    def list_entries(self, limit: int = 100, config_hash_filter: str | None = None) -> list[RankJournalEntry]:
        cache_key = f"{self._config_hash}:{limit}:{config_hash_filter or '*'}"
        if cache_key in self._query_cache:
            return list(self._query_cache[cache_key])
        if config_hash_filter:
            rows = self._store.fetch_all(
                """
                SELECT seq_no, entry_id, prev_hash, entry_hash, config_hash,
                       policy_version, payload_json, created_at_utc
                FROM icefall_journal_entries
                WHERE config_hash = ?
                ORDER BY seq_no ASC
                LIMIT ?
                """,
                (config_hash_filter, int(limit)),
            )
        else:
            rows = self._store.fetch_all(
                """
                SELECT seq_no, entry_id, prev_hash, entry_hash, config_hash,
                       policy_version, payload_json, created_at_utc
                FROM icefall_journal_entries
                ORDER BY seq_no ASC
                LIMIT ?
                """,
                (int(limit),),
            )
        entries = [
            RankJournalEntry(
                seq_no=int(r["seq_no"]),
                entry_id=str(r["entry_id"]),
                prev_hash=str(r["prev_hash"]),
                entry_hash=str(r["entry_hash"]),
                config_hash=str(r["config_hash"]),
                policy_version=int(r["policy_version"]),
                payload=json.loads(str(r["payload_json"])),
                created_at_utc=str(r["created_at_utc"]),
            )
            for r in rows
        ]
        self._query_cache[cache_key] = entries
        return list(entries)

    def verify_chain(self) -> ChainVerificationReport:
        rows = self._store.fetch_all(
            """
            SELECT seq_no, entry_id, prev_hash, entry_hash, config_hash,
                   policy_version, payload_json, created_at_utc
            FROM icefall_journal_entries
            ORDER BY seq_no ASC
            """
        )
        if not rows:
            return ChainVerificationReport(
                valid=True,
                total_entries=0,
                broken_seq=None,
                reason_code="EMPTY_CHAIN",
                head_hash=GENESIS_HASH,
            )

        expected_prev = GENESIS_HASH
        for expected_seq, row in enumerate(rows, start=1):
            seq_no = int(row["seq_no"])
            if seq_no != expected_seq or str(row["prev_hash"]) != expected_prev:
                return ChainVerificationReport(
                    valid=False,
                    total_entries=len(rows),
                    broken_seq=seq_no,
                    reason_code="JOURNAL_CHAIN_BROKEN",
                    head_hash=expected_prev,
                )
            payload = json.loads(str(row["payload_json"]))
            recomputed = compute_entry_hash(
                seq_no=seq_no,
                entry_id=str(row["entry_id"]),
                prev_hash=str(row["prev_hash"]),
                config_hash=str(row["config_hash"]),
                policy_version=int(row["policy_version"]),
                payload=payload,
                created_at_utc=str(row["created_at_utc"]),
            )
            if recomputed != str(row["entry_hash"]):
                return ChainVerificationReport(
                    valid=False,
                    total_entries=len(rows),
                    broken_seq=seq_no,
                    reason_code="JOURNAL_PAYLOAD_TAMPERED",
                    head_hash=expected_prev,
                )
            expected_prev = str(row["entry_hash"])

        return ChainVerificationReport(
            valid=True,
            total_entries=len(rows),
            broken_seq=None,
            reason_code="OK",
            head_hash=expected_prev,
        )

    def export_snapshot(self, dest_path: str | Path) -> JournalExportResult:
        target = Path(dest_path)
        entries = self.list_entries(limit=10000)
        report = self.verify_chain()
        snapshot = {
            "config_hash": self._config_hash,
            "verification": report.to_dict(),
            "entries": [e.to_dict() for e in entries],
        }
        encoded = json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"
        try:
            for ancestor in target.parents:
                if ancestor.exists() and not ancestor.is_dir():
                    raise NotADirectoryError(f"Parent path blocked by regular file: {ancestor}")
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".icefall_journal_", suffix=".tmp", dir=str(target.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, target)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
            return JournalExportResult(
                exported=True,
                dest_path=str(target),
                entry_count=len(entries),
                head_hash=report.head_hash,
                degraded=self._store.status.degraded,
            )
        except OSError as exc:
            return JournalExportResult(
                exported=False,
                dest_path=str(target),
                entry_count=len(entries),
                head_hash=report.head_hash,
                degraded=True,
                error_code="EXPORT_PATH_UNWRITABLE",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
