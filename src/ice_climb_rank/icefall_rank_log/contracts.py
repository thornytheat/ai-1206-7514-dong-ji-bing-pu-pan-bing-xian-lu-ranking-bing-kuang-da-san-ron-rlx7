from __future__ import annotations

from dataclasses import dataclass
from typing import Any

GENESIS_HASH: str = "0" * 64


class RankJournalError(RuntimeError):
    """Raised when journal operations fail validation or storage constraints."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class RankJournalEntry:
    seq_no: int
    entry_id: str
    prev_hash: str
    entry_hash: str
    config_hash: str
    policy_version: int
    payload: dict[str, Any]
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_no": self.seq_no,
            "entry_id": self.entry_id,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "payload": self.payload,
            "created_at_utc": self.created_at_utc,
        }


@dataclass(frozen=True)
class ChainVerificationReport:
    valid: bool
    total_entries: int
    broken_seq: int | None
    reason_code: str
    head_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "total_entries": self.total_entries,
            "broken_seq": self.broken_seq,
            "reason_code": self.reason_code,
            "head_hash": self.head_hash,
        }


@dataclass(frozen=True)
class JournalExportResult:
    exported: bool
    dest_path: str
    entry_count: int
    head_hash: str
    degraded: bool
    error_code: str | None = None
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "exported": self.exported,
            "dest_path": self.dest_path,
            "entry_count": self.entry_count,
            "head_hash": self.head_hash,
            "degraded": self.degraded,
            "error_code": self.error_code,
            "error_detail": self.error_detail,
        }
