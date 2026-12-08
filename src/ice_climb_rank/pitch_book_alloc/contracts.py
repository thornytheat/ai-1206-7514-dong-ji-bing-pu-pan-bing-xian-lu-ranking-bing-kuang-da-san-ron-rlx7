from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Order lifecycle statuses.
STATUS_PENDING = "PENDING"  # 已受理，等待决策点（候选未齐且未到出发决策时限）
STATUS_CONFIRMED = "CONFIRMED"  # 已确认，占用冰段
STATUS_WAITLISTED = "WAITLISTED"  # 已决策但未排上，排队等释放
STATUS_CANCEL_PENDING = "CANCEL_PENDING"  # 取消未落账，原单照常占用冰段
STATUS_CANCELLED = "CANCELLED"  # 取消已落账，冰段已释放
STATUS_EXPIRED = "EXPIRED"  # 超过出发时限仍未定到冰段

ACTIVE_OCCUPANCY_STATUSES = (STATUS_CONFIRMED, STATUS_CANCEL_PENDING)
OPEN_ORDER_STATUSES = (STATUS_PENDING, STATUS_WAITLISTED)

# Allocation trigger reason codes recorded on confirmation events.
TRIGGER_FAST_PATH = "FAST_PATH"  # 无稀缺冲突，提交即确认
TRIGGER_COHORT_COMPLETE = "COHORT_COMPLETE"  # 同批候选齐后统一定分配
TRIGGER_DEADLINE_DUE = "DEADLINE_DUE"  # 临近出发时限，立即定分配
TRIGGER_WAITLIST_PROMOTION = "WAITLIST_PROMOTION"  # 取消落账后候补接上


class PitchBookAllocError(ValueError):
    """Base error for pitch booking allocation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class InvalidBookingRequestError(PitchBookAllocError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message)


class BookingNotFoundError(PitchBookAllocError):
    def __init__(self, lookup: str) -> None:
        super().__init__("ORDER_NOT_FOUND", f"No booking order matches: {lookup}")


class IdempotencyMismatchError(PitchBookAllocError):
    def __init__(self, request_id: str) -> None:
        super().__init__(
            "IDEMPOTENCY_PAYLOAD_MISMATCH",
            f"request_id {request_id!r} was already submitted with a different payload",
        )
        self.request_id = request_id


class CancelStateError(PitchBookAllocError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message)


@dataclass(frozen=True)
class BookAllocPolicy:
    """Tunables deciding WHEN an allocation is finalized."""

    decision_lead_minutes: float = 45.0  # 出发前至少提前这么久必须出结果
    default_slot_duration_minutes: float = 120.0  # 由 climb_time 推导时段时的默认时长


@dataclass(frozen=True)
class BookingApplication:
    request_id: str  # 幂等键：同一申请重试携带同一 request_id
    team_id: str
    candidates: tuple[str, ...]  # 融冰重排后的合格冰段，按偏好降序
    slot_start_utc: str
    slot_end_utc: str
    depart_by_utc: str  # 出发时限：最晚必须拿到确定排单的时刻
    cohort_id: str | None = None  # 同批决策组；声明后等候选齐了再统一定
    cohort_expected: int | None = None  # 该批预期申请数，达到即触发统一定分配
    submitted_at_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "team_id": self.team_id,
            "candidates": list(self.candidates),
            "slot_start_utc": self.slot_start_utc,
            "slot_end_utc": self.slot_end_utc,
            "depart_by_utc": self.depart_by_utc,
            "cohort_id": self.cohort_id,
            "cohort_expected": self.cohort_expected,
            "submitted_at_utc": self.submitted_at_utc,
        }


@dataclass(frozen=True)
class BookingEvent:
    event_type: str
    detail: dict[str, Any]
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "detail": dict(self.detail),
            "created_at_utc": self.created_at_utc,
        }


@dataclass(frozen=True)
class BookingOrder:
    order_id: str
    request_id: str
    team_id: str
    confirmation_no: str
    status: str
    candidates: tuple[str, ...]
    assigned_pitch_id: str | None
    slot_start_utc: str
    slot_end_utc: str
    depart_by_utc: str
    decision_due_utc: str
    cohort_id: str | None
    cohort_expected: int | None
    submitted_at_utc: str
    decided_at_utc: str | None
    updated_at_utc: str
    events: tuple[BookingEvent, ...] = field(default_factory=tuple)

    def to_dict(self, include_events: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "order_id": self.order_id,
            "request_id": self.request_id,
            "team_id": self.team_id,
            "confirmation_no": self.confirmation_no,
            "status": self.status,
            "candidates": list(self.candidates),
            "assigned_pitch_id": self.assigned_pitch_id,
            "slot_start_utc": self.slot_start_utc,
            "slot_end_utc": self.slot_end_utc,
            "depart_by_utc": self.depart_by_utc,
            "decision_due_utc": self.decision_due_utc,
            "cohort_id": self.cohort_id,
            "cohort_expected": self.cohort_expected,
            "submitted_at_utc": self.submitted_at_utc,
            "decided_at_utc": self.decided_at_utc,
            "updated_at_utc": self.updated_at_utc,
        }
        if include_events:
            payload["events"] = [e.to_dict() for e in self.events]
        return payload


@dataclass(frozen=True)
class BookingSweepReport:
    now_utc: str
    confirmed: tuple[str, ...]
    waitlisted: tuple[str, ...]
    expired: tuple[str, ...]
    promoted: tuple[str, ...]
    still_pending: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "now_utc": self.now_utc,
            "confirmed": list(self.confirmed),
            "waitlisted": list(self.waitlisted),
            "expired": list(self.expired),
            "promoted": list(self.promoted),
            "still_pending": list(self.still_pending),
        }
