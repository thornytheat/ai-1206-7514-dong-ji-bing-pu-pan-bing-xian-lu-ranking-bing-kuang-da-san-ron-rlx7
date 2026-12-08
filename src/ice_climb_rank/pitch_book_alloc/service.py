from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

from ..crag_wal_store import CragWalStore
from ..melt_age_rerank.service import to_utc_datetime
from .contracts import (
    ACTIVE_OCCUPANCY_STATUSES,
    OPEN_ORDER_STATUSES,
    STATUS_CANCEL_PENDING,
    STATUS_CANCELLED,
    STATUS_CONFIRMED,
    STATUS_EXPIRED,
    STATUS_PENDING,
    STATUS_WAITLISTED,
    TRIGGER_COHORT_COMPLETE,
    TRIGGER_DEADLINE_DUE,
    TRIGGER_FAST_PATH,
    TRIGGER_WAITLIST_PROMOTION,
    BookAllocPolicy,
    BookingApplication,
    BookingEvent,
    BookingNotFoundError,
    BookingOrder,
    BookingSweepReport,
    CancelStateError,
    IdempotencyMismatchError,
    InvalidBookingRequestError,
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _fmt_utc(dt: datetime) -> str:
    return to_utc_datetime(dt).isoformat().replace("+00:00", "Z")


def _slots_overlap(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    """Half-open [start, end) overlap: adjacent slots never conflict."""
    return a_start < b_end and b_start < a_end


def confirmation_no_for(request_id: str) -> str:
    """Deterministic confirmation number: retries of the same request reproduce it."""
    digest = hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:12].upper()
    return f"ICF-{digest}"


def _canonical_request_hash(app: BookingApplication) -> str:
    payload = {
        "team_id": app.team_id,
        "candidates": list(app.candidates),
        "slot_start_utc": app.slot_start_utc,
        "slot_end_utc": app.slot_end_utc,
        "depart_by_utc": app.depart_by_utc,
        "cohort_id": app.cohort_id,
        "cohort_expected": app.cohort_expected,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PitchBookAllocService:
    """Confirms icefall pitch slots to teams with idempotent, deadline-aware allocation.

    Finalization timing combines each team's melt-rerank candidates, departure
    deadline, and already-confirmed orders:
    - FAST_PATH: confirm at submit when no scarcity conflict is known.
    - COHORT_COMPLETE: declared cohorts wait until all expected applications
      arrive, then a scarcity-ordered matching protects single-candidate teams.
    - DEADLINE_DUE: ``decision_due = depart_by - decision_lead`` forces
      finalization so near-departure teams are never delayed by an
      incomplete cohort.
    """

    def __init__(self, store: CragWalStore, policy: BookAllocPolicy | None = None) -> None:
        self._store = store
        self._policy = policy or BookAllocPolicy()

    @property
    def policy(self) -> BookAllocPolicy:
        return self._policy

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def submit_application(
        self, raw: BookingApplication | dict[str, Any], now_utc: str | datetime | None = None
    ) -> dict[str, Any]:
        """Idempotent submit: same request_id + same payload replays the original order."""
        app = self._normalize_application(raw)
        now = to_utc_datetime(now_utc) if now_utc is not None else _utc_now()

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            existing = conn.execute(
                "SELECT * FROM ice_booking_orders WHERE request_id = ?", (app.request_id,)
            ).fetchone()
            if existing is not None:
                if str(existing["request_hash"]) != _canonical_request_hash(app):
                    raise IdempotencyMismatchError(app.request_id)
                order = self._row_to_order(conn, existing)
                return {
                    "order": order.to_dict(),
                    "idempotent_replay": True,
                    "sweep": None,
                }
            self._insert_order(conn, app, now)
            sweep = self._allocate(conn, now)
            order = self._get_order_conn(conn, "request_id = ?", (app.request_id,))
            return {
                "order": order.to_dict(),
                "idempotent_replay": False,
                "sweep": sweep.to_dict(),
            }

        return self._store.run_immediate(_tx)

    def get_order(
        self,
        *,
        order_id: str | None = None,
        request_id: str | None = None,
        confirmation_no: str | None = None,
    ) -> BookingOrder:
        where, params = self._lookup_clause(order_id=order_id, request_id=request_id, confirmation_no=confirmation_no)
        return self._store.run_immediate(lambda conn: self._get_order_conn(conn, where, params))

    def list_orders(self, status: str | None = None) -> list[BookingOrder]:
        def _tx(conn: sqlite3.Connection) -> list[BookingOrder]:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM ice_booking_orders WHERE status = ? ORDER BY seq_no", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM ice_booking_orders ORDER BY seq_no").fetchall()
            return [self._row_to_order(conn, r) for r in rows]

        return self._store.run_immediate(_tx)

    def request_cancel(
        self,
        *,
        order_id: str | None = None,
        request_id: str | None = None,
        now_utc: str | datetime | None = None,
    ) -> BookingOrder:
        """Two-phase cancel: CONFIRMED -> CANCEL_PENDING keeps occupying the slot
        until settle_cancel commits it to the ledger."""
        now = to_utc_datetime(now_utc) if now_utc is not None else _utc_now()
        where, params = self._lookup_clause(order_id=order_id, request_id=request_id)

        def _tx(conn: sqlite3.Connection) -> BookingOrder:
            row = conn.execute(f"SELECT * FROM ice_booking_orders WHERE {where}", params).fetchone()
            if row is None:
                raise BookingNotFoundError(f"{where} {params!r}")
            status = str(row["status"])
            oid = str(row["order_id"])
            if status == STATUS_CONFIRMED:
                self._transition(conn, row, STATUS_CANCEL_PENDING, now)
                self._record_event(conn, oid, "CANCEL_REQUESTED", {"still_occupying": True}, now)
            elif status in (STATUS_PENDING, STATUS_WAITLISTED):
                # Nothing occupied: cancel settles immediately.
                self._transition(conn, row, STATUS_CANCELLED, now, decided=True)
                self._record_event(conn, oid, "CANCEL_REQUESTED", {"still_occupying": False}, now)
                self._record_event(conn, oid, "CANCEL_SETTLED", {"auto_settled": True}, now)
            # CANCEL_PENDING / CANCELLED / EXPIRED: idempotent no-op, return current state.
            return self._get_order_conn(conn, "order_id = ?", (oid,))

        return self._store.run_immediate(_tx)

    def settle_cancel(
        self,
        *,
        order_id: str | None = None,
        request_id: str | None = None,
        now_utc: str | datetime | None = None,
    ) -> dict[str, Any]:
        """Commit a pending cancellation: frees the slot and promotes waitlist
        inside the same BEGIN IMMEDIATE transaction."""
        now = to_utc_datetime(now_utc) if now_utc is not None else _utc_now()
        where, params = self._lookup_clause(order_id=order_id, request_id=request_id)

        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            row = conn.execute(f"SELECT * FROM ice_booking_orders WHERE {where}", params).fetchone()
            if row is None:
                raise BookingNotFoundError(f"{where} {params!r}")
            status = str(row["status"])
            oid = str(row["order_id"])
            if status == STATUS_CANCELLED:
                return {"order": self._get_order_conn(conn, "order_id = ?", (oid,)).to_dict(), "sweep": None}
            if status != STATUS_CANCEL_PENDING:
                raise CancelStateError(
                    "CANCEL_NOT_REQUESTED",
                    f"Order {oid} is {status}; request_cancel must precede settle",
                )
            freed_pitch = row["assigned_pitch_id"]
            self._transition(conn, row, STATUS_CANCELLED, now)
            self._record_event(
                conn, oid, "CANCEL_SETTLED", {"freed_pitch_id": freed_pitch}, now
            )
            sweep = self._allocate(conn, now)
            return {
                "order": self._get_order_conn(conn, "order_id = ?", (oid,)).to_dict(),
                "sweep": sweep.to_dict(),
            }

        return self._store.run_immediate(_tx)

    def run_sweep(self, now_utc: str | datetime | None = None) -> BookingSweepReport:
        """Run the allocation pass at an explicit time (scheduler/ops entry)."""
        now = to_utc_datetime(now_utc) if now_utc is not None else _utc_now()
        return self._store.run_immediate(lambda conn: self._allocate(conn, now))

    # ------------------------------------------------------------------
    # normalization & lookup
    # ------------------------------------------------------------------
    def _normalize_application(self, raw: BookingApplication | dict[str, Any]) -> BookingApplication:
        if isinstance(raw, BookingApplication):
            app = raw
        elif isinstance(raw, dict):
            app = BookingApplication(
                request_id=str(raw.get("request_id", "") or ""),
                team_id=str(raw.get("team_id", "") or ""),
                candidates=tuple(str(c) for c in (raw.get("candidates") or ())),
                slot_start_utc=str(raw.get("slot_start_utc", "") or ""),
                slot_end_utc=str(raw.get("slot_end_utc", "") or ""),
                depart_by_utc=str(raw.get("depart_by_utc", "") or ""),
                cohort_id=(str(raw["cohort_id"]) if raw.get("cohort_id") else None),
                cohort_expected=(
                    int(raw["cohort_expected"]) if raw.get("cohort_expected") is not None else None
                ),
                submitted_at_utc=(
                    str(raw["submitted_at_utc"]) if raw.get("submitted_at_utc") else None
                ),
            )
        else:
            raise InvalidBookingRequestError("INVALID_BOOKING_REQUEST", "application must be a mapping")

        if not app.request_id.strip():
            raise InvalidBookingRequestError("INVALID_BOOKING_REQUEST", "request_id cannot be empty")
        if not app.team_id.strip():
            raise InvalidBookingRequestError("INVALID_BOOKING_REQUEST", "team_id cannot be empty")

        deduped: list[str] = []
        for cand in app.candidates:
            cid = str(cand).strip()
            if not cid:
                raise InvalidBookingRequestError("INVALID_BOOKING_REQUEST", "candidate pitch_id cannot be empty")
            if cid not in deduped:
                deduped.append(cid)
        if not deduped:
            raise InvalidBookingRequestError(
                "EMPTY_CANDIDATE_LIST", "application needs at least one melt-rerank candidate pitch"
            )

        try:
            slot_start = to_utc_datetime(app.slot_start_utc)
            slot_end = to_utc_datetime(app.slot_end_utc)
            depart_by = to_utc_datetime(app.depart_by_utc)
        except (ValueError, KeyError, TypeError) as exc:
            raise InvalidBookingRequestError(
                "INVALID_SLOT_WINDOW", f"unparseable timestamps: {exc}"
            ) from exc
        if slot_end <= slot_start:
            raise InvalidBookingRequestError(
                "INVALID_SLOT_WINDOW",
                f"slot_end_utc must be after slot_start_utc: {app.slot_start_utc}..{app.slot_end_utc}",
            )
        if app.cohort_expected is not None:
            if app.cohort_id is None:
                raise InvalidBookingRequestError(
                    "INVALID_BOOKING_REQUEST", "cohort_expected requires cohort_id"
                )
            if app.cohort_expected < 1:
                raise InvalidBookingRequestError(
                    "INVALID_BOOKING_REQUEST", "cohort_expected must be >= 1"
                )

        return BookingApplication(
            request_id=app.request_id.strip(),
            team_id=app.team_id.strip(),
            candidates=tuple(deduped),
            slot_start_utc=_fmt_utc(slot_start),
            slot_end_utc=_fmt_utc(slot_end),
            depart_by_utc=_fmt_utc(depart_by),
            cohort_id=app.cohort_id.strip() if app.cohort_id else None,
            cohort_expected=app.cohort_expected,
            submitted_at_utc=app.submitted_at_utc,
        )

    @staticmethod
    def _lookup_clause(
        *,
        order_id: str | None = None,
        request_id: str | None = None,
        confirmation_no: str | None = None,
    ) -> tuple[str, tuple[str, ...]]:
        provided = [
            ("order_id = ?", order_id),
            ("request_id = ?", request_id),
            ("confirmation_no = ?", confirmation_no),
        ]
        active = [(clause, value) for clause, value in provided if value]
        if len(active) != 1:
            raise InvalidBookingRequestError(
                "INVALID_BOOKING_REQUEST",
                "provide exactly one of order_id, request_id, confirmation_no",
            )
        clause, value = active[0]
        return clause, (str(value),)

    # ------------------------------------------------------------------
    # persistence helpers (must run inside store.run_immediate)
    # ------------------------------------------------------------------
    def _insert_order(self, conn: sqlite3.Connection, app: BookingApplication, now: datetime) -> None:
        seq = conn.execute("SELECT COALESCE(MAX(seq_no), 0) + 1 FROM ice_booking_orders").fetchone()[0]
        order_id = f"ORD-{int(seq):06d}"
        submitted = to_utc_datetime(app.submitted_at_utc) if app.submitted_at_utc else now
        decision_due = to_utc_datetime(app.depart_by_utc) - timedelta(
            minutes=self._policy.decision_lead_minutes
        )
        conn.execute(
            """
            INSERT INTO ice_booking_orders (
                order_id, request_id, team_id, confirmation_no, status,
                cohort_id, cohort_expected,
                slot_start_utc, slot_end_utc, depart_by_utc, decision_due_utc,
                assigned_pitch_id, candidates_json, request_hash,
                submitted_at_utc, decided_at_utc, updated_at_utc, seq_no
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id,
                app.request_id,
                app.team_id,
                confirmation_no_for(app.request_id),
                STATUS_PENDING,
                app.cohort_id,
                app.cohort_expected,
                app.slot_start_utc,
                app.slot_end_utc,
                app.depart_by_utc,
                _fmt_utc(decision_due),
                None,
                json.dumps(list(app.candidates), ensure_ascii=False),
                _canonical_request_hash(app),
                _fmt_utc(submitted),
                None,
                _fmt_utc(now),
                int(seq),
            ),
        )
        self._record_event(
            conn,
            order_id,
            "SUBMITTED",
            {
                "team_id": app.team_id,
                "candidates": list(app.candidates),
                "decision_due_utc": _fmt_utc(decision_due),
            },
            now,
        )

    def _transition(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        new_status: str,
        now: datetime,
        *,
        assigned_pitch_id: str | None | object = ...,
        decided: bool = False,
    ) -> None:
        pitch = row["assigned_pitch_id"] if assigned_pitch_id is ... else assigned_pitch_id
        decided_at = _fmt_utc(now) if decided else row["decided_at_utc"]
        conn.execute(
            """
            UPDATE ice_booking_orders
            SET status = ?, assigned_pitch_id = ?, decided_at_utc = ?, updated_at_utc = ?
            WHERE order_id = ?
            """,
            (new_status, pitch, decided_at, _fmt_utc(now), row["order_id"]),
        )

    def _record_event(
        self,
        conn: sqlite3.Connection,
        order_id: str,
        event_type: str,
        detail: dict[str, Any],
        now: datetime,
    ) -> None:
        conn.execute(
            """
            INSERT INTO ice_booking_events (order_id, event_type, detail_json, created_at_utc)
            VALUES (?, ?, ?, ?)
            """,
            (order_id, event_type, json.dumps(detail, ensure_ascii=False), _fmt_utc(now)),
        )

    def _get_order_conn(self, conn: sqlite3.Connection, where: str, params: tuple[Any, ...]) -> BookingOrder:
        row = conn.execute(f"SELECT * FROM ice_booking_orders WHERE {where}", params).fetchone()
        if row is None:
            raise BookingNotFoundError(f"{where} {params!r}")
        return self._row_to_order(conn, row)

    def _row_to_order(self, conn: sqlite3.Connection, row: sqlite3.Row) -> BookingOrder:
        events = conn.execute(
            "SELECT event_type, detail_json, created_at_utc FROM ice_booking_events WHERE order_id = ? ORDER BY event_id",
            (row["order_id"],),
        ).fetchall()
        return BookingOrder(
            order_id=str(row["order_id"]),
            request_id=str(row["request_id"]),
            team_id=str(row["team_id"]),
            confirmation_no=str(row["confirmation_no"]),
            status=str(row["status"]),
            candidates=tuple(json.loads(row["candidates_json"])),
            assigned_pitch_id=row["assigned_pitch_id"],
            slot_start_utc=str(row["slot_start_utc"]),
            slot_end_utc=str(row["slot_end_utc"]),
            depart_by_utc=str(row["depart_by_utc"]),
            decision_due_utc=str(row["decision_due_utc"]),
            cohort_id=row["cohort_id"],
            cohort_expected=row["cohort_expected"],
            submitted_at_utc=str(row["submitted_at_utc"]),
            decided_at_utc=row["decided_at_utc"],
            updated_at_utc=str(row["updated_at_utc"]),
            events=tuple(
                BookingEvent(
                    event_type=str(e["event_type"]),
                    detail=json.loads(e["detail_json"]),
                    created_at_utc=str(e["created_at_utc"]),
                )
                for e in events
            ),
        )

    # ------------------------------------------------------------------
    # allocation core
    # ------------------------------------------------------------------
    def _open_orders(self, conn: sqlite3.Connection, statuses: Iterable[str]) -> list[sqlite3.Row]:
        marks = ",".join("?" for _ in statuses)
        return conn.execute(
            f"SELECT * FROM ice_booking_orders WHERE status IN ({marks}) ORDER BY submitted_at_utc, seq_no",
            tuple(statuses),
        ).fetchall()

    def _occupancy(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        """Confirmed and cancel-pending orders occupy their pitch slot."""
        marks = ",".join("?" for _ in ACTIVE_OCCUPANCY_STATUSES)
        rows = conn.execute(
            f"SELECT order_id, assigned_pitch_id, slot_start_utc, slot_end_utc "
            f"FROM ice_booking_orders WHERE status IN ({marks}) AND assigned_pitch_id IS NOT NULL",
            ACTIVE_OCCUPANCY_STATUSES,
        ).fetchall()
        return [
            {
                "order_id": str(r["order_id"]),
                "pitch_id": str(r["assigned_pitch_id"]),
                "start": to_utc_datetime(r["slot_start_utc"]),
                "end": to_utc_datetime(r["slot_end_utc"]),
            }
            for r in rows
        ]

    def _feasible_candidates(
        self,
        occupancy: Sequence[dict[str, Any]],
        row: sqlite3.Row,
        extra_blocks: Sequence[dict[str, Any]] = (),
    ) -> list[str]:
        start = to_utc_datetime(row["slot_start_utc"])
        end = to_utc_datetime(row["slot_end_utc"])
        feasible: list[str] = []
        for pitch in json.loads(row["candidates_json"]):
            blocked = any(
                occ["pitch_id"] == pitch
                and _slots_overlap(start, end, occ["start"], occ["end"])
                for occ in list(occupancy) + list(extra_blocks)
            )
            if not blocked:
                feasible.append(pitch)
        return feasible

    def _cohort_complete(self, conn: sqlite3.Connection, cohort_id: str) -> bool:
        rows = conn.execute(
            "SELECT cohort_expected FROM ice_booking_orders WHERE cohort_id = ?", (cohort_id,)
        ).fetchall()
        expected = max((int(r["cohort_expected"] or 0) for r in rows), default=0)
        if expected <= 0:
            return False
        return len(rows) >= expected

    def _confirm(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        pitch_id: str,
        trigger: str,
        now: datetime,
        report: dict[str, list[str]],
    ) -> None:
        was_waitlisted = str(row["status"]) == STATUS_WAITLISTED
        self._transition(conn, row, STATUS_CONFIRMED, now, assigned_pitch_id=pitch_id, decided=True)
        self._record_event(
            conn,
            str(row["order_id"]),
            "CONFIRMED",
            {
                "assigned_pitch_id": pitch_id,
                "confirmation_no": str(row["confirmation_no"]),
                "trigger": trigger,
            },
            now,
        )
        report["promoted" if was_waitlisted else "confirmed"].append(str(row["order_id"]))

    def _waitlist(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        now: datetime,
        report: dict[str, list[str]],
    ) -> None:
        self._transition(conn, row, STATUS_WAITLISTED, now, decided=True)
        self._record_event(
            conn,
            str(row["order_id"]),
            "WAITLISTED",
            {"reason": "no feasible candidate slot at decision point"},
            now,
        )
        report["waitlisted"].append(str(row["order_id"]))

    def _allocate(self, conn: sqlite3.Connection, now: datetime) -> BookingSweepReport:
        report: dict[str, list[str]] = {
            "confirmed": [],
            "waitlisted": [],
            "expired": [],
            "promoted": [],
        }

        # 1. Expire open orders whose departure deadline has passed.
        for row in self._open_orders(conn, OPEN_ORDER_STATUSES):
            if to_utc_datetime(row["depart_by_utc"]) < now:
                self._transition(conn, row, STATUS_EXPIRED, now, decided=True)
                self._record_event(
                    conn, str(row["order_id"]), "EXPIRED", {"reason": "depart_by passed without slot"}, now
                )
                report["expired"].append(str(row["order_id"]))

        # 2. Promote waitlisted orders FIFO whenever a candidate slot is free.
        for row in self._open_orders(conn, (STATUS_WAITLISTED,)):
            occupancy = self._occupancy(conn)
            feasible = self._feasible_candidates(occupancy, row)
            if feasible:
                self._confirm(conn, row, feasible[0], TRIGGER_WAITLIST_PROMOTION, now, report)

        # 3. Batch decision points: deadline-due orders and complete cohorts.
        pending = list(self._open_orders(conn, (STATUS_PENDING,)))
        due_ids = {
            str(r["order_id"])
            for r in pending
            if to_utc_datetime(r["decision_due_utc"]) <= now
        }
        complete_cohorts = {
            str(r["cohort_id"])
            for r in pending
            if r["cohort_id"] and self._cohort_complete(conn, str(r["cohort_id"]))
        }
        decidable = [
            r
            for r in pending
            if str(r["order_id"]) in due_ids
            or (r["cohort_id"] and str(r["cohort_id"]) in complete_cohorts)
        ]
        if decidable:
            occupancy = self._occupancy(conn)
            placements: list[dict[str, Any]] = []
            feasible_snapshot: dict[str, list[str]] = {
                str(r["order_id"]): self._feasible_candidates(occupancy, r, placements)
                for r in decidable
            }
            # Scarcity-first: teams with fewer live options, then earliest
            # departure, then earliest submission get matched first.
            ordered = sorted(
                decidable,
                key=lambda r: (
                    len(feasible_snapshot[str(r["order_id"])]),
                    str(r["depart_by_utc"]),
                    str(r["submitted_at_utc"]),
                    int(r["seq_no"]),
                ),
            )
            for row in ordered:
                oid = str(row["order_id"])
                trigger = (
                    TRIGGER_DEADLINE_DUE if oid in due_ids else TRIGGER_COHORT_COMPLETE
                )
                feasible = self._feasible_candidates(occupancy, row, placements)
                if feasible:
                    pitch = feasible[0]
                    self._confirm(conn, row, pitch, trigger, now, report)
                    placements.append(
                        {
                            "order_id": oid,
                            "pitch_id": pitch,
                            "start": to_utc_datetime(row["slot_start_utc"]),
                            "end": to_utc_datetime(row["slot_end_utc"]),
                        }
                    )
                else:
                    self._waitlist(conn, row, now, report)

        # 4. Fast path for the remaining pending orders that are not held back
        #    by an incomplete cohort: confirm immediately unless the best
        #    candidate is the only live option of another pending team.
        for row in self._open_orders(conn, (STATUS_PENDING,)):
            if row["cohort_id"] and not self._cohort_complete(conn, str(row["cohort_id"])):
                continue  # 等候选齐
            occupancy = self._occupancy(conn)
            feasible = self._feasible_candidates(occupancy, row)
            if not feasible:
                continue  # 暂无可定冰段，等到决策时限再转候补
            chosen: str | None = None
            for pitch in feasible:
                start = to_utc_datetime(row["slot_start_utc"])
                end = to_utc_datetime(row["slot_end_utc"])
                protected = False
                for other in self._open_orders(conn, (STATUS_PENDING,)):
                    if str(other["order_id"]) == str(row["order_id"]):
                        continue
                    other_feasible = self._feasible_candidates(occupancy, other)
                    if other_feasible != [pitch]:
                        continue
                    o_start = to_utc_datetime(other["slot_start_utc"])
                    o_end = to_utc_datetime(other["slot_end_utc"])
                    if _slots_overlap(start, end, o_start, o_end):
                        protected = True  # 该冰段是别队唯一合格线路，让位
                        break
                if not protected:
                    chosen = pitch
                    break
            if chosen is not None:
                self._confirm(conn, row, chosen, TRIGGER_FAST_PATH, now, report)

        still_pending = [
            str(r["order_id"]) for r in self._open_orders(conn, (STATUS_PENDING,))
        ]
        return BookingSweepReport(
            now_utc=_fmt_utc(now),
            confirmed=tuple(report["confirmed"]),
            waitlisted=tuple(report["waitlisted"]),
            expired=tuple(report["expired"]),
            promoted=tuple(report["promoted"]),
            still_pending=tuple(still_pending),
        )
