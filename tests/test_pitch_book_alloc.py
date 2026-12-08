import threading
import unittest

from ice_climb_rank.crag_wal_store import CragWalStore
from ice_climb_rank.pitch_book_alloc import (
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
    CancelStateError,
    IdempotencyMismatchError,
    InvalidBookingRequestError,
    PitchBookAllocService,
    confirmation_no_for,
)


def _app(
    request_id: str,
    team_id: str,
    candidates: list[str],
    slot: tuple[str, str] = ("2026-01-18T06:00:00Z", "2026-01-18T10:00:00Z"),
    depart_by: str = "2026-01-18T12:00:00Z",
    cohort_id: str | None = None,
    cohort_expected: int | None = None,
) -> dict:
    return {
        "request_id": request_id,
        "team_id": team_id,
        "candidates": list(candidates),
        "slot_start_utc": slot[0],
        "slot_end_utc": slot[1],
        "depart_by_utc": depart_by,
        "cohort_id": cohort_id,
        "cohort_expected": cohort_expected,
    }


class TestPitchBookAlloc(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CragWalStore(":memory:")
        self.svc = PitchBookAllocService(
            store=self.store, policy=BookAllocPolicy(decision_lead_minutes=45.0)
        )
        self.t0 = "2026-01-18T05:00:00Z"

    def tearDown(self) -> None:
        self.store.close()

    # --------------------------------------------------------------
    # 确认号与幂等
    # --------------------------------------------------------------
    def test_confirm_issues_confirmation_number_and_retry_is_idempotent(self) -> None:
        app = _app("REQ-A", "TEAM-A", ["P1"])
        first = self.svc.submit_application(app, now_utc=self.t0)
        self.assertFalse(first["idempotent_replay"])
        order = first["order"]
        self.assertEqual(order["status"], STATUS_CONFIRMED)
        self.assertEqual(order["assigned_pitch_id"], "P1")
        self.assertEqual(order["confirmation_no"], confirmation_no_for("REQ-A"))
        self.assertTrue(order["confirmation_no"].startswith("ICF-"))
        confirm_events = [e for e in order["events"] if e["event_type"] == "CONFIRMED"]
        self.assertEqual(confirm_events[0]["detail"]["trigger"], TRIGGER_FAST_PATH)

        # 同一申请重试：不新增确认，仍可查到原单当前状态
        replay = self.svc.submit_application(app, now_utc="2026-01-18T05:10:00Z")
        self.assertTrue(replay["idempotent_replay"])
        self.assertIsNone(replay["sweep"])
        self.assertEqual(replay["order"]["order_id"], order["order_id"])
        self.assertEqual(replay["order"]["confirmation_no"], order["confirmation_no"])
        self.assertEqual(len(self.svc.list_orders()), 1)

        queried = self.svc.get_order(request_id="REQ-A")
        self.assertEqual(queried.status, STATUS_CONFIRMED)
        self.assertEqual(queried.confirmation_no, order["confirmation_no"])
        by_no = self.svc.get_order(confirmation_no=order["confirmation_no"])
        self.assertEqual(by_no.order_id, order["order_id"])

    def test_retry_with_different_payload_conflicts(self) -> None:
        self.svc.submit_application(_app("REQ-B", "TEAM-B", ["P1"]), now_utc=self.t0)
        changed = _app("REQ-B", "TEAM-B", ["P2"])
        with self.assertRaises(IdempotencyMismatchError) as ctx:
            self.svc.submit_application(changed, now_utc=self.t0)
        self.assertEqual(ctx.exception.code, "IDEMPOTENCY_PAYLOAD_MISMATCH")
        self.assertEqual(len(self.svc.list_orders()), 1)

    def test_confirmation_number_is_deterministic_across_stores(self) -> None:
        self.assertEqual(confirmation_no_for("REQ-X"), confirmation_no_for("REQ-X"))
        self.assertNotEqual(confirmation_no_for("REQ-X"), confirmation_no_for("REQ-Y"))

    # --------------------------------------------------------------
    # 并发互斥：重叠时段同一冰段只能确认给一队
    # --------------------------------------------------------------
    def test_concurrent_submits_only_one_confirms_overlapping_slot(self) -> None:
        results: list[dict] = []
        errors: list[Exception] = []

        def _submit(req_id: str, team: str) -> None:
            try:
                results.append(
                    self.svc.submit_application(
                        _app(req_id, team, ["P-HOT"]), now_utc=self.t0
                    )
                )
            except Exception as exc:  # pragma: no cover - diagnostic
                errors.append(exc)

        threads = [threading.Thread(target=_submit, args=(f"REQ-C{i}", f"TEAM-C{i}")) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 6)

        orders = self.svc.list_orders()
        confirmed_on_hot = [
            o for o in orders if o.status == STATUS_CONFIRMED and o.assigned_pitch_id == "P-HOT"
        ]
        self.assertEqual(len(confirmed_on_hot), 1, "重叠时段同一冰段只能确认给一队")
        for o in orders:
            if o.order_id != confirmed_on_hot[0].order_id:
                self.assertNotEqual(o.status, STATUS_CONFIRMED)

        # 决策时限过后，其余单转候补而非重复确认
        sweep = self.svc.run_sweep(now_utc="2026-01-18T11:30:00Z")
        self.assertEqual(len(sweep.waitlisted), 5)
        still_one = [
            o
            for o in self.svc.list_orders(status=STATUS_CONFIRMED)
            if o.assigned_pitch_id == "P-HOT"
        ]
        self.assertEqual(len(still_one), 1)

    def test_half_open_adjacent_slots_do_not_conflict(self) -> None:
        a = self.svc.submit_application(
            _app("REQ-ADJ-1", "TEAM-1", ["P1"], slot=("2026-01-18T06:00:00Z", "2026-01-18T10:00:00Z")),
            now_utc=self.t0,
        )
        b = self.svc.submit_application(
            _app("REQ-ADJ-2", "TEAM-2", ["P1"], slot=("2026-01-18T10:00:00Z", "2026-01-18T14:00:00Z")),
            now_utc=self.t0,
        )
        self.assertEqual(a["order"]["status"], STATUS_CONFIRMED)
        self.assertEqual(b["order"]["status"], STATUS_CONFIRMED)
        self.assertEqual(b["order"]["assigned_pitch_id"], "P1")

    def test_non_overlapping_teams_both_confirm_same_pitch(self) -> None:
        self.svc.submit_application(
            _app("REQ-N1", "TEAM-N1", ["P1"], slot=("2026-01-18T06:00:00Z", "2026-01-18T08:00:00Z")),
            now_utc=self.t0,
        )
        res = self.svc.submit_application(
            _app("REQ-N2", "TEAM-N2", ["P1"], slot=("2026-01-18T09:00:00Z", "2026-01-18T11:00:00Z")),
            now_utc=self.t0,
        )
        self.assertEqual(res["order"]["status"], STATUS_CONFIRMED)

    # --------------------------------------------------------------
    # 取消两阶段：未落账照常占用，落账后候补接上
    # --------------------------------------------------------------
    def test_cancel_unsettled_still_occupies_then_settle_promotes_waitlist(self) -> None:
        occ = self.svc.submit_application(_app("REQ-OCC", "TEAM-OCC", ["P1"]), now_utc=self.t0)
        self.assertEqual(occ["order"]["status"], STATUS_CONFIRMED)

        # 候补队：唯一候选被占，先到决策时限转候补
        self.svc.submit_application(_app("REQ-W1", "TEAM-W1", ["P1"]), now_utc="2026-01-18T05:05:00Z")
        sweep = self.svc.run_sweep(now_utc="2026-01-18T11:20:00Z")
        self.assertEqual(len(sweep.waitlisted), 1)
        w1 = self.svc.get_order(request_id="REQ-W1")
        self.assertEqual(w1.status, STATUS_WAITLISTED)
        w1_confirmation = w1.confirmation_no

        # 取消未落账：原单照常占用
        cancelling = self.svc.request_cancel(request_id="REQ-OCC", now_utc="2026-01-18T11:25:00Z")
        self.assertEqual(cancelling.status, STATUS_CANCEL_PENDING)
        self.assertEqual(cancelling.assigned_pitch_id, "P1")

        late = self.svc.submit_application(
            _app("REQ-LATE", "TEAM-LATE", ["P1"]), now_utc="2026-01-18T11:26:00Z"
        )
        self.assertNotEqual(late["order"]["status"], STATUS_CONFIRMED)
        self.assertEqual(self.svc.get_order(request_id="REQ-W1").status, STATUS_WAITLISTED)

        # 未请求取消直接落账 -> 409 语义
        with self.assertRaises(CancelStateError):
            self.svc.settle_cancel(request_id="REQ-LATE", now_utc="2026-01-18T11:27:00Z")

        # 落账：同一事务内释放冰段并提升候补
        settled = self.svc.settle_cancel(request_id="REQ-OCC", now_utc="2026-01-18T11:30:00Z")
        self.assertEqual(settled["order"]["status"], STATUS_CANCELLED)
        self.assertEqual(settled["sweep"]["promoted"], [w1.order_id])

        promoted = self.svc.get_order(request_id="REQ-W1")
        self.assertEqual(promoted.status, STATUS_CONFIRMED)
        self.assertEqual(promoted.assigned_pitch_id, "P1")
        self.assertEqual(promoted.confirmation_no, w1_confirmation, "候补提升不换新确认号")
        promote_events = [e for e in promoted.events if e.event_type == "CONFIRMED"]
        self.assertEqual(promote_events[-1].detail["trigger"], TRIGGER_WAITLIST_PROMOTION)

        # 落账幂等：重复 settle 返回当前状态，不重复提升
        again = self.svc.settle_cancel(request_id="REQ-OCC", now_utc="2026-01-18T11:31:00Z")
        self.assertEqual(again["order"]["status"], STATUS_CANCELLED)
        self.assertIsNone(again["sweep"])

    def test_cancel_request_is_idempotent_and_pending_cancel_settles_immediately(self) -> None:
        # PENDING 单不占冰段，取消直接落账
        self.svc.submit_application(_app("REQ-HOLD", "TEAM-H", ["P1"], cohort_id="CB", cohort_expected=3), now_utc=self.t0)
        cancelled = self.svc.request_cancel(request_id="REQ-HOLD", now_utc=self.t0)
        self.assertEqual(cancelled.status, STATUS_CANCELLED)

        self.svc.submit_application(_app("REQ-C2", "TEAM-C2", ["P9"]), now_utc=self.t0)
        first = self.svc.request_cancel(request_id="REQ-C2", now_utc=self.t0)
        self.assertEqual(first.status, STATUS_CANCEL_PENDING)
        second = self.svc.request_cancel(request_id="REQ-C2", now_utc=self.t0)
        self.assertEqual(second.status, STATUS_CANCEL_PENDING)
        cancel_events = [e for e in second.events if e.event_type == "CANCEL_REQUESTED"]
        self.assertEqual(len(cancel_events), 1, "重复取消请求不重复记账")

    # --------------------------------------------------------------
    # 分配时机：候选齐统一定（稀缺优先）与临出发即定
    # --------------------------------------------------------------
    def test_cohort_waits_for_all_candidates_then_scarcity_matching(self) -> None:
        # 单候选队先进批：候选未齐，保持待定
        solo = self.svc.submit_application(
            _app("REQ-SOLO", "TEAM-SOLO", ["P-ONLY"], cohort_id="DAWN", cohort_expected=2),
            now_utc=self.t0,
        )
        self.assertEqual(solo["order"]["status"], STATUS_PENDING)

        # 多候选队入批后候选齐：稀缺优先——单候选队拿 P-ONLY，多候选队让位到备选
        multi = self.svc.submit_application(
            _app(
                "REQ-MULTI",
                "TEAM-MULTI",
                ["P-ONLY", "P-ALT"],
                slot=("2026-01-18T07:00:00Z", "2026-01-18T11:00:00Z"),
                cohort_id="DAWN",
                cohort_expected=2,
            ),
            now_utc="2026-01-18T05:05:00Z",
        )
        self.assertEqual(multi["order"]["status"], STATUS_CONFIRMED)
        self.assertEqual(multi["order"]["assigned_pitch_id"], "P-ALT")
        solo_after = self.svc.get_order(request_id="REQ-SOLO")
        self.assertEqual(solo_after.status, STATUS_CONFIRMED)
        self.assertEqual(solo_after.assigned_pitch_id, "P-ONLY")
        triggers = {
            e.detail.get("trigger")
            for e in solo_after.events
            if e.event_type == "CONFIRMED"
        }
        self.assertEqual(triggers, {TRIGGER_COHORT_COMPLETE})

    def test_fast_path_yields_to_pending_single_option_team(self) -> None:
        # 唯一线路队在批内待定；无批多候选队后到，fast-path 不得抢其唯一线路
        self.svc.submit_application(
            _app("REQ-ONE", "TEAM-ONE", ["P-ONLY"], cohort_id="CB2", cohort_expected=2),
            now_utc=self.t0,
        )
        late = self.svc.submit_application(
            _app("REQ-FLEX", "TEAM-FLEX", ["P-ONLY", "P-ALT"]), now_utc="2026-01-18T05:10:00Z"
        )
        self.assertEqual(late["order"]["status"], STATUS_CONFIRMED)
        self.assertEqual(late["order"]["assigned_pitch_id"], "P-ALT", "多候选队须让位，不得挤占唯一合格线路")

        # 批齐后唯一线路队顺利定到 P-ONLY
        self.svc.submit_application(
            _app("REQ-FILL", "TEAM-FILL", ["P-OTHER"], cohort_id="CB2", cohort_expected=2),
            now_utc="2026-01-18T05:20:00Z",
        )
        one = self.svc.get_order(request_id="REQ-ONE")
        self.assertEqual(one.status, STATUS_CONFIRMED)
        self.assertEqual(one.assigned_pitch_id, "P-ONLY")

    def test_deadline_forces_decision_even_if_cohort_incomplete(self) -> None:
        # 临出发：决策时限已过，即使同批候选未齐也立即定
        res = self.svc.submit_application(
            _app(
                "REQ-URGENT",
                "TEAM-URGENT",
                ["P1"],
                depart_by="2026-01-18T05:30:00Z",
                cohort_id="SLOW",
                cohort_expected=5,
            ),
            now_utc="2026-01-18T05:10:00Z",
        )
        self.assertEqual(res["order"]["status"], STATUS_CONFIRMED)
        self.assertEqual(res["order"]["assigned_pitch_id"], "P1")
        triggers = {
            e["detail"].get("trigger")
            for e in res["order"]["events"]
            if e["event_type"] == "CONFIRMED"
        }
        self.assertEqual(triggers, {TRIGGER_DEADLINE_DUE})

    def test_contention_at_deadline_prefers_earlier_submission(self) -> None:
        # 两队同为单候选且互相冲突：待定到决策时限，先提交者确认，后到者候补
        self.svc.submit_application(
            _app("REQ-EARLY", "TEAM-EARLY", ["P1"], cohort_id="C3", cohort_expected=9),
            now_utc=self.t0,
        )
        self.svc.submit_application(
            _app("REQ-LATE2", "TEAM-LATE2", ["P1"], cohort_id="C4", cohort_expected=9),
            now_utc="2026-01-18T05:20:00Z",
        )
        sweep = self.svc.run_sweep(now_utc="2026-01-18T11:20:00Z")
        early = self.svc.get_order(request_id="REQ-EARLY")
        late = self.svc.get_order(request_id="REQ-LATE2")
        self.assertEqual(early.status, STATUS_CONFIRMED)
        self.assertEqual(early.assigned_pitch_id, "P1")
        self.assertEqual(late.status, STATUS_WAITLISTED)
        self.assertIn(late.order_id, sweep.waitlisted)

    def test_expire_after_depart_by_without_slot(self) -> None:
        self.svc.submit_application(_app("REQ-BLOCK", "TEAM-B", ["P1"]), now_utc=self.t0)
        self.svc.submit_application(
            _app("REQ-DOOMED", "TEAM-D", ["P1"], depart_by="2026-01-18T06:00:00Z"),
            now_utc=self.t0,
        )
        sweep = self.svc.run_sweep(now_utc="2026-01-18T06:30:00Z")
        doomed = self.svc.get_order(request_id="REQ-DOOMED")
        self.assertEqual(doomed.status, STATUS_EXPIRED)
        self.assertIn(doomed.order_id, sweep.expired)

    # --------------------------------------------------------------
    # 输入校验
    # --------------------------------------------------------------
    def test_validation_errors(self) -> None:
        with self.assertRaises(InvalidBookingRequestError) as empty_ctx:
            self.svc.submit_application(_app("REQ-V1", "TEAM-V", []), now_utc=self.t0)
        self.assertEqual(empty_ctx.exception.code, "EMPTY_CANDIDATE_LIST")

        with self.assertRaises(InvalidBookingRequestError) as slot_ctx:
            self.svc.submit_application(
                _app("REQ-V2", "TEAM-V", ["P1"], slot=("2026-01-18T10:00:00Z", "2026-01-18T06:00:00Z")),
                now_utc=self.t0,
            )
        self.assertEqual(slot_ctx.exception.code, "INVALID_SLOT_WINDOW")

        with self.assertRaises(InvalidBookingRequestError):
            self.svc.submit_application(_app("REQ-V3", "TEAM-V", ["P1"], cohort_expected=2), now_utc=self.t0)

        with self.assertRaises(InvalidBookingRequestError):
            self.svc.submit_application(_app("", "TEAM-V", ["P1"]), now_utc=self.t0)


if __name__ == "__main__":
    unittest.main()
