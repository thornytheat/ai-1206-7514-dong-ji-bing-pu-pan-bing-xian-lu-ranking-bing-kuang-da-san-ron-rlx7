import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from ice_climb_rank import IceClimbPipeline
from ice_climb_rank.cli import run_cli
from ice_climb_rank.server import create_server


class TestEndToEnd(unittest.TestCase):
    def test_pipeline_demo_and_journal_integrity(self) -> None:
        pipe = IceClimbPipeline()
        try:
            demo = pipe.run_demo()
            self.assertEqual(demo["mode"], "demo")
            self.assertEqual(len(demo["ranked_runs"]), 2)
            self.assertEqual(len(demo["rejected_requests"]), 1)
            self.assertEqual(demo["rejected_requests"][0]["error_code"], "INVALID_FREEZING_ALTITUDE")
            self.assertTrue(demo["journal_verification"]["valid"])

            # Verify melt exclusion on first run (14:00+08:00 == 06:00Z excludes SQG-SUNWARD-P1, SQG-BUDDHA-P2, SQG-CRACK-M6)
            first_excluded = {e["pitch_id"] for e in demo["ranked_runs"][0]["melt_rerank"]["excluded_pitches"]}
            self.assertIn("SQG-SUNWARD-P1", first_excluded)
        finally:
            pipe.close()

    def test_pipeline_degraded_scenarios_with_blocker_file(self) -> None:
        pipe = IceClimbPipeline()
        try:
            deg = pipe.run_degraded_scenarios()
            self.assertTrue(deg["store_status"]["degraded"])
            self.assertIn("DB_PATH_UNWRITABLE", deg["store_status"]["fallback_reason"])
            self.assertIn("ice_surface_temp_c", deg["dirty_telemetry_run"]["zero_variance_features"])
            self.assertFalse(deg["blocked_export_result"]["exported"])
            self.assertEqual(deg["eval_degenerate_slices"]["empty_relevant_count"], 1)
            self.assertEqual(deg["eval_degenerate_slices"]["empty_predictions_count"], 1)
            self.assertEqual(deg["eval_degenerate_slices"]["all_negative_bucket_count"], 1)
        finally:
            pipe.close()

    def test_cli_subcommands_return_structured_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "cli_vault.sqlite")
            code_demo, out_demo = run_cli(["--db", db, "demo"])
            self.assertEqual(code_demo, 0)
            self.assertIn("ranked_runs", out_demo)

            code_deg, out_deg = run_cli(["degraded"])
            self.assertEqual(code_deg, 0)
            self.assertTrue(out_deg["store_status"]["degraded"])

            code_rerank, out_rerank = run_cli(
                ["--db", db, "rerank", "--climber-grade", "WI5", "--preference", "PURE_ICE", "--top-k", "5"]
            )
            self.assertEqual(code_rerank, 0)
            self.assertIn("final_schedule", out_rerank)

            code_pub, out_pub = run_cli(
                ["--db", db, "policy", "publish", "--expected-version", "1", "--top-k", "4"]
            )
            self.assertEqual(code_pub, 0)
            self.assertEqual(out_pub["version"], 2)

            code_rb, out_rb = run_cli(
                ["--db", db, "policy", "rollback", "--expected-version", "2", "--target-version", "1"]
            )
            self.assertEqual(code_rb, 0)
            self.assertEqual(out_rb["version"], 3)

            code_eval, out_eval = run_cli(["eval"])
            self.assertEqual(code_eval, 0)
            self.assertEqual(out_eval["total_queries"], 4)

    def test_http_server_health_routes_rank_and_error_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "http_vault.sqlite")
            srv = create_server(host="127.0.0.1", port=0, db_path=db)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                with urllib.request.urlopen(f"{base}/healthz", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")
                    self.assertEqual(health["policy_version"], 1)

                with urllib.request.urlopen(f"{base}/routes", timeout=3) as resp:
                    routes = json.loads(resp.read().decode("utf-8"))
                    self.assertGreaterEqual(len(routes["routes"]), 7)

                req_rank = urllib.request.Request(
                    f"{base}/api/v1/pitches/rank",
                    data=json.dumps({
                        "guide_id": "HTTP-GUIDE",
                        "max_wi_grade": "WI5",
                        "style_preference": "ALPINE_ANY",
                        "freezing_level_m": 3850.0,
                        "climb_time_utc": "2026-01-18T14:00:00+08:00",
                        "top_k": 5,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_rank, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    ranked = json.loads(resp.read().decode("utf-8"))
                    self.assertGreater(len(ranked["final_schedule"]), 0)

                # Invalid input -> HTTP 400
                bad_req = urllib.request.Request(
                    f"{base}/api/v1/pitches/rank",
                    data=json.dumps({
                        "guide_id": "HTTP-BAD",
                        "max_wi_grade": "WI99",
                        "freezing_level_m": -10.0,
                        "climb_time_utc": "2026-01-18T06:00:00Z",
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as http_err:
                    urllib.request.urlopen(bad_req, timeout=3)
                self.assertEqual(http_err.exception.code, 400)
            finally:
                srv.shutdown()
                srv.pipeline.close()
                srv.server_close()

    def test_http_policy_publish_conflict_and_eval_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "http_policy.sqlite")
            srv = create_server(host="127.0.0.1", port=0, db_path=db)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                with urllib.request.urlopen(f"{base}/api/v1/crag/policy", timeout=3) as resp:
                    cur = json.loads(resp.read().decode("utf-8"))["active"]

                policy_doc = dict(cur["policy"])
                policy_doc["top_k"] = 4
                pub_req = urllib.request.Request(
                    f"{base}/api/v1/crag/policy/publish",
                    data=json.dumps({"expected_version": 1, "policy": policy_doc}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(pub_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["version"], 2)

                stale_req = urllib.request.Request(
                    f"{base}/api/v1/crag/policy/publish",
                    data=json.dumps({"expected_version": 1, "policy": policy_doc}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as err_409:
                    urllib.request.urlopen(stale_req, timeout=3)
                self.assertEqual(err_409.exception.code, 409)

                eval_req = urllib.request.Request(
                    f"{base}/api/v1/eval/ndcg",
                    data=json.dumps({
                        "k": 3,
                        "queries": [
                            {"query_id": "Q1", "wi_bucket": "WI4", "predicted": ["A"], "relevance": {"A": 2}},
                            {"query_id": "Q2", "wi_bucket": "WI4", "predicted": ["A"], "relevance": {}},
                        ],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(eval_req, timeout=3) as resp:
                    ev = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(ev["empty_relevant_count"], 1)
            finally:
                srv.shutdown()
                srv.pipeline.close()
                srv.server_close()

    def test_batch_invariance_end_to_end_pipeline(self) -> None:
        pipe = IceClimbPipeline()
        try:
            req = {
                "guide_id": "G-INV",
                "max_wi_grade": "WI5",
                "style_preference": "ALPINE_ANY",
                "freezing_level_m": 3800.0,
                "climb_time_utc": "2026-01-18T03:00:00Z",
                "top_k": 5,
            }
            first = pipe.rank_pitches(req)
            second = pipe.rank_pitches(req)
            self.assertEqual(
                [p["pitch_id"] for p in first["final_schedule"]],
                [p["pitch_id"] for p in second["final_schedule"]],
            )
            for a, b in zip(first["final_schedule"], second["final_schedule"]):
                self.assertAlmostEqual(a["final_score"], b["final_score"], places=12)
        finally:
            pipe.close()

    def test_booking_demo_scenario_acceptance(self) -> None:
        pipe = IceClimbPipeline()
        try:
            demo = pipe.run_booking_demo()
            self.assertEqual(demo["mode"], "booking_demo")
            self.assertEqual(len(demo["steps"]), 10)

            # 候选齐后统一定：单候选 ORIOLE 拿 MYL-BLUE-PILLAR，多候选 FALCON 让位
            oriole = pipe.get_booking(request_id="REQ-ORIOLE-0118")
            falcon = pipe.get_booking(request_id="REQ-FALCON-0118")
            self.assertEqual(falcon.assigned_pitch_id, "SQG-MIRROR-P1")
            self.assertEqual(falcon.status, "CONFIRMED")

            # 临出发即定：IBEX 未被等候选齐耽误
            ibex = pipe.get_booking(request_id="REQ-IBEX-0118")
            self.assertEqual(ibex.status, "CONFIRMED")
            ibex_triggers = [e.detail.get("trigger") for e in ibex.events if e.event_type == "CONFIRMED"]
            self.assertEqual(ibex_triggers, ["DEADLINE_DUE"])

            # 同一申请重试不新增确认，仍可查到原单当前状态
            retry_step = demo["steps"][6]["result"]
            self.assertTrue(retry_step["idempotent_replay"])
            self.assertEqual(retry_step["order"]["status"], "CANCEL_PENDING")
            self.assertEqual(retry_step["order"]["confirmation_no"], oriole.confirmation_no)
            self.assertEqual(len(demo["final_orders"]), 5)

            # 取消落账后候补接上：KESTREL 先于 CRANE 拿到释放的冰段
            self.assertEqual(oriole.status, "CANCELLED")
            kestrel = pipe.get_booking(request_id="REQ-KESTREL-0118")
            crane = pipe.get_booking(request_id="REQ-CRANE-0118")
            self.assertEqual(kestrel.status, "CONFIRMED")
            self.assertEqual(kestrel.assigned_pitch_id, "MYL-BLUE-PILLAR")
            self.assertEqual(crane.status, "WAITLISTED")
            kestrel_triggers = [e.detail.get("trigger") for e in kestrel.events if e.event_type == "CONFIRMED"]
            self.assertEqual(kestrel_triggers, ["WAITLIST_PROMOTION"])
        finally:
            pipe.close()

    def test_submit_booking_derives_candidates_from_melt_rerank(self) -> None:
        pipe = IceClimbPipeline()
        try:
            payload = {
                "request_id": "REQ-GUIDE-01",
                "team_id": "TEAM-GUIDE",
                "depart_by_utc": "2026-01-18T12:00:00Z",
                "guide_request": {
                    "guide_id": "GUIDE-BOOK",
                    "max_wi_grade": "WI5",
                    "style_preference": "ALPINE_ANY",
                    "freezing_level_m": 3800.0,
                    "climb_time_utc": "2026-01-18T03:00:00Z",
                    "top_k": 4,
                },
            }
            result = pipe.submit_booking(payload, now_utc="2026-01-18T01:00:00Z")
            order = result["order"]
            self.assertEqual(order["status"], "CONFIRMED")
            self.assertTrue(order["confirmation_no"].startswith("ICF-"))
            self.assertIn(order["assigned_pitch_id"], order["candidates"])
            self.assertEqual(order["slot_start_utc"], "2026-01-18T03:00:00Z")
            self.assertEqual(order["slot_end_utc"], "2026-01-18T05:00:00Z")

            # 候选必须来自融冰重排后的存活冰段（与直接精排结果一致）
            ranked = pipe.rank_pitches(payload["guide_request"])
            expected = [p["pitch_id"] for p in ranked["final_schedule"]]
            self.assertEqual(order["candidates"], expected)
        finally:
            pipe.close()

    def test_http_booking_endpoints_full_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "http_booking.sqlite")
            srv = create_server(host="127.0.0.1", port=0, db_path=db)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"

            def _post(path: str, payload: dict) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"{base}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=3) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            try:
                application = {
                    "request_id": "REQ-HTTP-1",
                    "team_id": "TEAM-HTTP",
                    "candidates": ["MYL-BLUE-PILLAR"],
                    "slot_start_utc": "2026-01-18T06:00:00Z",
                    "slot_end_utc": "2026-01-18T10:00:00Z",
                    "depart_by_utc": "2026-01-18T12:00:00Z",
                }
                code, applied = _post(
                    "/api/v1/booking/apply",
                    {"application": application, "now_utc": "2026-01-18T05:00:00Z"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(applied["order"]["status"], "CONFIRMED")
                conf_no = applied["order"]["confirmation_no"]
                self.assertTrue(conf_no.startswith("ICF-"))

                # 重试同一申请：幂等回放，不新增确认
                code, replay = _post(
                    "/api/v1/booking/apply",
                    {"application": application, "now_utc": "2026-01-18T05:01:00Z"},
                )
                self.assertEqual(code, 200)
                self.assertTrue(replay["idempotent_replay"])
                self.assertEqual(replay["order"]["confirmation_no"], conf_no)

                # 同 request_id 不同载荷：409
                changed = dict(application, candidates=["SQG-MIRROR-P1"])
                code, mismatch = _post("/api/v1/booking/apply", {"application": changed})
                self.assertEqual(code, 409)
                self.assertEqual(mismatch["error_code"], "IDEMPOTENCY_PAYLOAD_MISMATCH")

                # 查询原单当前状态
                code, queried = _post("/api/v1/booking/query", {"request_id": "REQ-HTTP-1"})
                self.assertEqual(code, 200)
                self.assertEqual(queried["order"]["status"], "CONFIRMED")
                code, missing = _post("/api/v1/booking/query", {"request_id": "REQ-NOPE"})
                self.assertEqual(code, 404)

                # 候补队 + 取消未落账仍占用 + 落账后接上
                waiter = dict(application, request_id="REQ-HTTP-2", team_id="TEAM-WAIT")
                _post("/api/v1/booking/apply", {"application": waiter, "now_utc": "2026-01-18T05:05:00Z"})
                code, swept = _post("/api/v1/booking/sweep", {"now_utc": "2026-01-18T11:20:00Z"})
                self.assertEqual(code, 200)
                self.assertEqual(len(swept["waitlisted"]), 1)

                code, cancelled = _post(
                    "/api/v1/booking/cancel",
                    {"request_id": "REQ-HTTP-1", "now_utc": "2026-01-18T11:25:00Z"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(cancelled["order"]["status"], "CANCEL_PENDING")
                code, still = _post("/api/v1/booking/query", {"request_id": "REQ-HTTP-2"})
                self.assertEqual(still["order"]["status"], "WAITLISTED")

                code, settled = _post(
                    "/api/v1/booking/settle",
                    {"request_id": "REQ-HTTP-1", "now_utc": "2026-01-18T11:30:00Z"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(settled["order"]["status"], "CANCELLED")
                code, promoted = _post("/api/v1/booking/query", {"request_id": "REQ-HTTP-2"})
                self.assertEqual(promoted["order"]["status"], "CONFIRMED")
                self.assertEqual(promoted["order"]["assigned_pitch_id"], "MYL-BLUE-PILLAR")

                with urllib.request.urlopen(f"{base}/api/v1/booking/orders", timeout=3) as resp:
                    listing = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(listing["count"], 2)
            finally:
                srv.shutdown()
                srv.pipeline.close()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
