from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .alpinist_ctx_prep.contracts import AlpinistContextError
from .crag_policy_vault.contracts import CragPolicyError, StalePolicyVersionError
from .ice_ndcg_eval.contracts import IceEvalInputError
from .pipeline import IceClimbPipeline
from .pitch_book_alloc.contracts import (
    BookingNotFoundError,
    CancelStateError,
    IdempotencyMismatchError,
    PitchBookAllocError,
)

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active crag policy status"},
    {"method": "GET", "path": "/routes", "summary": "JSON endpoint manifest"},
    {"method": "GET", "path": "/api/v1/crag/policy", "summary": "Read active crag policy and version history"},
    {"method": "POST", "path": "/api/v1/crag/policy/publish", "summary": "Publish new crag policy with optimistic version lock"},
    {"method": "POST", "path": "/api/v1/crag/policy/rollback", "summary": "Rollback crag policy to prior version"},
    {"method": "POST", "path": "/api/v1/pitches/rank", "summary": "Rank, scatter, and melt-filter icefall pitches"},
    {"method": "GET", "path": "/api/v1/journal/verify", "summary": "Verify SHA-256 ranking journal hash chain"},
    {"method": "POST", "path": "/api/v1/eval/ndcg", "summary": "Run empty-safe NDCG@k, MRR, and Recall@k evaluation"},
    {"method": "POST", "path": "/api/v1/booking/apply", "summary": "Submit idempotent team booking application"},
    {"method": "POST", "path": "/api/v1/booking/query", "summary": "Query current status of an existing booking order"},
    {"method": "POST", "path": "/api/v1/booking/cancel", "summary": "Request two-phase cancellation (slot stays occupied)"},
    {"method": "POST", "path": "/api/v1/booking/settle", "summary": "Settle cancellation and promote waitlist"},
    {"method": "POST", "path": "/api/v1/booking/sweep", "summary": "Run allocation sweep at an explicit UTC time"},
    {"method": "GET", "path": "/api/v1/booking/orders", "summary": "List booking orders, optionally filtered by status"},
)


class IceClimbHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: IceClimbPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, IceClimbRequestHandler)


class IceClimbRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0 or length > 2_000_000:
            raise ValueError("Request body must be non-empty JSON under 2MB")
        raw_bytes = self.rfile.read(length)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        pipe: IceClimbPipeline = self.server.pipeline  # type: ignore[attr-defined]
        if path == "/healthz":
            snap = pipe.get_active_policy()
            self._send_json(
                HTTPStatus.OK,
                {
                    "service": "ice_climb_rank",
                    "status": "ok",
                    "policy_version": snap.version,
                    "config_hash": snap.config_hash,
                    "degraded": snap.degraded,
                    "store_mode": pipe.store.status.journal_mode,
                },
            )
            return
        if path == "/routes":
            self._send_json(
                HTTPStatus.OK,
                {"service": "ice_climb_rank", "routes": list(ROUTE_MANIFEST)},
            )
            return
        if path == "/api/v1/crag/policy":
            active = pipe.get_active_policy()
            versions = [v.to_dict() for v in pipe.policy_vault.list_versions()]
            self._send_json(
                HTTPStatus.OK,
                {"active": active.to_dict(), "versions": versions},
            )
            return
        if path == "/api/v1/journal/verify":
            report = pipe.verify_journal()
            entries = [e.to_dict() for e in pipe.rank_log.list_entries(limit=50)]
            self._send_json(
                HTTPStatus.OK,
                {"verification": report.to_dict(), "entries": entries},
            )
            return
        if path == "/api/v1/booking/orders":
            query = urlparse(self.path).query
            params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            status = params.get("status")
            orders = [o.to_dict() for o in pipe.list_bookings(status=status)]
            self._send_json(HTTPStatus.OK, {"orders": orders, "count": len(orders)})
            return
        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error_code": "ROUTE_NOT_FOUND", "error": f"Unknown GET path: {path}"},
        )

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        pipe: IceClimbPipeline = self.server.pipeline  # type: ignore[attr-defined]
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": "INVALID_REQUEST_BODY", "error": str(exc)},
            )
            return

        try:
            if path == "/api/v1/pitches/rank":
                guide_req = body.get("guide_request", body)
                if not isinstance(guide_req, dict):
                    raise ValueError("guide_request must be an object")
                for req_field in ("max_wi_grade", "freezing_level_m", "climb_time_utc"):
                    if req_field not in guide_req:
                        raise ValueError(f"Missing required field: {req_field}")
                candidates = body.get("candidates")
                if candidates is not None and not isinstance(candidates, list):
                    raise ValueError("candidates must be a list of pitch objects")
                result = pipe.rank_pitches(
                    guide_req,
                    candidates=candidates,
                    fit_custom_baseline=bool(candidates),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/crag/policy/publish":
                if "expected_version" not in body or "policy" not in body:
                    raise ValueError("publish requires expected_version and policy")
                receipt = pipe.publish_policy(
                    payload=dict(body["policy"]),
                    expected_version=int(body["expected_version"]),
                    published_by=str(body.get("published_by", "api-guide")),
                    reason=str(body.get("reason", "api_publish")),
                )
                self._send_json(HTTPStatus.OK, receipt.to_dict())
                return

            if path == "/api/v1/crag/policy/rollback":
                if "expected_version" not in body or "target_version" not in body:
                    raise ValueError("rollback requires expected_version and target_version")
                receipt = pipe.rollback_policy(
                    target_version=int(body["target_version"]),
                    expected_version=int(body["expected_version"]),
                    published_by=str(body.get("published_by", "api-guide")),
                    reason=str(body.get("reason", "api_rollback")),
                )
                self._send_json(HTTPStatus.OK, receipt.to_dict())
                return

            if path == "/api/v1/eval/ndcg":
                if "queries" not in body or not isinstance(body["queries"], list):
                    raise ValueError("eval requires a queries list")
                summary = pipe.run_eval(eval_payload=body, k_override=body.get("k"))
                self._send_json(HTTPStatus.OK, summary.to_dict())
                return

            if path == "/api/v1/booking/apply":
                application = body.get("application", body)
                if not isinstance(application, dict):
                    raise ValueError("application must be an object")
                result = pipe.submit_booking(application, now_utc=body.get("now_utc"))
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/booking/query":
                order = pipe.get_booking(
                    order_id=body.get("order_id"),
                    request_id=body.get("request_id"),
                    confirmation_no=body.get("confirmation_no"),
                )
                self._send_json(HTTPStatus.OK, {"order": order.to_dict()})
                return

            if path == "/api/v1/booking/cancel":
                order = pipe.cancel_booking(
                    order_id=body.get("order_id"),
                    request_id=body.get("request_id"),
                    now_utc=body.get("now_utc"),
                )
                self._send_json(HTTPStatus.OK, {"order": order.to_dict()})
                return

            if path == "/api/v1/booking/settle":
                result = pipe.settle_booking_cancel(
                    order_id=body.get("order_id"),
                    request_id=body.get("request_id"),
                    now_utc=body.get("now_utc"),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/v1/booking/sweep":
                report = pipe.sweep_bookings(now_utc=body.get("now_utc"))
                self._send_json(HTTPStatus.OK, report.to_dict())
                return

            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error_code": "ROUTE_NOT_FOUND", "error": f"Unknown POST path: {path}"},
            )
        except StalePolicyVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error_code": exc.code,
                    "error": exc.message,
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
        except BookingNotFoundError as exc:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error_code": exc.code, "error": exc.message},
            )
        except (IdempotencyMismatchError, CancelStateError) as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error_code": exc.code, "error": exc.message},
            )
        except (AlpinistContextError, CragPolicyError, IceEvalInputError, PitchBookAllocError, ValueError, KeyError, TypeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error_code": getattr(exc, "code", "BAD_REQUEST"),
                    "error": str(exc),
                },
            )


def create_server(
    host: str = "127.0.0.1", port: int = 8000, db_path: str | None = None
) -> IceClimbHttpServer:
    pipe = IceClimbPipeline(vault_db_path=db_path)
    return IceClimbHttpServer((host, port), pipe)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ice Climb Rank HTTP JSON Server")
    parser.add_argument("--host", default=os.environ.get("ICE_CLIMB_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("ICE_CLIMB_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("ICE_CLIMB_VAULT_DB"))
    args = parser.parse_args()
    srv = create_server(host=args.host, port=args.port, db_path=args.db)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.pipeline.close()
        srv.server_close()


if __name__ == "__main__":
    main()
