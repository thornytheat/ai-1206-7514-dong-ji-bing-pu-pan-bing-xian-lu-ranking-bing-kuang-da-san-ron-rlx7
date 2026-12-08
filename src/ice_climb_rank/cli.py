from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .pipeline import IceClimbPipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ice_climb_rank.cli",
        description="Icefall climbing route ranker, slope/condition scatterer, and melt-window reranker",
    )
    parser.add_argument("--db", default=None, help="Optional SQLite WAL vault path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end sample ranking workflow")
    sub.add_parser("degraded", help="Run degraded storage, zero-variance telemetry, and empty-set eval")

    rerank_p = sub.add_parser("rerank", help="Rank icefall pitches for a guide request")
    rerank_p.add_argument("--guide-id", default="GUIDE-CLI-01")
    rerank_p.add_argument("--climber-grade", default="WI5")
    rerank_p.add_argument("--preference", default="PURE_ICE")
    rerank_p.add_argument("--freezing-level-m", type=float, default=3800.0)
    rerank_p.add_argument("--climb-time-utc", default="2026-01-18T06:45:00Z")
    rerank_p.add_argument("--top-k", type=int, default=6)
    rerank_p.add_argument("--input", default=None, help="Optional JSON file with guide_request and candidates")

    policy_p = sub.add_parser("policy", help="Inspect, publish, or rollback crag policy versions")
    policy_p.add_argument("action", choices=["show", "publish", "rollback"])
    policy_p.add_argument("--expected-version", type=int, default=1)
    policy_p.add_argument("--target-version", type=int, default=1)
    policy_p.add_argument("--policy-file", default=None)
    policy_p.add_argument("--top-k", type=int, default=None)
    policy_p.add_argument("--half-life-hours", type=float, default=None)
    policy_p.add_argument("--actor", default="cli-guide")
    policy_p.add_argument("--reason", default="cli_policy_change")

    eval_p = sub.add_parser("eval", help="Evaluate offline NDCG@k, MRR, and Recall@k")
    eval_p.add_argument("--eval-file", default=None, help="Optional JSON file with eval queries")
    eval_p.add_argument("--k", type=int, default=None)

    book_p = sub.add_parser("booking", help="Team pitch-slot booking: apply, query, cancel, settle, sweep")
    book_p.add_argument("action", choices=["apply", "query", "cancel", "settle", "sweep", "list", "demo"])
    book_p.add_argument("--input", default=None, help="JSON file with the booking application")
    book_p.add_argument("--request-id", default=None)
    book_p.add_argument("--order-id", default=None)
    book_p.add_argument("--confirmation-no", default=None)
    book_p.add_argument("--status", default=None, help="Filter for list action")
    book_p.add_argument("--now", default=None, help="Explicit UTC time for the operation")
    return parser


def _handle_rerank(pipe: IceClimbPipeline, args: argparse.Namespace) -> dict[str, Any]:
    candidates: list[dict[str, Any]] | None = None
    fit_custom = False
    guide_req: dict[str, Any] = {
        "guide_id": args.guide_id,
        "max_wi_grade": args.climber_grade,
        "style_preference": args.preference,
        "freezing_level_m": args.freezing_level_m,
        "climb_time_utc": args.climb_time_utc,
        "top_k": args.top_k,
    }
    if args.input:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if "guide_request" in payload:
            guide_req.update(payload["guide_request"])
        if "candidates" in payload:
            candidates = list(payload["candidates"])
            fit_custom = True
    return pipe.rank_pitches(guide_req, candidates=candidates, fit_custom_baseline=fit_custom)


def _handle_policy(pipe: IceClimbPipeline, args: argparse.Namespace) -> dict[str, Any]:
    if args.action == "show":
        return {
            "active": pipe.get_active_policy().to_dict(),
            "versions": [v.to_dict() for v in pipe.policy_vault.list_versions()],
        }
    if args.action == "publish":
        active_dict = pipe.get_active_policy().policy.to_canonical_dict()
        if args.policy_file:
            active_dict.update(json.loads(Path(args.policy_file).read_text(encoding="utf-8")))
        if args.top_k is not None:
            active_dict["top_k"] = args.top_k
        if args.half_life_hours is not None:
            active_dict["freshness_half_life_hours"] = args.half_life_hours
        receipt = pipe.publish_policy(
            payload=active_dict,
            expected_version=args.expected_version,
            published_by=args.actor,
            reason=args.reason,
        )
        return receipt.to_dict()
    receipt = pipe.rollback_policy(
        target_version=args.target_version,
        expected_version=args.expected_version,
        published_by=args.actor,
        reason=args.reason,
    )
    return receipt.to_dict()


def _handle_eval(pipe: IceClimbPipeline, args: argparse.Namespace) -> dict[str, Any]:
    payload = None
    if args.eval_file:
        payload = json.loads(Path(args.eval_file).read_text(encoding="utf-8"))
    summary = pipe.run_eval(eval_payload=payload, k_override=args.k)
    return summary.to_dict()


def _handle_booking(pipe: IceClimbPipeline, args: argparse.Namespace) -> dict[str, Any]:
    if args.action == "demo":
        return pipe.run_booking_demo()
    if args.action == "apply":
        if not args.input:
            raise ValueError("booking apply requires --input JSON file")
        application = json.loads(Path(args.input).read_text(encoding="utf-8"))
        return pipe.submit_booking(application, now_utc=args.now)
    if args.action == "query":
        order = pipe.get_booking(
            order_id=args.order_id,
            request_id=args.request_id,
            confirmation_no=args.confirmation_no,
        )
        return {"order": order.to_dict()}
    if args.action == "cancel":
        order = pipe.cancel_booking(
            order_id=args.order_id, request_id=args.request_id, now_utc=args.now
        )
        return {"order": order.to_dict()}
    if args.action == "settle":
        return pipe.settle_booking_cancel(
            order_id=args.order_id, request_id=args.request_id, now_utc=args.now
        )
    if args.action == "sweep":
        return pipe.sweep_bookings(now_utc=args.now).to_dict()
    orders = pipe.list_bookings(status=args.status)
    return {"orders": [o.to_dict() for o in orders], "count": len(orders)}


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, Any]]:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    pipe = IceClimbPipeline(vault_db_path=args.db)
    try:
        if args.command == "demo":
            return 0, pipe.run_demo()
        if args.command == "degraded":
            return 0, pipe.run_degraded_scenarios()
        if args.command == "rerank":
            return 0, _handle_rerank(pipe, args)
        if args.command == "policy":
            return 0, _handle_policy(pipe, args)
        if args.command == "eval":
            return 0, _handle_eval(pipe, args)
        if args.command == "booking":
            return 0, _handle_booking(pipe, args)
        return 2, {"error_code": "UNKNOWN_COMMAND", "error": f"Unknown command {args.command}"}
    except Exception as exc:
        return 1, {
            "error_code": getattr(exc, "code", type(exc).__name__),
            "error": str(exc),
        }
    finally:
        pipe.close()


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
