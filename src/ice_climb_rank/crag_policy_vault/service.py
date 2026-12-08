from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from typing import Any

from ..crag_wal_store import CragWalStore
from ..icefall_rank_log.service import IcefallRankLogService
from ..melt_age_rerank.contracts import MeltRerankPolicy
from ..melt_age_rerank.service import MeltAgeRerankService, parse_melt_window
from ..pitch_safety_ranker.service import PitchSafetyRankerService
from .contracts import (
    CragPolicyDocument,
    CragPolicyError,
    PolicyPublishReceipt,
    PolicyVersionSnapshot,
    StalePolicyVersionError,
)


def compute_policy_config_hash(policy: CragPolicyDocument) -> str:
    canonical = json.dumps(
        policy.to_canonical_dict(),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def parse_policy_document(raw: dict[str, Any]) -> CragPolicyDocument:
    policy_name = str(raw.get("policy_name", "crag-default")).strip()
    if not policy_name:
        raise CragPolicyError("INVALID_POLICY", "policy_name cannot be empty")
    top_k = int(raw.get("top_k", 6))
    window_size = int(raw.get("window_size", 3))
    max_per_win = int(raw.get("max_per_bucket_in_window", 1))
    max_consec = int(raw.get("max_consecutive_same_grade", 1))
    half_life = float(raw.get("freshness_half_life_hours", 36.0))
    freeze_margin = float(raw.get("freezing_margin_m", 250.0))
    over_steps = int(raw.get("allow_over_grade_steps", 0))
    temperature = float(raw.get("temperature", 1.0))

    if top_k < 1 or window_size < 1 or max_per_win < 1:
        raise CragPolicyError("INVALID_POLICY", "top_k, window_size, max_per_bucket_in_window must be >= 1")
    if half_life <= 0.0 or not math.isfinite(half_life):
        raise CragPolicyError("INVALID_POLICY", "freshness_half_life_hours must be positive finite")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise CragPolicyError("INVALID_POLICY", "temperature must be positive finite")
    if freeze_margin < 0.0 or not math.isfinite(freeze_margin):
        raise CragPolicyError("INVALID_POLICY", "freezing_margin_m must be non-negative finite")

    slope_weights = {
        str(k): float(v) for k, v in dict(raw.get("slope_bucket_weights", {})).items()
    }
    cond_weights = {
        str(k): float(v) for k, v in dict(raw.get("condition_bucket_weights", {})).items()
    }
    rerank_weights = {
        str(k): float(v)
        for k, v in dict(
            raw.get(
                "rerank_weights",
                {"safety_prob": 0.62, "freshness": 0.28, "delamination_penalty": 0.25},
            )
        ).items()
    }
    blackout = tuple(dict(item) for item in raw.get("global_melt_blackout_windows", []))
    return CragPolicyDocument(
        policy_name=policy_name,
        top_k=top_k,
        window_size=window_size,
        max_per_bucket_in_window=max_per_win,
        max_consecutive_same_grade=max_consec,
        slope_bucket_weights=slope_weights,
        condition_bucket_weights=cond_weights,
        freshness_half_life_hours=half_life,
        freezing_margin_m=freeze_margin,
        allow_over_grade_steps=over_steps,
        rerank_weights=rerank_weights,
        temperature=temperature,
        global_melt_blackout_windows=blackout,
    )


def default_crag_policy() -> CragPolicyDocument:
    return parse_policy_document(
        {
            "policy_name": "shuangqiao-midwinter-default",
            "top_k": 6,
            "window_size": 3,
            "max_per_bucket_in_window": 1,
            "max_consecutive_same_grade": 1,
            "slope_bucket_weights": {
                "GENTLE_45_60": 0.2,
                "STEEP_60_75": 0.35,
                "VERTICAL_75_85": 0.3,
                "OVERHANG_MIXED_85P": 0.15,
            },
            "condition_bucket_weights": {
                "SOLID_BLUE": 0.4,
                "BRITTLE_COLD": 0.25,
                "CANDLE_SHELL": 0.15,
                "MIXED_DRY": 0.2,
            },
            "freshness_half_life_hours": 36.0,
            "freezing_margin_m": 250.0,
            "allow_over_grade_steps": 0,
            "rerank_weights": {
                "safety_prob": 0.62,
                "freshness": 0.28,
                "delamination_penalty": 0.25,
            },
            "temperature": 1.0,
            "global_melt_blackout_windows": [],
        }
    )


class CragPolicyVaultService:
    """SQLite WAL optimistic-lock policy vault broadcasting cache invalidation."""

    def __init__(
        self,
        store: CragWalStore | None = None,
        initial_policy: dict[str, Any] | CragPolicyDocument | None = None,
        safety_ranker: PitchSafetyRankerService | None = None,
        melt_reranker: MeltAgeRerankService | None = None,
        rank_logger: IcefallRankLogService | None = None,
    ) -> None:
        self._store = store or CragWalStore(":memory:")
        self._safety_ranker = safety_ranker
        self._melt_reranker = melt_reranker
        self._rank_logger = rank_logger

        if initial_policy is None:
            seed_doc = default_crag_policy()
        elif isinstance(initial_policy, CragPolicyDocument):
            seed_doc = initial_policy
        else:
            seed_doc = parse_policy_document(initial_policy)

        self._bootstrap_if_empty(seed_doc)
        active = self.get_active_policy()
        self._sync_downstream_caches(active.config_hash, active.policy)

    def bind_downstream(
        self,
        safety_ranker: PitchSafetyRankerService | None = None,
        melt_reranker: MeltAgeRerankService | None = None,
        rank_logger: IcefallRankLogService | None = None,
    ) -> None:
        if safety_ranker is not None:
            self._safety_ranker = safety_ranker
        if melt_reranker is not None:
            self._melt_reranker = melt_reranker
        if rank_logger is not None:
            self._rank_logger = rank_logger
        active = self.get_active_policy()
        self._sync_downstream_caches(active.config_hash, active.policy)

    def _bootstrap_if_empty(self, seed_doc: CragPolicyDocument) -> None:
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        cfg_hash = compute_policy_config_hash(seed_doc)
        policy_json = json.dumps(seed_doc.to_canonical_dict(), sort_keys=True, ensure_ascii=False)

        def _seed(conn: sqlite3.Connection) -> None:
            row = conn.execute("SELECT active_version FROM crag_active_state WHERE slot_id = 1").fetchone()
            if row is not None:
                return
            conn.execute(
                """
                INSERT INTO crag_policy_versions (
                    version, policy_name, config_hash, policy_json,
                    published_by, reason, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (1, seed_doc.policy_name, cfg_hash, policy_json, "bootstrap", "initial_seed", now_utc),
            )
            conn.execute(
                """
                INSERT INTO crag_active_state (slot_id, active_version, config_hash, updated_at_utc)
                VALUES (1, 1, ?, ?)
                """,
                (cfg_hash, now_utc),
            )

        self._store.run_immediate(_seed)

    def _build_melt_policy(self, doc: CragPolicyDocument) -> MeltRerankPolicy:
        global_wins = tuple(
            parse_melt_window(win, fallback_id=f"global-melt-{idx + 1}")
            for idx, win in enumerate(doc.global_melt_blackout_windows)
        )
        return MeltRerankPolicy(
            freshness_half_life_hours=doc.freshness_half_life_hours,
            safety_prob_weight=doc.rerank_weights.get("safety_prob", 0.62),
            freshness_weight=doc.rerank_weights.get("freshness", 0.28),
            delamination_penalty=doc.rerank_weights.get("delamination_penalty", 0.25),
            global_blackout_windows=global_wins,
        )

    def _sync_downstream_caches(self, new_hash: str, doc: CragPolicyDocument) -> dict[str, int]:
        counts: dict[str, int] = {}
        if self._safety_ranker is not None:
            counts["pitch_safety_ranker"] = self._safety_ranker.invalidate_cache(
                new_hash, new_temperature=doc.temperature
            )
        if self._melt_reranker is not None:
            counts["melt_age_rerank"] = self._melt_reranker.invalidate_cache(
                new_hash, new_policy=self._build_melt_policy(doc)
            )
        if self._rank_logger is not None:
            counts["icefall_rank_log"] = self._rank_logger.invalidate_cache(new_hash)
        return counts

    def get_active_policy(self) -> PolicyVersionSnapshot:
        row = self._store.fetch_one(
            """
            SELECT v.version, v.config_hash, v.policy_json, v.published_by, v.reason, v.created_at_utc
            FROM crag_active_state a
            JOIN crag_policy_versions v ON a.active_version = v.version
            WHERE a.slot_id = 1
            """
        )
        if row is None:
            raise CragPolicyError("POLICY_MISSING", "No active crag policy state found")
        doc = parse_policy_document(json.loads(str(row["policy_json"])))
        status = self._store.status
        return PolicyVersionSnapshot(
            version=int(row["version"]),
            config_hash=str(row["config_hash"]),
            policy=doc,
            published_by=str(row["published_by"]),
            reason=str(row["reason"]),
            created_at_utc=str(row["created_at_utc"]),
            degraded=status.degraded,
            fallback_reason=status.fallback_reason,
        )

    def list_versions(self) -> list[PolicyVersionSnapshot]:
        rows = self._store.fetch_all(
            """
            SELECT version, config_hash, policy_json, published_by, reason, created_at_utc
            FROM crag_policy_versions
            ORDER BY version ASC
            """
        )
        status = self._store.status
        return [
            PolicyVersionSnapshot(
                version=int(r["version"]),
                config_hash=str(r["config_hash"]),
                policy=parse_policy_document(json.loads(str(r["policy_json"]))),
                published_by=str(r["published_by"]),
                reason=str(r["reason"]),
                created_at_utc=str(r["created_at_utc"]),
                degraded=status.degraded,
                fallback_reason=status.fallback_reason,
            )
            for r in rows
        ]

    def publish_policy(
        self,
        new_policy: dict[str, Any] | CragPolicyDocument,
        expected_version: int,
        published_by: str = "chief-guide",
        reason: str = "policy_update",
    ) -> PolicyPublishReceipt:
        doc = new_policy if isinstance(new_policy, CragPolicyDocument) else parse_policy_document(new_policy)
        new_hash = compute_policy_config_hash(doc)
        policy_json = json.dumps(doc.to_canonical_dict(), sort_keys=True, ensure_ascii=False)
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        def _commit(conn: sqlite3.Connection) -> tuple[int, int]:
            cur = conn.execute("SELECT active_version FROM crag_active_state WHERE slot_id = 1").fetchone()
            actual_ver = int(cur["active_version"]) if cur is not None else 0
            if actual_ver != int(expected_version):
                raise StalePolicyVersionError(int(expected_version), actual_ver)
            next_ver = actual_ver + 1
            conn.execute(
                """
                INSERT INTO crag_policy_versions (
                    version, policy_name, config_hash, policy_json,
                    published_by, reason, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (next_ver, doc.policy_name, new_hash, policy_json, published_by, reason, now_utc),
            )
            conn.execute(
                """
                UPDATE crag_active_state
                SET active_version = ?, config_hash = ?, updated_at_utc = ?
                WHERE slot_id = 1
                """,
                (next_ver, new_hash, now_utc),
            )
            return actual_ver, next_ver

        prev_ver, new_ver = self._store.run_immediate(_commit)
        invalidated = self._sync_downstream_caches(new_hash, doc)
        self._store.record_invalidation(new_ver, new_hash, sorted(invalidated.keys()), now_utc)
        status = self._store.status
        return PolicyPublishReceipt(
            version=new_ver,
            previous_version=prev_ver,
            config_hash=new_hash,
            invalidated_targets=invalidated,
            degraded=status.degraded,
            fallback_reason=status.fallback_reason,
            action="PUBLISH",
        )

    def rollback_to_version(
        self,
        target_version: int,
        expected_version: int,
        published_by: str = "chief-guide",
        reason: str = "policy_rollback",
    ) -> PolicyPublishReceipt:
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        def _rollback(conn: sqlite3.Connection) -> tuple[int, int, str, CragPolicyDocument]:
            cur = conn.execute("SELECT active_version FROM crag_active_state WHERE slot_id = 1").fetchone()
            actual_ver = int(cur["active_version"]) if cur is not None else 0
            if actual_ver != int(expected_version):
                raise StalePolicyVersionError(int(expected_version), actual_ver)
            target_row = conn.execute(
                "SELECT policy_name, config_hash, policy_json FROM crag_policy_versions WHERE version = ?",
                (int(target_version),),
            ).fetchone()
            if target_row is None:
                raise CragPolicyError("TARGET_VERSION_NOT_FOUND", f"Policy version {target_version} does not exist")
            next_ver = actual_ver + 1
            cfg_hash = str(target_row["config_hash"])
            policy_json = str(target_row["policy_json"])
            doc = parse_policy_document(json.loads(policy_json))
            conn.execute(
                """
                INSERT INTO crag_policy_versions (
                    version, policy_name, config_hash, policy_json,
                    published_by, reason, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_ver,
                    str(target_row["policy_name"]),
                    cfg_hash,
                    policy_json,
                    published_by,
                    f"{reason}:to_v{target_version}",
                    now_utc,
                ),
            )
            conn.execute(
                """
                UPDATE crag_active_state
                SET active_version = ?, config_hash = ?, updated_at_utc = ?
                WHERE slot_id = 1
                """,
                (next_ver, cfg_hash, now_utc),
            )
            return actual_ver, next_ver, cfg_hash, doc

        prev_ver, new_ver, cfg_hash, doc = self._store.run_immediate(_rollback)
        invalidated = self._sync_downstream_caches(cfg_hash, doc)
        self._store.record_invalidation(new_ver, cfg_hash, sorted(invalidated.keys()), now_utc)
        status = self._store.status
        return PolicyPublishReceipt(
            version=new_ver,
            previous_version=prev_ver,
            config_hash=cfg_hash,
            invalidated_targets=invalidated,
            degraded=status.degraded,
            fallback_reason=status.fallback_reason,
            action="ROLLBACK",
        )
