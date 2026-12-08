from __future__ import annotations

import math
from typing import Any, Sequence

from .contracts import (
    ALL_NEGATIVE_BUCKET,
    EMPTY_PREDICTIONS,
    EMPTY_RELEVANT_SET,
    EvalAggregateSummary,
    EvalQueryRecord,
    IceEvalInputError,
    QueryEvalOutcome,
)


def compute_dcg_at_k(gains: Sequence[float], k: int) -> float:
    if k < 1:
        raise IceEvalInputError("INVALID_EVAL_K", f"k must be >= 1, got {k}")
    dcg = 0.0
    for idx, gain in enumerate(gains[:k]):
        g = max(0.0, float(gain))
        if g > 0.0:
            dcg += (math.pow(2.0, g) - 1.0) / math.log2(idx + 2.0)
    return dcg


def parse_eval_query(raw: dict[str, Any]) -> EvalQueryRecord:
    qid = str(raw.get("query_id", "")).strip()
    if not qid:
        raise IceEvalInputError("MISSING_QUERY_ID", "Eval query missing query_id")
    bucket = str(raw.get("wi_bucket", "UNSPECIFIED")).strip() or "UNSPECIFIED"
    predicted_raw = raw.get("predicted", [])
    if not isinstance(predicted_raw, (list, tuple)):
        raise IceEvalInputError("INVALID_PREDICTED", f"predicted must be list for {qid}")
    rel_raw = raw.get("relevance", {})
    if not isinstance(rel_raw, dict):
        raise IceEvalInputError("INVALID_RELEVANCE", f"relevance must be mapping for {qid}")
    rel_clean: dict[str, float] = {}
    for pid, val in rel_raw.items():
        score = float(val)
        if not math.isfinite(score):
            raise IceEvalInputError("INVALID_RELEVANCE_SCORE", f"Non-finite relevance for {pid}")
        rel_clean[str(pid)] = max(0.0, score)
    return EvalQueryRecord(
        query_id=qid,
        wi_bucket=bucket,
        predicted=tuple(str(p) for p in predicted_raw),
        relevance=rel_clean,
    )


class IceNdcgEvalService:
    """Safe offline ranking evaluator handling empty relevant, empty prediction, and all-negative buckets."""

    def evaluate_query(self, record: EvalQueryRecord, k: int = 5) -> QueryEvalOutcome:
        if k < 1:
            raise IceEvalInputError("INVALID_EVAL_K", f"k must be >= 1, got {k}")

        positive_rel = {pid: grade for pid, grade in record.relevance.items() if grade > 0.0}
        relevant_total = len(positive_rel)

        if relevant_total == 0:
            return QueryEvalOutcome(
                query_id=record.query_id,
                wi_bucket=record.wi_bucket,
                k=k,
                status_code=EMPTY_RELEVANT_SET,
                ndcg_at_k=0.0,
                mrr=0.0,
                recall_at_k=0.0,
                relevant_total=0,
                hits_at_k=0,
            )

        if not record.predicted:
            return QueryEvalOutcome(
                query_id=record.query_id,
                wi_bucket=record.wi_bucket,
                k=k,
                status_code=EMPTY_PREDICTIONS,
                ndcg_at_k=0.0,
                mrr=0.0,
                recall_at_k=0.0,
                relevant_total=relevant_total,
                hits_at_k=0,
            )

        # Deduplicate predictions preserving first occurrence rank
        seen: set[str] = set()
        dedup_preds: list[str] = []
        for pid in record.predicted:
            if pid not in seen:
                seen.add(pid)
                dedup_preds.append(pid)

        top_preds = dedup_preds[:k]
        pred_gains = [positive_rel.get(pid, 0.0) for pid in top_preds]
        ideal_gains = sorted(positive_rel.values(), reverse=True)
        idcg = compute_dcg_at_k(ideal_gains, k)
        dcg = compute_dcg_at_k(pred_gains, k)
        ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

        hits_at_k = sum(1 for pid in top_preds if pid in positive_rel)
        recall = hits_at_k / float(relevant_total)

        mrr = 0.0
        for idx, pid in enumerate(dedup_preds, start=1):
            if pid in positive_rel:
                mrr = 1.0 / float(idx)
                break

        status = ALL_NEGATIVE_BUCKET if hits_at_k == 0 and mrr == 0.0 else "OK"
        return QueryEvalOutcome(
            query_id=record.query_id,
            wi_bucket=record.wi_bucket,
            k=k,
            status_code=status,
            ndcg_at_k=ndcg,
            mrr=mrr,
            recall_at_k=recall,
            relevant_total=relevant_total,
            hits_at_k=hits_at_k,
        )

    def evaluate_suite(
        self, queries: Sequence[EvalQueryRecord | dict[str, Any]], k: int = 5
    ) -> EvalAggregateSummary:
        if k < 1:
            raise IceEvalInputError("INVALID_EVAL_K", f"k must be >= 1, got {k}")
        parsed = [
            q if isinstance(q, EvalQueryRecord) else parse_eval_query(q)
            for q in queries
        ]
        outcomes = [self.evaluate_query(q, k=k) for q in parsed]

        empty_rel_cnt = sum(1 for o in outcomes if o.status_code == EMPTY_RELEVANT_SET)
        empty_pred_cnt = sum(1 for o in outcomes if o.status_code == EMPTY_PREDICTIONS)
        all_neg_cnt = sum(1 for o in outcomes if o.status_code == ALL_NEGATIVE_BUCKET)

        evaluable = [o for o in outcomes if o.status_code != EMPTY_RELEVANT_SET]
        denom = float(len(evaluable))
        mean_ndcg = (sum(o.ndcg_at_k for o in evaluable) / denom) if denom > 0.0 else 0.0
        mean_mrr = (sum(o.mrr for o in evaluable) / denom) if denom > 0.0 else 0.0
        mean_recall = (sum(o.recall_at_k for o in evaluable) / denom) if denom > 0.0 else 0.0

        buckets: dict[str, list[QueryEvalOutcome]] = {}
        for o in outcomes:
            buckets.setdefault(o.wi_bucket, []).append(o)

        breakdown: dict[str, dict[str, Any]] = {}
        for bname, items in sorted(buckets.items()):
            eval_items = [x for x in items if x.status_code != EMPTY_RELEVANT_SET]
            b_denom = float(len(eval_items))
            breakdown[bname] = {
                "total": len(items),
                "evaluable": len(eval_items),
                "mean_ndcg_at_k": round(sum(x.ndcg_at_k for x in eval_items) / b_denom, 6)
                if b_denom > 0.0
                else 0.0,
                "empty_relevant_count": sum(1 for x in items if x.status_code == EMPTY_RELEVANT_SET),
                "empty_predictions_count": sum(1 for x in items if x.status_code == EMPTY_PREDICTIONS),
                "all_negative_bucket_count": sum(1 for x in items if x.status_code == ALL_NEGATIVE_BUCKET),
            }

        return EvalAggregateSummary(
            k=k,
            total_queries=len(outcomes),
            evaluable_queries=len(evaluable),
            mean_ndcg_at_k=mean_ndcg,
            mean_mrr=mean_mrr,
            mean_recall_at_k=mean_recall,
            empty_relevant_count=empty_rel_cnt,
            empty_predictions_count=empty_pred_cnt,
            all_negative_bucket_count=all_neg_cnt,
            bucket_breakdown=breakdown,
            query_outcomes=tuple(outcomes),
        )
