from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

EMPTY_RELEVANT_SET: str = "EMPTY_RELEVANT_SET"
EMPTY_PREDICTIONS: str = "EMPTY_PREDICTIONS"
ALL_NEGATIVE_BUCKET: str = "ALL_NEGATIVE_BUCKET"
VALID_EVAL_STATUSES: tuple[str, ...] = (
    "OK",
    EMPTY_RELEVANT_SET,
    EMPTY_PREDICTIONS,
    ALL_NEGATIVE_BUCKET,
)


class IceEvalInputError(ValueError):
    """Raised when evaluation parameters or query payloads are malformed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class EvalQueryRecord:
    query_id: str
    wi_bucket: str
    predicted: tuple[str, ...]
    relevance: dict[str, float]


@dataclass(frozen=True)
class QueryEvalOutcome:
    query_id: str
    wi_bucket: str
    k: int
    status_code: str
    ndcg_at_k: float
    mrr: float
    recall_at_k: float
    relevant_total: int
    hits_at_k: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "wi_bucket": self.wi_bucket,
            "k": self.k,
            "status_code": self.status_code,
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "mrr": round(self.mrr, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "relevant_total": self.relevant_total,
            "hits_at_k": self.hits_at_k,
        }


@dataclass(frozen=True)
class EvalAggregateSummary:
    k: int
    total_queries: int
    evaluable_queries: int
    mean_ndcg_at_k: float
    mean_mrr: float
    mean_recall_at_k: float
    empty_relevant_count: int
    empty_predictions_count: int
    all_negative_bucket_count: int
    bucket_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)
    query_outcomes: tuple[QueryEvalOutcome, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "total_queries": self.total_queries,
            "evaluable_queries": self.evaluable_queries,
            "mean_ndcg_at_k": round(self.mean_ndcg_at_k, 6),
            "mean_mrr": round(self.mean_mrr, 6),
            "mean_recall_at_k": round(self.mean_recall_at_k, 6),
            "empty_relevant_count": self.empty_relevant_count,
            "empty_predictions_count": self.empty_predictions_count,
            "all_negative_bucket_count": self.all_negative_bucket_count,
            "bucket_breakdown": self.bucket_breakdown,
            "query_outcomes": [q.to_dict() for q in self.query_outcomes],
        }
