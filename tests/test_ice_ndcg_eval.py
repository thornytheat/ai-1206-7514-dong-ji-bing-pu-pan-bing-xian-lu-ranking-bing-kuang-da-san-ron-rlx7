import unittest

from ice_climb_rank.ice_ndcg_eval import (
    ALL_NEGATIVE_BUCKET,
    EMPTY_PREDICTIONS,
    EMPTY_RELEVANT_SET,
    EvalQueryRecord,
    IceNdcgEvalService,
)
from ice_climb_rank.ice_ndcg_eval.contracts import IceEvalInputError


class TestIceNdcgEval(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = IceNdcgEvalService()

    def test_perfect_ranking_yields_unit_ndcg_mrr_recall(self) -> None:
        rec = EvalQueryRecord(
            query_id="Q-PERFECT",
            wi_bucket="WI4-5",
            predicted=("P1", "P2", "P3"),
            relevance={"P1": 3.0, "P2": 2.0, "P3": 1.0},
        )
        out = self.svc.evaluate_query(rec, k=3)
        self.assertEqual(out.status_code, "OK")
        self.assertAlmostEqual(out.ndcg_at_k, 1.0, places=9)
        self.assertAlmostEqual(out.mrr, 1.0, places=9)
        self.assertAlmostEqual(out.recall_at_k, 1.0, places=9)

    def test_empty_relevant_empty_predictions_and_all_negative_bucket(self) -> None:
        queries = [
            EvalQueryRecord("Q-EMPTY-REL", "WI6-7", ("P1", "P2"), {}),
            EvalQueryRecord("Q-EMPTY-PRED", "WI2-3", (), {"P1": 3.0, "P2": 2.0}),
            EvalQueryRecord("Q-ALL-NEG", "WI4-5", ("X1", "X2"), {"P1": 3.0, "P2": 2.0}),
            EvalQueryRecord("Q-OK", "WI4-5", ("P2", "P1"), {"P1": 3.0, "P2": 1.0}),
        ]
        summary = self.svc.evaluate_suite(queries, k=3)
        self.assertEqual(summary.total_queries, 4)
        self.assertEqual(summary.evaluable_queries, 3)
        self.assertEqual(summary.empty_relevant_count, 1)
        self.assertEqual(summary.empty_predictions_count, 1)
        self.assertEqual(summary.all_negative_bucket_count, 1)
        by_id = {o.query_id: o for o in summary.query_outcomes}
        self.assertEqual(by_id["Q-EMPTY-REL"].status_code, EMPTY_RELEVANT_SET)
        self.assertEqual(by_id["Q-EMPTY-PRED"].status_code, EMPTY_PREDICTIONS)
        self.assertEqual(by_id["Q-ALL-NEG"].status_code, ALL_NEGATIVE_BUCKET)
        self.assertEqual(by_id["Q-OK"].status_code, "OK")

    def test_duplicate_predictions_do_not_inflate_recall_above_one(self) -> None:
        rec = EvalQueryRecord(
            query_id="Q-DUP",
            wi_bucket="WI4-5",
            predicted=("P1", "P1", "P1"),
            relevance={"P1": 3.0, "P2": 2.0},
        )
        out = self.svc.evaluate_query(rec, k=3)
        self.assertEqual(out.hits_at_k, 1)
        self.assertAlmostEqual(out.recall_at_k, 0.5, places=9)
        self.assertLessEqual(out.ndcg_at_k, 1.0)

    def test_zero_relevance_grades_treated_as_empty_relevant_set(self) -> None:
        rec = EvalQueryRecord("Q-ZEROS", "WI3", ("P1",), {"P1": 0.0, "P2": 0.0})
        out = self.svc.evaluate_query(rec, k=2)
        self.assertEqual(out.status_code, EMPTY_RELEVANT_SET)
        self.assertEqual(out.ndcg_at_k, 0.0)

    def test_bucket_breakdown_aggregates_per_wi_grade(self) -> None:
        summary = self.svc.evaluate_suite(
            [
                {"query_id": "Q1", "wi_bucket": "WI2-3", "predicted": ["A"], "relevance": {"A": 2}},
                {"query_id": "Q2", "wi_bucket": "WI6-7", "predicted": ["B"], "relevance": {}},
            ],
            k=2,
        )
        self.assertIn("WI2-3", summary.bucket_breakdown)
        self.assertIn("WI6-7", summary.bucket_breakdown)
        self.assertEqual(summary.bucket_breakdown["WI2-3"]["mean_ndcg_at_k"], 1.0)
        self.assertEqual(summary.bucket_breakdown["WI6-7"]["empty_relevant_count"], 1)

    def test_invalid_k_and_missing_query_id_raise(self) -> None:
        with self.assertRaises(IceEvalInputError) as ctx_k:
            self.svc.evaluate_suite([], k=0)
        self.assertEqual(ctx_k.exception.code, "INVALID_EVAL_K")
        with self.assertRaises(IceEvalInputError) as ctx_id:
            self.svc.evaluate_suite([{"predicted": [], "relevance": {}}], k=3)
        self.assertEqual(ctx_id.exception.code, "MISSING_QUERY_ID")


if __name__ == "__main__":
    unittest.main()
