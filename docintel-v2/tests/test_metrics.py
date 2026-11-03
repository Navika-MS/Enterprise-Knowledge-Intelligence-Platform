import math

from evaluation.metrics import (completeness, ndcg_at_k, numerical_accuracy, precision_at_k, recall_at_k,
                                    reciprocal_rank, retrieval_scores)

R = [("a", 1), ("b", 2), ("a", 3), ("c", 1)]
REL = {("b", 2), ("c", 1)}


def test_rank_metrics():
    assert precision_at_k(R, REL, 2) == 0.5
    assert recall_at_k(R, REL, 2) == 0.5
    assert recall_at_k(R, REL, 4) == 1.0
    assert reciprocal_rank(R, REL) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert abs(ndcg_at_k(R, REL, 4) - expected) < 1e-9


def test_duplicate_pages_count_once():
    s = retrieval_scores([("b", 2), ("b", 2), ("c", 1)], REL)
    assert s["P@1"] == 1.0 and s["R@3"] == 1.0 and s["MRR"] == 1.0


def test_answer_checks():
    assert completeness(["24 days", "12 days"], "You get 24 days of leave and 12 days sick leave") == 1.0
    assert completeness(["24 days", "12 days"], "You get 24 days of leave") == 0.5
    assert numerical_accuracy([63], "Total revenue was USD 63.0 million") == 1.0
    assert numerical_accuracy([14400], "The bonus is $14,400") == 1.0
    assert numerical_accuracy([15.79], "growth of 15.8%") == 1.0
