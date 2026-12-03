"""Metric maths, checked against rankings whose answers can be worked out by hand."""

import math

import pytest

from evals.harness.metrics import (
    aggregate,
    duplicate_rate,
    hit_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

A, B, C, D = "a", "b", "c", "d"


class TestHitAtK:
    def test_hit_inside_k(self):
        assert hit_at_k([C, A, D], {A}, k=3) == 1.0

    def test_relevant_just_outside_k(self):
        assert hit_at_k([C, D, A], {A}, k=2) == 0.0

    def test_no_relevant_retrieved(self):
        assert hit_at_k([C, D], {A}, k=10) == 0.0

    def test_empty_relevant_is_an_error_not_a_zero(self):
        # An unanswerable question has no right page, so the metric is
        # undefined rather than failed. Returning 0.0 would quietly drag the
        # average down and make the system look worse than it is.
        with pytest.raises(ValueError):
            hit_at_k([A], set(), k=1)


class TestRecallAtK:
    def test_finds_one_of_two(self):
        assert recall_at_k([A, C], {A, B}, k=2) == 0.5

    def test_finds_both(self):
        assert recall_at_k([A, B, C], {A, B}, k=3) == 1.0

    def test_duplicates_do_not_inflate(self):
        # The whole point: three copies of page A is one page found.
        assert recall_at_k([A, A, A], {A, B}, k=3) == 0.5

    def test_truncates_at_k(self):
        assert recall_at_k([C, C, A], {A}, k=2) == 0.0


class TestReciprocalRank:
    def test_first_position(self):
        assert reciprocal_rank([A, B], {A}) == 1.0

    def test_third_position(self):
        assert reciprocal_rank([C, D, A], {A}) == pytest.approx(1 / 3)

    def test_missing(self):
        assert reciprocal_rank([C, D], {A}) == 0.0

    def test_takes_the_first_of_several(self):
        assert reciprocal_rank([C, B, A], {A, B}) == 0.5


class TestNdcgAtK:
    def test_perfect_ranking_is_one(self):
        assert ndcg_at_k([A, B], {A, B}, k=2) == pytest.approx(1.0)

    def test_single_hit_at_rank_two(self):
        # DCG = 1/log2(3); IDCG = 1/log2(2) = 1
        assert ndcg_at_k([C, A], {A}, k=2) == pytest.approx(1 / math.log2(3))

    def test_duplicate_earns_no_second_gain(self):
        # [A, A] must score the same as [A, C]: the copy adds nothing.
        assert ndcg_at_k([A, A], {A}, k=2) == pytest.approx(ndcg_at_k([A, C], {A}, k=2))

    def test_order_matters(self):
        early = ndcg_at_k([A, C, D], {A}, k=3)
        late = ndcg_at_k([C, D, A], {A}, k=3)
        assert early > late

    def test_idcg_capped_by_k(self):
        # Two relevant pages but only one slot: finding one is a perfect score.
        assert ndcg_at_k([A], {A, B}, k=1) == pytest.approx(1.0)


class TestDuplicateRate:
    def test_all_distinct(self):
        assert duplicate_rate([A, B, C], k=3) == 0.0

    def test_all_identical(self):
        assert duplicate_rate([A, A, A], k=3) == pytest.approx(2 / 3)

    def test_half_duplicated(self):
        assert duplicate_rate([A, A, B, B], k=4) == 0.5

    def test_empty(self):
        assert duplicate_rate([], k=5) == 0.0


class TestAggregate:
    def test_means_numeric_fields_only(self):
        rows = [
            {"question": "q1", "recall": 1.0, "mrr": 0.5},
            {"question": "q2", "recall": 0.0, "mrr": 0.25},
        ]
        assert aggregate(rows) == {"recall": 0.5, "mrr": 0.375}

    def test_empty_input(self):
        assert aggregate([]) == {}
