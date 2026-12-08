"""Hand-computed checks for recall_at_k. These fail until Sakshi implements it."""

import pytest

from evidencegate.evaluate import auroc, recall_at_k, risk_coverage_curve


def test_all_hits_at_rank_one() -> None:
    """Every question's first result is relevant -> recall@1 = 1."""
    retrieved = [["a", "b"], ["c", "d"]]
    relevant = [{"a"}, {"c"}]
    assert recall_at_k(retrieved, relevant, k=1) == 1.0


def test_no_hits() -> None:
    """Nothing relevant retrieved -> recall = 0."""
    retrieved = [["x", "y", "z"]]
    relevant = [{"a"}]
    assert recall_at_k(retrieved, relevant, k=3) == 0.0


def test_hit_only_at_rank_three() -> None:
    """Q1 hits at rank 3, Q2 at rank 1: recall@1 = 0.5, recall@3 = 1.0."""
    retrieved = [["x", "y", "a"], ["b", "z", "w"]]
    relevant = [{"a"}, {"b"}]
    assert recall_at_k(retrieved, relevant, k=1) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)


def test_multiple_relevant_counts_once() -> None:
    """Two relevant ids in the top-k still count as one hit for that question."""
    retrieved = [["a", "b"], ["x", "y"]]
    relevant = [{"a", "b"}, {"c"}]
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)


def test_empty_input() -> None:
    """Decide what an empty input should do; this test expects a ValueError."""
    with pytest.raises(ValueError):
        recall_at_k([], [], k=1)

def test_auroc_perfect_separation() -> None:
    assert auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0


def test_auroc_reversed_is_zero() -> None:
    assert auroc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == 0.0


def test_auroc_ties_count_half() -> None:
    assert auroc([0.5, 0.5], [True, False]) == 0.5


def test_auroc_needs_both_classes() -> None:
    with pytest.raises(ValueError):
        auroc([0.5, 0.6], [True, True])


def test_risk_coverage_hand_computed() -> None:
    # t=0.9 keeps 1 (correct): coverage 1/3, risk 0
    # t=0.6 keeps 2 (1 wrong): coverage 2/3, risk 1/2
    # t=0.3 keeps 3 (1 wrong): coverage 1,   risk 1/3
    cov, risk = risk_coverage_curve([0.9, 0.6, 0.3], [True, True, True], [True, False, True])
    assert cov == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert risk == pytest.approx([0.0, 0.5, 1 / 3])


def test_risk_coverage_ignores_m0_abstentions() -> None:
    # M0 refused the first question, so only the second can ever be answered
    cov, risk = risk_coverage_curve([0.9, 0.1], [False, True], [False, True])
    assert cov == pytest.approx([0.5])
    assert risk == pytest.approx([0.0])