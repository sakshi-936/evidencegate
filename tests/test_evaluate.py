"""Hand-computed checks for recall_at_k. These fail until Sakshi implements it."""

import pytest

from evidencegate.evaluate import recall_at_k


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
