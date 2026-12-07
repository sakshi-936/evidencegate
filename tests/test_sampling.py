"""Tests for question sampling and the sufficiency label."""

from typing import Any

import pytest

from evidencegate.sampling import balanced_sample, label_sufficiency, split_questions


def make_questions(n_answerable: int, n_unanswerable: int) -> list[dict[str, Any]]:
    """Fake question rows with predictable ids."""
    rows = [{"id": f"a{i:03d}", "is_impossible": False} for i in range(n_answerable)]
    rows += [{"id": f"u{i:03d}", "is_impossible": True} for i in range(n_unanswerable)]
    return rows


def test_split_questions_keeps_both_kinds_and_filters_titles() -> None:
    """Only questions from chosen titles; unanswerable ones have empty answers."""
    data = {
        "data": [
            {"title": "A", "paragraphs": [{"context": "c", "qas": [
                {"id": "1", "question": "q1", "is_impossible": False, "answers": [{"text": "x", "answer_start": 0}]},
                {"id": "2", "question": "q2", "is_impossible": True, "answers": []},
            ]}]},
            {"title": "B", "paragraphs": [{"context": "c", "qas": [
                {"id": "3", "question": "q3", "is_impossible": False, "answers": [{"text": "y", "answer_start": 0}]},
            ]}]},
        ]
    }
    rows = split_questions(data, {"A"})
    assert [r["id"] for r in rows] == ["1", "2"]
    assert rows[0]["answers"] == ["x"] and rows[0]["paragraph_id"] == "A#0"
    assert rows[1]["is_impossible"] and rows[1]["answers"] == []


def test_balanced_sample_is_half_and_half() -> None:
    """n = 10 -> 5 answerable, 5 unanswerable, alternating A, U."""
    sample = balanced_sample(make_questions(50, 50), 10, seed=42)
    flags = [q["is_impossible"] for q in sample]
    assert flags == [False, True] * 5


def test_balanced_sample_same_seed_same_sample() -> None:
    """Same seed -> identical sample, even if input order differs."""
    questions = make_questions(30, 30)
    a = balanced_sample(questions, 20, seed=1)
    b = balanced_sample(list(reversed(questions)), 20, seed=1)
    assert [q["id"] for q in a] == [q["id"] for q in b]


def test_balanced_sample_different_seed_differs() -> None:
    """Different seed -> (almost surely) a different sample."""
    questions = make_questions(30, 30)
    assert [q["id"] for q in balanced_sample(questions, 20, 1)] != [q["id"] for q in balanced_sample(questions, 20, 2)]


def test_balanced_sample_prefix_property() -> None:
    """The sample of 10 is exactly the first 10 of the sample of 40."""
    questions = make_questions(30, 30)
    small = balanced_sample(questions, 10, seed=42)
    large = balanced_sample(questions, 40, seed=42)
    assert [q["id"] for q in small] == [q["id"] for q in large[:10]]


def test_balanced_sample_too_large_raises() -> None:
    """Asking for more than either group holds is an error."""
    with pytest.raises(ValueError):
        balanced_sample(make_questions(3, 10), 10, seed=0)


def test_label_sufficiency_case_insensitive_hit() -> None:
    """Gold answer appears in the second passage (different case) -> sufficient."""
    assert label_sufficiency(["nothing here", "Built by the NORMANS in 1066."], ["Normans"])


def test_label_sufficiency_miss() -> None:
    """Gold answer in no passage -> insufficient."""
    assert not label_sufficiency(["about Paris", "about Rome"], ["London"])


def test_label_sufficiency_unanswerable_is_insufficient() -> None:
    """No gold answers (unanswerable question) -> always insufficient."""
    assert not label_sufficiency(["anything at all"], [])
