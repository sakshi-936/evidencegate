"""Tests for evidencegate.squad (no network needed)."""

import copy
from typing import Any

import pytest

from evidencegate.squad import summarize_squad, validate_squad

TINY_SQUAD: dict[str, Any] = {
    "version": "v2.0",
    "data": [
        {
            "title": "Cats",
            "paragraphs": [
                {
                    "context": "Cats are small domesticated mammals.",
                    "qas": [
                        {
                            "id": "q1",
                            "question": "What are cats?",
                            "is_impossible": False,
                            "answers": [{"text": "small domesticated mammals", "answer_start": 9}],
                        },
                        {
                            "id": "q2",
                            "question": "How many legs do dogs have?",
                            "is_impossible": True,
                            "answers": [],
                        },
                    ],
                }
            ],
        }
    ],
}


def test_validate_accepts_valid() -> None:
    """A well-formed tiny dataset passes validation."""
    validate_squad(TINY_SQUAD)


def test_validate_rejects_wrong_version() -> None:
    """SQuAD 1.1 (or anything not v2.0) is rejected."""
    bad = copy.deepcopy(TINY_SQUAD)
    bad["version"] = "1.1"
    with pytest.raises(ValueError, match="version"):
        validate_squad(bad)


def test_validate_rejects_answerable_without_answer() -> None:
    """An answerable question with an empty answers list is rejected."""
    bad = copy.deepcopy(TINY_SQUAD)
    bad["data"][0]["paragraphs"][0]["qas"][0]["answers"] = []
    with pytest.raises(ValueError, match="q1"):
        validate_squad(bad)


def test_summarize_counts() -> None:
    """Summary counts match the tiny dataset."""
    row = summarize_squad(TINY_SQUAD, name="tiny").iloc[0]
    assert row["articles"] == 1
    assert row["paragraphs"] == 1
    assert row["questions"] == 2
    assert row["answerable"] == 1
    assert row["unanswerable"] == 1
    assert row["unanswerable_frac"] == 0.5
