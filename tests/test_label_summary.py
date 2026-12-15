"""Tests for validating and counting the week-7 hand labels."""

import pandas as pd

from evidencegate.error_analysis import count_labels, validate_labels

ALLOWED = {"hallucination": ["H-distractor", "other"], "over_refusal": ["O-paraphrase", "other"]}
POOLS = pd.DataFrame({"failure_type": ["hallucination", "over_refusal"], "pool_size": [133, 29]})


def sheet(categories: list[str], types: list[str]) -> pd.DataFrame:
    """A minimal labelled sheet."""
    return pd.DataFrame({"row": range(1, len(types) + 1), "failure_type": types, "category": categories})


def test_validate_accepts_good_labels_with_spaces() -> None:
    s = sheet([" H-distractor", "other", "O-paraphrase "], ["hallucination", "hallucination", "over_refusal"])
    assert validate_labels(s, ALLOWED) == []


def test_validate_reports_empty_unknown_and_wrong_type() -> None:
    s = sheet(["", "H-typo", "H-distractor"], ["hallucination", "hallucination", "over_refusal"])
    problems = validate_labels(s, ALLOWED)
    assert len(problems) == 3
    assert "row 1" in problems[0] and "empty" in problems[0]
    assert "row 2" in problems[1] and "H-typo" in problems[1]
    assert "row 3" in problems[2] and "over_refusal" in problems[2]


def test_count_labels_includes_zeros_and_shares() -> None:
    s = sheet(["H-distractor", "H-distractor", "other", "O-paraphrase"],
              ["hallucination", "hallucination", "hallucination", "over_refusal"])
    out = count_labels(s, ALLOWED, POOLS)
    h = out[out["failure_type"] == "hallucination"].set_index("category")
    assert h.loc["H-distractor", "n"] == 2 and h.loc["other", "n"] == 1
    assert h.loc["H-distractor", "share_of_type"] == round(2 / 3, 4)
    assert (h["sample_size"] == 3).all() and (h["pool_size"] == 133).all()
    o = out[out["failure_type"] == "over_refusal"].set_index("category")
    assert o.loc["other", "n"] == 0
    assert out.groupby("failure_type")["n"].sum().to_dict() == {"hallucination": 3, "over_refusal": 1}
