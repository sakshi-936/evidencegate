"""Tests for the week-7 labelling sheet helpers (tiny hand-made tables, no real data)."""

import pandas as pd
import pytest

from evidencegate.error_analysis import (add_failure_columns, failure_type, passage_columns, pool_table,
                                         require_new_file, sample_failures, shorten_passage)


def test_failure_type_covers_every_case() -> None:
    assert failure_type(sufficient=False, m4_abstained=False, exact_match=float("nan")) == "hallucination"
    assert failure_type(sufficient=False, m4_abstained=True, exact_match=float("nan")) is None
    assert failure_type(sufficient=True, m4_abstained=True, exact_match=1.0) == "over_refusal"
    assert failure_type(sufficient=True, m4_abstained=False, exact_match=0.0) == "wrong_answer"
    assert failure_type(sufficient=True, m4_abstained=False, exact_match=1.0) is None


def fake_table() -> pd.DataFrame:
    """Eight questions: two of each failure type plus two handled correctly."""
    return pd.DataFrame({
        "id": list("abcdefgh"),
        "sufficient":   [False, False, True, True, True, True, True, False],
        "m0_abstained": [False, False, True, False, False, False, False, True],
        "exact_match":  [None, None, 1.0, 1.0, 0.0, 0.0, 1.0, None],
    })


def test_add_failure_columns_and_abstained_by() -> None:
    m4 = [False, False, True, True, False, False, False, True]
    out = add_failure_columns(fake_table(), m4)
    assert out["failure_type"].tolist() == ["hallucination", "hallucination", "over_refusal", "over_refusal",
                                            "wrong_answer", "wrong_answer", "", ""]
    assert out["abstained_by"].tolist() == ["", "", "M0", "gate", "", "", "", ""]


def test_sampling_is_seeded_capped_and_grouped() -> None:
    df = add_failure_columns(fake_table(), [False, False, True, True, False, False, False, True])
    sizes = {"hallucination": 1, "over_refusal": 5, "wrong_answer": 2}   # 5 > pool of 2: take all
    a, b = sample_failures(df, sizes, seed=42), sample_failures(df, sizes, seed=42)
    assert a["id"].tolist() == b["id"].tolist()
    assert a["failure_type"].tolist() == ["hallucination", "over_refusal", "over_refusal",
                                          "wrong_answer", "wrong_answer"]
    pools = pool_table(df, a, seed=42)
    assert pools["pool_size"].tolist() == [2, 2, 2]
    assert pools["sample_size"].tolist() == [1, 2, 2]


def test_shorten_passage_keeps_short_text_and_flattens_newlines() -> None:
    assert shorten_passage("one\ntwo   three", ["x"], 50) == "one two three"


def test_shorten_passage_centres_on_gold_answer() -> None:
    text = "a" * 200 + " Möngke Khan " + "b" * 200
    short = shorten_passage(text, ["möngke khan"], 60)
    assert "Möngke Khan" in short
    assert short.startswith("…") and short.endswith("…")
    assert len(short) <= 60 + 2


def test_shorten_passage_without_answer_keeps_start() -> None:
    short = shorten_passage("start " + "x" * 100, ["absent"], 20)
    assert short.startswith("start") and short.endswith("…") and not short.startswith("…")


def test_passage_columns_rank_order_and_missing_id() -> None:
    texts = {"A#0#0": "alpha text", "B#1#0": "beta text"}
    cols = passage_columns("A#0#0|B#1#0", "alpha || x", texts, 100)
    assert cols == {"p1": "[A#0#0] alpha text", "p2": "[B#1#0] beta text", "p3": "", "p4": "", "p5": ""}
    with pytest.raises(KeyError):
        passage_columns("Z#9#9", "", texts, 100)


def test_passage_columns_falls_back_to_m0_answer_without_gold() -> None:
    texts = {"A#0#0": "x" * 200 + " Kublai Khan " + "y" * 200}
    no_gold = passage_columns("A#0#0", "", texts, 60, fallback_answer="Kublai Khan.")
    assert "Kublai Khan" in no_gold["p1"]
    with_gold = passage_columns("A#0#0", "absent", texts, 60, fallback_answer="Kublai Khan.")
    assert "Kublai Khan" not in with_gold["p1"]   # gold answers take priority


def test_require_new_file_refuses_existing(tmp_path) -> None:
    path = tmp_path / "sheet.csv"
    assert require_new_file(path) == path
    path.write_text("labels", encoding="utf-8")
    with pytest.raises(FileExistsError):
        require_new_file(path)
