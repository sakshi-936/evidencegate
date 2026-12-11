"""Tests for the cheap M4 features (hand-computed cases)."""

import math

import pytest

from evidencegate.gate.features import (answer_in_passages, article_title, mean_top_k, n_distinct_articles,
                                        question_overlap, retrieval_gap, safe_logit)
from evidencegate.retrieve import RetrievedPassage, check_same_passages


def test_safe_logit_values_and_clipping() -> None:
    assert safe_logit(0.5) == pytest.approx(0.0)
    assert safe_logit(0.9) == pytest.approx(math.log(9))
    assert safe_logit(0.0) == pytest.approx(math.log(1e-6 / (1 - 1e-6)))   # finite, not -inf
    assert safe_logit(1.0) == pytest.approx(-safe_logit(0.0))


def test_safe_logit_rejects_non_probabilities() -> None:
    with pytest.raises(ValueError):
        safe_logit(1.5)


def test_retrieval_gap_and_mean() -> None:
    scores = [0.8, 0.5, 0.4, 0.3, 0.0]
    assert retrieval_gap(scores) == pytest.approx(0.3)
    assert mean_top_k(scores, 5) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        retrieval_gap([0.8])
    with pytest.raises(ValueError):
        mean_top_k(scores, 6)


def test_article_title_handles_hash_in_title() -> None:
    assert article_title("Normans#3#0") == "Normans"
    assert article_title("C#_(programming)#2#1") == "C#_(programming)"
    with pytest.raises(ValueError):
        article_title("Normans")


def test_n_distinct_articles() -> None:
    assert n_distinct_articles(["A#0#0", "A#1#0", "B#0#0", "A#0#1", "C#2#0"]) == 3


def test_answer_in_passages_uses_squad_normalisation_and_whole_words() -> None:
    passages = ["The Normans came from Normandy.", "Unrelated text."]
    assert answer_in_passages("the Normans,", passages)
    assert not answer_in_passages("Norman", passages)        # part of a word does not count
    assert not answer_in_passages("Vikings", passages)
    assert not answer_in_passages("", passages)


def test_question_overlap_ignores_stopwords() -> None:
    # Content words: {normans, come, from?} -> "from" is a stopword, so {normans, come}; only "normans" is present.
    assert question_overlap("Where did the Normans come from?", "The Normans lived in France.") == pytest.approx(0.5)
    assert question_overlap("What is it?", "anything") == 0.0


def test_check_same_passages() -> None:
    def ps(*ids: str) -> list[RetrievedPassage]:
        return [RetrievedPassage(i, i.rsplit("#", 1)[0], "", 0.0) for i in ids]

    check_same_passages(["A#0#0|B#0#0"], [ps("A#0#0", "B#0#0")])
    with pytest.raises(ValueError):
        check_same_passages(["A#0#0|B#0#0"], [ps("B#0#0", "A#0#0")])   # same passages, wrong order
