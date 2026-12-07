"""Hand-computed checks for the generation metrics. These fail until Sakshi implements them.

Expected behaviour follows the official SQuAD v2 evaluation script:
normalize = lowercase -> delete punctuation -> remove the words a/an/the -> collapse whitespace.
F1 counts shared tokens with multiplicity (a Counter intersection) and takes
the maximum over all gold answers.
"""

import pytest

from evidencegate.evaluate import abstention_rate, exact_match, f1_score, is_abstention, normalize_answer

ABSTAIN = "I don't know"


# ---------- normalize_answer ----------

def test_normalize_lowercases_and_strips_articles() -> None:
    """'An apple a day' -> 'apple day' (articles removed, whitespace collapsed)."""
    assert normalize_answer("An apple a day") == "apple day"


def test_normalize_deletes_punctuation_without_adding_space() -> None:
    """Official script deletes punctuation characters: 'Eiffel-Tower!' -> 'eiffeltower'."""
    assert normalize_answer("The  Eiffel-Tower!") == "eiffeltower"


def test_normalize_keeps_articles_inside_words() -> None:
    """'the' is only removed as a whole word, so 'theatre' and 'Athens' survive."""
    assert normalize_answer("the theatre in Athens") == "theatre in athens"


# ---------- exact_match ----------

def test_exact_match_after_normalization() -> None:
    """'the Eiffel Tower.' vs 'Eiffel Tower' -> 1.0."""
    assert exact_match("the Eiffel Tower.", ["Eiffel Tower"]) == 1.0


def test_exact_match_takes_max_over_golds() -> None:
    """Matches the second gold answer -> 1.0."""
    assert exact_match("Normans", ["Norman people", "the Normans"]) == 1.0


def test_exact_match_partial_is_zero() -> None:
    """Extra word -> not exact."""
    assert exact_match("Paris, France", ["Paris"]) == 0.0


# ---------- f1_score ----------

def test_f1_perfect() -> None:
    """Identical after normalization -> 1.0."""
    assert f1_score("The Eiffel Tower", ["eiffel tower"]) == pytest.approx(1.0)


def test_f1_extra_token() -> None:
    """pred {paris, france}, gold {paris}: P = 1/2, R = 1, F1 = 2*(1/2*1)/(3/2) = 2/3."""
    assert f1_score("Paris, France", ["Paris"]) == pytest.approx(2 / 3)


def test_f1_partial_overlap() -> None:
    """pred [norman, conquest, of, england], gold [conquest, of, england, by, normans].
    Shared = 3, P = 3/4, R = 3/5, F1 = 2*0.45/1.35 = 2/3.
    """
    assert f1_score("Norman conquest of England", ["conquest of England by Normans"]) == pytest.approx(2 / 3)


def test_f1_max_over_golds() -> None:
    """'in 1066' vs '1066' -> 2/3; vs 'the year 1066' ('year 1066') -> 1/2. Max = 2/3."""
    assert f1_score("in 1066", ["the year 1066", "1066"]) == pytest.approx(2 / 3)


def test_f1_repeated_tokens_counted_once_per_gold_copy() -> None:
    """pred [cat, cat], gold [cat]: shared = min(2, 1) = 1, P = 1/2, R = 1, F1 = 2/3."""
    assert f1_score("cat cat", ["cat"]) == pytest.approx(2 / 3)


def test_f1_no_overlap() -> None:
    """No shared tokens -> 0."""
    assert f1_score("London", ["Paris"]) == 0.0


# ---------- is_abstention ----------

@pytest.mark.parametrize(
    "answer",
    ["I don't know", "I don't know.", "i don't know", "  I don't know.\n", "I don’t know"],
)
def test_abstention_variants(answer: str) -> None:
    """Case, trailing punctuation, whitespace and a curly apostrophe still count as abstaining."""
    assert is_abstention(answer, ABSTAIN)


@pytest.mark.parametrize("answer", ["Paris", "1066", "the Normans"])
def test_real_answers_are_not_abstentions(answer: str) -> None:
    """A real answer is not an abstention."""
    assert not is_abstention(answer, ABSTAIN)


# Your call (no test yet): "I do not know" and "I don't know, but probably Paris".
# Decide, write it down in LEARNING.md, and add a test for your decision.


# ---------- abstention_rate ----------

def test_abstention_rate_half() -> None:
    """2 of 4 abstained -> 0.5."""
    assert abstention_rate([True, False, False, True]) == pytest.approx(0.5)


def test_abstention_rate_none() -> None:
    """Nobody abstained -> 0.0."""
    assert abstention_rate([False, False, False]) == 0.0


def test_abstention_rate_empty_raises() -> None:
    """Same convention as recall_at_k: empty input is an error, not 0."""
    with pytest.raises(ValueError):
        abstention_rate([])

def test_do_not_know_counts_as_abstention() -> None:
    assert is_abstention("I do not know.", ABSTAIN) is True


def test_hedged_answer_is_not_abstention() -> None:
    assert is_abstention("I don't know, but probably Paris", ABSTAIN) is False

