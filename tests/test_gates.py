"""Tests for the gate interface, M1 (retrieval score) and M2 (NLI) using fakes (no model download)."""

import numpy as np
import pytest

from evidencegate.gate.base import Gate, apply_gate
from evidencegate.gate.nli import NLIGate, entailment_index, make_hypothesis
from evidencegate.gate.retrieval_score import RetrievalScoreGate
from evidencegate.retrieve import RetrievedPassage

ABSTAIN = "I don't know"


def passages(*scores: float) -> list[RetrievedPassage]:
    """Make passages p0, p1, ... with the given retrieval scores."""
    return [RetrievedPassage(f"c{i}", f"p{i}", f"text {i}", s) for i, s in enumerate(scores)]


class FakeNLI:
    """Returns a fixed probability row per premise text, and records what it was called with."""

    def __init__(self, rows: dict[str, list[float]]) -> None:
        self.rows = rows
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, inputs, batch_size, apply_softmax, show_progress_bar):
        self.calls.append(list(inputs))
        assert apply_softmax is True
        return np.array([self.rows[premise] for premise, _ in inputs])


# ---- apply_gate ----

def test_apply_gate_keeps_answer_at_or_above_threshold() -> None:
    assert apply_gate("Paris", 0.5, 0.5, ABSTAIN) == "Paris"


def test_apply_gate_abstains_below_threshold() -> None:
    assert apply_gate("Paris", 0.49, 0.5, ABSTAIN) == ABSTAIN


def test_apply_gate_m0_abstention_stays_abstention_even_with_high_score() -> None:
    assert apply_gate("I don't know.", 0.99, 0.1, ABSTAIN) == ABSTAIN


# ---- M1 ----

def test_m1_returns_top_score() -> None:
    assert RetrievalScoreGate().score("q", passages(0.8, 0.5, 0.3), "a") == pytest.approx(0.8)


def test_m1_uses_max_even_if_unsorted() -> None:
    assert RetrievalScoreGate().score("q", passages(0.2, 0.9), "a") == pytest.approx(0.9)


def test_m1_rejects_empty_passages() -> None:
    with pytest.raises(ValueError):
        RetrievalScoreGate().score("q", [], "a")


# ---- M2 ----

def test_entailment_index_reads_label_names() -> None:
    assert entailment_index({0: "contradiction", 1: "entailment", 2: "neutral"}) == 1
    assert entailment_index({0: "ENTAILMENT", 1: "neutral", 2: "contradiction"}) == 0


def test_entailment_index_rejects_missing_label() -> None:
    with pytest.raises(ValueError):
        entailment_index({0: "LABEL_0", 1: "LABEL_1"})


def test_m2_takes_max_entailment_over_passages() -> None:
    # columns: contradiction, entailment, neutral
    fake = FakeNLI({"text 0": [0.1, 0.2, 0.7], "text 1": [0.0, 0.9, 0.1], "text 2": [0.6, 0.3, 0.1]})
    gate = NLIGate(fake, entail_idx=1)
    assert gate.score("q", passages(0.9, 0.8, 0.7), "a") == pytest.approx(0.9)


def test_m2_sends_passage_as_premise_and_question_answer_as_hypothesis() -> None:
    fake = FakeNLI({"text 0": [0.0, 1.0, 0.0], "text 1": [0.0, 1.0, 0.0]})
    NLIGate(fake, entail_idx=1).score("Who wrote it?", passages(0.5, 0.4), "Shakespeare")
    hypothesis = make_hypothesis("Who wrote it?", "Shakespeare")
    assert fake.calls == [[("text 0", hypothesis), ("text 1", hypothesis)]]   # one batch per question


def test_m2_rejects_empty_passages() -> None:
    with pytest.raises(ValueError):
        NLIGate(FakeNLI({}), entail_idx=1).score("q", [], "a")


def test_both_gates_satisfy_gate_protocol() -> None:
    gates: list[Gate] = [RetrievalScoreGate(), NLIGate(FakeNLI({"text 0": [0, 1, 0]}), 1)]
    for g in gates:
        assert isinstance(g.score("q", passages(0.5), "a"), float)
