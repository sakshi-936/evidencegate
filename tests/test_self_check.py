"""Tests for M3 (LLM self-check) and passage lookup, using a fake Ollama client (no model needed)."""

import math

import pytest

from evidencegate.gate.base import Gate
from evidencegate.gate.self_check import (
    SelfCheckGate,
    normalize_token,
    parse_rating,
    self_check_fingerprint,
    yes_no_probabilities,
    yes_score,
)
from evidencegate.ingest import Chunk
from evidencegate.m0 import passages_by_id
from evidencegate.retrieve import RetrievedPassage

TEMPLATE = "Passages:\n{passages}\nQuestion: {question}\nReply:"


def cand(token: str, p: float) -> dict:
    """One top-logprob candidate with probability p."""
    return {"token": token, "logprob": math.log(p)}


class FakeOllama:
    """Returns a canned response and records every call."""

    def __init__(self, response: dict) -> None:
        self.response = response
        self.calls: list[dict] = []

    def generate(self, model, prompt, options, **kwargs):
        self.calls.append({"model": model, "prompt": prompt, "options": options, **kwargs})
        return self.response


def logprob_response(*cands: dict) -> dict:
    return {"response": cands[0]["token"], "logprobs": [{"token": cands[0]["token"], "logprob": cands[0]["logprob"],
                                                          "top_logprobs": list(cands)}]}


# ---- token helpers ----

def test_normalize_token_strips_case_space_and_punctuation() -> None:
    assert normalize_token(' "Yes.') == "yes"
    assert normalize_token("NO") == "no"


def test_yes_no_probabilities_adds_spelling_variants() -> None:
    p_yes, p_no = yes_no_probabilities([cand("Yes", 0.6), cand(" yes", 0.1), cand("YES", 0.05),
                                        cand("No", 0.2), cand("Answer", 0.05)])
    assert p_yes == pytest.approx(0.75)
    assert p_no == pytest.approx(0.2)


def test_yes_no_probabilities_ignores_words_that_only_start_with_yes() -> None:
    assert yes_no_probabilities([cand("Yesterday", 0.5), cand("None", 0.3)]) == (0.0, 0.0)


def test_yes_score_renormalizes_over_yes_and_no() -> None:
    assert yes_score(0.6, 0.2) == pytest.approx(0.75)


def test_yes_score_none_when_neither_appears() -> None:
    assert yes_score(0.0, 0.0) is None


def test_parse_rating() -> None:
    assert parse_rating("4") == 4
    assert parse_rating(" Rating: 2.") == 2
    assert parse_rating("7 or 0") is None
    assert parse_rating("none") is None


# ---- gate ----

def test_logprob_mode_scores_and_requests_logprobs() -> None:
    fake = FakeOllama(logprob_response(cand("Yes", 0.6), cand("No", 0.2), cand("Maybe", 0.2)))
    gate = SelfCheckGate(fake, "m", {"temperature": 0, "num_predict": 1}, TEMPLATE, "logprob", top_logprobs=10)
    r = gate.ask("Who?", ["alpha", "beta"])
    assert r["score"] == pytest.approx(0.75)
    assert r["usable"] is True
    call = fake.calls[0]
    assert call["logprobs"] is True and call["top_logprobs"] == 10
    assert call["options"] == {"temperature": 0, "num_predict": 1}


def test_prompt_has_every_passage_in_rank_order() -> None:
    fake = FakeOllama(logprob_response(cand("No", 0.9)))
    SelfCheckGate(fake, "m", {}, TEMPLATE, "logprob").ask("Who?", ["alpha", "beta", "gamma"])
    prompt = fake.calls[0]["prompt"]
    assert prompt.index("[1] alpha") < prompt.index("[2] beta") < prompt.index("[3] gamma")
    assert "Question: Who?" in prompt


def test_logprob_mode_flags_unusable_reply() -> None:
    fake = FakeOllama(logprob_response(cand("Answer", 0.9), cand("The", 0.1)))
    r = SelfCheckGate(fake, "m", {}, TEMPLATE, "logprob").ask("q", ["p"])
    assert r["usable"] is False and r["score"] is None


def test_logprob_mode_fails_loudly_without_logprobs() -> None:
    fake = FakeOllama({"response": "Yes", "logprobs": None})
    with pytest.raises(RuntimeError):
        SelfCheckGate(fake, "m", {}, TEMPLATE, "logprob").ask("q", ["p"])


def test_rating_mode() -> None:
    gate = SelfCheckGate(FakeOllama({"response": "4"}), "m", {}, TEMPLATE, "rating")
    r = gate.ask("q", ["p"])
    assert r["score"] == 4.0 and r["rating"] == 4 and r["usable"] is True
    assert "logprobs" not in gate.client.calls[0]


def test_rating_mode_flags_unusable_reply() -> None:
    r = SelfCheckGate(FakeOllama({"response": "Sure"}), "m", {}, TEMPLATE, "rating").ask("q", ["p"])
    assert r["usable"] is False and r["score"] is None


def test_rejects_unknown_mode_and_empty_passages() -> None:
    with pytest.raises(ValueError):
        SelfCheckGate(FakeOllama({}), "m", {}, TEMPLATE, "vibes")
    with pytest.raises(ValueError):
        SelfCheckGate(FakeOllama({}), "m", {}, TEMPLATE, "rating").ask("q", [])


def test_satisfies_gate_protocol_and_ignores_answer() -> None:
    fake = FakeOllama(logprob_response(cand("Yes", 0.5), cand("No", 0.5)))
    gate: Gate = SelfCheckGate(fake, "m", {}, TEMPLATE, "logprob")
    s = gate.score("q", [RetrievedPassage("c0", "p0", "text", 0.9)], "some answer")
    assert s == pytest.approx(0.5)
    assert "some answer" not in fake.calls[0]["prompt"]


def test_score_is_nan_when_unusable() -> None:
    gate = SelfCheckGate(FakeOllama({"response": "Sure"}), "m", {}, TEMPLATE, "rating")
    assert math.isnan(gate.score("q", [RetrievedPassage("c0", "p0", "text", 0.9)], "a"))


# ---- fingerprint ----

def sc_cfg(**changes) -> dict:
    cfg = {"model": "m", "mode": "logprob", "top_logprobs": 10, "options": {"temperature": 0},
           "num_thread": 2, "pause_seconds": 0.0,
           "modes": {"logprob": {"num_predict": 1, "prompt_template": TEMPLATE}}}
    cfg.update(changes)
    return cfg


def test_fingerprint_changes_with_prompt_but_not_with_cooling_settings() -> None:
    base = self_check_fingerprint(sc_cfg(), "m0.csv")
    assert self_check_fingerprint(sc_cfg(num_thread=1, pause_seconds=2.0), "m0.csv") == base
    other = sc_cfg(modes={"logprob": {"num_predict": 1, "prompt_template": TEMPLATE + " "}})
    assert self_check_fingerprint(other, "m0.csv") != base


# ---- passage lookup ----

def chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, paragraph_id="p", title="t", text=text)


def test_passages_by_id_keeps_rank_order() -> None:
    chunks = [chunk("a", "A"), chunk("b", "B"), chunk("c", "C")]
    assert passages_by_id(["c|a", "b"], chunks) == [["C", "A"], ["B"]]


def test_passages_by_id_fails_on_unknown_id() -> None:
    with pytest.raises(KeyError):
        passages_by_id(["a|zzz"], [chunk("a", "A")])
