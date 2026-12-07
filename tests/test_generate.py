"""Tests for prompting, the Ollama wrapper and resumable answer storage. No Ollama needed."""

import json
from pathlib import Path
from typing import Any

import pytest

from evidencegate.generate import (
    OllamaGenerator,
    append_record,
    check_or_write_fingerprint,
    format_prompt,
    load_done,
    run_fingerprint,
)

TEMPLATE = "Passages:\n{passages}\nQuestion: {question}\nAnswer:"
GEN_CFG = {
    "model": "llama3.2:3b",
    "temperature": 0,
    "seed": 42,
    "num_ctx": 4096,
    "num_predict": 64,
    "top_k_passages": 5,
    "prompt_template": TEMPLATE,
}


class FakeClient:
    """Records the call and returns a canned response, like ollama.generate."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> dict[str, str]:
        self.calls.append(kwargs)
        return {"response": self.response}


def test_format_prompt_numbers_passages_in_order() -> None:
    """Passages appear as [1], [2] in rank order, followed by the question."""
    prompt = format_prompt("Who?", ["first text", "second text"], TEMPLATE)
    assert "[1] first text" in prompt and "[2] second text" in prompt
    assert prompt.index("[1]") < prompt.index("[2]") < prompt.index("Question: Who?")


def test_format_prompt_tolerates_braces_in_passages() -> None:
    """Curly braces inside passage text must not break str.format."""
    prompt = format_prompt("Q?", ["set {a, b}"], TEMPLATE)
    assert "[1] set {a, b}" in prompt


def test_ollama_generator_passes_options_and_strips() -> None:
    """Temperature 0, seed, num_ctx and num_predict reach the client; whitespace is stripped."""
    client = FakeClient("  Paris \n")
    gen = OllamaGenerator("llama3.2:3b", temperature=0, seed=42, num_ctx=4096, num_predict=64, client=client)
    assert gen.generate("prompt") == "Paris"
    call = client.calls[0]
    assert call["model"] == "llama3.2:3b"
    assert call["options"] == {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 64}


def test_append_and_load_round_trip(tmp_path: Path) -> None:
    """Records written one by one are read back keyed by id."""
    path = tmp_path / "answers.jsonl"
    append_record(path, {"id": "q1", "answer": "A"})
    append_record(path, {"id": "q2", "answer": "B"})
    done = load_done(path)
    assert set(done) == {"q1", "q2"} and done["q2"]["answer"] == "B"


def test_load_done_missing_file_is_empty(tmp_path: Path) -> None:
    """No file yet -> nothing done."""
    assert load_done(tmp_path / "nope.jsonl") == {}


def test_resume_after_half_written_line(tmp_path: Path) -> None:
    """A crash mid-write leaves a broken last line: it is skipped, and the next record still parses."""
    path = tmp_path / "answers.jsonl"
    append_record(path, {"id": "q1", "answer": "A"})
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"id": "q2", "ans')          # simulated crash, no newline
    assert set(load_done(path)) == {"q1"}
    append_record(path, {"id": "q2", "answer": "B"})
    assert set(load_done(path)) == {"q1", "q2"}


def test_fingerprint_written_then_accepted(tmp_path: Path) -> None:
    """First call saves the fingerprint; the same settings are accepted again."""
    fp = run_fingerprint(GEN_CFG, "minilm")
    check_or_write_fingerprint(tmp_path, fp)
    assert json.loads((tmp_path / "fingerprint.json").read_text(encoding="utf-8")) == fp
    check_or_write_fingerprint(tmp_path, fp)


def test_fingerprint_mismatch_refuses_to_resume(tmp_path: Path) -> None:
    """Changing the prompt between runs stops the script instead of mixing answers."""
    check_or_write_fingerprint(tmp_path, run_fingerprint(GEN_CFG, "minilm"))
    changed = {**GEN_CFG, "prompt_template": TEMPLATE + " Be brief."}
    with pytest.raises(ValueError, match="prompt_sha256"):
        check_or_write_fingerprint(tmp_path, run_fingerprint(changed, "minilm"))
