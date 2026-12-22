"""M3 gate: ask the local LLM itself whether the passages are enough to answer.

Two modes:
- "logprob": the model replies with one token; the score is P(yes) / (P(yes) + P(no))
  read from that token's top log-probabilities. Continuous, so many possible thresholds.
- "rating": the model replies with a digit 1-5; the score is that digit (only 5 values).

The check looks only at the question and passages, never at M0's answer, so it
could run before generation.
"""

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from evidencegate.generate import format_prompt
from evidencegate.retrieve import RetrievedPassage

MODES: tuple[str, ...] = ("logprob", "rating")


class OllamaLike(Protocol):
    """Anything with Ollama's generate() call. The real one is the ollama package; tests use a fake."""

    def generate(self, model: str, prompt: str, options: dict[str, Any], **kwargs: Any) -> Any: ...


def normalize_token(token: str) -> str:
    """Lower-case a token and strip spaces, quotes and punctuation: ' "Yes.' -> 'yes'."""
    return re.sub(r"[^a-z0-9]", "", token.lower())


def yes_no_probabilities(top_logprobs: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    """Sum the probabilities of first-token candidates that mean yes, and those that mean no.

    The model can spell the same reply several ways ("Yes", " yes", "YES"); each
    is a separate token, so their probabilities are added together.
    """
    p_yes = p_no = 0.0
    for cand in top_logprobs:
        word = normalize_token(str(cand["token"]))
        if word == "yes":
            p_yes += math.exp(float(cand["logprob"]))
        elif word == "no":
            p_no += math.exp(float(cand["logprob"]))
    return p_yes, p_no


def yes_score(p_yes: float, p_no: float) -> float | None:
    """P(yes) renormalized over yes + no; None if neither reply appeared in the candidates."""
    total = p_yes + p_no
    return p_yes / total if total > 0 else None


def parse_rating(text: str) -> int | None:
    """First digit 1-5 in the reply, or None if there is none."""
    match = re.search(r"[1-5]", text)
    return int(match.group()) if match else None


class SelfCheckGate:
    """Scores evidence by asking the LLM a yes/no (or 1-5) sufficiency question."""

    def __init__(self, client: OllamaLike, model: str, options: dict[str, Any], template: str, mode: str,
                 top_logprobs: int = 10) -> None:
        """Store the client and settings. `options` go to Ollama unchanged (temperature, num_predict, ...)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        self.client = client
        self.model = model
        self.options = dict(options)
        self.template = template
        self.mode = mode
        self.top_logprobs = top_logprobs

    def ask(self, question: str, passage_texts: Sequence[str]) -> dict[str, Any]:
        """Ask once; return the score plus the raw pieces needed to check it later.

        `usable` is False when no score could be read (no yes/no candidate, or no digit);
        then `score` is None and the raw reply is kept for inspection.
        """
        if not passage_texts:
            raise ValueError("M3 needs at least one passage.")
        prompt = format_prompt(question, passage_texts, self.template)
        if self.mode == "logprob":
            response = self.client.generate(model=self.model, prompt=prompt, options=self.options,
                                            logprobs=True, top_logprobs=self.top_logprobs)
            if not response["logprobs"]:
                raise RuntimeError("Ollama returned no log-probabilities; use mode: rating.")
            top = [{"token": c["token"], "logprob": c["logprob"]} for c in response["logprobs"][0]["top_logprobs"]]
            p_yes, p_no = yes_no_probabilities(top)
            score = yes_score(p_yes, p_no)
            return {"score": score, "p_yes": round(p_yes, 6), "p_no": round(p_no, 6),
                    "raw": str(response["response"]), "top_logprobs": top, "usable": score is not None}
        response = self.client.generate(model=self.model, prompt=prompt, options=self.options)
        raw = str(response["response"])
        rating = parse_rating(raw)
        return {"score": None if rating is None else float(rating), "rating": rating, "raw": raw,
                "usable": rating is not None}

    def score(self, question: str, passages: list[RetrievedPassage], answer: str) -> float:
        """Gate interface (same as M1/M2). `answer` is ignored; NaN if the reply was unusable."""
        result = self.ask(question, [p.text for p in passages])
        return math.nan if result["score"] is None else float(result["score"])


def make_self_check_gate(sc_cfg: dict[str, Any], mode: str, top_logprobs: int | None = None,
                         client: Any = None) -> SelfCheckGate:
    """Build the gate for one mode from the self_check config (options + that mode's num_predict and prompt).

    `client` is injectable for tests; defaults to the ollama package.
    """
    if client is None:
        import ollama

        client = ollama
    mode_cfg = sc_cfg["modes"][mode]
    options = {**sc_cfg["options"], "num_predict": mode_cfg["num_predict"], "num_thread": sc_cfg["num_thread"]}
    return SelfCheckGate(client, sc_cfg["model"], options, mode_cfg["prompt_template"], mode,
                         top_logprobs or sc_cfg.get("top_logprobs", 10))


def apply_fallback(done: Mapping[str, Mapping[str, Any]], ids: Sequence[str],
                   fallback: float) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Give every still-unusable reply the pre-registered fallback score; return new records and their ids.

    Week 6 protocol: a reply with neither Yes nor No even after the top-20 retry
    scores 0.5 (no information either way). The records on disk are not changed.
    """
    out = {k: dict(v) for k, v in done.items()}
    used = []
    for i in ids:
        if not done[i]["usable"]:
            out[i] = {**done[i], "score": float(fallback), "fallback": True}
            used.append(i)
    return out, used


def self_check_fingerprint(sc_cfg: dict[str, Any], m0_csv: str) -> dict[str, Any]:
    """Everything that changes M3's scores. A resumed run must match it exactly."""
    mode_cfg = sc_cfg["modes"][sc_cfg["mode"]]
    return {
        "model": sc_cfg["model"],
        "mode": sc_cfg["mode"],
        "options": {**sc_cfg["options"], "num_predict": mode_cfg["num_predict"]},
        "top_logprobs": sc_cfg.get("top_logprobs", 10),
        "prompt_sha256": hashlib.sha256(mode_cfg["prompt_template"].encode("utf-8")).hexdigest(),
        "m0_per_question_csv": m0_csv,
    }
