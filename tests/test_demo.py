"""Tests for the week-8 demo pipeline, with fakes only (no Ollama, no MiniLM, no NLI download)."""

import math
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evidencegate.demo import (DemoPipeline, FrozenM4, check_matches_frozen, load_frozen_m4, m4_features,
                               ollama_status, pick_examples, run_demo, self_check_with_retry)
from evidencegate.gate.features import safe_logit
from evidencegate.gate.learned import fit_gate, gate_weights, score_gate
from evidencegate.gate.nli import NLIGate
from evidencegate.gate.self_check import SelfCheckGate, make_self_check_gate
from evidencegate.gate.threshold import fit_learned_with_threshold
from evidencegate.generate import OllamaGenerator
from evidencegate.ingest import Chunk, build_index

ABSTAIN = "I don't know"
FEATS = ["m1_score", "m2_logit", "m3_logit"]
VOCAB = ["paris", "capital", "france", "river", "water", "sea"]
CORPUS = [
    Chunk("France#0#0", "France#0", "France", "paris is the capital of france"),
    Chunk("River#0#0", "River#0", "River", "a river takes water to the sea"),
]


# ---- fakes ----

class FakeEncoder:
    """Bag-of-words over a tiny vocabulary, unit-normalised."""

    def encode(self, texts: list[str]) -> np.ndarray:
        v = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
        for row, text in enumerate(texts):
            for w in text.lower().replace("?", "").split():
                if w in VOCAB:
                    v[row, VOCAB.index(w)] += 1.0
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


class FakeNLI:
    """Every pair gets the same entailment probability (column 1 = entailment)."""

    def __init__(self, p_entail: float) -> None:
        self.p = p_entail

    def predict(self, inputs, batch_size, apply_softmax, show_progress_bar):
        return np.array([[1 - self.p, self.p, 0.0]] * len(inputs))


def logprob_reply(p_yes: float | None) -> dict:
    """A one-token Ollama reply; p_yes None = neither Yes nor No among the candidates."""
    if p_yes is None:
        top = [{"token": "Maybe", "logprob": math.log(0.9)}]
    else:
        top = [{"token": "Yes", "logprob": math.log(p_yes)}, {"token": "No", "logprob": math.log(1 - p_yes)}]
    return {"response": top[0]["token"], "logprobs": [{"token": top[0]["token"], "top_logprobs": top}]}


class FakeOllama:
    """Answers generation calls with `answer`; self-check calls get the next reply in `checks`."""

    def __init__(self, answer: str = "Paris", checks: list[float | None] | None = None,
                 models: list[str] | None = None, down: bool = False) -> None:
        self.answer, self.checks, self.models, self.down = answer, list(checks or [0.9]), models or [], down
        self.calls: list[dict] = []

    def generate(self, model, prompt, options, **kwargs):
        self.calls.append({"options": options, **kwargs})
        if kwargs.get("logprobs"):
            return logprob_reply(self.checks.pop(0))
        return {"response": self.answer}

    def list(self):
        if self.down:
            raise ConnectionError("Failed to connect to Ollama.")
        return {"models": [{"model": m} for m in self.models]}


SC_CFG = {"model": "llama3.2:3b", "mode": "logprob", "top_logprobs": 10, "retry_top_logprobs": 20,
          "options": {"temperature": 0, "seed": 42}, "num_thread": 2,
          "modes": {"logprob": {"num_predict": 1, "prompt_template": "P:\n{passages}\nQ: {question}\nReply:"}}}


def toy_m4() -> FrozenM4:
    """A small M4 trained so that the self-check score drives the decision; threshold 0.5."""
    rng = np.random.default_rng(0)
    y = np.array([True, False] * 30)
    m3 = np.where(y, rng.uniform(0.7, 0.99, 60), rng.uniform(0.01, 0.3, 60))
    X = np.array([[0.5, 0.0, safe_logit(p)] for p in m3])
    return FrozenM4(fit_gate(X, y, seed=42), FEATS, 0.5)


def make_pipe(client: FakeOllama) -> DemoPipeline:
    """Demo pipeline wired with fakes."""
    enc = FakeEncoder()
    return DemoPipeline(
        encoder=enc, index=build_index(enc.encode([c.text for c in CORPUS])), chunks=CORPUS,
        generator=OllamaGenerator("llama3.2:3b", 0, 42, 4096, 64, client=client),
        nli=NLIGate(FakeNLI(0.6), entail_idx=1),
        self_check=make_self_check_gate(SC_CFG, "logprob", client=client),
        self_check_retry=make_self_check_gate(SC_CFG, "logprob", top_logprobs=20, client=client),
        m4=toy_m4(), top_k=2, prompt_template="P:\n{passages}\nQ: {question}\nA:", abstain_text=ABSTAIN,
        m3_fallback=0.5)


# ---- examples ----

def val_frame(n: int = 20) -> pd.DataFrame:
    return pd.DataFrame({"id": [f"q{i}" for i in range(n)], "question": [f"question {i}" for i in range(n)],
                         "is_impossible": [i % 2 == 0 for i in range(n)]})


def test_pick_examples_is_balanced_seeded_and_from_the_given_rows() -> None:
    df = val_frame()
    ex = pick_examples(df, 3, seed=42)
    assert ex["is_impossible"].tolist() == [False] * 3 + [True] * 3
    assert set(ex["id"]) <= set(df["id"])
    assert ex["id"].tolist() == pick_examples(df, 3, seed=42)["id"].tolist()


def test_pick_examples_refuses_a_too_small_group() -> None:
    with pytest.raises(ValueError):
        pick_examples(val_frame(4), 3, seed=42)


# ---- M4 features ----

def test_m4_features_logit_m2_m3_and_keep_m1() -> None:
    assert m4_features(0.61, 0.2, 0.9, FEATS) == pytest.approx([0.61, safe_logit(0.2), safe_logit(0.9)], abs=1e-6)


def test_m4_features_follow_the_requested_order_and_reject_unknown_names() -> None:
    assert m4_features(0.61, 0.2, 0.9, ["m3_logit", "m1_score"]) == pytest.approx([safe_logit(0.9), 0.61], abs=1e-6)
    with pytest.raises(KeyError):
        m4_features(0.61, 0.2, 0.9, ["ret_gap"])


# ---- M3 retry rule ----

def gates(client: FakeOllama) -> tuple[SelfCheckGate, SelfCheckGate]:
    return (make_self_check_gate(SC_CFG, "logprob", client=client),
            make_self_check_gate(SC_CFG, "logprob", top_logprobs=20, client=client))


def test_self_check_usable_first_time_needs_no_retry() -> None:
    client = FakeOllama(checks=[0.8])
    assert self_check_with_retry(*gates(client), "q", ["p"], 0.5) == (pytest.approx(0.8), "top10")
    assert len(client.calls) == 1


def test_self_check_retries_with_top_20() -> None:
    client = FakeOllama(checks=[None, 0.3])
    assert self_check_with_retry(*gates(client), "q", ["p"], 0.5) == (pytest.approx(0.3), "retry")
    assert [c["top_logprobs"] for c in client.calls] == [10, 20]


def test_self_check_falls_back_to_half_when_still_unusable() -> None:
    client = FakeOllama(checks=[None, None])
    assert self_check_with_retry(*gates(client), "q", ["p"], 0.5) == (0.5, "fallback")


def test_make_self_check_gate_takes_options_from_config() -> None:
    gate = make_self_check_gate(SC_CFG, "logprob", client=FakeOllama())
    assert gate.options == {"temperature": 0, "seed": 42, "num_predict": 1, "num_thread": 2}
    assert gate.top_logprobs == 10


# ---- Ollama status ----

def test_ollama_status_reports_server_down_kindly() -> None:
    ok, msg = ollama_status(FakeOllama(down=True), "llama3.2:3b")
    assert not ok and "isn't running" in msg


def test_ollama_status_reports_missing_model() -> None:
    ok, msg = ollama_status(FakeOllama(models=["other:1b"]), "llama3.2:3b")
    assert not ok and "ollama pull llama3.2:3b" in msg


def test_ollama_status_ok() -> None:
    assert ollama_status(FakeOllama(models=["llama3.2:3b"]), "llama3.2:3b")[0]


# ---- frozen M4 check ----

def synthetic_val(path: Path) -> None:
    rng = np.random.default_rng(1)
    n = 60
    suff = np.array([True, False] * (n // 2))
    df = pd.DataFrame({"id": [f"q{i}" for i in range(n)], "question": "q", "is_impossible": ~suff,
                       "sufficient": suff, "answer": "a", "m0_abstained": rng.random(n) < 0.1,
                       "exact_match": np.where(suff, 1.0, np.nan), "f1": np.where(suff, 1.0, np.nan),
                       "m1_score": rng.uniform(0.3, 0.8, n) + 0.1 * suff,
                       "m2_logit": rng.normal(0, 1, n) + suff, "m3_logit": rng.normal(0, 1, n) + 2 * suff})
    df.to_csv(path, index=False)


@pytest.fixture
def frozen_setup(tmp_path: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Config + frozen files written from the same deterministic fit."""
    val_csv = tmp_path / "val.csv"
    synthetic_val(val_csv)
    config = {"seed": 42, "gate": {"target_max_over_refusal": 0.1},
              "final": {"val_scores_csv": str(val_csv), "learned": {"M4": {"features": FEATS}},
                        "learned_C": 1.0, "learned_inner_folds": 5},
              "outputs": {"frozen_thresholds": str(tmp_path / "t.csv"), "frozen_m4_weights": str(tmp_path / "w.csv")}}
    df = pd.read_csv(val_csv)
    model, t, _ = fit_learned_with_threshold(df[FEATS].to_numpy(float), df["sufficient"].to_numpy(bool),
                                             df["m0_abstained"].tolist(), 0.1, 5, 42,
                                             fit=partial(fit_gate, seed=42, C=1.0), score=score_gate)
    w = pd.DataFrame([{"method": "M4", "feature": f, "weight": v} for f, v in gate_weights(model, FEATS).items()])
    th = pd.DataFrame([{"method": "M1", "threshold": 0.4}, {"method": "M4", "threshold": t}])
    return config, w, th


def write_frozen(config: dict, w: pd.DataFrame, th: pd.DataFrame) -> None:
    w.to_csv(config["outputs"]["frozen_m4_weights"], index=False)
    th.to_csv(config["outputs"]["frozen_thresholds"], index=False)


def test_load_frozen_m4_accepts_matching_files(frozen_setup) -> None:
    config, w, th = frozen_setup
    write_frozen(config, w, th)
    m4 = load_frozen_m4(config)
    assert m4.features == FEATS
    assert m4.threshold == pytest.approx(float(th.loc[th["method"] == "M4", "threshold"].iloc[0]), abs=0)


def test_load_frozen_m4_refuses_a_changed_weight(frozen_setup) -> None:
    config, w, th = frozen_setup
    w.loc[0, "weight"] += 1e-6
    write_frozen(config, w, th)
    with pytest.raises(ValueError, match="weights"):
        load_frozen_m4(config)


def test_load_frozen_m4_refuses_a_changed_threshold(frozen_setup) -> None:
    config, w, th = frozen_setup
    th.loc[th["method"] == "M4", "threshold"] += 1e-6
    write_frozen(config, w, th)
    with pytest.raises(ValueError, match="threshold"):
        load_frozen_m4(config)


def test_check_matches_frozen_refuses_other_features() -> None:
    frozen = pd.DataFrame([{"method": "M4", "feature": "m1_score", "weight": 1.0}])
    with pytest.raises(ValueError, match="features"):
        check_matches_frozen({"m3_logit": 1.0}, 0.3, frozen, 0.3)


# ---- whole pipeline ----

def test_run_demo_keeps_the_answer_when_m4_is_above_threshold() -> None:
    r = run_demo("What is the capital of France?", make_pipe(FakeOllama("Paris", checks=[0.95])))
    assert r.passages[0].chunk_id == "France#0#0"
    assert r.m1 == pytest.approx(r.passages[0].score)
    assert r.m2 == pytest.approx(0.6)
    assert r.m3 == pytest.approx(0.95) and r.m3_how == "top10"
    assert r.m4 >= r.threshold == 0.5
    assert r.final_output == "Paris" and not r.gate_abstained


def test_run_demo_abstains_when_m4_is_below_threshold() -> None:
    r = run_demo("What is the capital of France?", make_pipe(FakeOllama("Paris", checks=[0.05])))
    assert r.m4 < r.threshold
    assert r.final_output == ABSTAIN and r.gate_abstained and not r.m0_abstained


def test_run_demo_keeps_m0_abstention_even_when_m4_is_high() -> None:
    r = run_demo("What is the capital of France?", make_pipe(FakeOllama("I don't know.", checks=[0.95])))
    assert r.m4 >= r.threshold
    assert r.m0_abstained and r.final_output == ABSTAIN and not r.gate_abstained


def test_run_demo_uses_the_fallback_when_self_check_is_unusable() -> None:
    r = run_demo("What is the capital of France?", make_pipe(FakeOllama("Paris", checks=[None, None])))
    assert (r.m3, r.m3_how) == (0.5, "fallback")
