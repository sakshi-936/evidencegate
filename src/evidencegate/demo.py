"""Week 8 demo: run the frozen pipeline (retrieve -> M0 -> M1/M2/M3 -> M4 gate) on one question.

Nothing here is tuned. Model settings come from the frozen week-6 config, and M4 is
rebuilt on validation with the same code as scripts/evaluate_test.py, then checked
against the frozen files in results/ (week6_val_*). The Streamlit app
(app/streamlit_app.py) only displays what these functions return.
"""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from evidencegate.config import load_config
from evidencegate.evaluate import is_abstention
from evidencegate.gate.base import apply_gate
from evidencegate.gate.features import safe_logit
from evidencegate.gate.learned import fit_gate, gate_weights, score_gate
from evidencegate.gate.nli import NLIGate
from evidencegate.gate.retrieval_score import RetrievalScoreGate
from evidencegate.gate.self_check import SelfCheckGate
from evidencegate.gate.threshold import fit_learned_with_threshold
from evidencegate.generate import Generator, format_prompt
from evidencegate.ingest import Chunk
from evidencegate.protocol import stage_path
from evidencegate.report import load_scores
from evidencegate.retrieve import Encoder, RetrievedPassage, retrieve

FROZEN_ATOL = 1e-9   # same tolerance evaluate_test.py uses to compare with the frozen files
ROUND = 6            # the scores CSVs store scores rounded to 6 decimals; M4 saw those values


@dataclass(frozen=True)
class FrozenM4:
    """The M4 gate exactly as frozen on validation."""

    model: Any               # sklearn Pipeline from fit_gate
    features: list[str]      # feature names, in the order the model expects
    threshold: float         # from week6_val_frozen_thresholds.csv


@dataclass(frozen=True)
class DemoPipeline:
    """Everything one question needs: loaded models plus the frozen settings."""

    encoder: Encoder
    index: Any               # faiss.Index
    chunks: list[Chunk]
    generator: Generator     # M0
    nli: NLIGate             # M2
    self_check: SelfCheckGate              # M3, top-10 candidates
    self_check_retry: SelfCheckGate | None  # M3 retry with more candidates (None = no retry)
    m4: FrozenM4
    top_k: int
    prompt_template: str
    abstain_text: str
    m3_fallback: float


@dataclass(frozen=True)
class DemoResult:
    """What the app shows for one question."""

    question: str
    passages: list[RetrievedPassage]
    m0_answer: str
    m0_abstained: bool
    m1: float
    m2: float
    m3: float
    m3_how: str              # "top10", "retry" or "fallback" (pre-registered M3 rule)
    m4: float                # M4's P(evidence sufficient)
    threshold: float         # M4's frozen threshold
    final_output: str        # M0's answer, or abstain_text

    @property
    def gate_abstained(self) -> bool:
        """True if M4 (not M0) turned an answer into an abstention."""
        return not self.m0_abstained and self.m4 < self.threshold


def load_demo_config(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (demo config, frozen base config it points to)."""
    with open(path, encoding="utf-8") as f:
        demo = yaml.safe_load(f)
    if not isinstance(demo, dict) or "base_config" not in demo:
        raise ValueError(f"{path} must be a YAML mapping with a 'base_config' key.")
    return demo, load_config(demo["base_config"])


def pick_examples(val_scores: pd.DataFrame, n_per_group: int, seed: int) -> pd.DataFrame:
    """Seeded random sample of answerable and unanswerable questions (answerable first).

    Random rather than hand-picked, so the examples are not cherry-picked.
    """
    groups = []
    for impossible in (False, True):
        group = val_scores[val_scores["is_impossible"] == impossible]
        if len(group) < n_per_group:
            raise ValueError(f"Only {len(group)} questions with is_impossible={impossible}; need {n_per_group}.")
        groups.append(group.sample(n=n_per_group, random_state=seed))
    return pd.concat(groups).reset_index(drop=True)


def load_frozen_thresholds(path: str | Path) -> dict[str, float]:
    """Method -> frozen validation threshold, from week6_val_frozen_thresholds.csv."""
    df = pd.read_csv(path)
    return {str(m): float(t) for m, t in zip(df["method"], df["threshold"])}


def check_matches_frozen(weights: dict[str, float], threshold: float, frozen_weights: pd.DataFrame,
                         frozen_threshold: float, method: str = "M4") -> None:
    """Raise unless the refitted weights and threshold equal the frozen ones (same features, same order)."""
    frozen = frozen_weights[frozen_weights["method"] == method]
    if frozen["feature"].tolist() != list(weights):
        raise ValueError(f"Refitted {method} features {list(weights)} differ from frozen {frozen['feature'].tolist()}.")
    if not np.allclose(list(weights.values()), frozen["weight"].to_numpy(float), rtol=0, atol=FROZEN_ATOL):
        raise ValueError(f"Refitted {method} weights differ from the frozen weights. Stop and investigate.")
    if not np.isclose(threshold, frozen_threshold, rtol=0, atol=FROZEN_ATOL):
        raise ValueError(f"Refitted {method} threshold {threshold} differs from frozen {frozen_threshold}.")


def load_frozen_m4(config: dict[str, Any]) -> FrozenM4:
    """Rebuild M4 on validation (as evaluate_test.py does) and check it equals the frozen files.

    The frozen weights are on the standardised scale, so the scaler's means and
    standard deviations have to come from refitting on the same validation rows.
    The fit is deterministic (seed and C fixed), so this reproduces M4; it tunes nothing.
    """
    fcfg = config["final"]
    feats = list(fcfg["learned"]["M4"]["features"])
    seed = int(config["seed"])
    val = load_scores(fcfg["val_scores_csv"], feats)
    model, t, _ = fit_learned_with_threshold(
        val[feats].to_numpy(float), val["sufficient"].to_numpy(bool), val["m0_abstained"].tolist(),
        float(config["gate"]["target_max_over_refusal"]), int(fcfg["learned_inner_folds"]), seed,
        fit=partial(fit_gate, seed=seed, C=float(fcfg["learned_C"])), score=score_gate)
    frozen_t = load_frozen_thresholds(stage_path(config, "frozen_thresholds", None))["M4"]
    frozen_w = pd.read_csv(stage_path(config, "frozen_m4_weights", None))
    check_matches_frozen(gate_weights(model, feature_names=feats), t, frozen_w, frozen_t)
    return FrozenM4(model, feats, frozen_t)


def m4_features(m1: float, m2: float, m3: float, names: list[str]) -> list[float]:
    """M4's input row in the order of `names`, computed the way the pipeline did (round, then logit)."""
    m1, m2, m3 = round(m1, ROUND), round(m2, ROUND), round(m3, ROUND)
    available = {"m1_score": m1, "m2_score": m2, "m3_score": m3,
                 "m2_logit": round(safe_logit(m2), ROUND), "m3_logit": round(safe_logit(m3), ROUND)}
    missing = [n for n in names if n not in available]
    if missing:
        raise KeyError(f"The demo cannot compute M4 features {missing}.")
    return [available[n] for n in names]


def self_check_with_retry(gate: SelfCheckGate, retry_gate: SelfCheckGate | None, question: str,
                          passage_texts: list[str], fallback: float) -> tuple[float, str]:
    """The pre-registered M3 rule for one question; returns (score, how it was obtained).

    Ask with the top-10 candidates; if neither Yes nor No is among them, ask once
    more with more candidates; if still unusable, use the fallback score (0.5).
    """
    result = gate.ask(question, passage_texts)
    if result["usable"]:
        return float(result["score"]), "top10"
    if retry_gate is not None:
        result = retry_gate.ask(question, passage_texts)
        if result["usable"]:
            return float(result["score"]), "retry"
    return float(fallback), "fallback"


def ollama_status(client: Any, model: str) -> tuple[bool, str]:
    """(ok, message) saying whether the Ollama server is up and has the model."""
    try:
        listed = client.list()
    except ConnectionError:
        return False, ("Ollama isn't running. Open the Ollama app (or run `ollama serve` in a terminal), "
                       "then press Run again.")
    except Exception as e:   # any other client error: show it rather than crash the app
        return False, f"Could not talk to Ollama: {e}"
    names = {str(m["model"]) for m in listed["models"]}
    if model not in names and f"{model}:latest" not in names:
        return False, f"Ollama is running but the model {model!r} is missing. Run `ollama pull {model}`."
    return True, f"Ollama is running with {model}."


def retrieve_passages(question: str, pipe: DemoPipeline) -> list[RetrievedPassage]:
    """Top-k passages for one question (needs no Ollama)."""
    return retrieve([question], pipe.encoder, pipe.index, pipe.chunks, k=pipe.top_k)[0]


def score_question(question: str, passages: list[RetrievedPassage], pipe: DemoPipeline) -> DemoResult:
    """M0 answer, M1-M3 scores, and the frozen M4 decision for one question and its passages."""
    texts = [p.text for p in passages]
    answer = pipe.generator.generate(format_prompt(question, texts, pipe.prompt_template))
    m1 = RetrievalScoreGate().score(question, passages, answer)
    m2 = pipe.nli.score(question, passages, answer)
    m3, how = self_check_with_retry(pipe.self_check, pipe.self_check_retry, question, texts, pipe.m3_fallback)
    x = np.asarray([m4_features(m1, m2, m3, pipe.m4.features)], dtype=float)
    m4 = float(score_gate(pipe.m4.model, x)[0])
    return DemoResult(question=question, passages=passages, m0_answer=answer,
                      m0_abstained=is_abstention(answer, pipe.abstain_text), m1=m1, m2=m2, m3=m3, m3_how=how,
                      m4=m4, threshold=pipe.m4.threshold,
                      final_output=apply_gate(answer, m4, pipe.m4.threshold, pipe.abstain_text))


def run_demo(question: str, pipe: DemoPipeline) -> DemoResult:
    """The whole pipeline for one question."""
    return score_question(question, retrieve_passages(question, pipe), pipe)
