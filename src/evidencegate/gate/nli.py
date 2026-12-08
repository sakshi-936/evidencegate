"""M2 gate: does any retrieved passage entail the answer? (NLI cross-encoder)"""

from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np

from evidencegate.retrieve import RetrievedPassage


class PairClassifier(Protocol):
    """Anything that maps (premise, hypothesis) pairs to class probabilities.

    The real implementation is a sentence-transformers CrossEncoder; tests use a fake.
    """

    def predict(self, inputs: list[tuple[str, str]], batch_size: int, apply_softmax: bool,
                show_progress_bar: bool) -> np.ndarray: ...


def entailment_index(id2label: Mapping[int, str]) -> int:
    """Find which output column is 'entailment'. NLI models order their labels differently."""
    matches = [i for i, label in id2label.items() if label.lower() == "entailment"]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one 'entailment' label, got labels {dict(id2label)}.")
    return int(matches[0])


def make_hypothesis(question: str, answer: str) -> str:
    """Turn a question and its answer into one hypothesis string for NLI."""
    return f"{question} {answer}"


def load_nli_model(model_name: str, max_length: int) -> Any:
    """Load a CrossEncoder on CPU (imported lazily so tests never need it)."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, device="cpu", max_length=max_length)


class NLIGate:
    """Scores evidence as the highest entailment probability over the passages."""

    def __init__(self, model: PairClassifier, entail_idx: int) -> None:
        """Store the pair classifier and which output column means 'entailment'."""
        self.model = model
        self.entail_idx = entail_idx

    def score(self, question: str, passages: list[RetrievedPassage], answer: str) -> float:
        """Max over passages of P(entailment | premise=passage, hypothesis=question + answer).

        All passages of one question go through the model as one small batch.
        """
        if not passages:
            raise ValueError("M2 needs at least one retrieved passage.")
        hypothesis = make_hypothesis(question, answer)
        pairs = [(p.text, hypothesis) for p in passages]
        probs = np.asarray(
            self.model.predict(pairs, batch_size=len(pairs), apply_softmax=True, show_progress_bar=False)
        )
        return float(probs[:, self.entail_idx].max())
