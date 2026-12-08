"""Shared gate interface and the rule that turns a gate score into a final answer."""

from typing import Protocol

from evidencegate.evaluate import is_abstention
from evidencegate.retrieve import RetrievedPassage


class Gate(Protocol):
    """Anything that scores how well the retrieved passages support an answer.

    Higher score = more confident the evidence is sufficient.
    """

    def score(self, question: str, passages: list[RetrievedPassage], answer: str) -> float: ...


def apply_gate(answer: str, score: float, threshold: float, abstain_text: str) -> str:
    """Return the gated system's output.

    If the model already abstained, it stays an abstention. Otherwise the answer
    is replaced by abstain_text when score < threshold, and kept when score >= threshold.
    """
    if is_abstention(answer, abstain_text) or score < threshold:
        return abstain_text
    return answer
