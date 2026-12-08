"""M1 gate: the cosine similarity of the top-ranked retrieved passage."""

from evidencegate.retrieve import RetrievedPassage


class RetrievalScoreGate:
    """Scores evidence by how close the best passage is to the question.

    Uses only retrieval; the question and answer arguments are ignored but
    accepted so the gate matches the shared Gate interface.
    """

    def score(self, question: str, passages: list[RetrievedPassage], answer: str) -> float:
        """Return the top-1 passage's retrieval score (passages are sorted best first)."""
        if not passages:
            raise ValueError("M1 needs at least one retrieved passage.")
        return max(p.score for p in passages)
