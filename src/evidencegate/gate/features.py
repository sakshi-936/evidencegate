"""Cheap per-question features for the learned gate M4 (no model calls, only arithmetic and string checks)."""

import math
from collections.abc import Sequence

from evidencegate.evaluate import normalize_answer

LOGIT_EPS = 1e-6   # probabilities are clipped to [eps, 1 - eps] so the logit stays finite

# Very common question words that say nothing about whether a passage is relevant.
STOPWORDS: frozenset[str] = frozenset({
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "is", "are", "was", "were",
    "be", "been", "do", "does", "did", "of", "in", "on", "at", "to", "for", "by", "with", "from", "and",
    "or", "as", "that", "this", "it", "its", "their", "his", "her", "they", "he", "she", "has", "have",
    "had", "can", "could", "would", "will", "many", "much", "name", "into", "about", "than", "not",
})


def safe_logit(p: float, eps: float = LOGIT_EPS) -> float:
    """log(p / (1 - p)) after clipping p to [eps, 1 - eps]; spreads out probabilities squeezed near 0 or 1."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"Probability must be in [0, 1], got {p}.")
    p = min(max(p, eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def retrieval_gap(scores: Sequence[float]) -> float:
    """Top-1 minus top-2 retrieval score (scores sorted best first). Large gap = one clear winner."""
    if len(scores) < 2:
        raise ValueError("Need at least two retrieval scores for a gap.")
    return float(scores[0] - scores[1])


def mean_top_k(scores: Sequence[float], k: int) -> float:
    """Mean of the k best retrieval scores (scores sorted best first)."""
    if k < 1 or len(scores) < k:
        raise ValueError(f"Need k >= 1 and at least k scores, got k={k} and {len(scores)} scores.")
    return float(sum(scores[:k]) / k)


def article_title(chunk_id: str) -> str:
    """Article title of a chunk id "Title#paragraph#window" (titles may themselves contain '#')."""
    parts = chunk_id.rsplit("#", 2)
    if len(parts) != 3:
        raise ValueError(f"Chunk id {chunk_id!r} is not of the form 'Title#paragraph#window'.")
    return parts[0]


def n_distinct_articles(chunk_ids: Sequence[str]) -> int:
    """How many different articles the retrieved chunks come from. Scattered = weaker retrieval."""
    if not chunk_ids:
        raise ValueError("No chunk ids.")
    return len({article_title(c) for c in chunk_ids})


def answer_in_passages(answer: str, passages: Sequence[str]) -> bool:
    """True if the normalized answer occurs as whole words in any normalized passage.

    Uses the same SQuAD normalisation as EM/F1, so "The Normans," matches "normans".
    An empty answer is never grounded.
    """
    ans = normalize_answer(answer)
    if not ans:
        return False
    return any(f" {ans} " in f" {normalize_answer(p)} " for p in passages)


def question_overlap(question: str, passage: str) -> float:
    """Share of the question's content words (normalized, stopwords removed) that appear in the passage.

    Returns 0.0 if the question has no content words.
    """
    q_words = {w for w in normalize_answer(question).split() if w not in STOPWORDS}
    if not q_words:
        return 0.0
    p_words = set(normalize_answer(passage).split())
    return len(q_words & p_words) / len(q_words)
