"""Pick gate thresholds on one half of the data and apply them to the other (cross-fitting)."""

import math
import random

from evidencegate.evaluate import abstention_rate


def assign_folds(sufficient: list[bool], n_folds: int, seed: int) -> list[int]:
    """Give each question a fold number 0..n_folds-1, stratified by sufficiency.

    Sufficient and insufficient questions are shuffled separately and dealt out
    round-robin, so every fold gets (almost) the same mix of both.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")
    rng = random.Random(seed)
    folds = [0] * len(sufficient)
    for group in (True, False):
        idx = [i for i, s in enumerate(sufficient) if s == group]
        rng.shuffle(idx)
        for position, i in enumerate(idx):
            folds[i] = position % n_folds
    return folds


def gated_abstentions(scores: list[float], m0_abstained: list[bool], threshold: float) -> list[bool]:
    """True where the gated system abstains: M0 already abstained, or score < threshold."""
    return [a or s < threshold for s, a in zip(scores, m0_abstained)]


def choose_threshold(
    scores: list[float], sufficient: list[bool], m0_abstained: list[bool], max_over_refusal: float
) -> float:
    """Highest threshold whose over-refusal on sufficient questions is <= max_over_refusal.

    Over-refusal only changes at scores of sufficient questions M0 answered, so
    those are the only candidates. Returns -inf (gate never fires) if no
    candidate fits the budget.
    """
    if not (len(scores) == len(sufficient) == len(m0_abstained)):
        raise ValueError("scores, sufficient and m0_abstained must have the same length.")
    suff_scores = [s for s, ok in zip(scores, sufficient) if ok]
    suff_m0 = [a for a, ok in zip(m0_abstained, sufficient) if ok]
    candidates = sorted({s for s, a in zip(suff_scores, suff_m0) if not a}, reverse=True)
    for t in candidates:   # highest first: first one within budget is the answer
        if abstention_rate(gated_abstentions(suff_scores, suff_m0, t)) <= max_over_refusal:
            return t
    return -math.inf
