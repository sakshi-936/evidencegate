"""Pick gate thresholds on one half of the data and apply them to the other (cross-fitting)."""

import math
import random
from collections.abc import Callable
from typing import Any

import numpy as np

from evidencegate.evaluate import abstention_rate, auroc

FitFn = Callable[[np.ndarray, np.ndarray], Any]           # (X, y) -> fitted model
ScoreFn = Callable[[Any, np.ndarray], np.ndarray]         # (model, X) -> P(sufficient) per row
WeightsFn = Callable[[Any], dict[str, float]]             # model -> {feature: weight, "intercept": b}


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


def over_refusal(scores: list[float], sufficient: list[bool], m0_abstained: list[bool], threshold: float) -> float:
    """Share of sufficient questions the gated system abstains on."""
    idx = [i for i, s in enumerate(sufficient) if s]
    return abstention_rate(gated_abstentions([scores[i] for i in idx], [m0_abstained[i] for i in idx], threshold))


def out_of_fold_scores(X: np.ndarray, y: np.ndarray, n_folds: int, seed: int, fit: FitFn,
                       score: ScoreFn) -> np.ndarray:
    """Score every row with a model trained on the other inner folds (stratified, seeded).

    Each row's score comes from a model that never saw that row, so a threshold
    chosen on these scores is chosen the way it will be used: on unseen questions.
    """
    folds = np.array(assign_folds(y.tolist(), n_folds, seed))
    oof = np.full(len(y), np.nan)
    for k in range(n_folds):
        train, test = folds != k, folds == k
        oof[test] = score(fit(X[train], y[train]), X[test])
    return oof


def fit_learned_with_threshold(
    X: np.ndarray, y: np.ndarray, m0_abstained: list[bool], max_over_refusal: float,
    inner_folds: int, seed: int, fit: FitFn, score: ScoreFn,
) -> tuple[Any, float, list[float]]:
    """Train a learned gate on (X, y) and pick its threshold without scoring any row with its own model.

    (1) out-of-fold scores on these rows, (2) threshold from those scores,
    (3) final model trained on all rows. Returns (model, threshold, out-of-fold scores).
    """
    y = np.asarray(y, dtype=bool)
    oof = out_of_fold_scores(X, y, inner_folds, seed, fit, score).tolist()
    t = choose_threshold(oof, y.tolist(), list(m0_abstained), max_over_refusal)
    return fit(X, y), t, oof


def crossfit_learned(
    X: np.ndarray, sufficient: list[bool], m0_abstained: list[bool], folds: list[int], max_over_refusal: float,
    inner_folds: int, seed: int, fit: FitFn, score: ScoreFn, weights: WeightsFn,
) -> tuple[list[float], list[bool], list[dict[str, Any]], list[dict[str, Any]]]:
    """Cross-fit a learned gate with a threshold that never sees the held-out fold.

    For each held-out fold k: (1) inner out-of-fold scores on the other folds,
    (2) threshold from those scores, (3) final model trained on all other folds,
    (4) score fold k and apply the threshold. Returns per-question scores and
    abstention flags (each from the model not trained on that question), a
    threshold log per fold and the final models' weights per fold.
    """
    if not (len(X) == len(sufficient) == len(m0_abstained) == len(folds)):
        raise ValueError("X, sufficient, m0_abstained and folds must have the same length.")
    y, fold_arr = np.asarray(sufficient, dtype=bool), np.asarray(folds)
    scores: list[float | None] = [None] * len(y)
    flags: list[bool | None] = [None] * len(y)
    log, weight_rows = [], []
    for k in sorted(set(folds)):
        train, held = np.flatnonzero(fold_arr != k), np.flatnonzero(fold_arr == k)
        y_tr, m0_tr = y[train].tolist(), [m0_abstained[i] for i in train]
        model, t, oof = fit_learned_with_threshold(X[train], y[train], m0_tr, max_over_refusal,
                                                   inner_folds, seed, fit, score)
        held_scores = [float(s) for s in score(model, X[held])]
        y_held, m0_held = y[held].tolist(), [m0_abstained[i] for i in held]
        for i, s, flag in zip(held, held_scores, gated_abstentions(held_scores, m0_held, t)):
            scores[i], flags[i] = s, flag

        log.append({"held_out_fold": k, "threshold": t, "n_sufficient_tune": sum(y_tr),
                    "over_refusal_tune": round(over_refusal(oof, y_tr, m0_tr, t), 4),
                    "n_sufficient_held_out": sum(y_held),
                    "over_refusal_held_out": round(over_refusal(held_scores, y_held, m0_held, t), 4),
                    "auroc_held_out": round(auroc(held_scores, y_held), 4)})
        weight_rows += [{"held_out_fold": k, "feature": f, "weight": round(w, 4)} for f, w in weights(model).items()]
    return [float(s) for s in scores], [bool(f) for f in flags], log, weight_rows
