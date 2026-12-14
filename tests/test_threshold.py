"""Tests for cross-fit fold assignment and threshold selection (hand-computed cases)."""

import math

import numpy as np
import pytest

from evidencegate.gate.threshold import (assign_folds, choose_threshold, crossfit_learned,
                                         fit_learned_with_threshold, gated_abstentions, out_of_fold_scores)

SUFF_SCORES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]   # 10 sufficient questions


def test_gated_abstentions_combines_m0_and_threshold() -> None:
    assert gated_abstentions([0.9, 0.2, 0.9], [False, False, True], 0.5) == [False, True, True]


def test_choose_threshold_highest_within_budget() -> None:
    # t = 0.1 abstains only on 0.05 -> 1/10 = 10% over-refusal (allowed);
    # the next higher candidate, t = 0.2, abstains on 2/10 = 20% (too many).
    scores = SUFF_SCORES + [0.95, 0.15]          # two insufficient questions; must not affect the choice
    sufficient = [True] * 10 + [False] * 2
    t = choose_threshold(scores, sufficient, [False] * 12, max_over_refusal=0.10)
    assert t == pytest.approx(0.1)


def test_choose_threshold_counts_m0_abstentions_toward_budget() -> None:
    # M0 already refused the 0.9 question (10%), so the gate may not add any more refusals:
    # the only allowed t is the lowest answered score, 0.05.
    m0_abstained = [True] + [False] * 9
    assert choose_threshold(SUFF_SCORES, [True] * 10, m0_abstained, 0.10) == pytest.approx(0.05)


def test_choose_threshold_returns_minus_inf_when_m0_alone_exceeds_budget() -> None:
    m0_abstained = [True, True] + [False] * 8                  # 20% over-refusal before gating
    assert choose_threshold(SUFF_SCORES, [True] * 10, m0_abstained, 0.10) == -math.inf


def test_choose_threshold_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        choose_threshold([0.5], [True, False], [False], 0.1)


def test_assign_folds_is_stratified() -> None:
    sufficient = [True] * 10 + [False] * 7
    folds = assign_folds(sufficient, n_folds=2, seed=42)
    for group, expected in ((True, [5, 5]), (False, [4, 3])):
        counts = [sum(1 for f, s in zip(folds, sufficient) if s == group and f == k) for k in (0, 1)]
        assert counts == expected


def test_assign_folds_is_reproducible_and_seed_dependent() -> None:
    sufficient = [i % 3 == 0 for i in range(60)]
    assert assign_folds(sufficient, 2, 42) == assign_folds(sufficient, 2, 42)
    assert assign_folds(sufficient, 2, 42) != assign_folds(sufficient, 2, 7)


def test_assign_folds_rejects_single_fold() -> None:
    with pytest.raises(ValueError):
        assign_folds([True, False], n_folds=1, seed=42)


# --- Learned gates (M4): cross-fit with a threshold from inner out-of-fold scores ---------------

def _toy_problem(n: int = 40) -> tuple[np.ndarray, list[bool], list[bool], list[int]]:
    """Column 0 = question id (lets the spy see which rows it was trained on); column 1 = a fixed score."""
    rng = np.random.default_rng(0)
    sufficient = [i % 2 == 0 for i in range(n)]
    score_col = np.where(sufficient, rng.uniform(0.3, 1.0, n), rng.uniform(0.0, 0.7, n))
    X = np.column_stack([np.arange(n), score_col])
    m0 = [i % 7 == 0 for i in range(n)]
    return X, sufficient, m0, assign_folds(sufficient, 2, seed=1)


class _Spy:
    """Fake fit/score/weights: the 'model' ignores training and returns column 1, but every fit is recorded."""

    def __init__(self) -> None:
        self.trained_on: list[set[int]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> str:
        self.trained_on.append({int(i) for i in X[:, 0]})
        return "model"

    def score(self, model: str, X: np.ndarray) -> np.ndarray:
        return X[:, 1]

    def weights(self, model: str) -> dict[str, float]:
        return {"score": 1.0, "intercept": 0.0}


def _run(spy: _Spy, X: np.ndarray, suff: list[bool], m0: list[bool], folds: list[int]) -> tuple:
    return crossfit_learned(X, suff, m0, folds, 0.10, inner_folds=5, seed=3, fit=spy.fit, score=spy.score,
                            weights=spy.weights)


def test_crossfit_learned_never_trains_on_held_out_fold() -> None:
    X, suff, m0, folds = _toy_problem()
    spy = _Spy()
    _run(spy, X, suff, m0, folds)
    # Per held-out fold: 5 inner models + 1 final model, all trained on the OTHER fold only.
    assert len(spy.trained_on) == 2 * 6
    for k, calls in ((0, spy.trained_on[:6]), (1, spy.trained_on[6:])):
        held = {i for i, f in enumerate(folds) if f == k}
        assert all(not (ids & held) for ids in calls)
    # Each inner model leaves out a different fifth of the training half.
    other = {i for i, f in enumerate(folds) if f != 0}
    left_out = [other - ids for ids in spy.trained_on[:5]]
    assert set().union(*left_out) == other and sum(len(s) for s in left_out) == len(other)


def test_crossfit_learned_threshold_comes_from_training_half_only() -> None:
    # The spy's scores do not depend on training, so the inner out-of-fold scores equal column 1
    # of the training half, and the threshold must equal choose_threshold on exactly those rows.
    X, suff, m0, folds = _toy_problem()
    _, _, log, _ = _run(_Spy(), X, suff, m0, folds)
    for row in log:
        tr = [i for i, f in enumerate(folds) if f != row["held_out_fold"]]
        expected = choose_threshold([X[i, 1] for i in tr], [suff[i] for i in tr], [m0[i] for i in tr], 0.10)
        assert row["threshold"] == expected


def test_crossfit_learned_scores_every_row_once_and_is_deterministic() -> None:
    X, suff, m0, folds = _toy_problem()
    scores, flags, log, weights = _run(_Spy(), X, suff, m0, folds)
    assert scores == pytest.approx(X[:, 1].tolist())
    assert [r["held_out_fold"] for r in log] == [0, 1]
    assert len(weights) == 2 * 2                         # 2 folds x (1 feature + intercept)
    for i, flag in enumerate(flags):                     # flags follow each fold's own threshold
        t = log[folds[i]]["threshold"]
        assert flag == (m0[i] or scores[i] < t)
    assert _run(_Spy(), X, suff, m0, folds)[1] == flags


def test_fit_learned_with_threshold_uses_out_of_fold_scores_then_all_rows() -> None:
    # Week 6: train on all validation rows; threshold from inner out-of-fold scores of those rows.
    X, suff, m0, _ = _toy_problem()
    spy = _Spy()
    model, t, oof = fit_learned_with_threshold(X, np.array(suff), m0, 0.10, inner_folds=5, seed=3,
                                               fit=spy.fit, score=spy.score)
    assert model == "model"
    assert len(spy.trained_on) == 6                                   # 5 inner models + 1 final
    assert all(len(ids) < len(suff) for ids in spy.trained_on[:5])    # inner models leave rows out
    assert spy.trained_on[5] == set(range(len(suff)))                 # final model sees every row
    assert oof == pytest.approx(X[:, 1].tolist())
    assert t == choose_threshold(X[:, 1].tolist(), suff, m0, 0.10)


def test_out_of_fold_scores_cover_every_row() -> None:
    X, suff, _, _ = _toy_problem()
    spy = _Spy()
    oof = out_of_fold_scores(X, np.array(suff), 5, seed=3, fit=spy.fit, score=spy.score)
    assert not np.isnan(oof).any()
    assert len(spy.trained_on) == 5
