"""Tests for cross-fit fold assignment and threshold selection (hand-computed cases)."""

import math

import pytest

from evidencegate.gate.threshold import assign_folds, choose_threshold, gated_abstentions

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
