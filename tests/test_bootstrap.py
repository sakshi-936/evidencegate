"""Tests for the bootstrap CI functions in evaluate.py (functions written by Sakshi).

Interface under test:
    bootstrap_indices(n, n_resamples, seed, strata=None) -> np.ndarray of shape (n_resamples, n)
    bootstrap_ci(statistic, n, *, n_resamples=10_000, confidence=0.95, seed=42, strata=None)
        -> {"estimate", "low", "high"}       statistic(idx) computes the metric on rows idx
    paired_bootstrap_diff(statistic_a, statistic_b, n, **same_kwargs)
        -> {"estimate", "low", "high"}       for statistic_a - statistic_b on the same resamples

The functions are looked up when each test runs, so until they exist these tests
fail one by one instead of stopping the whole test run.
"""

import numpy as np
import pytest

from evidencegate import evaluate as ev


def mean_of(values: np.ndarray):
    """Statistic: mean of values over the resampled rows."""
    return lambda idx: float(values[idx].mean())


def coin(n: int, seed: int = 0) -> np.ndarray:
    """n fair 0/1 outcomes (fixed seed)."""
    return np.random.default_rng(seed).integers(0, 2, n).astype(float)


# --- bootstrap_indices --------------------------------------------------------------------------------

def test_indices_shape_and_range() -> None:
    idx = ev.bootstrap_indices(50, 200, seed=1)
    assert idx.shape == (200, 50)
    assert idx.min() >= 0 and idx.max() < 50
    assert np.issubdtype(idx.dtype, np.integer)


def test_indices_draw_with_replacement() -> None:
    idx = ev.bootstrap_indices(50, 200, seed=1)
    assert any(len(set(row)) < 50 for row in idx)          # some rows repeat: drawn with replacement


def test_indices_with_strata_keep_group_sizes_and_stay_in_group() -> None:
    strata = [True] * 30 + [False] * 20
    idx = ev.bootstrap_indices(50, 300, seed=2, strata=strata)
    group = np.asarray(strata)
    for row in idx:
        assert group[row].sum() == 30                       # always 30 from the True group
        assert (~group[row]).sum() == 20                    # and 20 from the False group


def test_indices_are_reproducible_and_seed_dependent() -> None:
    a = ev.bootstrap_indices(40, 100, seed=5)
    assert np.array_equal(a, ev.bootstrap_indices(40, 100, seed=5))
    assert not np.array_equal(a, ev.bootstrap_indices(40, 100, seed=6))


# --- bootstrap_ci -----------------------------------------------------------------------------------

def test_ci_is_reproducible_and_seed_dependent() -> None:
    values = coin(200)
    a = ev.bootstrap_ci(mean_of(values), 200, n_resamples=2000, seed=42)
    assert a == ev.bootstrap_ci(mean_of(values), 200, n_resamples=2000, seed=42)
    b = ev.bootstrap_ci(mean_of(values), 200, n_resamples=2000, seed=7)
    assert (a["low"], a["high"]) != (b["low"], b["high"])


def test_ci_of_constant_data_has_zero_width() -> None:
    r = ev.bootstrap_ci(mean_of(np.ones(30)), 30, n_resamples=500)
    assert r["estimate"] == r["low"] == r["high"] == 1.0


def test_ci_estimate_is_full_sample_value_and_inside_interval() -> None:
    values = coin(300, seed=3)
    r = ev.bootstrap_ci(mean_of(values), 300, n_resamples=2000)
    assert r["estimate"] == pytest.approx(values.mean())    # not the mean of the bootstrap values
    assert r["low"] <= r["estimate"] <= r["high"]


def test_ci_width_matches_theory_for_a_proportion() -> None:
    # Proportion near 0.5 with n = 400: 95% width is about 2 * 1.96 * sqrt(0.25 / 400) = 0.098.
    values = coin(400, seed=4)
    r = ev.bootstrap_ci(mean_of(values), 400, n_resamples=10_000)
    assert 0.08 < r["high"] - r["low"] < 0.12


def test_ci_wider_at_higher_confidence() -> None:
    values = coin(200, seed=8)
    r90 = ev.bootstrap_ci(mean_of(values), 200, n_resamples=4000, confidence=0.90)
    r99 = ev.bootstrap_ci(mean_of(values), 200, n_resamples=4000, confidence=0.99)
    assert r99["high"] - r99["low"] > r90["high"] - r90["low"]


def test_ci_with_strata_never_leaves_a_group_empty() -> None:
    # A rate over 3 rows of 60: without strata, some resamples would contain none of them.
    group = np.array([True] * 3 + [False] * 57)
    values = np.array([1.0, 0.0, 1.0] + [0.0] * 57)
    stat = lambda idx: float(values[idx][group[idx]].mean())   # fails on an empty group
    r = ev.bootstrap_ci(stat, 60, n_resamples=1000, strata=group.tolist())
    assert 0.0 <= r["low"] <= r["high"] <= 1.0


@pytest.mark.parametrize("kwargs", [{"n_resamples": 0}, {"confidence": 0.0}, {"confidence": 1.0},
                                    {"strata": [True, False]}])
def test_ci_rejects_invalid_inputs(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ev.bootstrap_ci(mean_of(np.ones(10)), 10, **kwargs)


# --- paired_bootstrap_diff ----------------------------------------------------------------------------

def test_paired_diff_of_identical_systems_is_exactly_zero() -> None:
    values = coin(200, seed=9)
    r = ev.paired_bootstrap_diff(mean_of(values), mean_of(values), 200, n_resamples=1000)
    assert r["estimate"] == r["low"] == r["high"] == 0.0


def test_paired_diff_estimate_and_sign() -> None:
    a = coin(400, seed=10)
    b = a.copy()
    b[np.flatnonzero(a == 0)[:20]] = 1.0                    # b scores 1 on 20 extra rows, never lower
    r = ev.paired_bootstrap_diff(mean_of(a), mean_of(b), 400, n_resamples=4000)
    assert r["estimate"] == pytest.approx(a.mean() - b.mean())
    assert r["high"] < 0                                    # a - b < 0 on (practically) every resample


def test_paired_diff_narrower_than_unpaired() -> None:
    # Two systems that differ on only 5 of 400 questions: pairing cancels the shared
    # question difficulty, so its interval is far narrower than the independent one.
    a = coin(400, seed=11)
    b = a.copy()
    b[:5] = 1.0 - b[:5]
    paired = ev.paired_bootstrap_diff(mean_of(a), mean_of(b), 400, n_resamples=4000, seed=1)
    ca = ev.bootstrap_ci(mean_of(a), 400, n_resamples=4000, seed=1)
    cb = ev.bootstrap_ci(mean_of(b), 400, n_resamples=4000, seed=2)
    unpaired_width = np.hypot(ca["high"] - ca["low"], cb["high"] - cb["low"])
    assert paired["high"] - paired["low"] < 0.5 * unpaired_width
