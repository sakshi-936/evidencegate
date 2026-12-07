"""Tests for evidencegate.splits."""

import pytest

from evidencegate.splits import split_titles

TITLES = [f"Article{i}" for i in range(35)]
FRACTIONS = {"train": 0.6, "val": 0.2, "test": 0.2}


def test_splits_are_disjoint_and_cover_all() -> None:
    """Every title lands in exactly one split."""
    splits = split_titles(TITLES, FRACTIONS, seed=42)
    train, val, test = splits["train"], splits["val"], splits["test"]
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == set(TITLES)
    assert (len(train), len(val), len(test)) == (21, 7, 7)


def test_same_seed_same_split_regardless_of_order() -> None:
    """Same seed gives the same split, even if input order changes."""
    a = split_titles(TITLES, FRACTIONS, seed=42)
    b = split_titles(list(reversed(TITLES)), FRACTIONS, seed=42)
    assert a == b


def test_different_seed_changes_split() -> None:
    """A different seed shuffles differently."""
    assert split_titles(TITLES, FRACTIONS, seed=1) != split_titles(TITLES, FRACTIONS, seed=2)


def test_fractions_must_sum_to_one() -> None:
    """Bad fractions are rejected."""
    with pytest.raises(ValueError, match="sum to 1"):
        split_titles(TITLES, {"train": 0.5, "val": 0.2, "test": 0.2}, seed=0)
