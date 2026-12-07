"""Tests for evidencegate.ingest chunking (no model needed)."""

import pytest

from evidencegate.ingest import build_chunks, chunk_text


def test_short_text_is_one_chunk() -> None:
    """Text no longer than the window stays whole."""
    assert chunk_text("one two three", size=5, overlap=1) == ["one two three"]


def test_windows_overlap_and_lose_no_words() -> None:
    """Long text is split into overlapping windows that cover every word."""
    words = [f"w{i}" for i in range(23)]  # windows start at 0, 7, and 13 (end-aligned)
    split = [c.split() for c in chunk_text(" ".join(words), size=10, overlap=3)]
    assert all(len(c) == 10 for c in split)
    for prev, nxt in zip(split, split[1:]):
        assert len(set(prev) & set(nxt)) >= 3  # neighbours share at least `overlap` words
    assert split[0][0] == "w0"
    assert split[-1][-1] == "w22"
    assert {w for c in split for w in c} == set(words)


def test_regular_overlap_is_exact() -> None:
    """When the windows fit evenly, neighbours share exactly `overlap` words."""
    words = [f"w{i}" for i in range(17)]  # windows start at 0 and 7
    split = [c.split() for c in chunk_text(" ".join(words), size=10, overlap=3)]
    assert len(split) == 2
    assert split[0][-3:] == split[1][:3]


def test_bad_overlap_rejected() -> None:
    """Overlap must be smaller than the window."""
    with pytest.raises(ValueError):
        chunk_text("a b c", size=3, overlap=3)


def test_build_chunks_keeps_paragraph_link() -> None:
    """Each chunk records which article paragraph it came from."""
    data = {"data": [{"title": "T", "paragraphs": [{"context": "a b c", "qas": []}, {"context": "d e", "qas": []}]}]}
    chunks = build_chunks(data, size=10, overlap=2)
    assert [c.paragraph_id for c in chunks] == ["T#0", "T#1"]
    assert [c.chunk_id for c in chunks] == ["T#0#0", "T#1#0"]
