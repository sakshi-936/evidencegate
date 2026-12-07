"""Tests for evidencegate.retrieve on a tiny fake corpus (no model download)."""

from pathlib import Path

import numpy as np
import pytest

from evidencegate.ingest import Chunk, build_index, save_index
from evidencegate.retrieve import load_index, retrieve

VOCAB: list[str] = [
    "cat", "cats", "purr", "whiskers",
    "volcano", "lava", "hot", "eruption",
    "chess", "king", "board", "checkmate",
    "river", "water", "flows", "sea",
]

CORPUS: list[Chunk] = [
    Chunk("Cats#0#0", "Cats#0", "Cats", "cats purr and have whiskers"),
    Chunk("Volcano#0#0", "Volcano#0", "Volcano", "a volcano eruption sends hot lava"),
    Chunk("Chess#0#0", "Chess#0", "Chess", "in chess checkmate traps the king on the board"),
    Chunk("River#0#0", "River#0", "River", "a river flows water to the sea"),
]

MODEL_NAME = "fake-bow"


class FakeEncoder:
    """Bag-of-words encoder over a fixed vocabulary, unit-normalised."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Count vocabulary words in each text and scale each row to length 1."""
        vectors = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                word = word.strip("?.,")
                if word in VOCAB:
                    vectors[row, VOCAB.index(word)] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)


@pytest.fixture
def index_and_encoder():
    """A FAISS index over the fake corpus plus the matching encoder."""
    encoder = FakeEncoder()
    index = build_index(encoder.encode([c.text for c in CORPUS]))
    return index, encoder


def test_volcano_question_ranks_volcano_first(index_and_encoder) -> None:
    """The passage sharing the most words with the question comes first."""
    index, encoder = index_and_encoder
    [top] = retrieve(["how hot is volcano lava?"], encoder, index, CORPUS, k=3)
    assert top[0].paragraph_id == "Volcano#0"


def test_returns_k_results_sorted_by_score(index_and_encoder) -> None:
    """Exactly k results, scores from highest to lowest."""
    index, encoder = index_and_encoder
    [top] = retrieve(["chess king"], encoder, index, CORPUS, k=3)
    assert len(top) == 3
    scores = [p.score for p in top]
    assert scores == sorted(scores, reverse=True)


def test_k_larger_than_corpus_is_capped(index_and_encoder) -> None:
    """Asking for more passages than exist returns the whole corpus."""
    index, encoder = index_and_encoder
    [top] = retrieve(["river water"], encoder, index, CORPUS, k=10)
    assert len(top) == len(CORPUS)
    assert {p.chunk_id for p in top} == {c.chunk_id for c in CORPUS}


def test_batch_of_questions(index_and_encoder) -> None:
    """Several questions at once give one result list each, in order."""
    index, encoder = index_and_encoder
    results = retrieve(["cats purr", "river sea"], encoder, index, CORPUS, k=1)
    assert [r[0].paragraph_id for r in results] == ["Cats#0", "River#0"]


def test_save_load_roundtrip(tmp_path: Path, index_and_encoder) -> None:
    """A saved and reloaded index gives the same results."""
    index, encoder = index_and_encoder
    save_index(tmp_path, index, CORPUS, {"embedding_model": MODEL_NAME})
    loaded_index, loaded_chunks, manifest = load_index(tmp_path, expected_model=MODEL_NAME)
    assert loaded_chunks == CORPUS
    assert manifest["n_chunks"] == len(CORPUS)
    before = retrieve(["volcano eruption"], encoder, index, CORPUS, k=4)
    after = retrieve(["volcano eruption"], encoder, loaded_index, loaded_chunks, k=4)
    assert [p.chunk_id for p in before[0]] == [p.chunk_id for p in after[0]]


def test_load_rejects_wrong_model(tmp_path: Path, index_and_encoder) -> None:
    """Loading an index built with a different model raises an error."""
    index, _ = index_and_encoder
    save_index(tmp_path, index, CORPUS, {"embedding_model": MODEL_NAME})
    with pytest.raises(ValueError, match="built with"):
        load_index(tmp_path, expected_model="some-other-model")


def test_load_missing_index_gives_hint(tmp_path: Path) -> None:
    """A missing index tells the user to run build_index.py."""
    with pytest.raises(FileNotFoundError, match="build_index"):
        load_index(tmp_path / "nope", expected_model=MODEL_NAME)
