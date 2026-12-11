"""Load a saved FAISS index and return the top-k passages for questions."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import faiss
import numpy as np

from evidencegate.ingest import CHUNKS_FILE, INDEX_FILE, MANIFEST_FILE, Chunk, embed_texts


class Encoder(Protocol):
    """Anything that turns a list of texts into unit-length vectors.

    The real implementation wraps MiniLM; tests use a tiny fake.
    """

    def encode(self, texts: list[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class RetrievedPassage:
    """One search result. score is cosine similarity (higher = closer)."""

    chunk_id: str
    paragraph_id: str
    text: str
    score: float


class MiniLMEncoder:
    """Adapter so a sentence-transformers model matches the Encoder protocol."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        """Load the model on CPU (imported lazily so tests never need it)."""
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed texts as float32 unit vectors."""
        return embed_texts(self.model, texts, self.batch_size)


def load_index(index_dir: str | Path, expected_model: str) -> tuple[faiss.Index, list[Chunk], dict[str, Any]]:
    """Load index, chunks and manifest; refuse an index built with another model."""
    index_dir = Path(index_dir)
    if not (index_dir / INDEX_FILE).exists():
        raise FileNotFoundError(f"No index at {index_dir}. Run scripts/build_index.py first.")
    with open(index_dir / MANIFEST_FILE, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("embedding_model") != expected_model:
        raise ValueError(
            f"Index was built with {manifest.get('embedding_model')!r}, but config asks for {expected_model!r}."
        )
    index = faiss.read_index(str(index_dir / INDEX_FILE))
    with open(index_dir / CHUNKS_FILE, encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
    if index.ntotal != len(chunks):
        raise ValueError(f"Index has {index.ntotal} vectors but chunks file has {len(chunks)} rows.")
    return index, chunks, manifest


def retrieve(
    questions: list[str], encoder: Encoder, index: faiss.Index, chunks: list[Chunk], k: int
) -> list[list[RetrievedPassage]]:
    """Return the top-k passages for each question, highest score first.

    All questions are embedded in one batch (much faster than one at a time).
    k is capped at the corpus size.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not questions:
        return []
    k = min(k, index.ntotal)
    query_vectors = np.ascontiguousarray(encoder.encode(questions), dtype=np.float32)
    scores, ids = index.search(query_vectors, k)
    results: list[list[RetrievedPassage]] = []
    for row_scores, row_ids in zip(scores, ids):
        passages = [
            RetrievedPassage(chunks[i].chunk_id, chunks[i].paragraph_id, chunks[i].text, float(s))
            for s, i in zip(row_scores, row_ids)
            if i != -1
        ]
        results.append(passages)
    return results


def check_same_passages(saved_ids: list[str], retrieved: list[list[RetrievedPassage]]) -> None:
    """Stop if re-retrieval does not give the exact passages (and order) saved as "id1|id2|..." strings."""
    if len(saved_ids) != len(retrieved):
        raise ValueError(f"{len(saved_ids)} saved rows but {len(retrieved)} retrieved rows.")
    bad = [i for i, (s, r) in enumerate(zip(saved_ids, retrieved)) if s.split("|") != [p.chunk_id for p in r]]
    if bad:
        raise ValueError(f"{len(bad)} questions retrieved different passages than M0 (first row: {bad[0]}). "
                         "Index or retrieval settings changed since M0 was run.")
