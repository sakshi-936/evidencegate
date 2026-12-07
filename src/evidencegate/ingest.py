"""Turn SQuAD paragraphs into chunks, embed them, and save a FAISS index.

Pipeline: paragraphs -> word-window chunks -> unit-length embeddings ->
FAISS inner-product index (inner product of unit vectors = cosine similarity).
"""

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import faiss
import numpy as np

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"


class SentenceEncoder(Protocol):
    """Minimal interface of a sentence-transformers model that we rely on."""

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray: ...


@dataclass(frozen=True)
class Chunk:
    """One searchable piece of text and where it came from."""

    chunk_id: str       # e.g. "Normans#3#0"  (paragraph id + window number)
    paragraph_id: str   # e.g. "Normans#3"    (article title + paragraph index)
    title: str
    text: str


def iter_paragraphs(data: dict[str, Any]) -> Iterator[tuple[str, str, str]]:
    """Yield (paragraph_id, title, context) for every paragraph in a SQuAD dict."""
    for article in data["data"]:
        title = article["title"]
        for p_idx, paragraph in enumerate(article["paragraphs"]):
            yield f"{title}#{p_idx}", title, paragraph["context"]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of at most `size` words, sharing `overlap` words.

    Texts with <= size words come back as a single chunk. The last window is
    aligned to the end of the text so no words are lost.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    starts = list(range(0, len(words) - size, step)) + [len(words) - size]
    return [" ".join(words[s : s + size]) for s in starts]


def build_chunks(data: dict[str, Any], size: int, overlap: int) -> list[Chunk]:
    """Chunk every paragraph of a SQuAD dict, keeping a link to its paragraph."""
    chunks: list[Chunk] = []
    for paragraph_id, title, context in iter_paragraphs(data):
        for w_idx, piece in enumerate(chunk_text(context, size, overlap)):
            chunks.append(Chunk(f"{paragraph_id}#{w_idx}", paragraph_id, title, piece))
    return chunks


def embed_texts(model: SentenceEncoder, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed texts as float32 unit vectors, shape (len(texts), dim)."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 100,
    )
    return np.asarray(vectors, dtype=np.float32)


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build an exact inner-product FAISS index from unit-length embeddings."""
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("embeddings must be a non-empty 2-D array")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
    return index


def save_index(index_dir: str | Path, index: faiss.Index, chunks: list[Chunk], manifest: dict[str, Any]) -> Path:
    """Write index.faiss, chunks.jsonl and manifest.json into index_dir.

    Row i of the FAISS index corresponds to line i of chunks.jsonl.
    """
    if index.ntotal != len(chunks):
        raise ValueError(f"index has {index.ntotal} vectors but there are {len(chunks)} chunks")
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / INDEX_FILE))
    with open(index_dir / CHUNKS_FILE, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    full_manifest = {**manifest, "n_chunks": len(chunks), "dim": index.d}
    with open(index_dir / MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(full_manifest, f, indent=2)
    return index_dir
