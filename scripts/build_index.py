"""Chunk all SQuAD 2.0 dev paragraphs, embed them, and save a FAISS index.

Usage:
    python scripts/build_index.py --config configs/week2_retrieval.yaml
"""

import argparse
import random

import numpy as np

from evidencegate.config import load_config
from evidencegate.ingest import build_chunks, build_index, save_index
from evidencegate.retrieve import MiniLMEncoder
from evidencegate.squad import load_squad, validate_squad


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    return parser.parse_args()


def main() -> None:
    """Load SQuAD -> chunk every paragraph -> embed -> save index under data/processed/."""
    args = parse_args()
    config = load_config(args.config)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    ret_cfg = config["retrieval"]

    data = load_squad(config["data"]["raw_path"])
    validate_squad(data)

    # All dev paragraphs go in the index: other articles act as realistic distractors.
    chunks = build_chunks(data, ret_cfg["chunk_words"], ret_cfg["chunk_overlap"])
    print(f"Built {len(chunks)} chunks")

    encoder = MiniLMEncoder(ret_cfg["embedding_model"], batch_size=ret_cfg["batch_size"])
    embeddings = encoder.encode([c.text for c in chunks])
    index = build_index(embeddings)

    manifest = {
        "embedding_model": ret_cfg["embedding_model"],
        "chunk_words": ret_cfg["chunk_words"],
        "chunk_overlap": ret_cfg["chunk_overlap"],
        "source": config["data"]["raw_path"],
    }
    out_dir = save_index(ret_cfg["index_dir"], index, chunks, manifest)
    print(f"Saved index ({index.ntotal} vectors, dim {index.d}) to {out_dir}")


if __name__ == "__main__":
    main()
