"""Measure retrieval recall@k on answerable questions from one split.

Usage:
    python scripts/build_index.py --config configs/week2_retrieval.yaml   # first
    python scripts/eval_retrieval.py --config configs/week2_retrieval.yaml

Writes:
    results/retrieval_recall_<split>.csv         one summary row
    results/retrieval_<split>_per_question.csv   one row per question (for error analysis)
"""

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evidencegate.config import load_config
from evidencegate.evaluate import recall_at_k
from evidencegate.ingest import Chunk
from evidencegate.retrieve import MiniLMEncoder, load_index, retrieve
from evidencegate.splits import split_titles
from evidencegate.squad import load_squad, validate_squad


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    return parser.parse_args()


def answerable_questions(data: dict[str, Any], titles: set[str]) -> list[dict[str, Any]]:
    """Collect answerable questions from the given articles, with their gold paragraph id."""
    rows = []
    for article in data["data"]:
        if article["title"] not in titles:
            continue
        for p_idx, paragraph in enumerate(article["paragraphs"]):
            for qa in paragraph["qas"]:
                if qa["is_impossible"]:
                    continue
                rows.append(
                    {
                        "id": qa["id"],
                        "question": qa["question"],
                        "paragraph_id": f"{article['title']}#{p_idx}",
                        "answers": [a["text"] for a in qa["answers"]],
                    }
                )
    return rows


def relevant_chunk_ids(chunks_by_paragraph: dict[str, list[Chunk]], paragraph_id: str, answers: list[str]) -> set[str]:
    """Chunks of the gold paragraph that contain a gold answer (case-insensitive).

    For a paragraph that was not split this is just its single chunk. If no
    chunk contains the answer text (rare whitespace quirks), fall back to all
    chunks of the gold paragraph.
    """
    candidates = chunks_by_paragraph[paragraph_id]
    lowered = [a.lower() for a in answers]
    hits = {c.chunk_id for c in candidates if any(a in c.text.lower() for a in lowered)}
    return hits or {c.chunk_id for c in candidates}


def main() -> None:
    """Load index -> pick split questions -> retrieve -> recall@k -> write CSVs."""
    args = parse_args()
    config = load_config(args.config)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    ret_cfg = config["retrieval"]
    split_name = ret_cfg["eval_split"]
    if split_name == "test":
        raise ValueError("Refusing to evaluate retrieval settings on the test split.")

    index, chunks, manifest = load_index(ret_cfg["index_dir"], ret_cfg["embedding_model"])

    data = load_squad(config["data"]["raw_path"])
    validate_squad(data)
    split_cfg = config["data"]["split"]
    splits = split_titles(
        [a["title"] for a in data["data"]],
        {name: split_cfg[name] for name in ("train", "val", "test")},
        seed=config["seed"],
    )
    questions = answerable_questions(data, splits[split_name])
    print(f"{split_name}: {len(splits[split_name])} articles, {len(questions)} answerable questions")

    chunks_by_paragraph: dict[str, list[Chunk]] = {}
    for c in chunks:
        chunks_by_paragraph.setdefault(c.paragraph_id, []).append(c)
    relevant = [relevant_chunk_ids(chunks_by_paragraph, q["paragraph_id"], q["answers"]) for q in questions]

    k_values = sorted(ret_cfg["k_values"])
    encoder = MiniLMEncoder(ret_cfg["embedding_model"], batch_size=ret_cfg["batch_size"])
    results = retrieve([q["question"] for q in questions], encoder, index, chunks, k=max(k_values))
    retrieved = [[p.chunk_id for p in passages] for passages in results]

    summary: dict[str, Any] = {
        "experiment": config.get("experiment_name", ""),
        "split": split_name,
        "n_questions": len(questions),
        "n_chunks": len(chunks),
        "model": manifest["embedding_model"],
        "chunk_words": manifest["chunk_words"],
        "chunk_overlap": manifest["chunk_overlap"],
    }
    for k in k_values:
        summary[f"recall@{k}"] = round(recall_at_k(retrieved, relevant, k), 4)

    results_dir = Path(config["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / f"retrieval_recall_{split_name}.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)

    per_question = pd.DataFrame(
        {
            "id": [q["id"] for q in questions],
            "question": [q["question"] for q in questions],
            "gold_paragraph": [q["paragraph_id"] for q in questions],
            "top_ids": ["|".join(ids) for ids in retrieved],
            "top_scores": ["|".join(f"{p.score:.4f}" for p in passages) for passages in results],
            "rank_of_first_hit": [
                next((r + 1 for r, cid in enumerate(ids) if cid in rel), None) for ids, rel in zip(retrieved, relevant)
            ],
        }
    )
    per_question_path = results_dir / f"retrieval_{split_name}_per_question.csv"
    per_question.to_csv(per_question_path, index=False)

    print(pd.DataFrame([summary]).to_string(index=False))
    print(f"Wrote {summary_path} and {per_question_path}")


if __name__ == "__main__":
    main()
