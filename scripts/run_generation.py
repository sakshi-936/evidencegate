"""Generate M0 baseline answers: top-k retrieved passages -> llama3.2:3b, resumable.

Usage:
    python scripts/run_generation.py --config configs/week2_generation_m0.yaml --limit 10   # timing run
    python scripts/run_generation.py --config configs/week2_generation_m0.yaml              # full sample
    python scripts/run_generation.py --config configs/week6_test.yaml --allow-test-split    # final test run

Writes (gitignored, under run_dir):
    answers.jsonl      one JSON record per question, appended as it goes
    fingerprint.json   settings of this run; resuming with other settings is refused
Score afterwards with scripts/score_generation.py.
"""

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from evidencegate.config import load_config
from evidencegate.generate import (
    ANSWERS_FILE,
    OllamaGenerator,
    append_record,
    check_or_write_fingerprint,
    format_prompt,
    load_done,
    run_fingerprint,
)
from evidencegate.protocol import guard_split
from evidencegate.retrieve import MiniLMEncoder, load_index, retrieve
from evidencegate.sampling import balanced_sample, label_sufficiency, split_questions
from evidencegate.splits import split_titles
from evidencegate.squad import load_squad, validate_squad

CANDIDATE_SIZES: tuple[int, ...] = (200, 400, 600, 1000)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N sampled questions")
    parser.add_argument("--allow-test-split", action="store_true",
                        help="Required to run on the test split (protocol must be committed)")
    return parser.parse_args()


def choose_sample_size(config: dict[str, Any], limit: int | None, n_available: int) -> int:
    """Use --limit if given (timing run), else sample.size from the config."""
    size = config["sample"]["size"]
    if limit is not None:
        return limit
    if size is None:
        raise ValueError("sample.size is not set. Run with --limit 10 first to time it, then set sample.size.")
    return min(int(size), n_available)


def print_timing(seconds: list[float], already_done: int) -> None:
    """Print per-question timing and projected total time for candidate sample sizes."""
    if not seconds:
        print(f"No new questions generated ({already_done} already on disk).")
        return
    mean, worst = float(np.mean(seconds)), float(np.max(seconds))
    print(f"\nTiming over {len(seconds)} new questions: mean {mean:.1f}s, max {worst:.1f}s per question")
    for n in CANDIDATE_SIZES:
        print(f"  n = {n:5d}: about {n * mean / 3600:.1f} hours")


def main() -> None:
    """Sample val questions -> retrieve -> generate missing answers -> append to disk."""
    args = parse_args()
    config = load_config(args.config)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    gen_cfg, ret_cfg = config["generation"], config["retrieval"]
    split_name = config["sample"]["split"]
    guard_split(config, args.config, split_name, args.allow_test_split)

    data = load_squad(config["data"]["raw_path"])
    validate_squad(data)
    split_cfg = config["data"]["split"]
    splits = split_titles(
        [a["title"] for a in data["data"]], {name: split_cfg[name] for name in ("train", "val", "test")}, seed=seed
    )
    questions = split_questions(data, splits[split_name])
    n = choose_sample_size(config, args.limit, len(questions))
    sample = balanced_sample(questions, n, seed)
    print(f"{split_name}: {len(questions)} questions; sampled {len(sample)} (balanced answerable/unanswerable)")

    run_dir = Path(config["run_dir"])
    check_or_write_fingerprint(run_dir, run_fingerprint(gen_cfg, ret_cfg["embedding_model"]))
    answers_path = run_dir / ANSWERS_FILE
    done = load_done(answers_path)
    todo = [q for q in sample if q["id"] not in done]
    print(f"{len(sample) - len(todo)} already answered, {len(todo)} to go")
    if not todo:
        return

    index, chunks, _ = load_index(ret_cfg["index_dir"], ret_cfg["embedding_model"])
    encoder = MiniLMEncoder(ret_cfg["embedding_model"], batch_size=ret_cfg["batch_size"])
    retrieved = retrieve([q["question"] for q in todo], encoder, index, chunks, k=gen_cfg["top_k_passages"])

    generator = OllamaGenerator(
        gen_cfg["model"], gen_cfg["temperature"], gen_cfg["seed"], gen_cfg["num_ctx"], gen_cfg["num_predict"]
    )
    seconds: list[float] = []
    for q, passages in tqdm(list(zip(todo, retrieved)), desc="generating"):
        texts = [p.text for p in passages]
        prompt = format_prompt(q["question"], texts, gen_cfg["prompt_template"])
        start = time.perf_counter()
        answer = generator.generate(prompt)
        elapsed = time.perf_counter() - start
        seconds.append(elapsed)
        append_record(
            answers_path,
            {
                "id": q["id"],
                "question": q["question"],
                "is_impossible": q["is_impossible"],
                "gold_answers": q["answers"],
                "retrieved_ids": [p.chunk_id for p in passages],
                "sufficient": label_sufficiency(texts, q["answers"]),
                "answer": answer,
                "seconds": round(elapsed, 3),
            },
        )
    print_timing(seconds, len(sample) - len(todo))
    print(f"Answers in {answers_path}")


if __name__ == "__main__":
    main()
