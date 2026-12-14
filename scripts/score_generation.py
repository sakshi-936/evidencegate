"""Score M0 answers with the metric functions in evaluate.py and write results CSVs.

Usage:
    python scripts/score_generation.py --config configs/week2_generation_m0.yaml

Writes:
    results/<experiment>_<split>_summary.csv        one row per group, with n
    results/<experiment>_<split>_per_question.csv   every answer, for error analysis

Groups:
    sufficient                      a gold answer string is in the top-k passages
    insufficient                    everything else, split further into:
      insufficient_unanswerable       SQuAD marks the question unanswerable
      insufficient_retrieval_miss     answerable, but retrieval missed the answer
Abstentions count as 0 for EM and F1 on sufficient questions.
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evidencegate.config import load_config
from evidencegate.evaluate import abstention_rate, exact_match, f1_score, is_abstention
from evidencegate.generate import ANSWERS_FILE, load_done
from evidencegate.protocol import guard_split, stage_path
from evidencegate.sampling import balanced_sample, split_questions
from evidencegate.splits import split_titles
from evidencegate.squad import load_squad


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--allow-test-split", action="store_true",
                        help="Required to score the test split (protocol must be committed)")
    return parser.parse_args()


def sample_ids(config: dict[str, Any]) -> list[str]:
    """Rebuild the same balanced sample as run_generation.py and return its ids in order."""
    data = load_squad(config["data"]["raw_path"])
    split_cfg = config["data"]["split"]
    splits = split_titles(
        [a["title"] for a in data["data"]],
        {name: split_cfg[name] for name in ("train", "val", "test")},
        seed=config["seed"],
    )
    questions = split_questions(data, splits[config["sample"]["split"]])
    size = config["sample"]["size"]
    if size is None:
        raise ValueError("sample.size is not set in the config.")
    return [q["id"] for q in balanced_sample(questions, min(int(size), len(questions)), config["seed"])]


def score_records(records: list[dict[str, Any]], abstain_text: str) -> pd.DataFrame:
    """One row per question with abstained / EM / F1 from evaluate.py (abstention -> EM = F1 = 0)."""
    rows = []
    for r in records:
        abstained = is_abstention(r["answer"], abstain_text)
        em = f1 = np.nan
        if r["sufficient"]:
            em = 0.0 if abstained else exact_match(r["answer"], r["gold_answers"])
            f1 = 0.0 if abstained else f1_score(r["answer"], r["gold_answers"])
        rows.append(
            {
                "id": r["id"],
                "question": r["question"],
                "is_impossible": r["is_impossible"],
                "sufficient": r["sufficient"],
                "answer": r["answer"],
                "abstained": abstained,
                "exact_match": em,
                "f1": f1,
                "gold_answers": " || ".join(r["gold_answers"]),
                "retrieved_ids": "|".join(r["retrieved_ids"]),
                "seconds": r["seconds"],
            }
        )
    return pd.DataFrame(rows)


def summarize(per_q: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-question scores into one row per group, always reporting n."""
    groups = {
        "all": per_q,
        "sufficient": per_q[per_q["sufficient"]],
        "insufficient": per_q[~per_q["sufficient"]],
        "insufficient_unanswerable": per_q[~per_q["sufficient"] & per_q["is_impossible"]],
        "insufficient_retrieval_miss": per_q[~per_q["sufficient"] & ~per_q["is_impossible"]],
    }
    rows = []
    for name, g in groups.items():
        row: dict[str, Any] = {"group": name, "n": len(g)}
        if len(g) > 0:
            rate = abstention_rate(g["abstained"].tolist())
            row["abstention_rate"] = round(rate, 4)
            if name == "sufficient":
                row["exact_match"] = round(float(g["exact_match"].mean()), 4)
                row["f1"] = round(float(g["f1"].mean()), 4)
                row["over_refusal_rate"] = round(rate, 4)
            if name.startswith("insufficient"):
                row["hallucination_rate"] = round(1.0 - rate, 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Load answers for the configured sample -> score -> write summary and per-question CSVs."""
    args = parse_args()
    config = load_config(args.config)
    split_name = config["sample"]["split"]
    guard_split(config, args.config, split_name, args.allow_test_split)
    ids = sample_ids(config)
    done = load_done(Path(config["run_dir"]) / ANSWERS_FILE)
    missing = [i for i in ids if i not in done]
    if missing:
        raise ValueError(f"{len(missing)} of {len(ids)} sampled questions have no answer yet. Finish run_generation.py first.")
    records = [done[i] for i in ids]

    per_q = score_records(records, config["generation"]["abstain_text"])
    summary = summarize(per_q)
    summary.insert(0, "experiment", config.get("experiment_name", ""))
    summary.insert(1, "split", split_name)
    summary.insert(2, "model", config["generation"]["model"])

    results_dir = Path(config["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{config.get('experiment_name', 'generation')}_{split_name}"
    summary_path = stage_path(config, "m0_summary", results_dir / f"{prefix}_summary.csv")
    per_q_path = stage_path(config, "m0_per_question", results_dir / f"{prefix}_per_question.csv")
    summary.to_csv(summary_path, index=False)
    per_q.to_csv(per_q_path, index=False)
    print(summary.to_string(index=False))
    print(f"Wrote {summary_path} and {per_q_path}")


if __name__ == "__main__":
    main()
