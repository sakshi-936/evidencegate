"""Add cheap features for the learned gate M4 to the week-4 scores CSV. No LLM or NLI calls.

Usage:
    python scripts/compute_features.py --config configs/week5_gates.yaml [--force]

Re-runs MiniLM + FAISS retrieval only to get the top-5 cosine scores (the saved
retrieval CSV covers answerable questions only), and stops if the passages differ
from what M0 saw. Passage texts are looked up by M0's saved chunk ids.

Writes:
    results/<experiment>_<split>_scores.csv   week-4 columns unchanged + m2_logit, m3_logit, ret_gap,
                                              ret_mean5, n_articles5, answer_in_passages, q_overlap_top1
Skips if that file already exists, unless --force is given.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from evidencegate.config import load_config
from evidencegate.gate.features import (answer_in_passages, mean_top_k, n_distinct_articles, question_overlap,
                                        retrieval_gap, safe_logit)
from evidencegate.m0 import load_m0, passages_by_id
from evidencegate.protocol import guard_split, stage_path
from evidencegate.retrieve import MiniLMEncoder, check_same_passages, load_index, retrieve

FEATURE_COLS = ["m2_logit", "m3_logit", "ret_gap", "ret_mean5", "n_articles5", "answer_in_passages",
                "q_overlap_top1"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--force", action="store_true", help="Recompute even if the scores file exists")
    parser.add_argument("--allow-test-split", action="store_true",
                        help="Required for the test split (protocol must be committed)")
    return parser.parse_args()


def build_features(base: pd.DataFrame, m0: pd.DataFrame, top_scores: list[list[float]],
                   texts: list[list[str]]) -> pd.DataFrame:
    """Return base (week-4 scores, same row order as m0) with the M4 feature columns appended."""
    if base["id"].tolist() != m0["id"].tolist():
        raise ValueError("Base scores CSV and M0 CSV list different questions or a different order.")
    out = base.copy()
    out["m2_logit"] = [round(safe_logit(p), 6) for p in base["m2_score"]]
    out["m3_logit"] = [round(safe_logit(p), 6) for p in base["m3_score"]]
    out["ret_gap"] = [round(retrieval_gap(s), 6) for s in top_scores]
    out["ret_mean5"] = [round(mean_top_k(s, 5), 6) for s in top_scores]
    out["n_articles5"] = [n_distinct_articles(ids.split("|")) for ids in m0["retrieved_ids"]]
    # An abstention is not an answer, so it cannot be grounded; these rows abstain whatever the gate says.
    out["answer_in_passages"] = [int(not abst and answer_in_passages(a, t))
                                 for a, abst, t in zip(m0["answer"], m0["abstained"], texts)]
    out["q_overlap_top1"] = [round(question_overlap(q, t[0]), 6) for q, t in zip(m0["question"], texts)]
    return out


def main() -> None:
    """Week-4 scores + M0 passages -> M4 features -> week-5 scores CSV."""
    args = parse_args()
    config = load_config(args.config)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    m0_cfg, ret_cfg = config["m0"], config["retrieval"]
    guard_split(config, args.config, m0_cfg["split"], args.allow_test_split)

    out_path = stage_path(config, "scores",
                          Path(config["output"]["results_dir"]) / f"{config['experiment_name']}_{m0_cfg['split']}_scores.csv")
    if out_path.exists() and not args.force:
        print(f"{out_path} already exists; use --force to recompute.")
        return

    m0 = load_m0(m0_cfg["per_question_csv"])
    base_csv = stage_path(config, "scores_m1m3", config.get("base_scores_csv"))
    base = pd.read_csv(base_csv, dtype={"answer": str}, keep_default_na=False)
    print(f"Loaded {len(m0)} M0 answers and {len(base)} rows of week-4 scores")

    index, chunks, _ = load_index(ret_cfg["index_dir"], ret_cfg["embedding_model"])
    encoder = MiniLMEncoder(ret_cfg["embedding_model"], batch_size=ret_cfg["batch_size"])
    retrieved = retrieve(m0["question"].tolist(), encoder, index, chunks, k=ret_cfg["top_k_passages"])
    check_same_passages(m0["retrieved_ids"].tolist(), retrieved)
    print("Re-retrieved passages match M0 for every question.")
    top1 = np.array([r[0].score for r in retrieved])
    if not np.allclose(top1, pd.to_numeric(base["m1_score"]), atol=1e-5):
        raise ValueError("Recomputed top-1 scores differ from m1_score in the base CSV.")

    texts = passages_by_id(m0["retrieved_ids"].tolist(), chunks)
    out = build_features(base, m0, [[p.score for p in r] for r in retrieved], texts)
    if out[FEATURE_COLS].isna().any().any():
        raise ValueError("Some features are missing.")
    out.to_csv(out_path, index=False)
    print(out[FEATURE_COLS].describe().round(3).to_string())
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
