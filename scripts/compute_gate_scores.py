"""Compute M1 (retrieval score) and M2 (NLI entailment) gate scores for the saved M0 answers.

Usage:
    python scripts/compute_gate_scores.py --config configs/week3_gates.yaml [--force]

Reads the M0 per-question CSV (answers + EM/F1 from evaluate.py), re-runs retrieval
to get the same top-k passages M0 saw (and stops if they differ), then scores
each question with both gates. No LLM generation.

Writes:
    results/<experiment>_<split>_scores.csv   one row per question: M0 outcome, fold, m1_score, m2_score
Skips if that file already exists, unless --force is given.
"""

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from evidencegate.config import load_config
from evidencegate.gate.nli import NLIGate, entailment_index, load_nli_model, make_hypothesis
from evidencegate.gate.retrieval_score import RetrievalScoreGate
from evidencegate.gate.threshold import assign_folds
from evidencegate.retrieve import MiniLMEncoder, RetrievedPassage, load_index, retrieve


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--force", action="store_true", help="Recompute even if the scores file exists")
    return parser.parse_args()


def load_m0(path: str | Path) -> pd.DataFrame:
    """Read M0's per-question CSV; keep answers as text (an empty answer must not become NaN)."""
    df = pd.read_csv(path, dtype={"answer": str, "retrieved_ids": str}, keep_default_na=False)
    for col in ("is_impossible", "sufficient", "abstained"):
        df[col] = df[col].astype(str).map({"True": True, "False": False})
        if df[col].isna().any():
            raise ValueError(f"Column {col!r} in {path} has values other than True/False.")
    for col in ("exact_match", "f1"):
        df[col] = pd.to_numeric(df[col].replace("", np.nan))
    if df["id"].duplicated().any():
        raise ValueError(f"Duplicate question ids in {path}.")
    return df


def check_same_passages(saved_ids: list[str], retrieved: list[list[RetrievedPassage]]) -> None:
    """Stop if re-retrieval does not give the exact passages (and order) M0 saw."""
    bad = [i for i, (s, r) in enumerate(zip(saved_ids, retrieved)) if s.split("|") != [p.chunk_id for p in r]]
    if bad:
        raise ValueError(f"{len(bad)} questions retrieved different passages than M0 (first row: {bad[0]}). "
                         "Index or retrieval settings changed since M0 was run.")


def count_truncated(model_name: str, df: pd.DataFrame, retrieved: list[list[RetrievedPassage]], max_len: int) -> int:
    """Number of (passage, hypothesis) pairs longer than max_len tokens (they would be cut off)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    n = 0
    for q, a, passages in zip(df["question"], df["answer"], retrieved):
        hyp = make_hypothesis(q, a)
        n += sum(len(tok(p.text, hyp)["input_ids"]) > max_len for p in passages)
    return n


def score_all(df: pd.DataFrame, retrieved: list[list[RetrievedPassage]], gate_cfg: dict[str, Any]) -> pd.DataFrame:
    """Add m1_score and m2_score columns; NLI runs one question (top-k pairs) at a time."""
    m1 = RetrievalScoreGate()
    model = load_nli_model(gate_cfg["nli_model"], gate_cfg["nli_max_length"])
    m2 = NLIGate(model, entailment_index(model.config.id2label))
    pause = float(gate_cfg.get("pause_seconds", 0.0))
    m1_scores, m2_scores = [], []
    for q, a, passages in tqdm(list(zip(df["question"], df["answer"], retrieved)), desc="NLI"):
        m1_scores.append(m1.score(q, passages, a))
        m2_scores.append(m2.score(q, passages, a))
        if pause > 0:
            time.sleep(pause)
    out = df.copy()
    out["m1_score"] = np.round(m1_scores, 6)
    out["m2_score"] = np.round(m2_scores, 6)
    return out


def main() -> None:
    """M0 CSV -> re-retrieve and verify -> M1/M2 scores -> folds -> scores CSV."""
    args = parse_args()
    config = load_config(args.config)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    m0_cfg, ret_cfg, gate_cfg = config["m0"], config["retrieval"], config["gate"]
    if m0_cfg["split"] == "test":
        raise ValueError("Refusing to run experiments on the test split.")

    out_path = Path(config["output"]["results_dir"]) / f"{config['experiment_name']}_{m0_cfg['split']}_scores.csv"
    if out_path.exists() and not args.force:
        print(f"{out_path} already exists; use --force to recompute.")
        return

    import torch

    torch.set_num_threads(int(gate_cfg["torch_threads"]))   # fewer threads = less heat

    df = load_m0(m0_cfg["per_question_csv"])
    print(f"Loaded {len(df)} M0 answers from {m0_cfg['per_question_csv']}")

    index, chunks, _ = load_index(ret_cfg["index_dir"], ret_cfg["embedding_model"])
    encoder = MiniLMEncoder(ret_cfg["embedding_model"], batch_size=ret_cfg["batch_size"])
    retrieved = retrieve(df["question"].tolist(), encoder, index, chunks, k=ret_cfg["top_k_passages"])
    check_same_passages(df["retrieved_ids"].tolist(), retrieved)
    print("Re-retrieved passages match M0 for every question.")

    n_trunc = count_truncated(gate_cfg["nli_model"], df, retrieved, gate_cfg["nli_max_length"])
    print(f"Pairs longer than {gate_cfg['nli_max_length']} tokens (truncated): {n_trunc} of {len(df) * ret_cfg['top_k_passages']}")

    start = time.perf_counter()
    scored = score_all(df, retrieved, gate_cfg)
    print(f"Scored in {time.perf_counter() - start:.0f}s")

    scored["m0_abstained"] = scored["abstained"]
    scored["fold"] = assign_folds(scored["sufficient"].tolist(), int(gate_cfg["n_folds"]), seed)
    cols = ["id", "question", "is_impossible", "sufficient", "answer", "m0_abstained",
            "exact_match", "f1", "fold", "m1_score", "m2_score"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored[cols].to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
