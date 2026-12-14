"""Compute M3 (LLM self-check) scores for the same questions and passages as M0, resumable.

Usage:
    python scripts/compute_self_check.py --config configs/week4_gates.yaml --probe      # try both modes on 5 questions
    python scripts/compute_self_check.py --config configs/week4_gates.yaml --limit 10   # timing run
    python scripts/compute_self_check.py --config configs/week4_gates.yaml              # all questions

Passages are looked up by the chunk ids M0 saved, so they are exactly what M0 saw.
Each reply is appended to <run_dir>/self_check.jsonl and synced to disk at once;
rerunning skips questions already done.

Writes, once every question is done and every reply was usable:
    results/<experiment>_<split>_scores.csv   week-3 scores CSV (folds, M1, M2) + M3 columns
--probe and --limit write nothing to results/.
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
from evidencegate.gate.self_check import SelfCheckGate, apply_fallback, self_check_fingerprint
from evidencegate.generate import append_record, check_or_write_fingerprint, load_done
from evidencegate.m0 import load_m0, passages_by_id
from evidencegate.protocol import guard_split, stage_path
from evidencegate.retrieve import load_index

RECORDS_FILE = "self_check.jsonl"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--probe", action="store_true", help="Try both modes on 5 questions; write nothing")
    parser.add_argument("--limit", type=int, default=None, help="Only score the next N questions not yet done")
    parser.add_argument("--force", action="store_true", help="Rewrite the scores CSV even if it exists")
    parser.add_argument("--allow-test-split", action="store_true",
                        help="Required to score the test split (protocol must be committed)")
    return parser.parse_args()


def make_gate(sc_cfg: dict[str, Any], mode: str, top_logprobs: int | None = None, client: Any = None) -> SelfCheckGate:
    """Build the gate for one mode from the config (options + that mode's num_predict and prompt)."""
    if client is None:
        import ollama

        client = ollama
    mode_cfg = sc_cfg["modes"][mode]
    options = {**sc_cfg["options"], "num_predict": mode_cfg["num_predict"], "num_thread": sc_cfg["num_thread"]}
    return SelfCheckGate(client, sc_cfg["model"], options, mode_cfg["prompt_template"], mode,
                         top_logprobs or sc_cfg.get("top_logprobs", 10))


def retry_unusable(df: pd.DataFrame, texts: list[list[str]], done: dict[str, dict[str, Any]],
                   sc_cfg: dict[str, Any], records_path: Path) -> int:
    """Ask unusable logprob questions once more with more candidates; append the new records.

    Seeing more candidates does not change P(yes) or P(no), it only reveals them
    when they are ranked below the top 10. Returns how many were retried.
    """
    k = sc_cfg.get("retry_top_logprobs")
    rows = [i for i in range(len(df)) if df.at[i, "id"] in done and not done[df.at[i, "id"]]["usable"]
            and done[df.at[i, "id"]]["mode"] == "logprob" and "retried_top_logprobs" not in done[df.at[i, "id"]]]
    if not k or not rows:
        return 0
    gate = make_gate(sc_cfg, "logprob", top_logprobs=int(k))
    for i in rows:
        start = time.perf_counter()
        result = gate.ask(df.at[i, "question"], texts[i])
        result.pop("top_logprobs", None)
        append_record(records_path, {"id": df.at[i, "id"], "mode": "logprob", **result,
                                     "retried_top_logprobs": int(k), "seconds": round(time.perf_counter() - start, 3)})
        print(f"Retried {df.at[i, 'id']} with top {k}: usable={result['usable']}, score={result['score']}")
    return len(rows)


def probe(df: pd.DataFrame, texts: list[list[str]], sc_cfg: dict[str, Any]) -> None:
    """Ask 3 sufficient + 2 insufficient questions in both modes and print what comes back."""
    rows = list(df.index[df["sufficient"]][:3]) + list(df.index[~df["sufficient"]][:2])
    gates = {mode: make_gate(sc_cfg, mode) for mode in sc_cfg["modes"]}
    for i in rows:
        print(f"\n[{'sufficient' if df.at[i, 'sufficient'] else 'INSUFFICIENT'}] {df.at[i, 'question']}")
        for mode, gate in gates.items():
            start = time.perf_counter()
            r = gate.ask(df.at[i, "question"], texts[i])
            secs = time.perf_counter() - start
            if mode == "logprob":
                top = ", ".join(f"{c['token']!r} {np.exp(c['logprob']):.3f}" for c in r["top_logprobs"][:6])
                print(f"  logprob ({secs:.1f}s): score {r['score']}  p_yes {r['p_yes']}  p_no {r['p_no']}  top: {top}")
            else:
                print(f"  rating  ({secs:.1f}s): reply {r['raw']!r} -> {r['rating']}")


def print_timing(seconds: list[float], n_total: int, n_done: int) -> None:
    """Mean/max seconds per question and projected time for what is left."""
    if not seconds:
        return
    mean, worst = float(np.mean(seconds)), float(np.max(seconds))
    print(f"\nTiming over {len(seconds)} questions: mean {mean:.1f}s, max {worst:.1f}s per question")
    print(f"  all {n_total}: about {n_total * mean / 3600:.1f} hours; remaining {n_total - n_done}: "
          f"about {(n_total - n_done) * mean / 3600:.1f} hours")


def build_scores_csv(base_csv: str | Path, ids: list[str], done: dict[str, dict[str, Any]], mode: str,
                     with_fallback_column: bool = False) -> pd.DataFrame:
    """Week-3 scores CSV (kept as text, so its columns are unchanged) plus the M3 columns."""
    base = pd.read_csv(base_csv, dtype=str, keep_default_na=False)
    if base["id"].tolist() != ids:
        raise ValueError(f"{base_csv} does not have the same questions in the same order as the M0 CSV.")
    recs = [done[i] for i in ids]
    base["m3_score"] = [round(r["score"], 6) for r in recs]
    if with_fallback_column:
        base["m3_fallback"] = [bool(r.get("fallback", False)) for r in recs]
    if mode == "logprob":
        base["m3_p_yes"] = [r["p_yes"] for r in recs]
        base["m3_p_no"] = [r["p_no"] for r in recs]
    else:
        base["m3_rating"] = [r["rating"] for r in recs]
    base["m3_raw"] = [r["raw"] for r in recs]
    return base


def main() -> None:
    """M0 CSV + chunks -> ask the LLM per question (resumable) -> scores CSV with M3."""
    args = parse_args()
    config = load_config(args.config)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    m0_cfg, ret_cfg, sc_cfg = config["m0"], config["retrieval"], config["self_check"]
    guard_split(config, args.config, m0_cfg["split"], args.allow_test_split)
    if args.probe and m0_cfg["split"] == "test":
        raise ValueError("--probe is a design tool for validation; it is never run on the test split.")

    df = load_m0(m0_cfg["per_question_csv"])
    _, chunks, _ = load_index(ret_cfg["index_dir"], ret_cfg["embedding_model"])
    texts = passages_by_id(df["retrieved_ids"].tolist(), chunks)
    print(f"Loaded {len(df)} M0 questions and their saved top-{len(texts[0])} passages")

    if args.probe:
        probe(df, texts, sc_cfg)
        return

    mode = sc_cfg["mode"]
    run_dir = Path(sc_cfg["run_dir"])
    check_or_write_fingerprint(run_dir, self_check_fingerprint(sc_cfg, m0_cfg["per_question_csv"]))
    records_path = run_dir / RECORDS_FILE
    done = load_done(records_path)
    todo = [i for i in range(len(df)) if df.at[i, "id"] not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"Mode {mode}: {len(done)} of {len(df)} already done, {len(todo)} to score now")

    gate = make_gate(sc_cfg, mode)
    pause = float(sc_cfg.get("pause_seconds", 0.0))
    seconds: list[float] = []
    for i in tqdm(todo, desc="self-check"):
        start = time.perf_counter()
        result = gate.ask(df.at[i, "question"], texts[i])
        elapsed = time.perf_counter() - start
        seconds.append(elapsed)
        result.pop("top_logprobs", None)   # p_yes/p_no are kept; the 10 candidates are only needed in --probe
        append_record(records_path, {"id": df.at[i, "id"], "mode": mode, **result, "seconds": round(elapsed, 3)})
        if pause > 0:
            time.sleep(pause)
    done = load_done(records_path)
    print_timing(seconds, len(df), len(done))

    if len(done) < len(df):
        print(f"{len(done)} of {len(df)} done; run again to continue.")
        return
    if retry_unusable(df, texts, done, sc_cfg, records_path):
        done = load_done(records_path)   # later lines replace earlier ones for the same id
    n_retried = sum("retried_top_logprobs" in r for r in done.values())
    print(f"Replies scored after a top-{sc_cfg.get('retry_top_logprobs')} retry: {n_retried}")
    ids = df["id"].tolist()
    unusable = [i for i in ids if not done[i]["usable"]]
    fallback = sc_cfg.get("unusable_fallback_score")
    if unusable and fallback is None:
        print(f"{len(unusable)} replies had no usable score (first ids: {unusable[:5]}). "
              f"Inspect {records_path} before evaluating; no scores CSV written.")
        return
    if fallback is not None:
        done, used = apply_fallback(done, ids, float(fallback))
        print(f"Replies still unusable after the retry, given the fallback score {fallback}: {len(used)}"
              + (f" (ids: {used})" if used else ""))

    default_out = Path(config["output"]["results_dir"]) / f"{config['experiment_name']}_{m0_cfg['split']}_scores.csv"
    out_path = stage_path(config, "scores_m1m3", default_out)
    if out_path.exists() and not args.force:
        print(f"{out_path} already exists; use --force to rewrite.")
        return
    base_csv = stage_path(config, "scores_m1m2", config.get("base_scores_csv"))
    scores = build_scores_csv(base_csv, ids, done, mode, with_fallback_column=fallback is not None)
    scores.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
