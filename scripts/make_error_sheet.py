"""Week 7: write a labelling sheet of sampled M4 failures on the test split (descriptive only).

Usage:
    python scripts/make_error_sheet.py --config configs/week7_error_analysis.yaml

Steps:
    1. Rebuild M4 exactly as week 6 did: train on validation with the frozen settings,
       stop unless the weights equal results/week6_val_m4_weights.csv; use the frozen threshold.
    2. Score the saved test features (no retrieval, no LLM, no new test evaluation) and stop
       unless M4's hallucination, over-refusal and EM equal results/week6_test_summary.csv.
    3. Find the three failure pools, sample each with the config seed, add shortened passages.
    4. Write the sheet (with empty category / note columns) and a pool-size table.
       Refuses to overwrite an existing sheet, so hand labels are never lost.
"""

import argparse
from typing import Any

import numpy as np
import pandas as pd

from evidencegate.config import load_config
from evidencegate.error_analysis import (add_failure_columns, load_chunks, passage_columns, pool_table,
                                         require_new_file, sample_failures)
from evidencegate.gate.learned import fit_gate, gate_weights, score_gate
from evidencegate.gate.threshold import gated_abstentions
from evidencegate.m0 import load_m0
from evidencegate.report import load_scores, summarize

SINGLE_GATES: list[str] = ["m1_score", "m2_score", "m3_score"]
SHEET_COLUMNS: list[str] = ["row", "id", "failure_type", "abstained_by", "question", "gold_answers", "m0_answer",
                            "is_impossible", "f1", "answer_in_passages", "p1", "p2", "p3", "p4", "p5",
                            "m1_score", "m2_score", "m3_score", "m4_score", "m4_threshold", "category", "note"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to configs/week7_error_analysis.yaml")
    return parser.parse_args()


def rebuild_m4(m4_cfg: dict[str, Any], frozen_weights_path: str) -> tuple[Any, list[str]]:
    """Train M4 on validation with the week-6 settings; stop unless it matches the frozen weights."""
    final = m4_cfg["final"]
    feats = list(final["learned"]["M4"]["features"])
    val = load_scores(final["val_scores_csv"], feats)
    model = fit_gate(val[feats].to_numpy(float), val["sufficient"].to_numpy(bool),
                     seed=int(m4_cfg["seed"]), C=float(final["learned_C"]))
    frozen = pd.read_csv(frozen_weights_path)
    frozen = frozen[frozen["method"] == "M4"]
    new = gate_weights(model, feature_names=feats)
    if list(frozen["feature"]) != list(new) or not np.allclose(frozen["weight"].to_numpy(float),
                                                               list(new.values()), rtol=0, atol=1e-9):
        raise ValueError("Rebuilt M4 weights differ from the frozen week-6 weights. Stop and investigate.")
    return model, feats


def frozen_threshold(path: str, method: str = "M4") -> float:
    """The threshold chosen on validation in week 6 for one method."""
    t = pd.read_csv(path)
    return float(t.loc[t["method"] == method, "threshold"].iloc[0])


def check_matches_week6(df: pd.DataFrame, m4_abstained: list[bool], summary_path: str) -> dict[str, float]:
    """Stop unless M4's rates (same summarize code as week 6) equal the reported week-6 M4 rows."""
    ours = {r["group"]: r for r in summarize(df, m4_abstained)}
    rep = pd.read_csv(summary_path)
    rep = rep[rep["method"] == "M4"].set_index("group")
    checks = {"hallucination_rate": ("insufficient", "hallucination_rate"),
              "over_refusal_rate": ("sufficient", "over_refusal_rate"),
              "exact_match": ("sufficient", "exact_match")}
    values = {}
    for name, (group, col) in checks.items():
        mine, reported = ours[group][col], float(rep.loc[group, col])
        if not np.isclose(mine, reported, rtol=0, atol=1e-9):
            raise ValueError(f"M4 {name}: rebuilt {mine} != week-6 reported {reported}. Stop and investigate.")
        values[name] = mine
    return values


def build_sheet(sample: pd.DataFrame, text_by_id: dict[str, str], threshold: float, max_chars: int) -> pd.DataFrame:
    """The labelling sheet: one row per sampled failure, passages shortened, empty label columns."""
    rows = []
    for i, r in enumerate(sample.itertuples(index=False), start=1):
        rows.append({"row": i, "id": r.id, "failure_type": r.failure_type, "abstained_by": r.abstained_by,
                     "question": r.question, "gold_answers": r.gold_answers, "m0_answer": r.answer,
                     "is_impossible": r.is_impossible,
                     "f1": "" if pd.isna(r.f1) else round(float(r.f1), 4),
                     "answer_in_passages": r.answer_in_passages,
                     **passage_columns(r.retrieved_ids, r.gold_answers, text_by_id, max_chars,
                                       fallback_answer=r.answer),
                     "m1_score": round(r.m1_score, 4), "m2_score": round(r.m2_score, 4),
                     "m3_score": round(r.m3_score, 4), "m4_score": round(r.m4_score, 4),
                     "m4_threshold": round(threshold, 4), "category": "", "note": ""})
    return pd.DataFrame(rows, columns=SHEET_COLUMNS)


def main() -> None:
    """Rebuild M4, check it against week 6, sample failures and write the sheet."""
    cfg = load_config(parse_args().config)
    inp, out = cfg["inputs"], cfg["outputs"]
    sheet_path = require_new_file(out["sheet"])

    model, feats = rebuild_m4(load_config(cfg["m4_source_config"]), inp["frozen_m4_weights"])
    t = frozen_threshold(inp["frozen_thresholds"])

    test = load_scores(inp["test_scores"], [*SINGLE_GATES, *[f for f in feats if f not in SINGLE_GATES]])
    m0 = load_m0(inp["m0_per_question"])
    if test["id"].tolist() != m0["id"].tolist():
        raise ValueError("Test scores CSV and M0 test CSV list different questions or a different order.")
    test["gold_answers"] = m0["gold_answers"].to_numpy()
    test["retrieved_ids"] = m0["retrieved_ids"].to_numpy()
    test["m4_score"] = [float(s) for s in score_gate(model, test[feats].to_numpy(float))]
    m4_abstained = gated_abstentions(test["m4_score"].tolist(), test["m0_abstained"].tolist(), t)

    rates = check_matches_week6(test, m4_abstained, inp["test_summary"])
    print("Consistency check passed (rebuilt M4 = week-6 M4): "
          + ", ".join(f"{k} {v:.4f}" for k, v in rates.items()))

    df = add_failure_columns(test, m4_abstained)
    seed = int(cfg["seed"])
    sample = sample_failures(df, {k: int(v) for k, v in cfg["sample"].items()}, seed)
    pools = pool_table(df, sample, seed)
    text_by_id = {c.chunk_id: c.text for c in load_chunks(inp["chunks"])}
    sheet = build_sheet(sample, text_by_id, t, int(cfg["passage_chars"]))

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")   # BOM: Excel shows accents correctly
    pools.to_csv(out["pools"], index=False)
    print(pools.to_string(index=False))
    print(f"Wrote {sheet_path} ({len(sheet)} rows) and {out['pools']}. Fill in 'category' and 'note'.")


if __name__ == "__main__":
    main()
