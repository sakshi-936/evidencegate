"""Week 7 error analysis helpers: find M4 failures, sample them, shorten passages, count labels.

Descriptive only: nothing here trains, tunes or changes a gate. The M4 decisions are rebuilt
from the frozen validation model and checked against the week-6 test summary before use.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evidencegate.ingest import Chunk

FAILURE_TYPES: tuple[str, ...] = ("hallucination", "over_refusal", "wrong_answer")
GOLD_SEPARATOR = " || "   # how the M0 CSV joins several gold answers


def load_chunks(path: str | Path) -> list[Chunk]:
    """Read chunks.jsonl (one Chunk per line) without loading the FAISS index."""
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def require_new_file(path: str | Path) -> Path:
    """Raise if path exists (it may hold hand labels); otherwise return it as a Path."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists (it may hold your labels). Move it away to regenerate.")
    return path


def failure_type(sufficient: bool, m4_abstained: bool, exact_match: float) -> str | None:
    """Which M4 failure a question is, or None if M4 handled it correctly.

    hallucination: evidence insufficient but M4 answered.
    over_refusal:  evidence sufficient but M4 abstained.
    wrong_answer:  evidence sufficient, M4 answered, exact match = 0.
    """
    if not sufficient:
        return None if m4_abstained else "hallucination"
    if m4_abstained:
        return "over_refusal"
    return "wrong_answer" if exact_match == 0.0 else None


def add_failure_columns(df: pd.DataFrame, m4_abstained: list[bool]) -> pd.DataFrame:
    """Copy of df with failure_type ("" = handled correctly) and abstained_by ("M0"/"gate", over-refusals only)."""
    out = df.copy()
    out["m4_abstained"] = m4_abstained
    out["failure_type"] = [failure_type(bool(s), bool(a), float(em) if pd.notna(em) else np.nan) or ""
                           for s, a, em in zip(out["sufficient"], out["m4_abstained"], out["exact_match"])]
    out["abstained_by"] = [("M0" if m0 else "gate") if ft == "over_refusal" else ""
                           for ft, m0 in zip(out["failure_type"], out["m0_abstained"])]
    return out


def sample_failures(df: pd.DataFrame, sizes: dict[str, int], seed: int) -> pd.DataFrame:
    """Sample up to sizes[type] rows from each failure pool, same seed for every pool.

    Rows come out grouped by failure type (in the order of sizes), shuffled within a type.
    """
    parts = []
    for ftype, n in sizes.items():
        pool = df[df["failure_type"] == ftype]
        parts.append(pool.sample(n=min(int(n), len(pool)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def pool_table(df: pd.DataFrame, sample: pd.DataFrame, seed: int) -> pd.DataFrame:
    """One row per failure type: how many failures exist on test and how many were sampled."""
    return pd.DataFrame([{"failure_type": t, "pool_size": int((df["failure_type"] == t).sum()),
                          "sample_size": int((sample["failure_type"] == t).sum()), "seed": seed}
                         for t in FAILURE_TYPES])


def shorten_passage(text: str, answers: list[str], max_chars: int) -> str:
    """One line of at most about max_chars characters, centred on the first gold answer found.

    Newlines become spaces. "…" marks text cut at either end. With no answer in the
    text, keeps the beginning.
    """
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    lower = text.lower()
    hits = [lower.find(a.lower()) for a in answers if a.strip()]
    hits = [h for h in hits if h >= 0]
    start = 0
    if hits:
        first = min(hits)
        start = max(0, min(first - max_chars // 3, len(text) - max_chars))
    end = start + max_chars
    return ("…" if start > 0 else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def passage_columns(retrieved_ids: str, gold_answers: str, text_by_id: dict[str, str],
                    max_chars: int, k: int = 5, fallback_answer: str = "") -> dict[str, str]:
    """p1..pk columns as "[chunk_id] shortened text", in M0's rank order.

    Windows centre on a gold answer; with no gold answers (unanswerable questions) they
    centre on fallback_answer (M0's answer), so the span M0 copied stays visible.
    """
    answers = [a.strip() for a in gold_answers.split(GOLD_SEPARATOR.strip()) if a.strip()]
    if not answers and fallback_answer.strip():
        answers = [fallback_answer.strip().rstrip(".")]
    ids = retrieved_ids.split("|")
    cols = {}
    for i in range(k):
        if i < len(ids):
            if ids[i] not in text_by_id:
                raise KeyError(f"Chunk id {ids[i]!r} not in chunks.jsonl. Was the index rebuilt?")
            cols[f"p{i + 1}"] = f"[{ids[i]}] {shorten_passage(text_by_id[ids[i]], answers, max_chars)}"
        else:
            cols[f"p{i + 1}"] = ""
    return cols


def validate_labels(sheet: pd.DataFrame, allowed: dict[str, list[str]]) -> list[str]:
    """Problems with the filled-in sheet, one message per bad row (empty list = all good)."""
    problems = []
    for _, r in sheet.iterrows():
        cat, ftype = str(r["category"]).strip(), str(r["failure_type"])
        if ftype not in allowed:
            problems.append(f"row {r['row']}: unknown failure_type {ftype!r}")
        elif not cat:
            problems.append(f"row {r['row']}: category is empty")
        elif cat not in allowed[ftype]:
            problems.append(f"row {r['row']}: {cat!r} is not a {ftype} category ({', '.join(allowed[ftype])})")
    return problems


def count_labels(sheet: pd.DataFrame, allowed: dict[str, list[str]], pools: pd.DataFrame) -> pd.DataFrame:
    """Counts per failure type x category (zeros included), share of that type's sample, pool size."""
    pool_of = dict(zip(pools["failure_type"], pools["pool_size"]))
    cats = sheet["category"].astype(str).str.strip()
    rows: list[dict[str, Any]] = []
    for ftype, categories in allowed.items():
        mask = sheet["failure_type"] == ftype
        n_type = int(mask.sum())
        for cat in categories:
            n = int((mask & (cats == cat)).sum())
            rows.append({"failure_type": ftype, "category": cat, "n": n,
                         "share_of_type": round(n / n_type, 4) if n_type else np.nan,
                         "sample_size": n_type, "pool_size": int(pool_of.get(ftype, 0))})
    return pd.DataFrame(rows)
