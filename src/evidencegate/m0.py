"""Read the saved M0 run: per-question answers and the exact passages M0 saw."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from evidencegate.ingest import Chunk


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


def passages_by_id(retrieved_ids: Sequence[str], chunks: Sequence[Chunk]) -> list[list[str]]:
    """Turn each saved "id1|id2|..." string into the passage texts, in the same (rank) order.

    Looking passages up by the ids M0 saved guarantees the gate sees exactly
    what M0 saw, without re-running retrieval.
    """
    text = {c.chunk_id: c.text for c in chunks}
    out = []
    for row, ids in enumerate(retrieved_ids):
        missing = [i for i in ids.split("|") if i not in text]
        if missing:
            raise KeyError(f"Row {row}: chunk ids {missing} not in the index. Was the index rebuilt?")
        out.append([text[i] for i in ids.split("|")])
    return out
