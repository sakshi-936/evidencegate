"""Download, load, validate and summarize the SQuAD 2.0 dataset.

SQuAD 2.0 JSON structure:
    {"version": "v2.0",
     "data": [                                   # one entry per Wikipedia article
        {"title": ...,
         "paragraphs": [
            {"context": ...,
             "qas": [
                {"id": ..., "question": ..., "is_impossible": bool,
                 "answers": [{"text": ..., "answer_start": int}, ...]}
             ]}
         ]}
     ]}
Unanswerable questions have is_impossible=True and an empty "answers" list.
"""

import json
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

EXPECTED_VERSION = "v2.0"
REQUIRED_QA_FIELDS = ("id", "question", "is_impossible", "answers")


def download_file(url: str, dest: str | Path, force: bool = False) -> Path:
    """Download url to dest, skipping if dest already exists (unless force).

    Writes to a temporary '.part' file first and renames only when the
    download completes, so an interrupted download never leaves a
    half-written file at dest.
    """
    dest = Path(dest)
    if dest.exists() and not force:
        print(f"Already present, skipping download: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
        while chunk := response.read(1 << 16):
            out.write(chunk)
    tmp.replace(dest)
    return dest


def load_squad(path: str | Path) -> dict[str, Any]:
    """Parse a SQuAD JSON file into a dict."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def validate_squad(data: dict[str, Any]) -> None:
    """Check the structure of a SQuAD 2.0 dict; raise ValueError if invalid.

    Checks the version tag, that every question has the required fields,
    and that answerable questions have at least one answer while
    unanswerable ones have none.
    """
    if data.get("version") != EXPECTED_VERSION:
        raise ValueError(f"Expected version {EXPECTED_VERSION!r}, got {data.get('version')!r}")
    if not isinstance(data.get("data"), list) or not data["data"]:
        raise ValueError("'data' must be a non-empty list of articles")
    for article in data["data"]:
        for paragraph in article.get("paragraphs", []):
            for qa in paragraph.get("qas", []):
                missing = [f for f in REQUIRED_QA_FIELDS if f not in qa]
                if missing:
                    raise ValueError(f"Question {qa.get('id', '?')} missing fields: {missing}")
                if not qa["is_impossible"] and not qa["answers"]:
                    raise ValueError(f"Answerable question {qa['id']} has no answers")
                if qa["is_impossible"] and qa["answers"]:
                    raise ValueError(f"Unanswerable question {qa['id']} has answers")


def summarize_squad(data: dict[str, Any], name: str = "squad2") -> pd.DataFrame:
    """Count articles, paragraphs, questions, answerable and unanswerable.

    Returns a one-row DataFrame so it can be written straight to CSV.
    """
    n_paragraphs = n_questions = n_unanswerable = 0
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            n_paragraphs += 1
            for qa in paragraph["qas"]:
                n_questions += 1
                n_unanswerable += int(qa["is_impossible"])
    return pd.DataFrame(
        [
            {
                "dataset": name,
                "articles": len(data["data"]),
                "paragraphs": n_paragraphs,
                "questions": n_questions,
                "answerable": n_questions - n_unanswerable,
                "unanswerable": n_unanswerable,
                "unanswerable_frac": round(n_unanswerable / n_questions, 4) if n_questions else 0.0,
            }
        ]
    )
