"""Pick questions for an experiment and label whether retrieval found the answer."""

import random
from collections.abc import Iterable
from typing import Any


def split_questions(data: dict[str, Any], titles: set[str]) -> list[dict[str, Any]]:
    """Collect every question (answerable and unanswerable) from the given articles.

    Each row has id, question, is_impossible, paragraph_id and answers
    (gold answer strings; empty for unanswerable questions).
    """
    rows = []
    for article in data["data"]:
        if article["title"] not in titles:
            continue
        for p_idx, paragraph in enumerate(article["paragraphs"]):
            for qa in paragraph["qas"]:
                rows.append(
                    {
                        "id": qa["id"],
                        "question": qa["question"],
                        "is_impossible": bool(qa["is_impossible"]),
                        "paragraph_id": f"{article['title']}#{p_idx}",
                        "answers": [a["text"] for a in qa["answers"]],
                    }
                )
    return rows


def balanced_sample(questions: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Return n questions, alternating answerable / unanswerable.

    Each group is sorted by id and shuffled with the seed, then the groups
    are interleaved A, U, A, U, ... Because of the interleaving, a sample
    of size n is always the first n items of a larger sample, so answers
    already on disk are reused when the sample grows.

    Raises ValueError if either group is too small for n.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    answerable = sorted((q for q in questions if not q["is_impossible"]), key=lambda q: q["id"])
    unanswerable = sorted((q for q in questions if q["is_impossible"]), key=lambda q: q["id"])
    rng = random.Random(seed)
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    n_a, n_u = (n + 1) // 2, n // 2
    if n_a > len(answerable) or n_u > len(unanswerable):
        raise ValueError(
            f"Need {n_a} answerable and {n_u} unanswerable, have {len(answerable)} and {len(unanswerable)}"
        )
    interleaved: list[dict[str, Any]] = []
    for a, u in zip(answerable, unanswerable):
        interleaved.extend([a, u])
    return interleaved[:n]


def label_sufficiency(passage_texts: Iterable[str], gold_answers: list[str]) -> bool:
    """True if any gold answer string appears in any passage (case-insensitive).

    Unanswerable questions have no gold answers, so they are always False.
    Same matching rule as relevant_chunk_ids in scripts/eval_retrieval.py.
    """
    golds = [g.lower() for g in gold_answers if g.strip()]
    if not golds:
        return False
    return any(g in text.lower() for text in passage_texts for g in golds)
