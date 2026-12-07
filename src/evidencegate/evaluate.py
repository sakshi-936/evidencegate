"""Evaluation metrics. Written by Sakshi (Claude only reviews)."""

import re
import string
from collections import Counter


def recall_at_k(retrieved_ids: list[list[str]], relevant_ids: list[set[str]], k: int) -> float:
    """Fraction of questions where at least one of the top-k retrieved ids is relevant."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    if len(retrieved_ids) == 0:
        raise ValueError("No questions to evaluate.")
    if len(retrieved_ids) != len(relevant_ids):
        raise ValueError("retrieved_ids and relevant_ids must have the same length.")

    hits = 0
    for retrieved, relevant in zip(retrieved_ids, relevant_ids):
        top_k = retrieved[:k]
        if any(chunk_id in relevant for chunk_id in top_k):
            hits += 1
    return hits / len(retrieved_ids)


def normalize_answer(s: str) -> str:
    """Standard SQuAD normalisation: lowercase, remove punctuation and articles, tidy spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, golds: list[str]) -> float:
    """1.0 if the prediction matches any gold answer after normalisation, else 0.0."""
    if not golds:
        return 0.0
    pred = normalize_answer(prediction)
    return max(float(pred == normalize_answer(g)) for g in golds)


def _f1_single(prediction: str, gold: str) -> float:
    """Word-overlap F1 between one prediction and one gold answer."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def f1_score(prediction: str, golds: list[str]) -> float:
    """Best word-overlap F1 over all gold answers."""
    if not golds:
        return 0.0
    return max(_f1_single(prediction, g) for g in golds)


def is_abstention(answer: str, abstain_text: str) -> bool:
    """True only if the whole answer is a refusal. Hedged answers like
    "I don't know, but probably Paris" count as answers, not abstentions."""
    norm = normalize_answer(answer.replace("\u2019", "'"))
    refusals = {normalize_answer(abstain_text), "i do not know"}
    return norm == "" or norm in refusals


def abstention_rate(flags: list[bool]) -> float:
    """Fraction of answers that were abstentions."""
    if not flags:
        raise ValueError("No answers to evaluate.")
    return sum(flags) / len(flags)