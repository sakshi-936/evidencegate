"""Evaluation metrics. Written by Sakshi (Claude only reviews)."""

def recall_at_k(retrieved_ids: list[list[str]], relevant_ids: list[set[str]], k: int) -> float:
    """Fraction of questions where at least one of the top-k retrieved ids is relevant.

    Args:
        retrieved_ids: for each question, the retrieved chunk ids, best first.
        relevant_ids: for each question, the set of correct chunk ids.
        k: how many top results to look at.

    Returns:
        A number between 0 and 1.
    """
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