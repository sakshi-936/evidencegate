"""Seeded train/val/test splits by article title.

Splitting by article (not by question) avoids leakage: questions about the
same article share wording and facts, so mixing them across splits would
make held-out scores look better than they really are.
"""

import random

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


def split_titles(titles: list[str], fractions: dict[str, float], seed: int) -> dict[str, set[str]]:
    """Assign each unique title to exactly one of train/val/test.

    Titles are sorted before shuffling so the result depends only on the
    seed, not on the order titles appear in the file. The last split ('test')
    takes whatever is left, so rounding never drops a title.

    Args:
        titles: Article titles (duplicates are ignored).
        fractions: Mapping with keys 'train', 'val', 'test' summing to 1.
        seed: Random seed for the shuffle.

    Returns:
        Mapping split name -> set of titles.
    """
    missing = [name for name in SPLIT_NAMES if name not in fractions]
    if missing:
        raise ValueError(f"fractions missing keys: {missing}")
    total = sum(fractions[name] for name in SPLIT_NAMES)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split fractions must sum to 1, got {total}")

    unique = sorted(set(titles))
    random.Random(seed).shuffle(unique)

    n = len(unique)
    n_train = round(n * fractions["train"])
    n_val = round(n * fractions["val"])
    return {
        "train": set(unique[:n_train]),
        "val": set(unique[n_train : n_train + n_val]),
        "test": set(unique[n_train + n_val :]),
    }
