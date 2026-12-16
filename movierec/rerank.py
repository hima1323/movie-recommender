"""Re-ranking for variety: maximal marginal relevance (Carbonell and Goldstein, 1998)."""

from __future__ import annotations

import numpy as np


def mmr(
    scores: np.ndarray,
    similarity: np.ndarray,
    k: int,
    variety: float = 0.3,
    pool: int = 200,
) -> np.ndarray:
    """Pick ``k`` items that score well but are not too similar to each other.

    ``variety`` is the weight on dissimilarity: 0 gives the plain ranking, 1 ignores
    scores after the first pick. Scores are min-max scaled over the candidate pool
    so ``variety`` means the same thing for every model.
    """
    finite = np.isfinite(scores)
    if not finite.any() or k <= 0:
        return np.array([], dtype=np.int64)
    pool = min(pool, int(finite.sum()))
    cand = np.argpartition(-np.where(finite, scores, -np.inf), pool - 1)[:pool]
    cand = cand[np.argsort(-scores[cand], kind="stable")]
    rel = scores[cand].astype(float)
    rel = (rel - rel.min()) / ((rel.max() - rel.min()) or 1.0)
    chosen: list[int] = []
    max_sim = np.zeros(len(cand))
    available = np.ones(len(cand), bool)
    for _ in range(min(k, len(cand))):
        value = (1 - variety) * rel - variety * max_sim
        value[~available] = -np.inf
        j = int(np.argmax(value))
        chosen.append(j)
        available[j] = False
        max_sim = np.maximum(max_sim, similarity[cand[j], cand])
    return cand[chosen]


def intra_list_similarity(items: np.ndarray, similarity: np.ndarray) -> float:
    """Mean pairwise similarity of a list (lower means more varied)."""
    if len(items) < 2:
        return 0.0
    s = similarity[np.ix_(items, items)]
    n = len(items)
    return float((s.sum() - np.trace(s)) / (n * (n - 1)))
