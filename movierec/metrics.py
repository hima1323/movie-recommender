"""Rating-prediction and top-N ranking metrics.

Ranking metrics use binary relevance: a held-out film is relevant to a user if
they rated it at or above a threshold (4 stars by default). All metrics are
averaged over users with at least one relevant test film.
"""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def precision_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    hits = sum(1 for i in recommended[:k] if i in relevant)
    return hits / k


def recall_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for i in recommended[:k] if i in relevant)
    return hits / len(relevant)


def hit_rate_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    return float(any(i in relevant for i in recommended[:k]))


def dcg_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    gains = np.array([1.0 if i in relevant else 0.0 for i in recommended[:k]])
    if gains.size == 0:
        return 0.0
    return float(np.sum(gains / np.log2(np.arange(2, gains.size + 2))))


def ndcg_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    ideal = np.sum(1.0 / np.log2(np.arange(2, min(len(relevant), k) + 2)))
    return dcg_at_k(recommended, relevant, k) / ideal


def average_precision_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    hits, score = 0, 0.0
    for rank, i in enumerate(recommended[:k], start=1):
        if i in relevant:
            hits += 1
            score += hits / rank
    return score / min(len(relevant), k)


def mrr_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    for rank, i in enumerate(recommended[:k], start=1):
        if i in relevant:
            return 1.0 / rank
    return 0.0


def catalogue_coverage(rec_lists: list[np.ndarray], n_items: int) -> float:
    """Share of the catalogue that appears in at least one user's top-N."""
    if not rec_lists:
        return 0.0
    return len(np.unique(np.concatenate(rec_lists))) / n_items


def novelty(rec_lists: list[np.ndarray], item_popularity: np.ndarray, n_users: int) -> float:
    """Mean self-information, -log2(p(i)), of recommended films (higher = less obvious)."""
    if not rec_lists:
        return 0.0
    p = np.clip(item_popularity / max(n_users, 1), 1e-12, 1.0)
    info = -np.log2(p)
    return float(np.mean(np.concatenate([info[r] for r in rec_lists])))


RANKING_METRICS = {
    "precision": precision_at_k,
    "recall": recall_at_k,
    "ndcg": ndcg_at_k,
    "map": average_precision_at_k,
    "mrr": mrr_at_k,
    "hit_rate": hit_rate_at_k,
}
