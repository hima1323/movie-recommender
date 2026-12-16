"""Weighted hybrid: blends standardised scores from several models."""

from __future__ import annotations

import numpy as np

from .base import Recommender


def _standardise(s: np.ndarray, axis: int = -1) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    mu = s.mean(axis=axis, keepdims=True)
    sd = s.std(axis=axis, keepdims=True)
    return (s - mu) / np.where(sd > 1e-12, sd, 1.0)


class Hybrid(Recommender):
    """``score = sum_m w_m * z(score_m)``, with z the per-user standard score.

    Standardising first matters: models score on wildly different scales (EASE
    weights, cosine sums, predicted stars), so a raw weighted sum would be
    dominated by whichever happens to produce the biggest numbers.
    """

    name = "Hybrid"
    supports_rating = False

    def __init__(self, models: list[Recommender], weights: list[float] | None = None) -> None:
        super().__init__()
        self.models = list(models)
        self.weights = np.asarray(weights if weights is not None else [1.0] * len(models), float)
        if len(self.weights) != len(self.models):
            raise ValueError("one weight per model")
        self.supports_fold_in = all(m.supports_fold_in for m in self.models)
        self.name = "Hybrid (" + " + ".join(m.name for m in self.models) + ")"

    def _fit(self, train):
        for m in self.models:
            if m.train is not train:
                m.fit(train)

    def score_users(self, users):
        total = None
        for w, m in zip(self.weights, self.models):
            z = w * _standardise(m.score_users(users), axis=1)
            total = z if total is None else total + z
        return total

    def fold_in(self, items, ratings):
        return sum(w * _standardise(m.fold_in(items, ratings)) for w, m in zip(self.weights, self.models))

    def explain(self, items, ratings, target, n=3):
        merged: dict[int, float] = {}
        for w, m in zip(self.weights, self.models):
            for item, c in m.explain(items, ratings, target, n):
                merged[item] = merged.get(item, 0.0) + w * c
        return sorted(merged.items(), key=lambda kv: -kv[1])[:n]
