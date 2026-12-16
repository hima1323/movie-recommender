"""EASE: Embarrassingly Shallow Autoencoder (Steck, 2019).

A linear item-to-item model with a closed-form solution. Given the binary
user x item matrix X, it learns B (zero diagonal) minimising
``||X - XB||^2 + lambda ||B||^2``:

    P = (X^T X + lambda I)^-1,   B_ij = -P_ij / P_jj,   B_jj = 0

Despite its simplicity it is one of the strongest top-N baselines on MovieLens,
and every score is a sum of per-film weights, so it explains itself.
"""

from __future__ import annotations

import numpy as np

from .base import Recommender


class EASE(Recommender):
    name = "EASE"
    supports_rating = False
    supports_fold_in = True

    def __init__(self, reg: float = 300.0, implicit: bool = True) -> None:
        super().__init__()
        self.reg, self.implicit = reg, implicit

    def _x(self, train):
        x = train.csr.copy().astype(np.float64)
        if self.implicit:
            x.data = np.ones_like(x.data)
        return x

    def _fit(self, train):
        X = self._x(train)
        G = (X.T @ X).toarray()
        G[np.diag_indices_from(G)] += self.reg
        P = np.linalg.inv(G)
        B = -P / np.diag(P)[None, :]
        np.fill_diagonal(B, 0.0)
        self.B_ = B.astype(np.float32)
        self.X_ = X

    def score_users(self, users):
        return np.asarray(self.X_[users] @ self.B_)

    def _x_new(self, items, ratings):
        x = np.zeros(self.B_.shape[0])
        x[np.asarray(items, int)] = 1.0 if self.implicit else np.asarray(ratings, float)
        return x

    def fold_in(self, items, ratings):
        items, ratings = np.asarray(items, int), np.asarray(ratings, float)
        # treat low ratings as "seen but not liked": they should not pull neighbours up
        liked = ratings >= np.median(ratings) if len(ratings) > 2 else np.ones(len(items), bool)
        return self._x_new(items[liked], ratings[liked]) @ self.B_

    def explain(self, items, ratings, target, n=3):
        items = np.asarray(items, int)
        contrib = self.B_[items, target].astype(float)
        order = np.argsort(-contrib)[:n]
        return [(int(items[o]), float(contrib[o])) for o in order if contrib[o] > 0]
