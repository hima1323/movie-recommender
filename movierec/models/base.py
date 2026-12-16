"""Common interface shared by every recommender."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from ..data import Interactions


class Recommender(ABC):
    """Base class.

    Subclasses implement :meth:`_fit` and :meth:`score_users`; rating models also
    implement :meth:`_predict`. Models that can score a brand-new user from a
    handful of ratings (used by the app) implement :meth:`fold_in`.
    """

    name: str = "recommender"
    supports_rating: bool = True
    supports_fold_in: bool = False

    def __init__(self) -> None:
        self.train: Interactions | None = None
        self.fit_seconds: float = 0.0
        self.r_min, self.r_max = 1.0, 5.0

    # ------------------------------------------------------------------ fit
    def fit(self, train: Interactions) -> Recommender:
        self.train = train
        if len(train):
            self.r_min, self.r_max = float(train.ratings.min()), float(train.ratings.max())
        t0 = time.perf_counter()
        self._fit(train)
        self.fit_seconds = time.perf_counter() - t0
        return self

    @abstractmethod
    def _fit(self, train: Interactions) -> None: ...

    def _check_fitted(self) -> Interactions:
        if self.train is None:
            raise RuntimeError(f"{self.name} is not fitted; call fit() first")
        return self.train

    # ------------------------------------------------------- rating prediction
    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Predicted ratings for (user, item) index pairs, clipped to the rating scale."""
        if not self.supports_rating:
            raise NotImplementedError(f"{self.name} ranks films but does not predict ratings")
        self._check_fitted()
        users, items = np.asarray(users, np.int64), np.asarray(items, np.int64)
        return np.clip(self._predict(users, items), self.r_min, self.r_max)

    def _predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # ------------------------------------------------------------- ranking
    @abstractmethod
    def score_users(self, users: np.ndarray) -> np.ndarray:
        """Ranking scores, shape ``(len(users), n_items)``; higher is better."""

    def recommend(self, user: int, k: int = 10, exclude_seen: bool = True) -> np.ndarray:
        """Top-``k`` item indices for a known user."""
        train = self._check_fitted()
        scores = self.score_users(np.array([user]))[0].astype(float)
        if exclude_seen:
            scores[train.user_items(user)[0]] = -np.inf
        return top_k(scores, k)

    # ------------------------------------------------------------- new users
    def fold_in(self, items: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        """Scores over all films for a new user who rated ``items`` with ``ratings``."""
        raise NotImplementedError(f"{self.name} cannot score new users")

    def explain(self, items: np.ndarray, ratings: np.ndarray, target: int, n: int = 3):
        """Which of the new user's rated films pushed ``target`` up the list.

        Returns a list of ``(item_index, contribution)`` sorted by contribution.
        """
        return []

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` largest finite scores, best first."""
    k = min(k, int(np.isfinite(scores).sum()))
    if k <= 0:
        return np.array([], dtype=np.int64)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


def fit_biases(
    train: Interactions, reg_item: float = 10.0, reg_user: float = 15.0, n_iter: int = 10
) -> tuple[float, np.ndarray, np.ndarray]:
    """Regularised baseline estimates ``r ~ mu + b_u + b_i`` (Koren, 2010).

    Solved by alternating least squares, which converges in a few sweeps.
    """
    mu = train.global_mean
    b_u = np.zeros(train.n_users)
    b_i = np.zeros(train.n_items)
    n_i = np.bincount(train.items, minlength=train.n_items)
    n_u = np.bincount(train.users, minlength=train.n_users)
    for _ in range(n_iter):
        res = train.ratings - mu - b_u[train.users]
        b_i = np.bincount(train.items, res, train.n_items) / (reg_item + n_i)
        res = train.ratings - mu - b_i[train.items]
        b_u = np.bincount(train.users, res, train.n_users) / (reg_user + n_u)
    return mu, b_u, b_i
