"""Non-personalised and bias-only baselines."""

from __future__ import annotations

import numpy as np

from ..data import Interactions
from .base import Recommender, fit_biases


class Popularity(Recommender):
    """Recommends the most-rated films to everyone.

    Rating predictions use a damped (Bayesian) item mean, which shrinks films
    with few ratings towards the global mean: (sum + m * mu) / (n + m).
    """

    name = "Popularity"
    supports_fold_in = True

    def __init__(self, damping: float = 5.0, positive_threshold: float | None = None) -> None:
        super().__init__()
        self.damping = damping
        self.positive_threshold = positive_threshold

    def _fit(self, train: Interactions) -> None:
        n = np.bincount(train.items, minlength=train.n_items).astype(float)
        s = np.bincount(train.items, train.ratings, train.n_items)
        mu = train.global_mean
        self.item_mean_ = (s + self.damping * mu) / (n + self.damping)
        if self.positive_threshold is None:
            self.popularity_ = n
        else:
            pos = train.ratings >= self.positive_threshold
            self.popularity_ = np.bincount(train.items[pos], minlength=train.n_items).astype(float)

    def _predict(self, users, items):
        return self.item_mean_[items]

    def score_users(self, users):
        return np.tile(self.popularity_, (len(users), 1))

    def fold_in(self, items, ratings):
        return self.popularity_.copy()


class BiasBaseline(Recommender):
    """``r_ui = mu + b_u + b_i`` with regularised biases; the RMSE floor to beat."""

    name = "Bias baseline"
    supports_fold_in = True

    def __init__(self, reg_item: float = 10.0, reg_user: float = 15.0) -> None:
        super().__init__()
        self.reg_item, self.reg_user = reg_item, reg_user

    def _fit(self, train):
        self.mu_, self.b_u_, self.b_i_ = fit_biases(train, self.reg_item, self.reg_user)

    def _predict(self, users, items):
        return self.mu_ + self.b_u_[users] + self.b_i_[items]

    def score_users(self, users):
        # the user bias does not change the order, so this ranks by item bias
        return np.tile(self.b_i_, (len(users), 1))

    def fold_in(self, items, ratings):
        return self.mu_ + self.b_i_
