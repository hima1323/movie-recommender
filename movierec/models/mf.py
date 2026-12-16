"""Matrix factorisation: Funk SVD (SGD), explicit ALS and implicit ALS."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Recommender, fit_biases


class _FactorModel(Recommender):
    """Shared prediction, ranking and fold-in for ``mu + b_u + b_i + p_u . q_i`` models."""

    supports_fold_in = True
    reg: float = 0.05

    def _predict(self, users, items):
        return (
            self.mu_
            + self.b_u_[users]
            + self.b_i_[items]
            + np.einsum("ij,ij->i", self.P_[users], self.Q_[items])
        )

    def score_users(self, users):
        # the user bias and mu are constant per user, so they do not change the order
        return self.b_i_[None, :] + self.P_[users] @ self.Q_.T

    def _fold_in_vector(self, items, ratings) -> tuple[np.ndarray, float]:
        """Solve a ridge regression for a new user's factors and bias, items fixed."""
        items, ratings = np.asarray(items, int), np.asarray(ratings, float)
        q = np.hstack([self.Q_[items], np.ones((len(items), 1))])
        y = ratings - self.mu_ - self.b_i_[items]
        lam = self.fold_in_reg * np.eye(q.shape[1])
        lam[-1, -1] = 1.0  # lighter penalty on the bias term
        sol = np.linalg.solve(q.T @ q + lam, q.T @ y)
        return sol[:-1], float(sol[-1])

    fold_in_reg: float = 1.0

    def fold_in(self, items, ratings):
        p, b = self._fold_in_vector(items, ratings)
        return self.mu_ + b + self.b_i_ + self.Q_ @ p

    def explain(self, items, ratings, target, n=3):
        """Rated films whose latent factors point the same way as the target's."""
        items, ratings = np.asarray(items, int), np.asarray(ratings, float)
        qn = self.Q_ / (np.linalg.norm(self.Q_, axis=1, keepdims=True) + 1e-9)
        sim = qn[items] @ qn[target]
        contrib = sim * (ratings - ratings.mean() + 0.5)
        order = np.argsort(-contrib)[:n]
        return [(int(items[o]), float(contrib[o])) for o in order if contrib[o] > 0]


class FunkSVD(_FactorModel):
    """Biased matrix factorisation trained with stochastic gradient descent.

    The "SVD" of the Netflix Prize (Funk, 2006; Koren et al., 2009). Updates are
    applied in small shuffled mini-batches, which is close to per-rating SGD but
    vectorised in NumPy.
    """

    name = "SVD (SGD)"

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 25,
        lr: float = 0.007,
        reg: float = 0.04,
        reg_bias: float = 0.01,
        batch_size: int = 128,
        init_std: float = 0.1,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.n_factors, self.n_epochs, self.lr = n_factors, n_epochs, lr
        self.reg, self.reg_bias, self.batch_size = reg, reg_bias, batch_size
        self.init_std, self.seed = init_std, seed
        self.history_: list[float] = []

    def _fit(self, train):
        rng = np.random.default_rng(self.seed)
        k = self.n_factors
        self.mu_ = train.global_mean
        self.b_u_ = np.zeros(train.n_users)
        self.b_i_ = np.zeros(train.n_items)
        self.P_ = rng.normal(0, self.init_std, (train.n_users, k))
        self.Q_ = rng.normal(0, self.init_std, (train.n_items, k))
        u_all, i_all, r_all = train.users, train.items, train.ratings
        self.history_ = []
        for _ in range(self.n_epochs):
            perm = rng.permutation(len(r_all))
            for s in range(0, len(perm), self.batch_size):
                b = perm[s : s + self.batch_size]
                u, i, r = u_all[b], i_all[b], r_all[b]
                pu, qi = self.P_[u], self.Q_[i]
                err = r - (self.mu_ + self.b_u_[u] + self.b_i_[i] + np.einsum("ij,ij->i", pu, qi))
                lr = self.lr
                np.add.at(self.b_u_, u, lr * (err - self.reg_bias * self.b_u_[u]))
                np.add.at(self.b_i_, i, lr * (err - self.reg_bias * self.b_i_[i]))
                np.add.at(self.P_, u, lr * (err[:, None] * qi - self.reg * pu))
                np.add.at(self.Q_, i, lr * (err[:, None] * pu - self.reg * qi))
            pred = self._predict(u_all, i_all)
            self.history_.append(float(np.sqrt(np.mean((r_all - pred) ** 2))))


class ALS(_FactorModel):
    """Explicit-feedback alternating least squares with biases.

    Each sweep solves a small ridge regression per user, then per film, using the
    weighted-lambda regularisation of Zhou et al. (2008): the penalty grows with
    the number of ratings, which keeps heavy raters from overfitting.
    """

    name = "ALS"

    def __init__(self, n_factors: int = 50, n_iter: int = 15, reg: float = 0.08, seed: int = 0) -> None:
        super().__init__()
        self.n_factors, self.n_iter, self.reg, self.seed = n_factors, n_iter, reg, seed
        self.history_: list[float] = []

    @staticmethod
    def _solve_side(
        csr: sp.csr_matrix, other: np.ndarray, other_bias: np.ndarray, mu: float, reg: float
    ) -> tuple[np.ndarray, np.ndarray]:
        n, k = csr.shape[0], other.shape[1]
        X = np.zeros((n, k))
        b = np.zeros(n)
        aug = np.hstack([other, np.ones((other.shape[0], 1))])
        eye = np.eye(k + 1)
        for row in range(n):
            lo, hi = csr.indptr[row], csr.indptr[row + 1]
            if lo == hi:
                continue
            idx = csr.indices[lo:hi]
            y = csr.data[lo:hi] - mu - other_bias[idx]
            a = aug[idx]
            sol = np.linalg.solve(a.T @ a + reg * (hi - lo) * eye, a.T @ y)
            X[row], b[row] = sol[:-1], sol[-1]
        return X, b

    def _fit(self, train):
        rng = np.random.default_rng(self.seed)
        k = self.n_factors
        self.mu_, self.b_u_, self.b_i_ = fit_biases(train)
        self.P_ = rng.normal(0, 0.1, (train.n_users, k))
        self.Q_ = rng.normal(0, 0.1, (train.n_items, k))
        R = train.csr
        Rt = R.T.tocsr()
        self.history_ = []
        for _ in range(self.n_iter):
            self.P_, self.b_u_ = self._solve_side(R, self.Q_, self.b_i_, self.mu_, self.reg)
            self.Q_, self.b_i_ = self._solve_side(Rt, self.P_, self.b_u_, self.mu_, self.reg)
            pred = self._predict(train.users, train.items)
            self.history_.append(float(np.sqrt(np.mean((train.ratings - pred) ** 2))))
        self.fold_in_reg = self.reg * 10


class ImplicitALS(Recommender):
    """Implicit-feedback ALS (Hu, Koren and Volinsky, 2008).

    Treats every rating as a positive interaction with confidence
    ``c = 1 + alpha * r`` and every unrated film as a weak negative. It does not
    predict star ratings, but it is a strong top-N ranker.
    """

    name = "iALS"
    supports_rating = False
    supports_fold_in = True

    def __init__(
        self, n_factors: int = 64, n_iter: int = 15, reg: float = 0.1, alpha: float = 2.0, seed: int = 0
    ) -> None:
        super().__init__()
        self.n_factors, self.n_iter, self.reg, self.alpha, self.seed = n_factors, n_iter, reg, alpha, seed

    def _solve(self, C: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
        k = Y.shape[1]
        YtY = Y.T @ Y + self.reg * np.eye(k)
        X = np.zeros((C.shape[0], k))
        for row in range(C.shape[0]):
            lo, hi = C.indptr[row], C.indptr[row + 1]
            if lo == hi:
                continue
            idx, c = C.indices[lo:hi], C.data[lo:hi]
            Yi = Y[idx]
            A = YtY + (Yi.T * (c - 1.0)) @ Yi
            X[row] = np.linalg.solve(A, Yi.T @ c)
        return X

    def _confidence(self, train):
        c = train.csr.copy().astype(np.float64)
        c.data = 1.0 + self.alpha * c.data
        return c

    def _fit(self, train):
        rng = np.random.default_rng(self.seed)
        C = self._confidence(train)
        Ct = C.T.tocsr()
        self.P_ = rng.normal(0, 0.01, (train.n_users, self.n_factors))
        self.Q_ = rng.normal(0, 0.01, (train.n_items, self.n_factors))
        for _ in range(self.n_iter):
            self.P_ = self._solve(C, self.Q_)
            self.Q_ = self._solve(Ct, self.P_)

    def score_users(self, users):
        return self.P_[users] @ self.Q_.T

    def fold_in(self, items, ratings):
        items, ratings = np.asarray(items, int), np.asarray(ratings, float)
        c = 1.0 + self.alpha * ratings
        Y = self.Q_
        Yi = Y[items]
        A = Y.T @ Y + self.reg * np.eye(Y.shape[1]) + (Yi.T * (c - 1.0)) @ Yi
        p = np.linalg.solve(A, Yi.T @ c)
        return Y @ p

    def explain(self, items, ratings, target, n=3):
        items = np.asarray(items, int)
        qn = self.Q_ / (np.linalg.norm(self.Q_, axis=1, keepdims=True) + 1e-9)
        contrib = qn[items] @ qn[target]
        order = np.argsort(-contrib)[:n]
        return [(int(items[o]), float(contrib[o])) for o in order if contrib[o] > 0]


class PureSVD(Recommender):
    """Truncated SVD of the rating matrix, used for ranking (Cremonesi et al., 2010).

    Missing entries are treated as zeros, so the factorisation also learns which
    films users choose to rate. Scores are ``r_u V V^T``, which lets a new user
    be folded in with one matrix product.
    """

    name = "PureSVD"
    supports_rating = False
    supports_fold_in = True

    def __init__(self, n_factors: int = 50, seed: int = 0) -> None:
        super().__init__()
        self.n_factors, self.seed = n_factors, seed

    def _fit(self, train):
        from scipy.sparse.linalg import svds

        k = min(self.n_factors, min(train.n_users, train.n_items) - 1)
        rng = np.random.default_rng(self.seed)
        v0 = rng.random(min(train.csr.shape))
        _, s, vt = svds(train.csr.astype(np.float64), k=k, v0=v0)
        order = np.argsort(-s)
        self.singular_values_ = s[order]
        self.V_ = vt[order].T  # items x k

    def score_users(self, users):
        return np.asarray(self.train.csr[users] @ self.V_) @ self.V_.T

    def fold_in(self, items, ratings):
        x = np.zeros(self.V_.shape[0])
        x[np.asarray(items, int)] = np.asarray(ratings, float)
        return (x @ self.V_) @ self.V_.T

    def explain(self, items, ratings, target, n=3):
        items, ratings = np.asarray(items, int), np.asarray(ratings, float)
        contrib = ratings * (self.V_[items] @ self.V_[target])
        order = np.argsort(-contrib)[:n]
        return [(int(items[o]), float(contrib[o])) for o in order if contrib[o] > 0]


class BPR(Recommender):
    """Bayesian Personalised Ranking matrix factorisation (Rendle et al., 2009).

    Optimises a pairwise objective directly: for a user, a film they rated should
    score higher than a random film they did not. Trained with vectorised
    mini-batch SGD on sampled (user, positive, negative) triples.
    """

    name = "BPR-MF"
    supports_rating = False
    supports_fold_in = False

    def __init__(
        self,
        n_factors: int = 64,
        n_epochs: int = 30,
        lr: float = 0.05,
        reg: float = 0.002,
        batch_size: int = 512,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.n_factors, self.n_epochs, self.lr, self.reg = n_factors, n_epochs, lr, reg
        self.batch_size, self.seed = batch_size, seed
        self.history_: list[float] = []

    def _fit(self, train):
        rng = np.random.default_rng(self.seed)
        k = self.n_factors
        self.P_ = rng.normal(0, 0.1, (train.n_users, k))
        self.Q_ = rng.normal(0, 0.1, (train.n_items, k))
        self.b_i_ = np.zeros(train.n_items)
        seen = train.csr
        u_all, i_all = train.users, train.items
        self.history_ = []
        for _ in range(self.n_epochs):
            perm = rng.permutation(len(u_all))
            loss = 0.0
            for s in range(0, len(perm), self.batch_size):
                b = perm[s : s + self.batch_size]
                u, i = u_all[b], i_all[b]
                j = rng.integers(0, train.n_items, len(b))
                clash = np.asarray(seen[u, j]).ravel() > 0
                j[clash] = rng.integers(0, train.n_items, clash.sum())
                pu, qi, qj = self.P_[u], self.Q_[i], self.Q_[j]
                x = self.b_i_[i] - self.b_i_[j] + np.einsum("ij,ij->i", pu, qi - qj)
                g = 1.0 / (1.0 + np.exp(np.clip(x, -30, 30)))  # d/dx log sigmoid(x)
                loss += float(np.sum(np.log1p(np.exp(-np.clip(x, -30, 30)))))
                lr, reg = self.lr, self.reg
                np.add.at(self.P_, u, lr * (g[:, None] * (qi - qj) - reg * pu))
                np.add.at(self.Q_, i, lr * (g[:, None] * pu - reg * qi))
                np.add.at(self.Q_, j, lr * (-g[:, None] * pu - reg * qj))
                np.add.at(self.b_i_, i, lr * (g - reg * self.b_i_[i]))
                np.add.at(self.b_i_, j, lr * (-g - reg * self.b_i_[j]))
            self.history_.append(loss / len(perm))

    def score_users(self, users):
        return self.b_i_[None, :] + self.P_[users] @ self.Q_.T
