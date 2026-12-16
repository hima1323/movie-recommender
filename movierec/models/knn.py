"""Neighbourhood (k-nearest-neighbour) collaborative filtering.

Both models work on baseline residuals ``r_ui - (mu + b_u + b_i)``, which makes
cosine similarity behave like a Pearson-baseline correlation, and shrink each
similarity by ``n_ij / (n_ij + shrinkage)`` so that pairs with little overlap
count for less (Koren, 2010).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..data import Interactions
from .base import Recommender, fit_biases


def _residual_matrix(train: Interactions, mu, b_u, b_i) -> sp.csr_matrix:
    res = train.ratings - (mu + b_u[train.users] + b_i[train.items])
    m = sp.csr_matrix((res, (train.users, train.items)), shape=(train.n_users, train.n_items))
    m.sum_duplicates()
    return m


def shrunk_cosine(x: sp.csr_matrix, shrinkage: float) -> np.ndarray:
    """Column-wise cosine similarity of ``x`` with overlap shrinkage, as a dense array."""
    x = x.tocsc().astype(np.float64)
    dot = (x.T @ x).toarray()
    norms = np.sqrt(np.diag(dot))
    norms[norms == 0] = 1.0
    sim = dot / np.outer(norms, norms)
    if shrinkage > 0:
        b = x.copy()
        b.data = np.ones_like(b.data)
        overlap = (b.T @ b).toarray()
        sim *= overlap / (overlap + shrinkage)
    np.fill_diagonal(sim, 0.0)
    return sim.astype(np.float32)


def keep_top_k(sim: np.ndarray, k: int) -> np.ndarray:
    """Zero all but the ``k`` largest entries of each row."""
    if k >= sim.shape[1]:
        return sim
    out = np.zeros_like(sim)
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    rows = np.arange(sim.shape[0])[:, None]
    out[rows, idx] = sim[rows, idx]
    return out


class ItemKNN(Recommender):
    """Item-based collaborative filtering (Sarwar et al., 2001).

    Rating prediction: ``b_ui + sum_j s_ij (r_uj - b_uj) / sum_j |s_ij|`` over the
    ``k`` most similar films the user has rated. Top-N ranking: films are scored
    by summing their similarity to everything the user rated, weighted by rating.
    """

    name = "Item-kNN"
    supports_fold_in = True

    def __init__(self, k: int = 40, shrinkage: float = 100.0, min_support: int = 1) -> None:
        super().__init__()
        self.k, self.shrinkage, self.min_support = k, shrinkage, min_support

    # similarity is a hook so the content-based model can swap it out
    def _similarity(self, train: Interactions) -> np.ndarray:
        return shrunk_cosine(self.residuals_, self.shrinkage)

    def _fit(self, train):
        self.mu_, self.b_u_, self.b_i_ = fit_biases(train)
        self.residuals_ = _residual_matrix(train, self.mu_, self.b_u_, self.b_i_)
        self.sim_ = self._similarity(train)
        self.sim_topk_ = keep_top_k(np.maximum(self.sim_, 0), self.k)

    def _predict(self, users, items):
        out = self.mu_ + self.b_u_[users] + self.b_i_[items]
        order = np.argsort(users, kind="stable")
        users_s = users[order]
        bounds = np.r_[0, np.flatnonzero(np.diff(users_s)) + 1, len(users_s)]
        csr = self.residuals_
        for a, b in zip(bounds[:-1], bounds[1:]):
            if a == b:
                continue
            u = users_s[a]
            pos = order[a:b]
            j = csr.indices[csr.indptr[u] : csr.indptr[u + 1]]
            if len(j) == 0:
                continue
            e = csr.data[csr.indptr[u] : csr.indptr[u + 1]]
            s = self.sim_[np.ix_(items[pos], j)]  # targets x rated
            kk = min(self.k, len(j))
            if kk < len(j):
                cut = np.argpartition(-s, kk - 1, axis=1)[:, :kk]
                mask = np.zeros_like(s, dtype=bool)
                np.put_along_axis(mask, cut, True, axis=1)
                s = np.where(mask, s, 0.0)
            s = np.maximum(s, 0.0)
            num = s @ e
            den = s.sum(axis=1)
            ok = den > 1e-9
            out[pos[ok]] += num[ok] / den[ok]
        return out

    def score_users(self, users):
        r = self.train.csr[users]
        w = r.copy()
        w.data = w.data / self.r_max
        return np.asarray(w @ self.sim_topk_.T)

    # ------------------------------------------------------- new users
    def fold_in(self, items, ratings):
        items, ratings = np.asarray(items, int), np.asarray(ratings, float)
        w = ratings / self.r_max
        return self.sim_topk_[:, items] @ w

    def explain(self, items, ratings, target, n=3):
        items, ratings = np.asarray(items, int), np.asarray(ratings, float)
        contrib = self.sim_topk_[target, items] * ratings / self.r_max
        order = np.argsort(-contrib)[:n]
        return [(int(items[o]), float(contrib[o])) for o in order if contrib[o] > 0]

    def similar_items(self, item: int, n: int = 10) -> np.ndarray:
        s = self.sim_[item].astype(float).copy()
        s[item] = -np.inf
        return np.argsort(-s)[:n]


class UserKNN(Recommender):
    """User-based collaborative filtering (Herlocker et al., 1999).

    Prediction: ``mu + b_u + b_i + sum_v s_uv (r_vi - b_vi) / sum_v |s_uv|`` over
    the ``k`` most similar users who rated the film.
    """

    name = "User-kNN"

    def __init__(self, k: int = 40, shrinkage: float = 50.0) -> None:
        super().__init__()
        self.k, self.shrinkage = k, shrinkage

    def _fit(self, train):
        self.mu_, self.b_u_, self.b_i_ = fit_biases(train)
        res = _residual_matrix(train, self.mu_, self.b_u_, self.b_i_)
        self.res_csc_ = res.tocsc()
        self.sim_ = shrunk_cosine(res.T.tocsr(), self.shrinkage)
        self.sim_topk_ = keep_top_k(np.maximum(self.sim_, 0), self.k)

    def _predict(self, users, items):
        out = self.mu_ + self.b_u_[users] + self.b_i_[items]
        csc = self.res_csc_
        for n, (u, i) in enumerate(zip(users, items)):
            v = csc.indices[csc.indptr[i] : csc.indptr[i + 1]]
            if len(v) == 0:
                continue
            e = csc.data[csc.indptr[i] : csc.indptr[i + 1]]
            s = self.sim_[u, v]
            if len(v) > self.k:
                top = np.argpartition(-s, self.k - 1)[: self.k]
                s, e = s[top], e[top]
            s = np.maximum(s, 0.0)
            den = s.sum()
            if den > 1e-9:
                out[n] += float(s @ e) / den
        return out

    def score_users(self, users):
        r = self.train.csr
        w = r.copy()
        w.data = w.data / self.r_max
        return np.asarray((w.T @ self.sim_topk_[users].T).T)
