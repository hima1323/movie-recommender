"""Content-based filtering from film metadata (genres, decade and user tags)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..data import Interactions, MovieLens
from .knn import ItemKNN


def item_features(
    movies: pd.DataFrame,
    tags: pd.DataFrame | None = None,
    genre_weight: float = 1.0,
    decade_weight: float = 0.5,
    tag_weight: float = 1.0,
    min_tag_df: int = 2,
) -> sp.csr_matrix:
    """TF-IDF film profiles; rows follow ``movies`` order (the item index).

    * genres: one token each ("genre_sci_fi")
    * decade: one token ("decade_1990s"), so era counts but weakly
    * tags: free-text user tags (ML-latest and ML-25M only), TF-IDF weighted
    """

    def tok(g: str) -> str:
        return "genre_" + g.lower().replace("-", "_").replace("'", "").replace(" ", "_")

    genre_docs = [" ".join(tok(g) for g in gs) for gs in movies["genres"]]
    blocks = []
    if any(genre_docs):
        gv = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
        blocks.append(genre_weight * gv.fit_transform(genre_docs))
    years = movies["year"].to_numpy()
    decade_docs = [f"decade_{int(y // 10 * 10)}s" if np.isfinite(y) else "" for y in years]
    if any(decade_docs):
        dv = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
        blocks.append(decade_weight * dv.fit_transform(decade_docs))
    if tags is not None and len(tags):
        by_item = tags.groupby("item_id")["tag"].apply(lambda t: " ".join(t.str.replace(" ", "_")))
        docs = [by_item.get(i, "") for i in movies["item_id"]]
        tv = TfidfVectorizer(token_pattern=r"\S+", min_df=min_tag_df, sublinear_tf=True)
        try:
            blocks.append(tag_weight * tv.fit_transform(docs))
        except ValueError:  # no tag survived min_df
            pass
    if not blocks:
        return sp.csr_matrix((len(movies), 1))
    return normalize(sp.hstack(blocks).tocsr())


class ContentKNN(ItemKNN):
    """Item-kNN where similarity comes from metadata instead of co-ratings.

    It needs no ratings for a film to recommend it (no item cold-start problem),
    but it can only find "more of the same".
    """

    name = "Content-based"

    def __init__(self, features: sp.csr_matrix, k: int = 40) -> None:
        super().__init__(k=k, shrinkage=0.0)
        self.features = features

    @classmethod
    def from_dataset(cls, ds: MovieLens, **kw) -> ContentKNN:
        return cls(item_features(ds.movies, ds.tags), **kw)

    def _similarity(self, train: Interactions) -> np.ndarray:
        if self.features.shape[0] != train.n_items:
            raise ValueError("features must have one row per item")
        f = normalize(self.features)
        sim = (f @ f.T).toarray().astype(np.float32)
        np.fill_diagonal(sim, 0.0)
        return sim

    def shared_features(self, a: int, b: int, vocab: list[str] | None = None) -> np.ndarray:
        fa, fb = self.features[a], self.features[b]
        return np.intersect1d(fa.indices, fb.indices)
