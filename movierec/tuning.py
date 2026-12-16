"""Grid search on a validation split carved out of the training data.

The test split is never touched: :func:`tune` splits *train* again into
train' and validation, scores each configuration on validation NDCG@k and
returns the winners, which can then be refitted on the full training set.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import pandas as pd

from .data import Interactions, MovieLens
from .evaluation import evaluate
from .models import ALS, BPR, EASE, ContentKNN, FunkSVD, ImplicitALS, ItemKNN, PureSVD, UserKNN
from .models.base import Recommender
from .split import random_split

# Small, sensible grids: each covers the range where the model usually peaks on MovieLens.
SEARCH_SPACES: dict[str, tuple[Callable[..., Recommender], dict[str, list]]] = {
    "item_knn": (ItemKNN, {"k": [20, 50, 100, 200], "shrinkage": [10, 50, 100]}),
    "user_knn": (UserKNN, {"k": [20, 50, 100], "shrinkage": [10, 50]}),
    "svd": (FunkSVD, {"n_factors": [50, 100], "reg": [0.02, 0.05], "n_epochs": [20]}),
    "als": (ALS, {"n_factors": [20, 50, 100], "reg": [0.05, 0.1, 0.2]}),
    "puresvd": (PureSVD, {"n_factors": [10, 20, 50, 100, 150]}),
    "bpr": (BPR, {"n_factors": [32, 64], "lr": [0.02, 0.05], "reg": [0.001, 0.01]}),
    "ials": (ImplicitALS, {"n_factors": [32, 64, 128], "reg": [0.1, 1.0, 10.0], "alpha": [1.0, 5.0, 20.0]}),
    "ease": (EASE, {"reg": [50, 100, 200, 400, 800, 1600]}),
}


def grid(space: dict[str, list]) -> list[dict]:
    keys = list(space)
    return [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*space.values())]


def tune(
    train: Interactions,
    ds: MovieLens | None = None,
    models: list[str] | None = None,
    k: int = 10,
    val_frac: float = 0.2,
    seed: int = 7,
    log: Callable[[str], None] | None = print,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Return every trial and the best parameters per model (by validation NDCG@k)."""
    tr, val = random_split(train, test_frac=val_frac, seed=seed)
    spaces = dict(SEARCH_SPACES)
    if ds is not None:
        spaces["content"] = (lambda k=40: ContentKNN.from_dataset(ds, k=k), {"k": [20, 50, 100, 200]})
    keys = models or list(spaces)
    rows = []
    for key in keys:
        cls, space = spaces[key]
        for params in grid(space):
            row = evaluate(cls(**params), tr, val, k=k, curve_ks=())
            rows.append(
                {
                    "model": key,
                    "params": params,
                    f"ndcg@{k}": row[f"ndcg@{k}"],
                    f"recall@{k}": row[f"recall@{k}"],
                    "fit_s": row["fit_s"],
                }
            )
            if log:
                log(f"[{key}] {params} -> ndcg@{k} {row[f'ndcg@{k}']:.4f}")
    trials = pd.DataFrame(rows)
    best = {
        key: trials.loc[g[f"ndcg@{k}"].idxmax(), "params"] for key, g in trials.groupby("model", sort=False)
    }
    return trials, best
