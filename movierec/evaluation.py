"""Evaluation and benchmarking."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from . import metrics as M
from .data import Interactions, MovieLens
from .models import (
    ALS,
    BPR,
    EASE,
    TORCH_AVAILABLE,
    BiasBaseline,
    ContentKNN,
    FunkSVD,
    ImplicitALS,
    ItemKNN,
    NeuMF,
    Popularity,
    PureSVD,
    Recommender,
    UserKNN,
)


def relevant_sets(test: Interactions, threshold: float) -> dict[int, set]:
    keep = test.ratings >= threshold
    out: dict[int, set] = {}
    for u, i in zip(test.users[keep], test.items[keep]):
        out.setdefault(int(u), set()).add(int(i))
    return out


def rank_all(
    model: Recommender, train: Interactions, users: np.ndarray, k: int, batch_size: int = 256
) -> dict[int, np.ndarray]:
    """Top-k unseen films for each user, scoring the whole catalogue."""
    csr = train.csr
    out: dict[int, np.ndarray] = {}
    for s in range(0, len(users), batch_size):
        batch = users[s : s + batch_size]
        scores = np.array(model.score_users(batch), dtype=np.float64, copy=True)
        for row, u in enumerate(batch):
            seen = csr.indices[csr.indptr[u] : csr.indptr[u + 1]]
            scores[row, seen] = -np.inf
        kk = min(k, scores.shape[1])
        part = np.argpartition(-scores, kk - 1, axis=1)[:, :kk]
        part_scores = np.take_along_axis(scores, part, axis=1)
        order = np.argsort(-part_scores, axis=1, kind="stable")
        ranked = np.take_along_axis(part, order, axis=1)
        for row, u in enumerate(batch):
            out[int(u)] = ranked[row]
    return out


def evaluate(
    model: Recommender,
    train: Interactions,
    test: Interactions,
    k: int = 10,
    threshold: float = 4.0,
    fit: bool = True,
    curve_ks: tuple[int, ...] = (1, 5, 10, 20, 50),
) -> dict[str, float]:
    """Fit (optionally) and score one model on accuracy and beyond-accuracy metrics.

    Each relevant test user's top-``max(k, curve_ks)`` list is computed once over
    the whole catalogue (minus films they rated in training); ``ndcg@n`` and
    ``recall@n`` for every ``n`` in ``curve_ks`` are reported for ranking curves.
    """
    if fit:
        model.fit(train)
    row: dict[str, float] = {"model": model.name, "fit_s": round(model.fit_seconds, 2)}
    t0 = time.perf_counter()
    if model.supports_rating:
        pred = model.predict(test.users, test.items)
        row["rmse"] = M.rmse(test.ratings, pred)
        row["mae"] = M.mae(test.ratings, pred)
    else:
        row["rmse"] = row["mae"] = np.nan
    rel = relevant_sets(test, threshold)
    users = np.array(sorted(rel), dtype=np.int64)
    depth = max((k, *curve_ks))
    recs = rank_all(model, train, users, depth)
    for name, fn in M.RANKING_METRICS.items():
        row[f"{name}@{k}"] = float(np.mean([fn(recs[u], rel[u], k) for u in users])) if len(users) else 0.0
    for n in curve_ks:
        if n == k:
            continue
        row[f"ndcg@{n}"] = (
            float(np.mean([M.ndcg_at_k(recs[u], rel[u], n) for u in users])) if len(users) else 0.0
        )
        row[f"recall@{n}"] = (
            float(np.mean([M.recall_at_k(recs[u], rel[u], n) for u in users])) if len(users) else 0.0
        )
    rec_lists = [r[:k] for r in recs.values()]
    pop = np.bincount(train.items, minlength=train.n_items)
    row["coverage"] = M.catalogue_coverage(rec_lists, train.n_items)
    row["novelty"] = M.novelty(rec_lists, pop, train.n_users)
    row["n_eval_users"] = len(users)
    row["eval_s"] = round(time.perf_counter() - t0, 2)
    return row


def default_models(
    ds: MovieLens | None = None, include_neural: bool = True, fast: bool = False
) -> dict[str, Callable[[], Recommender]]:
    """Factories for the benchmark line-up (factories so each run starts fresh)."""
    f = 0.4 if fast else 1.0
    models: dict[str, Callable[[], Recommender]] = {
        "popularity": lambda: Popularity(),
        "bias": lambda: BiasBaseline(),
        "user_knn": lambda: UserKNN(k=40, shrinkage=50),
        "item_knn": lambda: ItemKNN(k=40, shrinkage=100),
        "svd": lambda: FunkSVD(n_factors=100, n_epochs=max(5, int(25 * f))),
        "als": lambda: ALS(n_factors=50, n_iter=max(4, int(15 * f))),
        "puresvd": lambda: PureSVD(n_factors=50),
        "bpr": lambda: BPR(n_epochs=max(5, int(30 * f))),
        "ials": lambda: ImplicitALS(n_factors=64, n_iter=max(4, int(15 * f))),
        "ease": lambda: EASE(reg=300.0),
    }
    if ds is not None:
        models["content"] = lambda: ContentKNN.from_dataset(ds)
    if include_neural and TORCH_AVAILABLE:
        models["neumf"] = lambda: NeuMF(n_epochs=max(3, int(15 * f)))
    return models


def benchmark(
    train: Interactions,
    test: Interactions,
    factories: dict[str, Callable[[], Recommender]],
    k: int = 10,
    threshold: float = 4.0,
    only: Iterable[str] | None = None,
    log: Callable[[str], None] | None = print,
) -> tuple[pd.DataFrame, dict[str, Recommender]]:
    rows, fitted = [], {}
    keys = list(only) if only else list(factories)
    for key in keys:
        model = factories[key]()
        if log:
            log(f"[{key}] fitting {model.name} ...")
        row = evaluate(model, train, test, k=k, threshold=threshold)
        row["key"] = key
        rows.append(row)
        fitted[key] = model
        if log:
            rm = "" if np.isnan(row["rmse"]) else f"rmse {row['rmse']:.4f}  "
            log(f"[{key}] {rm}ndcg@{k} {row[f'ndcg@{k}']:.4f}  ({row['fit_s']}s fit)")
    df = pd.DataFrame(rows).set_index("key")
    return df, fitted


def to_markdown(df: pd.DataFrame, k: int = 10) -> str:
    """Results table formatted for the README."""
    cols = [
        "model",
        "rmse",
        "mae",
        f"precision@{k}",
        f"recall@{k}",
        f"ndcg@{k}",
        f"map@{k}",
        f"hit_rate@{k}",
        "coverage",
        "novelty",
        "fit_s",
    ]
    head = [
        "Model",
        "RMSE",
        "MAE",
        f"P@{k}",
        f"R@{k}",
        f"NDCG@{k}",
        f"MAP@{k}",
        f"HR@{k}",
        "Coverage",
        "Novelty",
        "Fit (s)",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    best = {c: df[c].max() for c in cols[3:9]}
    best.update({c: df[c].min() for c in ("rmse", "mae") if df[c].notna().any()})
    for _, r in df.iterrows():
        cells = [str(r["model"])]
        for c in cols[1:]:
            v = r[c]
            if pd.isna(v):
                cells.append("–")
                continue
            txt = (
                f"{v:.1f}"
                if c in ("fit_s", "novelty")
                else f"{v:.4f}"
                if c in ("rmse", "mae")
                else f"{v:.3f}"
            )
            if c in best and np.isclose(v, best[c]):
                txt = f"**{txt}**"
            cells.append(txt)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
