"""Command-line interface: ``python -m movierec <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .data import DATASETS, load_movielens
from .evaluation import benchmark, default_models, to_markdown
from .split import random_split, temporal_split


def _load(args):
    ds = load_movielens(args.dataset, args.data_dir, min_item_ratings=args.min_item_ratings)
    return ds


def cmd_benchmark(args) -> int:
    ds = _load(args)
    print(json.dumps(ds.summary(), indent=2))
    data = ds.interactions()
    if args.split == "temporal":
        train, test = temporal_split(data, n_test=args.n_test)
    else:
        train, test = random_split(data, test_frac=args.test_frac, seed=args.seed)
    print(f"train {len(train):,} ratings, test {len(test):,} ratings ({args.split} split)")
    factories = default_models(ds, include_neural=not args.no_neural, fast=args.fast)
    if args.params:
        factories.update(tuned_factories(ds, json.loads(Path(args.params).read_text())["best"]))
    only = args.models.split(",") if args.models else None
    df, _ = benchmark(train, test, factories, k=args.k, threshold=args.threshold, only=only)
    out = Path(args.out or f"results/{args.dataset}")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results.csv")
    md = to_markdown(df, k=args.k)
    meta = {
        **ds.summary(),
        "split": args.split,
        "test_frac": args.test_frac,
        "seed": args.seed,
        "k": args.k,
        "relevance_threshold": args.threshold,
        "train_ratings": len(train),
        "test_ratings": len(test),
    }
    (out / "results.md").write_text(md + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    if not args.no_plots:
        from .plots import all_figures

        all_figures(df.reset_index(), out, k=args.k)
    print()
    print(md)
    print(f"\nwrote {out}/results.csv, results.md, meta.json" + ("" if args.no_plots else " and figures"))
    return 0


def tuned_factories(ds, best: dict) -> dict:
    from .models import ContentKNN
    from .tuning import SEARCH_SPACES

    out = {}
    for key, params in best.items():
        if key == "content":
            out[key] = lambda p=params: ContentKNN.from_dataset(ds, **p)
        elif key in SEARCH_SPACES:
            out[key] = lambda c=SEARCH_SPACES[key][0], p=params: c(**p)
    return out


def cmd_tune(args) -> int:
    from .tuning import tune

    ds = _load(args)
    train, _ = random_split(ds.interactions(), test_frac=args.test_frac, seed=args.seed)
    only = args.models.split(",") if args.models else None
    trials, best = tune(train, ds, models=only, k=args.k)
    out = Path(args.out or f"results/{args.dataset}-tuning.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "note": "validation split carved from the training split; the test split is untouched",
        "k": args.k,
        "best": best,
        "trials": trials.assign(params=trials["params"].map(json.dumps)).to_dict("records"),
    }
    out.write_text(json.dumps(payload, indent=2, default=float))
    print(json.dumps(best, indent=2))
    print(f"wrote {out}; use it with: python -m movierec benchmark --params {out}")
    return 0


def _model_by_key(ds, key):
    factories = default_models(ds)
    if key not in factories:
        raise SystemExit(f"unknown model {key!r}; choose from {', '.join(factories)}")
    return factories[key]()


def cmd_recommend(args) -> int:
    ds = _load(args)
    data = ds.interactions()
    model = _model_by_key(ds, args.model).fit(data)
    uidx = ds.user_ids.get_loc(args.user)
    seen_items, seen_r = data.user_items(uidx)
    print(f"User {args.user} rated {len(seen_items)} films. Their favourites:")
    for i in seen_items[np.argsort(-seen_r)][:5]:
        print(f"  * {ds.title(i)}")
    print(f"\nTop {args.n} from {model.name}:")
    for rank, i in enumerate(model.recommend(uidx, args.n), 1):
        print(f"  {rank:>2}. {ds.title(i)}  [{', '.join(ds.movies.iloc[i]['genres'])}]")
    return 0


def cmd_similar(args) -> int:
    ds = _load(args)
    hits = ds.search(args.title, limit=1)
    if hits.empty:
        print(f"no film matching {args.title!r}")
        return 1
    item = int(hits.index[0])
    from .models import ItemKNN

    model = ItemKNN().fit(ds.interactions())
    print(f"Films most similar to {ds.title(item)} (item-item, shrunk cosine on residuals):")
    for i in model.similar_items(item, args.n):
        print(f"  * {ds.title(i)}  (similarity {model.sim_[item, i]:.3f})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="movierec", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--dataset", default="ml-100k", choices=[*DATASETS, "synthetic"])
        sp.add_argument("--data-dir", default=None, help="cache folder (default ~/.movierec/data)")
        sp.add_argument(
            "--min-item-ratings",
            type=int,
            default=1,
            help="drop films with fewer ratings (use ~20 for ml-25m)",
        )

    b = sub.add_parser("benchmark", help="train and evaluate every model")
    common(b)
    b.add_argument("--split", choices=["random", "temporal"], default="random")
    b.add_argument("--test-frac", type=float, default=0.2)
    b.add_argument("--n-test", type=int, default=10, help="films per user held out (temporal split)")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--k", type=int, default=10)
    b.add_argument("--threshold", type=float, default=4.0, help="test ratings >= this count as relevant")
    b.add_argument("--models", default=None, help="comma-separated keys, e.g. ease,item_knn,als")
    b.add_argument("--fast", action="store_true", help="fewer epochs, for quick checks")
    b.add_argument("--no-neural", action="store_true", help="skip NeuMF")
    b.add_argument("--no-plots", action="store_true")
    b.add_argument("--params", default=None, help="JSON from `movierec tune` with tuned hyperparameters")
    b.add_argument("--out", default=None)
    b.set_defaults(func=cmd_benchmark)

    t = sub.add_parser("tune", help="grid search on a validation split of the training data")
    common(t)
    t.add_argument("--test-frac", type=float, default=0.2)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--k", type=int, default=10)
    t.add_argument("--models", default=None, help="comma-separated keys to tune (default: all)")
    t.add_argument("--out", default=None)
    t.set_defaults(func=cmd_tune)

    r = sub.add_parser("recommend", help="top-N films for an existing user")
    common(r)
    r.add_argument("--user", type=int, required=True, help="raw MovieLens user id")
    r.add_argument("--model", default="ease")
    r.add_argument("-n", type=int, default=10)
    r.set_defaults(func=cmd_recommend)

    s = sub.add_parser("similar", help="films most similar to a title")
    common(s)
    s.add_argument("title")
    s.add_argument("-n", type=int, default=10)
    s.set_defaults(func=cmd_similar)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
