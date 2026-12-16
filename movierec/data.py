"""Loading MovieLens datasets and turning them into index-based interaction data.

Supported datasets (downloaded from GroupLens on first use and cached):

* ``ml-100k``        100,000 ratings, 943 users, 1,682 films (1998)
* ``ml-1m``          1,000,209 ratings, 6,040 users, 3,706 films (2003)
* ``ml-latest-small`` 100,836 ratings, 610 users, 9,742 films, with tags (2018)
* ``ml-25m``         25,000,095 ratings, 162,541 users, 59,047 films, with tags (2019)

A small synthetic dataset with a planted low-rank structure is also provided so
that tests and CI can run without a network connection.
"""

from __future__ import annotations

import io
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

GROUPLENS_URL = "https://files.grouplens.org/datasets/movielens/{name}.zip"
DATASETS = ("ml-100k", "ml-1m", "ml-latest-small", "ml-25m")

ML100K_GENRES = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def default_data_dir() -> Path:
    """Where datasets are cached (override with ``MOVIEREC_DATA``)."""
    return Path(os.environ.get("MOVIEREC_DATA", Path.home() / ".movierec" / "data"))


# --------------------------------------------------------------------------- #
# Interaction container
# --------------------------------------------------------------------------- #
@dataclass
class Interactions:
    """Explicit ratings stored as parallel index arrays.

    ``users`` and ``items`` are contiguous integer indices in ``[0, n_users)`` and
    ``[0, n_items)``. Models only ever see this object, never raw MovieLens ids.
    """

    users: np.ndarray
    items: np.ndarray
    ratings: np.ndarray
    n_users: int
    n_items: int
    timestamps: np.ndarray | None = None
    _csr: sp.csr_matrix | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.users = np.asarray(self.users, dtype=np.int64)
        self.items = np.asarray(self.items, dtype=np.int64)
        self.ratings = np.asarray(self.ratings, dtype=np.float64)
        if not (len(self.users) == len(self.items) == len(self.ratings)):
            raise ValueError("users, items and ratings must have the same length")

    def __len__(self) -> int:
        return len(self.ratings)

    @property
    def csr(self) -> sp.csr_matrix:
        """User x item rating matrix (zeros are missing)."""
        if self._csr is None:
            m = sp.csr_matrix((self.ratings, (self.users, self.items)), shape=(self.n_users, self.n_items))
            m.sum_duplicates()
            self._csr = m
        return self._csr

    @property
    def global_mean(self) -> float:
        return float(self.ratings.mean()) if len(self) else 0.0

    def user_items(self, u: int) -> tuple[np.ndarray, np.ndarray]:
        """Item indices and ratings of user ``u``."""
        row = self.csr.getrow(u)
        return row.indices, row.data

    def subset(self, mask: np.ndarray) -> Interactions:
        ts = self.timestamps[mask] if self.timestamps is not None else None
        return Interactions(
            self.users[mask], self.items[mask], self.ratings[mask], self.n_users, self.n_items, ts
        )

    def density(self) -> float:
        return len(self) / float(self.n_users * self.n_items)


@dataclass
class MovieLens:
    """A MovieLens dataset with raw-id to index mappings and film metadata."""

    name: str
    ratings: pd.DataFrame  # columns: user_id, item_id, rating, timestamp
    movies: pd.DataFrame  # columns: item_id, title, year, genres (list[str]); index = item index
    tags: pd.DataFrame | None = None  # columns: item_id, tag
    user_ids: pd.Index = field(default_factory=lambda: pd.Index([]))
    item_ids: pd.Index = field(default_factory=lambda: pd.Index([]))
    rating_scale: tuple[float, float] = (1.0, 5.0)

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def interactions(self) -> Interactions:
        u = self.user_ids.get_indexer(self.ratings["user_id"])
        i = self.item_ids.get_indexer(self.ratings["item_id"])
        return Interactions(
            u,
            i,
            self.ratings["rating"].to_numpy(),
            self.n_users,
            self.n_items,
            self.ratings["timestamp"].to_numpy(),
        )

    def title(self, item_idx: int) -> str:
        return str(self.movies.iloc[item_idx]["title"])

    def search(self, query: str, limit: int = 20) -> pd.DataFrame:
        q = query.strip().lower()
        m = self.movies[self.movies["title"].str.lower().str.contains(q, regex=False)]
        return m.head(limit)

    def summary(self) -> dict:
        return {
            "dataset": self.name,
            "ratings": len(self.ratings),
            "users": self.n_users,
            "films": self.n_items,
            "density": len(self.ratings) / (self.n_users * self.n_items),
            "mean rating": float(self.ratings["rating"].mean()),
        }


# --------------------------------------------------------------------------- #
# Download and parsing
# --------------------------------------------------------------------------- #
def download(name: str, data_dir: Path | None = None) -> Path:
    """Download and unzip a MovieLens dataset if it is not cached. Returns its folder."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    data_dir = Path(data_dir or default_data_dir())
    target = data_dir / name
    if target.exists() and any(target.iterdir()):
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    url = GROUPLENS_URL.format(name=name)
    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 (fixed https URL)
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for member in zf.namelist():
            # guard against path traversal in the archive
            dest = (data_dir / member).resolve()
            if not str(dest).startswith(str(data_dir.resolve())):
                raise RuntimeError(f"unsafe path in archive: {member}")
        zf.extractall(data_dir)
    return target


def _split_title(title: str) -> tuple[str, float]:
    m = _YEAR_RE.search(title)
    return (title, float(m.group(1))) if m else (title, np.nan)


def parse_ml100k(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, None]:
    ratings = pd.read_csv(folder / "u.data", sep="\t", names=["user_id", "item_id", "rating", "timestamp"])
    cols = ["item_id", "title", "release", "video", "url", *ML100K_GENRES]
    raw = pd.read_csv(folder / "u.item", sep="|", names=cols, encoding="latin-1")
    genres = raw[ML100K_GENRES].to_numpy().astype(bool)
    movies = pd.DataFrame(
        {
            "item_id": raw["item_id"],
            "title": raw["title"].fillna("Unknown"),
            "genres": [[g for g, on in zip(ML100K_GENRES, row) if on and g != "unknown"] for row in genres],
        }
    )
    movies["year"] = [_split_title(t)[1] for t in movies["title"]]
    return ratings, movies, None


def parse_ml1m(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, None]:
    ratings = pd.read_csv(
        folder / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    raw = pd.read_csv(
        folder / "movies.dat",
        sep="::",
        engine="python",
        names=["item_id", "title", "genres"],
        encoding="latin-1",
    )
    movies = pd.DataFrame(
        {"item_id": raw["item_id"], "title": raw["title"], "genres": raw["genres"].str.split("|")}
    )
    movies["year"] = [_split_title(t)[1] for t in movies["title"]]
    return ratings, movies, None


def parse_csv_format(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """ml-latest-small, ml-25m and other CSV releases."""
    ratings = pd.read_csv(folder / "ratings.csv").rename(columns={"userId": "user_id", "movieId": "item_id"})
    raw = pd.read_csv(folder / "movies.csv").rename(columns={"movieId": "item_id"})
    genres = raw["genres"].fillna("").map(lambda s: [] if s in ("", "(no genres listed)") else s.split("|"))
    movies = pd.DataFrame({"item_id": raw["item_id"], "title": raw["title"], "genres": genres})
    movies["year"] = [_split_title(str(t))[1] for t in movies["title"]]
    tags = None
    if (folder / "tags.csv").exists():
        tags = pd.read_csv(folder / "tags.csv").rename(columns={"movieId": "item_id"})[["item_id", "tag"]]
        tags["tag"] = tags["tag"].astype(str).str.lower().str.strip()
    return ratings, movies, tags


PARSERS = {
    "ml-100k": parse_ml100k,
    "ml-1m": parse_ml1m,
    "ml-latest-small": parse_csv_format,
    "ml-25m": parse_csv_format,
}


def build_dataset(
    name: str,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    tags: pd.DataFrame | None = None,
    min_item_ratings: int = 1,
    min_user_ratings: int = 1,
) -> MovieLens:
    """Filter sparse users/items and build contiguous index mappings."""
    ratings = ratings[["user_id", "item_id", "rating", "timestamp"]].copy()
    ratings = ratings[ratings["item_id"].isin(movies["item_id"])]
    # iterate the k-core filter until stable (usually one or two passes)
    for _ in range(10):
        before = len(ratings)
        ic = ratings["item_id"].value_counts()
        ratings = ratings[ratings["item_id"].isin(ic[ic >= min_item_ratings].index)]
        uc = ratings["user_id"].value_counts()
        ratings = ratings[ratings["user_id"].isin(uc[uc >= min_user_ratings].index)]
        if len(ratings) == before:
            break
    user_ids = pd.Index(np.sort(ratings["user_id"].unique()), name="user_id")
    item_ids = pd.Index(np.sort(ratings["item_id"].unique()), name="item_id")
    movies = movies.set_index("item_id").loc[item_ids].reset_index()
    if tags is not None:
        tags = tags[tags["item_id"].isin(item_ids)].reset_index(drop=True)
    lo, hi = float(ratings["rating"].min()), float(ratings["rating"].max())
    return MovieLens(name, ratings.reset_index(drop=True), movies, tags, user_ids, item_ids, (lo, hi))


def load_movielens(
    name: str = "ml-100k",
    data_dir: str | Path | None = None,
    min_item_ratings: int = 1,
    min_user_ratings: int = 1,
) -> MovieLens:
    """Load a MovieLens dataset, downloading it from GroupLens if needed.

    If ``data_dir`` already contains the unzipped folder (for example
    ``data/ml-100k/u.data``) nothing is downloaded.
    """
    if name == "synthetic":
        return synthetic_movielens()
    folder = download(name, Path(data_dir) if data_dir else None)
    ratings, movies, tags = PARSERS[name](folder)
    return build_dataset(name, ratings, movies, tags, min_item_ratings, min_user_ratings)


# --------------------------------------------------------------------------- #
# Synthetic data (offline tests and CI)
# --------------------------------------------------------------------------- #
SYNTH_GENRES = ["Action", "Comedy", "Drama", "Romance", "Sci-Fi", "Thriller", "Animation", "Horror"]


def synthetic_movielens(
    n_users: int = 300,
    n_items: int = 400,
    n_factors: int = 6,
    density: float = 0.08,
    seed: int = 0,
) -> MovieLens:
    """A MovieLens-shaped dataset generated from a planted low-rank model.

    Genres drive the latent factors, so content-based and collaborative models
    both have real signal, and item popularity follows a long tail like the real
    data. Ratings are integers on a 1 to 5 scale.
    """
    rng = np.random.default_rng(seed)
    n_genres = len(SYNTH_GENRES)
    genre_mat = (rng.random((n_items, n_genres)) < 0.22).astype(float)
    genre_mat[genre_mat.sum(1) == 0, rng.integers(0, n_genres)] = 1.0
    proj = rng.normal(0, 1, (n_genres, n_factors))
    q = genre_mat @ proj / np.sqrt(genre_mat.sum(1, keepdims=True)) + 0.5 * rng.normal(
        size=(n_items, n_factors)
    )
    p = rng.normal(0, 1, (n_users, n_factors))
    b_u = rng.normal(0, 0.35, n_users)
    b_i = rng.normal(0, 0.45, n_items)

    pop = rng.zipf(1.6, n_items).astype(float)
    pop = np.minimum(pop, np.percentile(pop, 99))
    item_p = pop / pop.sum()
    activity = rng.lognormal(0, 0.7, n_users)
    n_per_user = np.clip((activity / activity.mean() * density * n_items).astype(int), 8, n_items // 2)

    rows = []
    for u in range(n_users):
        # users pick films they expect to like: popularity x affinity
        affinity = np.exp(0.6 * (q @ p[u]) / np.sqrt(n_factors))
        w = item_p * affinity
        items = rng.choice(n_items, size=n_per_user[u], replace=False, p=w / w.sum())
        raw = 3.6 + b_u[u] + b_i[items] + (q[items] @ p[u]) / np.sqrt(n_factors) * 1.1
        raw += rng.normal(0, 0.55, len(items))
        r = np.clip(np.rint(raw), 1, 5)
        ts = 880_000_000 + np.sort(rng.integers(0, 10_000_000, len(items)))
        rows.append(np.column_stack([np.full(len(items), u + 1), items + 1, r, ts]))
    arr = np.vstack(rows)
    ratings = pd.DataFrame(arr, columns=["user_id", "item_id", "rating", "timestamp"]).astype(
        {"user_id": int, "item_id": int, "rating": float, "timestamp": int}
    )
    years = rng.integers(1950, 2000, n_items)
    movies = pd.DataFrame(
        {
            "item_id": np.arange(1, n_items + 1),
            "title": [f"Synthetic Film {i + 1} ({years[i]})" for i in range(n_items)],
            "genres": [[g for g, on in zip(SYNTH_GENRES, row) if on] for row in genre_mat],
            "year": years.astype(float),
        }
    )
    return build_dataset("synthetic", ratings, movies)


def write_ml100k_format(ds: MovieLens, folder: Path) -> Path:
    """Write a dataset in the ML-100K file layout (used by tests of the parser)."""
    folder.mkdir(parents=True, exist_ok=True)
    ds.ratings[["user_id", "item_id", "rating", "timestamp"]].astype(int).to_csv(
        folder / "u.data", sep="\t", header=False, index=False
    )
    lines = []
    for _, m in ds.movies.iterrows():
        flags = ["1" if g in m["genres"] else "0" for g in ML100K_GENRES]
        lines.append("|".join([str(m["item_id"]), m["title"], "01-Jan-1995", "", "http://x", *flags]))
    (folder / "u.item").write_text("\n".join(lines) + "\n", encoding="latin-1")
    return folder
