import numpy as np
import pandas as pd

from movierec.data import (
    Interactions,
    build_dataset,
    load_movielens,
    parse_csv_format,
    parse_ml1m,
    parse_ml100k,
    synthetic_movielens,
    write_ml100k_format,
)


def test_synthetic_shape_and_scale(ds):
    s = ds.summary()
    assert s["users"] == 200 and s["films"] <= 250
    assert ds.ratings["rating"].between(1, 5).all()
    assert set(ds.ratings["rating"].unique()) <= {1.0, 2.0, 3.0, 4.0, 5.0}
    assert ds.rating_scale == (1.0, 5.0)


def test_synthetic_is_deterministic():
    a = synthetic_movielens(n_users=50, n_items=60, seed=3)
    b = synthetic_movielens(n_users=50, n_items=60, seed=3)
    pd.testing.assert_frame_equal(a.ratings, b.ratings)


def test_interactions_indices_are_contiguous(ds):
    x = ds.interactions()
    assert x.users.min() == 0 and x.users.max() == ds.n_users - 1
    assert x.items.min() == 0 and x.items.max() == ds.n_items - 1
    assert x.csr.shape == (ds.n_users, ds.n_items)
    assert x.csr.nnz == len(x)
    items, ratings = x.user_items(0)
    assert len(items) == len(ratings) > 0


def test_subset_keeps_shape(ds):
    x = ds.interactions()
    sub = x.subset(np.arange(len(x)) % 2 == 0)
    assert sub.n_users == x.n_users and sub.n_items == x.n_items
    assert len(sub) == (len(x) + 1) // 2


def test_min_ratings_filter():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3],
            "item_id": [10, 11, 12, 10, 11, 12],
            "rating": [5, 4, 3, 2, 1, 5],
            "timestamp": range(6),
        }
    )
    movies = pd.DataFrame(
        {
            "item_id": [10, 11, 12],
            "title": ["A (1990)", "B (1991)", "C"],
            "genres": [["Drama"], ["Comedy"], []],
            "year": [1990.0, 1991.0, np.nan],
        }
    )
    ds = build_dataset("t", ratings, movies, min_item_ratings=2, min_user_ratings=2)
    # user 3 has one rating; dropping them leaves film 12 with one rating, so the core shrinks again
    assert ds.n_users == 2 and ds.n_items == 2
    assert list(ds.movies["item_id"]) == list(ds.item_ids)


def test_ml100k_round_trip(tmp_path, ds):
    folder = write_ml100k_format(ds, tmp_path / "ml-100k")
    ratings, movies, tags = parse_ml100k(folder)
    assert tags is None
    assert len(ratings) == len(ds.ratings)
    parsed = movies.set_index("item_id").loc[ds.movies["item_id"], "genres"].map(sorted).tolist()
    assert parsed == ds.movies["genres"].map(sorted).tolist()
    # load_movielens reuses an existing folder instead of downloading
    again = load_movielens("ml-100k", tmp_path)
    assert again.n_users == ds.n_users


def test_ml1m_parser(tmp_path):
    f = tmp_path / "ml-1m"
    f.mkdir()
    (f / "ratings.dat").write_text("1::1::5::978300760\n1::2::3::978302109\n2::1::4::978301968\n")
    (f / "movies.dat").write_text(
        "1::Toy Story (1995)::Animation|Children's|Comedy\n2::Jumanji (1995)::Adventure\n", encoding="latin-1"
    )
    ratings, movies, _ = parse_ml1m(f)
    assert len(ratings) == 3
    assert movies.loc[0, "genres"] == ["Animation", "Children's", "Comedy"]
    assert movies.loc[1, "year"] == 1995


def test_csv_parser_with_tags(tmp_path):
    f = tmp_path / "ml-latest-small"
    f.mkdir()
    (f / "ratings.csv").write_text("userId,movieId,rating,timestamp\n1,1,4.5,1\n1,2,3.0,2\n2,2,5.0,3\n")
    (f / "movies.csv").write_text(
        'movieId,title,genres\n1,"Heat (1995)",Action|Crime\n2,"Odd Film",(no genres listed)\n'
    )
    (f / "tags.csv").write_text("userId,movieId,tag,timestamp\n1,1,Heist,1\n2,1, De Niro ,2\n")
    ratings, movies, tags = parse_csv_format(f)
    assert ratings["rating"].tolist() == [4.5, 3.0, 5.0]
    assert movies.loc[1, "genres"] == []
    assert sorted(tags["tag"]) == ["de niro", "heist"]


def test_search_is_case_insensitive(ds):
    title = ds.movies.iloc[5]["title"]
    hits = ds.search(title.upper()[:18])
    assert len(hits) >= 1


def test_interactions_validates_lengths():
    import pytest

    with pytest.raises(ValueError):
        Interactions(np.array([0, 1]), np.array([0]), np.array([1.0]), 2, 2)
