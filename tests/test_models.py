import numpy as np
import pytest

from movierec.evaluation import evaluate
from movierec.metrics import rmse
from movierec.models import (
    ALS,
    BPR,
    EASE,
    TORCH_AVAILABLE,
    BiasBaseline,
    ContentKNN,
    FunkSVD,
    Hybrid,
    ImplicitALS,
    ItemKNN,
    NeuMF,
    Popularity,
    PureSVD,
    UserKNN,
    item_features,
    top_k,
)

FAST = {
    "popularity": lambda ds: Popularity(),
    "bias": lambda ds: BiasBaseline(),
    "user_knn": lambda ds: UserKNN(k=20),
    "item_knn": lambda ds: ItemKNN(k=20),
    "svd": lambda ds: FunkSVD(n_factors=16, n_epochs=8),
    "als": lambda ds: ALS(n_factors=8, n_iter=5),
    "ials": lambda ds: ImplicitALS(n_factors=16, n_iter=5),
    "puresvd": lambda ds: PureSVD(n_factors=12),
    "bpr": lambda ds: BPR(n_factors=16, n_epochs=8),
    "ease": lambda ds: EASE(reg=50),
    "content": lambda ds: ContentKNN.from_dataset(ds),
}


@pytest.fixture(scope="module")
def fitted(ds, split):
    train, _ = split
    return {k: f(ds).fit(train) for k, f in FAST.items()}


@pytest.mark.parametrize("key", list(FAST))
def test_scores_have_catalogue_shape(fitted, split, key):
    train, _ = split
    m = fitted[key]
    s = m.score_users(np.array([0, 3, 7]))
    assert s.shape == (3, train.n_items)
    assert np.isfinite(s).all()


@pytest.mark.parametrize("key", list(FAST))
def test_recommend_excludes_seen_and_is_sorted(fitted, split, key):
    train, _ = split
    m = fitted[key]
    seen = set(train.user_items(4)[0].tolist())
    recs = m.recommend(4, k=10)
    assert len(recs) == 10 and len(set(recs.tolist())) == 10
    assert not (set(recs.tolist()) & seen)
    s = m.score_users(np.array([4]))[0]
    assert np.all(np.diff(s[recs]) <= 1e-9)


@pytest.mark.parametrize("key", [k for k in FAST if k != "content"])
def test_rating_models_predict_in_scale(fitted, split, key):
    _, test = split
    m = fitted[key]
    if not m.supports_rating:
        with pytest.raises(NotImplementedError):
            m.predict(test.users[:5], test.items[:5])
        return
    p = m.predict(test.users, test.items)
    assert p.min() >= 1.0 and p.max() <= 5.0


def test_collaborative_models_beat_bias_baseline_on_rmse(fitted, split):
    _, test = split
    base = rmse(test.ratings, fitted["bias"].predict(test.users, test.items))
    mean = rmse(test.ratings, np.full(len(test), test.ratings.mean()))
    assert base < mean
    for key in ("item_knn", "user_knn", "als"):
        assert rmse(test.ratings, fitted[key].predict(test.users, test.items)) < base, key


def test_personalised_rankers_beat_random(fitted, split):
    train, test = split
    rng = np.random.default_rng(0)

    class Random(Popularity):
        name = "Random"

        def score_users(self, users):
            return rng.random((len(users), train.n_items))

    rand = evaluate(Random(), train, test, k=10)["ndcg@10"]
    for key in ("ease", "item_knn", "user_knn", "bpr", "popularity"):
        assert evaluate(fitted[key], train, test, k=10, fit=False)["ndcg@10"] > 2 * rand, key


def test_ease_has_zero_diagonal(fitted):
    assert np.allclose(np.diag(fitted["ease"].B_), 0)


def test_svd_training_error_decreases(fitted):
    h = fitted["svd"].history_
    assert h[-1] < h[0]


def test_als_training_error_decreases(fitted):
    h = fitted["als"].history_
    assert h[-1] <= h[0] + 1e-9


def test_knn_similarity_is_symmetric(fitted):
    s = fitted["item_knn"].sim_
    assert np.allclose(s, s.T, atol=1e-6)
    assert np.allclose(np.diag(s), 0)


@pytest.mark.parametrize("key", [k for k in FAST if k not in ("user_knn", "bpr")])
def test_fold_in_new_user(fitted, split, key):
    train, _ = split
    m = fitted[key]
    assert m.supports_fold_in
    items = np.array([1, 5, 9, 20])
    ratings = np.array([5.0, 4.0, 5.0, 2.0])
    s = m.fold_in(items, ratings)
    assert s.shape == (train.n_items,)
    assert np.isfinite(s).all()


def test_fold_in_matches_training_for_item_knn(fitted, split):
    train, _ = split
    m = fitted["item_knn"]
    items, ratings = train.user_items(2)
    np.testing.assert_allclose(
        m.fold_in(items, ratings), m.score_users(np.array([2]))[0], rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("key", ["item_knn", "ease", "als", "content", "ials", "puresvd"])
def test_explanations_point_at_rated_films(fitted, key):
    m = fitted[key]
    items = np.array([1, 5, 9, 20, 33])
    ratings = np.array([5.0, 4.0, 5.0, 3.0, 4.0])
    scores = m.fold_in(items, ratings).astype(float)
    scores[items] = -np.inf
    target = int(np.argmax(scores))
    out = m.explain(items, ratings, target, n=3)
    assert len(out) <= 3
    for item, weight in out:
        assert item in items and weight > 0


def test_hybrid_blends_and_folds_in(fitted, split):
    train, test = split
    h = Hybrid([fitted["ease"], fitted["content"]], [0.8, 0.2]).fit(train)
    s = h.score_users(np.array([0, 1]))
    assert s.shape == (2, train.n_items)
    assert h.fold_in(np.array([1, 2]), np.array([5.0, 4.0])).shape == (train.n_items,)
    with pytest.raises(ValueError):
        Hybrid([fitted["ease"]], [1.0, 2.0])


def test_item_features_are_unit_norm(ds):
    f = item_features(ds.movies)
    norms = np.sqrt(np.asarray(f.multiply(f).sum(axis=1))).ravel()
    assert np.allclose(norms[norms > 0], 1.0)


def test_top_k_handles_infinities():
    s = np.array([0.1, -np.inf, 0.5, 0.3])
    assert top_k(s, 10).tolist() == [2, 3, 0]


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError):
        EASE().recommend(0)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_neumf_learns(ds, split):
    train, test = split
    m = NeuMF(gmf_dim=8, mlp_layers=(16, 8), n_epochs=4, device="cpu")
    row = evaluate(m, train, test, k=10)
    assert m.history_[-1] < m.history_[0]
    assert row["hit_rate@10"] > 0.2
