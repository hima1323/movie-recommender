import numpy as np

from movierec.models.base import top_k
from movierec.rerank import intra_list_similarity, mmr


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(60, 5))
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    sim = f @ f.T
    scores = rng.normal(size=60)
    return scores, sim


def test_zero_variety_is_plain_ranking():
    scores, sim = _setup()
    assert np.array_equal(mmr(scores, sim, 10, variety=0.0), top_k(scores, 10))


def test_variety_lowers_similarity_and_keeps_unique_items():
    scores, sim = _setup()
    plain = top_k(scores, 10)
    varied = mmr(scores, sim, 10, variety=0.7)
    assert len(set(varied.tolist())) == 10
    assert intra_list_similarity(varied, sim) < intra_list_similarity(plain, sim)


def test_respects_excluded_items():
    scores, sim = _setup()
    scores[:30] = -np.inf
    assert (mmr(scores, sim, 10, variety=0.5) >= 30).all()
