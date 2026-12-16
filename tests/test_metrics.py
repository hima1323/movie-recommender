import math

import numpy as np
import pytest

from movierec import metrics as M


def test_rmse_and_mae():
    assert M.rmse([1, 2, 3], [1, 2, 3]) == 0
    assert M.rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))
    assert M.mae([0, 0], [3, -4]) == pytest.approx(3.5)


def test_precision_recall_hit_rate():
    rec = np.array([5, 1, 9, 2])
    rel = {1, 2, 7}
    assert M.precision_at_k(rec, rel, 2) == 0.5
    assert M.recall_at_k(rec, rel, 4) == pytest.approx(2 / 3)
    assert M.hit_rate_at_k(rec, rel, 1) == 0.0
    assert M.hit_rate_at_k(rec, rel, 2) == 1.0
    with pytest.raises(ValueError):
        M.precision_at_k(rec, rel, 0)


def test_ndcg_known_values():
    assert M.ndcg_at_k(np.array([1, 2, 3]), {1, 2, 3}, 3) == pytest.approx(1.0)
    # one hit at rank 2 of 3, two relevant: dcg = 1/log2(3); idcg = 1 + 1/log2(3)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert M.ndcg_at_k(np.array([9, 1, 8]), {1, 2}, 3) == pytest.approx(expected)
    assert M.ndcg_at_k(np.array([9, 8]), set(), 2) == 0.0


def test_map_and_mrr():
    rec = np.array([1, 9, 2])
    rel = {1, 2}
    assert M.average_precision_at_k(rec, rel, 3) == pytest.approx((1 + 2 / 3) / 2)
    assert M.mrr_at_k(np.array([9, 9, 2]), rel, 3) == pytest.approx(1 / 3)


def test_coverage_and_novelty():
    lists = [np.array([0, 1]), np.array([1, 2])]
    assert M.catalogue_coverage(lists, 10) == pytest.approx(0.3)
    pop = np.array([10, 5, 1])
    nov = M.novelty(lists, pop, 10)
    assert nov == pytest.approx(np.mean([0, 1, 1, np.log2(10)]))
