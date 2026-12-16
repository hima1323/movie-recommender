import numpy as np

from movierec import temporal_split


def _pairs(x):
    return set(zip(x.users.tolist(), x.items.tolist()))


def test_random_split_is_disjoint_and_complete(ds, split):
    train, test = split
    full = ds.interactions()
    assert len(train) + len(test) == len(full)
    assert not (_pairs(train) & _pairs(test))
    frac = len(test) / len(full)
    assert 0.17 < frac < 0.23


def test_every_test_user_has_training_history(split):
    train, test = split
    assert set(np.unique(test.users)) <= set(np.unique(train.users))


def test_temporal_split_holds_out_the_latest(ds):
    train, test = temporal_split(ds.interactions(), n_test=5, min_train=3)
    for u in np.unique(test.users)[:50]:
        assert train.timestamps[train.users == u].max() <= test.timestamps[test.users == u].min()
    counts = np.bincount(test.users)
    assert counts.max() <= 5
