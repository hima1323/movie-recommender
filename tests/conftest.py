import pytest

from movierec import random_split, synthetic_movielens


@pytest.fixture(scope="session")
def ds():
    return synthetic_movielens(n_users=200, n_items=250, seed=1)


@pytest.fixture(scope="session")
def split(ds):
    return random_split(ds.interactions(), test_frac=0.2, seed=0)
