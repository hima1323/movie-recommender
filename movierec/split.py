"""Train/test splitting protocols."""

from __future__ import annotations

import numpy as np

from .data import Interactions


def random_split(
    data: Interactions, test_frac: float = 0.2, seed: int = 42, min_train: int = 1
) -> tuple[Interactions, Interactions]:
    """Per-user random hold-out.

    Each user's ratings are shuffled and ``test_frac`` of them go to the test set,
    while at least ``min_train`` stay in training, so every test user has history.
    """
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(data)), data.users))
    users_sorted = data.users[order]
    starts = np.r_[0, np.flatnonzero(np.diff(users_sorted)) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    test_mask = np.zeros(len(data), dtype=bool)
    for s, c in zip(starts, counts):
        n_test = int(round(c * test_frac))
        n_test = min(n_test, c - min_train)
        if n_test > 0:
            test_mask[order[s : s + n_test]] = True
    return data.subset(~test_mask), data.subset(test_mask)


def temporal_split(
    data: Interactions, n_test: int = 10, min_train: int = 5
) -> tuple[Interactions, Interactions]:
    """Leave-last-N-out: each user's ``n_test`` most recent ratings form the test set.

    This mimics deployment more closely than a random split because the model
    never sees a user's future when predicting it.
    """
    if data.timestamps is None:
        raise ValueError("temporal_split needs timestamps")
    order = np.lexsort((data.timestamps, data.users))
    users_sorted = data.users[order]
    starts = np.r_[0, np.flatnonzero(np.diff(users_sorted)) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    test_mask = np.zeros(len(data), dtype=bool)
    for s, c in zip(starts, counts):
        k = min(n_test, c - min_train)
        if k > 0:
            test_mask[order[s + c - k : s + c]] = True
    return data.subset(~test_mask), data.subset(test_mask)
