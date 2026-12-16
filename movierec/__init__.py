"""movierec: a comparative study of film recommenders on MovieLens."""

from .data import Interactions, MovieLens, load_movielens, synthetic_movielens
from .split import random_split, temporal_split

__version__ = "0.1.0"
__all__ = [
    "Interactions",
    "MovieLens",
    "load_movielens",
    "random_split",
    "synthetic_movielens",
    "temporal_split",
]
