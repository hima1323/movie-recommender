# movierec: comparing film recommenders on MovieLens

[![CI](https://github.com/hima1323/movie-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/hima1323/movie-recommender/actions/workflows/ci.yml)
[![Benchmark](https://github.com/hima1323/movie-recommender/actions/workflows/benchmark.yml/badge.svg)](https://github.com/hima1323/movie-recommender/actions/workflows/benchmark.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/licence-MIT-green)

A small, readable library that implements twelve recommender models from scratch
in NumPy/SciPy (plus one in PyTorch), evaluates them under one honest protocol on
the MovieLens datasets, and serves them in a Streamlit app where you pick films
you like and get recommendations with explanations.

> Results tables and plots are produced by the `Benchmark` workflow on real
> MovieLens data; see [Results](#results).

## Models

| Key | Model | Family | Notes |
|---|---|---|---|
| `popularity` | Damped mean / popularity | Baseline | ranks by number of positive ratings |
| `bias` | Global + user + item biases | Baseline | ALS-fitted, regularised |
| `user_knn` | User-based kNN | Neighbourhood CF | shrunk cosine on baseline residuals |
| `item_knn` | Item-based kNN | Neighbourhood CF | Sarwar et al. (2001), top-k pruned |
| `svd` | Funk SVD (biased MF) | Matrix factorisation | mini-batch SGD, Koren et al. (2009) |
| `als` | Explicit ALS with biases | Matrix factorisation | weighted-λ regularisation |
| `puresvd` | PureSVD | Matrix factorisation | truncated SVD of the rating matrix, Cremonesi et al. (2010) |
| `bpr` | BPR-MF | Matrix factorisation | pairwise ranking loss, Rendle et al. (2009) |
| `ials` | Implicit ALS | Matrix factorisation | confidence-weighted, Hu, Koren and Volinsky (2008) |
| `ease` | EASE | Linear autoencoder | closed form, Steck (2019) |
| `content` | Content kNN | Content-based | TF-IDF over genres, decade and user tags |
| `neumf` | Neural matrix factorisation | Neural | GMF + MLP, He et al. (2017), PyTorch |
| `Hybrid` | z-score blend of any models | Hybrid | per-user standardisation |

Every model supports **fold-in** (scoring a brand-new user from a handful of
ratings without retraining) and **explanations** ("because you liked X"), which
is what the app uses.

## Evaluation protocol

- **Splits:** per-user random 80/20 (default) or temporal leave-last-10-out.
- **Rating accuracy:** RMSE and MAE on held-out ratings (explicit models only).
- **Top-N ranking:** each user's held-out films rated 4 or 5 are the relevant
  set; models rank the *whole catalogue* minus films already seen in training
  (no sampled negatives, which inflate scores; see Krichene and Rendle, 2020).
- **Metrics:** Precision, Recall, NDCG, MAP, MRR and hit rate at k, plus
  catalogue coverage and novelty (mean self-information of recommended films).

## Quick start

```bash
git clone https://github.com/hima1323/movie-recommender.git
cd movie-recommender
pip install -e ".[dev]"          # add ,neural for NeuMF and ,app for the app
pytest                           # runs on a synthetic MovieLens-shaped dataset

# downloads MovieLens 100K from GroupLens on first use (cached in ~/.movierec/data)
python -m movierec benchmark --dataset ml-100k
python -m movierec recommend --dataset ml-100k --user 196 --model ease
python -m movierec similar "Toy Story" --dataset ml-100k
```

## Heavier runs (GPU laptop)

The larger datasets are best run locally. NeuMF uses CUDA automatically when
PyTorch can see a GPU.

```bash
pip install -e ".[neural]"       # install the CUDA build of torch from pytorch.org first
python -m movierec benchmark --dataset ml-1m --out results/ml-1m
python -m movierec benchmark --dataset ml-1m --split temporal --out results/ml-1m-temporal
# MovieLens 25M: keep films with at least 20 ratings so EASE's item-item matrix fits in memory
python -m movierec benchmark --dataset ml-25m --min-item-ratings 20 --models popularity,item_knn,als,ials,ease,neumf --out results/ml-25m
```

## Results

_Filled in from the Benchmark workflow._

## Project layout

```
movierec/
  data.py         downloading, parsing, k-core filtering, synthetic data
  split.py        random and temporal splits
  metrics.py      accuracy and ranking metrics
  evaluation.py   full-catalogue evaluation and benchmark runner
  plots.py        figures for the README
  models/         baselines, kNN, MF family, EASE, content, NeuMF, hybrid
app/              Streamlit app
tests/            pytest suite (runs offline)
```

## References

- Sarwar et al. (2001). Item-based collaborative filtering recommendation algorithms. WWW.
- Hu, Koren and Volinsky (2008). Collaborative filtering for implicit feedback datasets. ICDM.
- Koren, Bell and Volinsky (2009). Matrix factorization techniques for recommender systems. IEEE Computer.
- Rendle et al. (2009). BPR: Bayesian personalised ranking from implicit feedback. UAI.
- Cremonesi, Koren and Turrin (2010). Performance of recommender algorithms on top-N recommendation tasks. RecSys.
- He et al. (2017). Neural collaborative filtering. WWW.
- Steck (2019). Embarrassingly shallow autoencoders for sparse data. WWW.
- Krichene and Rendle (2020). On sampled metrics for item recommendation. KDD.
- Harper and Konstan (2015). The MovieLens datasets: history and context. ACM TiiS.

## Licence

MIT. MovieLens data is © GroupLens Research and is downloaded at run time under
its own licence; it is not redistributed in this repository.
