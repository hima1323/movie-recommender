# movierec: comparing film recommenders on MovieLens

[![CI](https://github.com/hima1323/movie-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/hima1323/movie-recommender/actions/workflows/ci.yml)
[![Benchmark](https://github.com/hima1323/movie-recommender/actions/workflows/benchmark.yml/badge.svg)](https://github.com/hima1323/movie-recommender/actions/workflows/benchmark.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/licence-MIT-green)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://marquee-movies.streamlit.app/)

A small, readable library that implements twelve recommender models from scratch
in NumPy/SciPy (plus one in PyTorch), evaluates them under one honest protocol on
the MovieLens datasets, and serves them in a Streamlit app where you pick films
you like and get recommendations with explanations.

**Try it live:** [marquee-movies.streamlit.app](https://marquee-movies.streamlit.app/)

**Headline:** on MovieLens 1M the closed-form EASE model gives the best top-10 lists
(NDCG@10 0.357, trained in about a second), while the models with the best rating error rank
worse than a popularity chart. [Full results](#results).

## Models

| Key | Model | Family | Notes |
|---|---|---|---|
| `popularity` | Damped mean / popularity | Baseline | ranks films by number of ratings |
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
python -m movierec tune --dataset ml-100k   # validation-split grid search
```

## The app: Marquee

Live at [marquee-movies.streamlit.app](https://marquee-movies.streamlit.app/), or run it locally with
`streamlit run app/streamlit_app.py`.

- **For you:** search for films you have seen and mark each *Loved it*, *Liked it* or *Not for me*.
  You are folded in as a new user (no retraining), and each recommendation says which of your
  films led to it ("Because you liked *Heat* and *Fargo*").
- **Tune the results:** switch between the blend (EASE + item-kNN + content), EASE, item-kNN, ALS,
  content-based or popularity; filter by genre and year; and use the *Variety* slider, which
  re-ranks with maximal marginal relevance so you do not get five sequels in a row.
- **Films like this:** neighbours from rating patterns beside neighbours from genres and tags.
- **How the models compare:** the benchmark table and figures from this README.

The app uses MovieLens `ml-latest-small` (films with at least 10 ratings), downloaded on first run.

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

All numbers come from the [`Benchmark` workflow](.github/workflows/benchmark.yml), which
downloads the data from GroupLens, runs every model on a GitHub-hosted CPU runner and commits
the output to [`results/`](results). Ranking metrics use the full catalogue, k = 10, and count a
held-out film as relevant when it was rated 4 or 5. Seed 42 for the split.

### What the numbers say

1. **EASE is the strongest ranker**, with NDCG@10 of 0.357 on both MovieLens 100K and 1M, and it
   trains in 1.3 seconds on 1M ratings. A single closed-form solve beats every iterative model here.
2. **Lower RMSE does not mean better recommendations.** On ML-1M, ALS and Funk SVD predict ratings
   almost as well as item-kNN (RMSE 0.852 and 0.856 against 0.848), yet their top-10 lists are worse
   than simply recommending the most popular films (NDCG 0.055 and 0.082 against 0.173). They learn
   only from the ratings people chose to give, so an obscure film with three five-star ratings looks
   like a safe bet. Models that also learn from what people *did not* watch (PureSVD, iALS, EASE)
   rank far better. This is the Cremonesi et al. (2010) result, reproduced.
3. **Tuning matters as much as the model.** A small grid search on a validation split (carved out of
   the training data, so the test set stays untouched) lifts iALS from 0.273 to 0.342 and PureSVD
   from 0.312 to 0.362 on ML-100K, enough to overtake EASE there.
4. **The neural model does not win.** NeuMF reaches 0.299 on ML-1M, behind EASE, PureSVD and iALS,
   in line with Dacrema et al. (2019) and Rendle et al. (2020).
5. **Predicting the future is much harder.** With a temporal split (each user's last 10 ratings held
   out) every score falls by roughly three quarters on ML-1M. PureSVD and EASE still lead.
6. **Accuracy and variety pull apart.** Content-based filtering recommends 81% of the ML-1M catalogue
   to someone but has the lowest NDCG; popularity reaches 2%. EASE and iALS sit at a sensible middle.

### NDCG@10 across datasets and splits

| Model | 100K random | 100K random, tuned | 100K temporal | 1M random | 1M temporal |
|---|---:|---:|---:|---:|---:|
| EASE | **0.357** | 0.358 | **0.153** | **0.357** | 0.079 |
| PureSVD | 0.312 | **0.362** | 0.147 | 0.339 | **0.081** |
| iALS | 0.273 | 0.342 | 0.126 | 0.313 | 0.072 |
| NeuMF | 0.262 | – | – | 0.299 | – |
| User-kNN | 0.310 | 0.316 | 0.142 | 0.284 | 0.075 |
| Item-kNN | 0.278 | 0.278 | 0.134 | 0.284 | 0.071 |
| BPR-MF | 0.246 | 0.284 | 0.117 | 0.255 | 0.064 |
| Popularity | 0.178 | 0.178 | 0.085 | 0.173 | 0.046 |
| SVD (SGD) | 0.089 | 0.088 | 0.038 | 0.082 | 0.025 |
| ALS | 0.065 | 0.079 | 0.030 | 0.055 | 0.015 |
| Bias baseline | 0.091 | 0.091 | 0.034 | 0.054 | 0.016 |
| Content-based | 0.055 | 0.054 | 0.025 | 0.051 | 0.015 |

NeuMF is left out of the tuned and temporal runs to keep the CPU workflow short.

### MovieLens 1M (random 80/20 split)

| Model | RMSE | MAE | P@10 | R@10 | NDCG@10 | MAP@10 | HR@10 | Coverage | Novelty | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 0.9777 | 0.7815 | 0.148 | 0.088 | 0.173 | 0.094 | 0.608 | 0.019 | 1.5 | 0.0 |
| Bias baseline | 0.9069 | 0.7179 | 0.049 | 0.028 | 0.054 | 0.022 | 0.319 | 0.011 | 3.5 | 0.1 |
| User-kNN | 0.8664 | 0.6778 | 0.228 | 0.163 | 0.284 | 0.171 | 0.791 | 0.149 | 1.9 | 2.2 |
| Item-kNN | **0.8478** | **0.6628** | 0.234 | 0.154 | 0.284 | 0.170 | 0.788 | 0.233 | 2.4 | 0.9 |
| SVD (SGD) | 0.8557 | 0.6708 | 0.074 | 0.042 | 0.082 | 0.036 | 0.413 | 0.230 | 4.1 | 34.4 |
| ALS | 0.8520 | 0.6716 | 0.055 | 0.033 | 0.055 | 0.021 | 0.345 | 0.308 | 6.1 | 6.0 |
| PureSVD | – | – | 0.277 | 0.199 | 0.339 | 0.211 | 0.854 | 0.195 | 2.5 | 0.2 |
| BPR-MF | – | – | 0.214 | 0.158 | 0.255 | 0.142 | 0.802 | 0.528 | 2.9 | 40.6 |
| iALS | – | – | 0.252 | 0.205 | 0.313 | 0.181 | 0.873 | 0.397 | 2.7 | 7.8 |
| EASE | – | – | **0.287** | **0.218** | **0.357** | **0.223** | **0.878** | 0.307 | 2.4 | 1.3 |
| Content-based | 0.8892 | 0.6998 | 0.044 | 0.029 | 0.051 | 0.021 | 0.306 | **0.813** | 5.7 | 0.2 |
| NeuMF | – | – | 0.248 | 0.179 | 0.299 | 0.177 | 0.830 | 0.434 | 2.7 | 89.8 |

<p align="center">
  <img src="docs/img/ml-1m/ndcg.png" width="49%" alt="NDCG at 10 for every model on MovieLens 1M, EASE highest">
  <img src="docs/img/ml-1m/rmse_vs_ndcg.png" width="49%" alt="RMSE against NDCG at 10 on MovieLens 1M: ALS and SVD have low RMSE but low NDCG">
</p>
<p align="center">
  <img src="docs/img/ml-1m/accuracy_vs_coverage.png" width="49%" alt="NDCG against catalogue coverage on MovieLens 1M">
  <img src="docs/img/ml-1m/ndcg_curves.png" width="49%" alt="NDCG at k from 1 to 50 for the four best models on MovieLens 1M">
</p>

### MovieLens 100K (random 80/20 split)

| Model | RMSE | MAE | P@10 | R@10 | NDCG@10 | MAP@10 | HR@10 | Coverage | Novelty | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 1.0224 | 0.8178 | 0.134 | 0.138 | 0.178 | 0.092 | 0.674 | 0.029 | 1.4 | 0.0 |
| Bias baseline | 0.9442 | 0.7485 | 0.085 | 0.060 | 0.091 | 0.040 | 0.435 | 0.021 | 2.5 | 0.0 |
| User-kNN | 0.9236 | 0.7215 | 0.220 | 0.239 | 0.310 | 0.191 | 0.817 | 0.137 | 1.9 | 0.1 |
| Item-kNN | **0.9073** | **0.7102** | 0.206 | 0.210 | 0.278 | 0.165 | 0.774 | 0.193 | 2.2 | 0.1 |
| SVD (SGD) | 0.9253 | 0.7275 | 0.075 | 0.057 | 0.089 | 0.041 | 0.406 | 0.177 | 2.9 | 3.5 |
| ALS | 0.9213 | 0.7246 | 0.055 | 0.045 | 0.065 | 0.027 | 0.355 | 0.313 | 4.3 | 1.2 |
| PureSVD | – | – | 0.223 | 0.257 | 0.312 | 0.186 | 0.835 | 0.278 | 2.4 | 0.0 |
| BPR-MF | – | – | 0.182 | 0.220 | 0.246 | 0.133 | 0.803 | 0.392 | 2.4 | 4.2 |
| iALS | – | – | 0.192 | 0.242 | 0.273 | 0.153 | 0.824 | 0.383 | 2.5 | 1.6 |
| EASE | – | – | **0.263** | **0.286** | **0.357** | **0.222** | **0.871** | 0.204 | 2.0 | 0.2 |
| Content-based | 0.9298 | 0.7321 | 0.043 | 0.037 | 0.055 | 0.023 | 0.306 | **0.599** | 5.3 | 0.0 |
| NeuMF | – | – | 0.196 | 0.226 | 0.262 | 0.146 | 0.796 | 0.473 | 2.6 | 7.6 |

Tuned hyperparameters are in [`results/ml-100k-tuned/tuning.json`](results/ml-100k-tuned/tuning.json),
with every trial. To rerun: `python -m movierec tune --dataset ml-100k` then
`python -m movierec benchmark --dataset ml-100k --params results/ml-100k-tuned/tuning.json`.

More detail on each model, with the maths, is in [docs/methods.md](docs/methods.md).

## Project layout

```
movierec/
  data.py         downloading, parsing, k-core filtering, synthetic data
  split.py        random and temporal splits
  metrics.py      accuracy and ranking metrics
  evaluation.py   full-catalogue evaluation and benchmark runner
  plots.py        figures for the README
  tuning.py       grid search on a validation split
  rerank.py       maximal marginal relevance for variety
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
- Dacrema, Cremonesi and Jannach (2019). Are we really making much progress? A worrying analysis of recent neural recommendation approaches. RecSys.
- Rendle, Krichene, Zhang and Anderson (2020). Neural collaborative filtering vs. matrix factorization revisited. RecSys.
- Carbonell and Goldstein (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. SIGIR.
- Harper and Konstan (2015). The MovieLens datasets: history and context. ACM TiiS.

## Licence

MIT. MovieLens data is © GroupLens Research and is downloaded at run time under
its own licence; it is not redistributed in this repository.
