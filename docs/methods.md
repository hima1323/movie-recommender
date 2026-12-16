# How each model works

Notation: users *u*, films *i*, observed ratings *r<sub>ui</sub>*, the rating matrix **R**
(users × films), and the binary "has rated" matrix **X**. Code paths point into `movierec/models/`.

## Baselines (`baseline.py`)

- **Popularity** ranks films by the number of ratings of 4 or more; rating predictions use a
  damped mean, (Σ r + 5·μ) / (n + 5), so a film with two five-star ratings is not treated as the best film ever made.
- **Bias baseline** fits r̂<sub>ui</sub> = μ + b<sub>u</sub> + b<sub>i</sub> with separate ridge penalties
  for users and films, solved by a few sweeps of alternating least squares (Koren, 2010).

## Neighbourhood models (`knn.py`)

Both work on residuals r<sub>ui</sub> − (μ + b<sub>u</sub> + b<sub>i</sub>), so that a harsh critic and a
generous one can still be neighbours.

- **Item-kNN** computes a shrunk cosine similarity between films,
  s<sub>ij</sub> = cos(i, j) · n<sub>ij</sub> / (n<sub>ij</sub> + λ), where n<sub>ij</sub> is the number of users who rated
  both, keeps the top *k* neighbours per film, and predicts the baseline plus a similarity-weighted
  average of the user's residuals on those neighbours.
- **User-kNN** is the same idea across users.

## Matrix factorisation (`mf.py`)

- **Funk SVD** learns r̂<sub>ui</sub> = μ + b<sub>u</sub> + b<sub>i</sub> + p<sub>u</sub>·q<sub>i</sub> by mini-batch SGD on observed
  ratings only (Koren, Bell and Volinsky, 2009).
- **ALS** fits the same model by alternating closed-form ridge solves for **P** and **Q**, with
  weighted-λ regularisation (penalty scaled by each row's number of ratings).
- **PureSVD** takes a truncated SVD of **R** with missing entries set to zero and scores
  **R V V<sup>T</sup>** (Cremonesi et al., 2010). Treating "not rated" as zero is wrong for rating
  prediction but a strong signal for ranking.
- **BPR-MF** optimises the pairwise loss −log σ(x̂<sub>ui</sub> − x̂<sub>uj</sub>) for a rated film *i* and a sampled
  unrated film *j* (Rendle et al., 2009).
- **Implicit ALS** minimises Σ c<sub>ui</sub>(x<sub>ui</sub> − p<sub>u</sub>·q<sub>i</sub>)² over *all* user–film pairs with confidence
  c<sub>ui</sub> = 1 + α·r<sub>ui</sub>, using the Hu, Koren and Volinsky (2008) trick so each sweep costs
  O(nnz · f² + (users + films) · f³).

## EASE (`ease.py`)

A linear item-to-item model with no hidden layer: find **B** minimising
‖**X** − **XB**‖² + λ‖**B**‖² subject to diag(**B**) = 0. The solution is closed form:
with **P** = (**X**<sup>T</sup>**X** + λ**I**)<sup>−1</sup>, B<sub>ij</sub> = −P<sub>ij</sub> / P<sub>jj</sub> (Steck, 2019). One matrix inverse of
size films × films, which is why it trains in about a second on MovieLens 1M.

## Content-based (`content.py`)

Each film becomes a TF-IDF vector over its genres, its release decade and (where the dataset has
them) user tags. Similarities are cosines between those vectors, and scoring reuses the item-kNN
machinery, so it can explain itself in the same way.

## NeuMF (`neural.py`)

He et al. (2017): a generalised matrix factorisation branch (element-wise product of embeddings)
and an MLP branch (concatenated embeddings through 64 → 32 → 16 units) joined by a final linear
layer and trained with binary cross-entropy against four sampled negatives per positive.

## Hybrid (`hybrid.py`)

Scores from each model are standardised per user (z-scores) and summed with weights, so a model
whose raw scores happen to be large does not dominate.

## New users and explanations

The app never retrains. `fold_in(items, ratings)` scores a brand-new user from a handful of ratings:

| Model | Fold-in | Explanation |
|---|---|---|
| Item-kNN, content | Σ<sub>j</sub> s<sub>ij</sub> · r<sub>j</sub> | films j with the largest s<sub>ij</sub> · r<sub>j</sub> |
| EASE | **x**<sub>new</sub> **B** | films j with the largest B<sub>ji</sub> |
| ALS, SVD | ridge solve for p<sub>new</sub> with **Q** fixed | rated films whose factors are closest to q<sub>i</sub> |
| Hybrid | weighted sum of the above | contributions merged across models |

## Variety (`rerank.py`)

Maximal marginal relevance picks, one at a time, the film maximising
(1 − v) · relevance − v · max similarity to films already picked, where similarity comes from the
content model and *v* is the app's *Variety* slider.
