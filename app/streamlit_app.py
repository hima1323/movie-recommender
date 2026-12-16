"""Marquee: a Streamlit front end for the movierec models.

Pick a few films and say how you felt about them; the app folds you in as a
new user (no retraining), ranks the rest of the catalogue and explains each
pick by pointing at the films of yours that pushed it up the list.

Run locally with ``streamlit run app/streamlit_app.py``.
"""

from __future__ import annotations

import html
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from movierec import load_movielens  # noqa: E402
from movierec.models import ALS, EASE, ContentKNN, Hybrid, ItemKNN, Popularity  # noqa: E402
from movierec.models.base import top_k  # noqa: E402
from movierec.rerank import mmr  # noqa: E402

DATASET = os.environ.get("MOVIEREC_APP_DATASET", "ml-latest-small")
MIN_ITEM_RATINGS = int(os.environ.get("MOVIEREC_APP_MIN_RATINGS", "10"))

st.set_page_config(page_title="Marquee · film recommender", page_icon="🎞️", layout="wide")

# --------------------------------------------------------------------------- #
# Look and feel
# --------------------------------------------------------------------------- #
# One hue per genre for the typographic "posters". All are dark enough for
# white title text to pass WCAG AA (4.5:1) on the gradient's lighter end.
GENRE_HUES = {
    "Action": ("#7a1f1f", "#3a0d12"),
    "Adventure": ("#7a4a12", "#3a210a"),
    "Animation": ("#1f5f7a", "#0d2c3a"),
    "Children": ("#2f6b3a", "#12301a"),
    "Comedy": ("#7a6312", "#382c08"),
    "Crime": ("#3d3d4f", "#18181f"),
    "Documentary": ("#4a5a3a", "#1f2618"),
    "Drama": ("#5a2f6b", "#26122e"),
    "Fantasy": ("#4a2f7a", "#1d1236"),
    "Film-Noir": ("#2b2b2b", "#0e0e0e"),
    "Horror": ("#5a0f1f", "#22060c"),
    "IMAX": ("#1f4a7a", "#0b1f36"),
    "Musical": ("#7a2f5a", "#351227"),
    "Mystery": ("#2f3d6b", "#121a33"),
    "Romance": ("#7a2f45", "#36121d"),
    "Sci-Fi": ("#0f5a6b", "#06262e"),
    "Thriller": ("#4f2f1f", "#21130b"),
    "War": ("#4f4a2f", "#211f12"),
    "Western": ("#6b4a2f", "#2e1f12"),
}
DEFAULT_HUE = ("#3a3f4f", "#16181f")

CSS = """
<style>
:root { --gold: #f5b942; --ink: #eceff4; --muted: #a3aab8; --panel: #181b22; --line: #2a2f3a; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.mq-brand { display: flex; align-items: baseline; gap: .75rem; margin-bottom: .25rem; }
.mq-brand .word { font-size: 2.4rem; font-weight: 800; letter-spacing: .14em; color: var(--gold); }
.mq-brand .tag { color: var(--muted); font-size: 1rem; }
.mq-lede { color: var(--muted); font-size: 1.02rem; max-width: 60ch; margin: 0 0 1.2rem 0; }
.mq-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 18px; }
.mq-card { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; overflow: hidden;
           display: flex; flex-direction: column; }
.mq-poster { position: relative; aspect-ratio: 2 / 1; padding: 14px 16px; display: flex; flex-direction: column;
             justify-content: flex-end; }
.mq-rank { position: absolute; top: 10px; left: 12px; font-weight: 800; font-size: .85rem; color: #fff;
           background: rgba(0,0,0,.45); border-radius: 999px; padding: 2px 9px; }
.mq-year { position: absolute; top: 10px; right: 12px; font-size: .8rem; color: #fff; background: rgba(0,0,0,.45);
           border-radius: 999px; padding: 2px 9px; }
.mq-title { color: #fff; font-weight: 750; font-size: 1.08rem; line-height: 1.2; text-shadow: 0 1px 2px rgba(0,0,0,.5); }
.mq-body { padding: 12px 16px 14px; display: flex; flex-direction: column; gap: 8px; flex: 1; }
.mq-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.mq-chip { font-size: .72rem; color: var(--ink); border: 1px solid var(--line); border-radius: 999px; padding: 1px 8px; }
.mq-why { font-size: .86rem; color: var(--muted); line-height: 1.35; }
.mq-why b { color: var(--ink); font-weight: 600; }
.mq-meta { display: flex; justify-content: space-between; font-size: .78rem; color: var(--muted); margin-top: auto; }
.mq-fit { height: 4px; background: var(--line); border-radius: 4px; overflow: hidden; }
.mq-fit > span { display: block; height: 100%; background: var(--gold); border-radius: 4px; }
.mq-empty { border: 1px dashed var(--line); border-radius: 14px; padding: 28px; color: var(--muted); text-align: center; }
.mq-step { color: var(--gold); font-weight: 700; font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

YEAR_RE = re.compile(r"\s*\((\d{4})\)\s*$")


def display_title(title: str) -> str:
    """'Matrix, The (1999)' -> 'The Matrix'."""
    t = YEAR_RE.sub("", title).strip()
    m = re.match(r"^(.*), (The|A|An|Les|La|Le|Il|El|Das|Die)$", t)
    return f"{m.group(2)} {m.group(1)}" if m else t


# --------------------------------------------------------------------------- #
# Data and models (cached once per server process)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Downloading MovieLens and training the models…")
def load_everything(name: str, min_item_ratings: int):
    try:
        ds = load_movielens(name, min_item_ratings=min_item_ratings)
        offline = False
    except Exception:  # no network: fall back to the synthetic catalogue
        ds = load_movielens("synthetic")
        offline = True
    train = ds.interactions()
    ease = EASE(reg=250.0)
    iknn = ItemKNN(k=50, shrinkage=50.0)
    content = ContentKNN.from_dataset(ds, k=50)
    models = {
        "Blend (recommended)": Hybrid([ease, iknn, content], [0.5, 0.3, 0.2]),
        "EASE (linear autoencoder)": ease,
        "Item-based kNN": iknn,
        "Matrix factorisation (ALS)": ALS(n_factors=48, n_iter=12, reg=0.1),
        "Content: genres and tags": content,
        "Most popular": Popularity(),
    }
    for key in ("Blend (recommended)", "Matrix factorisation (ALS)", "Most popular"):
        models[key].fit(train)

    counts = np.bincount(train.items, minlength=train.n_items)
    means = np.bincount(train.items, train.ratings, train.n_items) / np.maximum(counts, 1)
    movies = ds.movies.reset_index(drop=True).copy()
    movies["display"] = [display_title(t) for t in movies["title"]]
    movies["n_ratings"] = counts
    movies["mean_rating"] = means
    years = movies["year"]
    movies["label"] = [
        f"{d} ({int(y)})" if pd.notna(y) else d for d, y in zip(movies["display"], years, strict=True)
    ]
    return ds, models, movies, offline


ds, MODELS, MOVIES, OFFLINE = load_everything(DATASET, MIN_ITEM_RATINGS)
ALL_GENRES = sorted({g for gs in MOVIES["genres"] for g in gs})
POPULAR = MOVIES.sort_values("n_ratings", ascending=False)
LABEL_TO_IDX = {lab: i for i, lab in zip(MOVIES.index, MOVIES["label"], strict=True)}

FEELINGS = {"Loved it": 5.0, "Liked it": 4.0, "Not for me": 1.5}

if "picks" not in st.session_state:
    st.session_state.picks = {}  # item index -> feeling label


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #
def score_new_user(model, items: np.ndarray, ratings: np.ndarray) -> np.ndarray:
    """Fold in a new user. Films marked 'Not for me' push their neighbours down."""
    liked = ratings >= 3.5
    scores = np.zeros(len(MOVIES))
    if liked.any():
        scores = np.asarray(model.fold_in(items[liked], ratings[liked]), float)
    if (~liked).any() and not isinstance(model, Popularity):
        neg = np.asarray(model.fold_in(items[~liked], np.full((~liked).sum(), 5.0)), float)
        scale = np.std(scores) / (np.std(neg) + 1e-9) if liked.any() else 1.0
        scores = scores - 0.6 * scale * neg
    return scores


def filtered_mask(genres: list[str], years: tuple[int, int], min_count: int) -> np.ndarray:
    m = MOVIES["n_ratings"].to_numpy() >= min_count
    y = MOVIES["year"].to_numpy()
    m &= (np.nan_to_num(y, nan=years[0]) >= years[0]) & (np.nan_to_num(y, nan=years[1]) <= years[1])
    if genres:
        gs = set(genres)
        m &= np.array([bool(gs.intersection(g)) for g in MOVIES["genres"]])
    return m


def why_text(model, items, ratings, target) -> str:
    liked = ratings >= 3.5
    if isinstance(model, Popularity) or not liked.any():
        n = int(MOVIES.at[target, "n_ratings"])
        return f"Widely loved: rated by <b>{n:,}</b> people"
    reasons = model.explain(items[liked], ratings[liked], target, n=2)
    names = [html.escape(MOVIES.at[i, "display"]) for i, _ in reasons]
    if not names:
        shared = set(MOVIES.at[target, "genres"]).intersection(
            *[set(MOVIES.at[i, "genres"]) for i in items[liked]]
        )
        return f"Matches your taste in <b>{html.escape(', '.join(sorted(shared)) or 'films like yours')}</b>"
    return "Because you liked " + " and ".join(f"<b>{n}</b>" for n in names)


def card(rank: int | None, idx: int, why: str, fit: float | None) -> str:
    row = MOVIES.loc[idx]
    genres = list(row["genres"]) or ["Unknown"]
    a, b = GENRE_HUES.get(genres[0], DEFAULT_HUE)
    year = f'<span class="mq-year">{int(row["year"])}</span>' if pd.notna(row["year"]) else ""
    rank_html = f'<span class="mq-rank">#{rank}</span>' if rank else ""
    chips = "".join(f'<span class="mq-chip">{html.escape(g)}</span>' for g in genres[:4])
    fit_html = (
        f'<div class="mq-fit" role="img" aria-label="Fit {fit:.0%} of the top pick">'
        f'<span style="width:{max(fit, 0.04):.0%}"></span></div>'
        if fit is not None
        else ""
    )
    return f"""
<div class="mq-card">
  <div class="mq-poster" style="background: linear-gradient(160deg, {a} 0%, {b} 100%);">
    {rank_html}{year}
    <div class="mq-title">{html.escape(row["display"])}</div>
  </div>
  <div class="mq-body">
    <div class="mq-chips">{chips}</div>
    <div class="mq-why">{why}</div>
    {fit_html}
    <div class="mq-meta"><span>★ {row["mean_rating"]:.1f} average</span><span>{int(row["n_ratings"]):,} ratings</span></div>
  </div>
</div>"""


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="mq-brand"><span class="word">MARQUEE</span>'
    '<span class="tag">a film recommender you can question</span></div>'
    '<p class="mq-lede">Tell it about a few films you have seen. It ranks every other film in MovieLens '
    "for you and shows which of your films led to each pick.</p>",
    unsafe_allow_html=True,
)
if OFFLINE:
    st.warning("MovieLens could not be downloaded, so the app is showing a synthetic catalogue.", icon="⚠️")

tab_you, tab_similar, tab_lab, tab_about = st.tabs(
    ["For you", "Films like this", "How the models compare", "About"]
)

with tab_you:
    left, right = st.columns([0.36, 0.64], gap="large")
    with left:
        st.markdown('<div class="mq-step">Step 1 · your films</div>', unsafe_allow_html=True)
        chosen = st.multiselect(
            "Search for films you have seen",
            options=list(POPULAR["label"]),
            default=[MOVIES.at[i, "label"] for i in st.session_state.picks],
            placeholder="Start typing a title, for example Toy Story",
            help="The list is ordered by how many people rated each film.",
        )
        chosen_idx = [LABEL_TO_IDX[c] for c in chosen]
        st.session_state.picks = {i: st.session_state.picks.get(i, "Loved it") for i in chosen_idx}

        if not chosen_idx:
            st.caption("No ideas? Add one of the most-rated films:")
            starters = [i for i in POPULAR.index[:40]][:12]
            cols = st.columns(2)
            for n, i in enumerate(starters):
                if cols[n % 2].button(MOVIES.at[i, "label"], key=f"start-{i}", use_container_width=True):
                    st.session_state.picks[i] = "Loved it"
                    st.rerun()

        for i in chosen_idx:
            st.session_state.picks[i] = (
                st.segmented_control(
                    MOVIES.at[i, "label"],
                    options=list(FEELINGS),
                    default=st.session_state.picks[i],
                    key=f"feel-{i}",
                )
                or "Loved it"
            )

        with st.expander("Tune the results"):
            model_name = st.selectbox("Model", list(MODELS), index=0)
            n_show = st.slider("How many films", 6, 30, 12, step=3)
            variety = st.slider(
                "Variety",
                0.0,
                0.8,
                0.2,
                step=0.1,
                help="Higher values swap near-duplicates (sequels, same genre) for a wider spread.",
            )
            genre_filter = st.multiselect("Only these genres", ALL_GENRES)
            yr = MOVIES["year"].dropna()
            y_lo, y_hi = (int(yr.min()), int(yr.max())) if len(yr) else (1900, 2025)
            years = st.slider("Released between", y_lo, y_hi, (y_lo, y_hi))
            min_count = st.slider(
                "Leave out films with fewer ratings than",
                MIN_ITEM_RATINGS,
                200,
                max(MIN_ITEM_RATINGS, 20),
                help="Raise this for safer, better-known picks; lower it for hidden gems.",
            )
        if chosen_idx and st.button("Clear my films", type="tertiary"):
            st.session_state.picks = {}
            st.rerun()

    with right:
        st.markdown('<div class="mq-step">Step 2 · your recommendations</div>', unsafe_allow_html=True)
        if not chosen_idx:
            st.markdown(
                '<div class="mq-empty">Add two or three films on the left and your recommendations appear here.'
                "<br>The more you add, the sharper they get.</div>",
                unsafe_allow_html=True,
            )
        else:
            model = MODELS[model_name]
            items = np.array(chosen_idx)
            ratings = np.array([FEELINGS[st.session_state.picks[i]] for i in chosen_idx])
            scores = score_new_user(model, items, ratings).astype(float)
            scores[~filtered_mask(genre_filter, years, min_count)] = -np.inf
            scores[items] = -np.inf
            best = mmr(scores, MODELS["Content: genres and tags"].sim_, n_show, variety=variety)
            if len(best) == 0:
                st.info("Nothing matches those filters. Try widening the years or genres.")
            else:
                top, low = scores[best[0]], scores[best[-1]]
                span = (top - low) or 1.0
                cards = [
                    card(
                        r + 1,
                        int(i),
                        why_text(model, items, ratings, int(i)),
                        0.15 + 0.85 * (scores[i] - low) / span,
                    )
                    for r, i in enumerate(best)
                ]
                st.markdown(f'<div class="mq-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
                st.caption(
                    f"Ranked by {model_name}. The gold bar shows how strongly each film fits compared with the top pick."
                )

with tab_similar:
    st.markdown('<div class="mq-step">Pick one film</div>', unsafe_allow_html=True)
    seed_label = st.selectbox("Film", list(POPULAR["label"]), index=0, label_visibility="collapsed")
    seed = LABEL_TO_IDX[seed_label]
    c1, c2 = st.columns(2, gap="large")
    iknn = MODELS["Item-based kNN"]
    content = MODELS["Content: genres and tags"]
    for col, mdl, heading, note in (
        (c1, iknn, "People who rated it highly also liked", "From rating patterns (item-based kNN)."),
        (c2, content, "Closest in genre and tags", "From genres, decade and user tags only."),
    ):
        with col:
            st.subheader(heading)
            st.caption(note)
            sims = mdl.sim_[seed].astype(float).copy()
            sims[seed] = -np.inf
            near = top_k(sims, 6)
            shared_g = set(MOVIES.at[seed, "genres"])
            cards = []
            for r, i in enumerate(near):
                common = sorted(shared_g.intersection(MOVIES.at[i, "genres"]))
                why = f"Similarity <b>{sims[i]:.2f}</b>" + (
                    f" · shares {html.escape(', '.join(common))}" if common else ""
                )
                cards.append(card(r + 1, int(i), why, None))
            st.markdown(f'<div class="mq-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

with tab_lab:
    st.subheader("Twelve models, one honest test")
    st.markdown(
        "Each model was trained on 80% of every MovieLens 1M user's ratings and asked to rank the "
        "whole catalogue. A hit is a held-out film the user rated 4 or 5. Full method in the "
        "[README](https://github.com/hima1323/movie-recommender#evaluation-protocol)."
    )
    res_path = ROOT / "results" / "ml-1m" / "results.csv"
    if res_path.exists():
        res = pd.read_csv(res_path).sort_values("ndcg@10", ascending=False)
        table = pd.DataFrame(
            {
                "Model": res["model"],
                "NDCG@10": res["ndcg@10"],
                "Hit rate@10": res.get("hit_rate@10"),
                "Precision@10": res["precision@10"],
                "Recall@10": res["recall@10"],
                "Coverage": res["coverage"],
                "Novelty": res["novelty"],
                # Ranking-only models predict no ratings, so RMSE is blank rather than "None".
                "RMSE": [f"{v:.3f}" if pd.notna(v) else "–" for v in res["rmse"]],
            }
        ).dropna(axis=1, how="all")
        num = st.column_config.NumberColumn
        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True,
            column_config={
                "NDCG@10": st.column_config.ProgressColumn(
                    "NDCG@10",
                    help="Ranking quality of the top 10, higher is better.",
                    format="%.3f",
                    min_value=0.0,
                    max_value=float(table["NDCG@10"].max()),
                ),
                "Hit rate@10": num(
                    help="Share of users with at least one hit in their top 10.", format="%.3f"
                ),
                "Precision@10": num(help="Share of the top 10 that the user rated 4 or 5.", format="%.3f"),
                "Recall@10": num(
                    help="Share of the user's held-out favourites found in the top 10.", format="%.3f"
                ),
                "Coverage": num(
                    help="Share of the catalogue recommended to at least one user.", format="%.3f"
                ),
                "Novelty": num(
                    help="How far from the obvious hits the picks go, higher is less popular.", format="%.2f"
                ),
                "RMSE": st.column_config.TextColumn(
                    help="Rating error on held-out ratings, lower is better. Blank for models that only rank."
                ),
            },
        )
    else:
        st.info("The benchmark table appears here once results/ml-1m/results.csv is committed.")
    img_dir = ROOT / "docs" / "img" / "ml-1m"
    figs = [
        p
        for p in ("ndcg.png", "ndcg_curves.png", "accuracy_vs_coverage.png", "rmse.png")
        if (img_dir / p).exists()
    ]
    for a, b in zip(figs[::2], figs[1::2] + [None], strict=False):
        c1, c2 = st.columns(2)
        c1.image(str(img_dir / a), use_container_width=True)
        if b:
            c2.image(str(img_dir / b), use_container_width=True)

with tab_about:
    s = ds.summary()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ratings", f"{s['ratings']:,}")
    m2.metric("People", f"{s['users']:,}")
    m3.metric("Films", f"{s['films']:,}")
    m4.metric("Average rating", f"{s['mean rating']:.2f}")
    st.markdown(
        f"""
**How a recommendation is made.** You are added as a new user with the films you picked
(*Loved it* counts as 5 stars, *Liked it* as 4, *Not for me* pushes similar films down).
The model scores every film without retraining, and the explanation lists the films of yours
that contributed most to each score.

**Data.** [MovieLens]({"https://grouplens.org/datasets/movielens/"}) `{ds.name}` from GroupLens Research,
keeping films with at least {MIN_ITEM_RATINGS} ratings. Titles and genres only: there are no posters,
so each card is coloured by its first genre.

**Code.** [github.com/hima1323/movie-recommender](https://github.com/hima1323/movie-recommender)
"""
    )
