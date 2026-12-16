"""Static figures for the README (matplotlib, PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Validated categorical slots (light mode) and neutral inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BASE_GREY = "#b4b4b4"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

BASELINES = {"Popularity", "Bias baseline"}


def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.set_axisbelow(True)


def _label_points(ax, xs, ys, names, reversed_x: bool = False) -> None:
    """Direct labels to the right of each point, flipped left or below when they would collide."""
    px, ys = np.asarray(xs, float), np.asarray(ys, float)
    xs = -px if reversed_x else px  # screen order
    xr = (xs.max() - xs.min()) or 1.0
    yr = (ys.max() - ys.min()) or 1.0
    for j, (x, y, name, x_data) in enumerate(zip(xs, ys, names, px)):
        crowded_right = any(
            0 < (xs[o] - x) / xr < 0.22 and abs(ys[o] - y) / yr < 0.06 for o in range(len(xs)) if o != j
        )
        near_edge = (x - xs.min()) / xr > 0.85
        if crowded_right and not near_edge:
            ax.annotate(
                name,
                (x_data, y),
                textcoords="offset points",
                xytext=(0, -13),
                ha="center",
                fontsize=8,
                color=TEXT,
            )
        elif near_edge:
            ax.annotate(
                name,
                (x_data, y),
                textcoords="offset points",
                xytext=(-7, 5),
                ha="right",
                fontsize=8,
                color=TEXT,
            )
        else:
            ax.annotate(name, (x_data, y), textcoords="offset points", xytext=(7, 4), fontsize=8, color=TEXT)


def bar_metric(df: pd.DataFrame, metric: str, path: Path, title: str, lower_is_better: bool = False) -> Path:
    d = df[["model", metric]].dropna().sort_values(metric, ascending=not lower_is_better)
    # best at the top of a horizontal bar chart
    d = d.iloc[::-1] if lower_is_better else d
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(d) + 1.1), dpi=160)
    best = d[metric].min() if lower_is_better else d[metric].max()
    colors = [BASE_GREY if m in BASELINES else SERIES[0] for m in d["model"]]
    bars = ax.barh(d["model"], d[metric], color=colors, height=0.62, edgecolor="white", linewidth=2)
    for b, v in zip(bars, d[metric]):
        weight = "bold" if np.isclose(v, best) else "normal"
        ax.text(
            b.get_width(),
            b.get_y() + b.get_height() / 2,
            f"  {v:.3f}",
            va="center",
            fontsize=8.5,
            color=TEXT,
            fontweight=weight,
        )
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    lo = d[metric].min()
    if lower_is_better:  # RMSE differences are small; do not start at zero
        ax.set_xlim(lo * 0.95, d[metric].max() * 1.03)
    else:
        ax.set_xlim(0, d[metric].max() * 1.18)
    _style(ax, title, metric.upper().replace("@", " @ "))
    fig.text(0.01, 0.01, "Grey: non-personalised baselines", fontsize=7.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def accuracy_vs_coverage(df: pd.DataFrame, k: int, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    x, y = df["coverage"] * 100, df[f"ndcg@{k}"]
    colors = [BASE_GREY if m in BASELINES else SERIES[0] for m in df["model"]]
    ax.scatter(x, y, s=70, c=colors, edgecolors="white", linewidths=2, zorder=3)
    _label_points(ax, x, y, df["model"])
    ax.grid(True, color=GRID, linewidth=0.8)
    _style(
        ax,
        f"Accuracy against catalogue coverage (top-{k})",
        "Catalogue coverage (% of films recommended to anyone)",
        f"NDCG@{k}",
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def ranking_curves(df: pd.DataFrame, path: Path, metric: str = "ndcg", top: int = 4) -> Path:
    ks = sorted({int(c.split("@")[1]) for c in df.columns if c.startswith(f"{metric}@")})
    cols = [f"{metric}@{n}" for n in ks]
    personal = df[~df["model"].isin(BASELINES)]
    leaders = personal.sort_values(cols[len(cols) // 2], ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    pop = df[df["model"] == "Popularity"]
    if len(pop):
        ax.plot(ks, pop[cols].to_numpy()[0], color=BASE_GREY, lw=2, ls="--", label="Popularity")
    for color, (_, r) in zip(SERIES, leaders.iterrows()):
        vals = r[cols].to_numpy(float)
        ax.plot(ks, vals, color=color, lw=2, marker="o", ms=5, mec="white", mew=1.5, label=r["model"])
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.minorticks_off()
    ax.set_xticklabels([str(n) for n in ks])
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=TEXT)
    _style(ax, f"{metric.upper()}@k for the strongest rankers", "k (list length)", f"{metric.upper()}@k")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def rmse_vs_ndcg(df: pd.DataFrame, k: int, path: Path) -> Path:
    """The headline finding: a lower RMSE does not buy a better top-N list."""
    d = df.dropna(subset=["rmse"])
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    colors = [BASE_GREY if m in BASELINES else SERIES[0] for m in d["model"]]
    ax.scatter(d["rmse"], d[f"ndcg@{k}"], s=70, c=colors, edgecolors="white", linewidths=2, zorder=3)
    ax.invert_xaxis()
    _label_points(ax, d["rmse"], d[f"ndcg@{k}"], d["model"], reversed_x=True)
    ax.grid(True, color=GRID, linewidth=0.8)
    _style(
        ax,
        f"Better ratings are not better rankings (top-{k})",
        "RMSE on held-out ratings (axis reversed: right is more accurate)",
        f"NDCG@{k}",
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def all_figures(df: pd.DataFrame, out: Path, k: int = 10) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    figs = [
        bar_metric(
            df, f"ndcg@{k}", out / "ndcg.png", f"Top-{k} ranking quality (NDCG@{k}, higher is better)"
        ),
        accuracy_vs_coverage(df, k, out / "accuracy_vs_coverage.png"),
        ranking_curves(df, out / "ndcg_curves.png"),
    ]
    if df["rmse"].notna().any():
        figs.append(
            bar_metric(df, "rmse", out / "rmse.png", "Rating prediction error (RMSE, lower is better)", True)
        )
        figs.append(rmse_vs_ndcg(df, k, out / "rmse_vs_ndcg.png"))
    return figs
