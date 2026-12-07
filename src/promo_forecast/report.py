"""Benchmark tables and figures from saved results.

Everything here reads ``results/`` (local and Colab runs alike) plus the panel
for actuals, and writes:

- ``results/tables/*.csv`` and ``results/benchmark_summary.json``
- ``results/figures/*.png``

Subsets are defined without looking past each fold's cutoff: a series'
demand class uses the 365 days before the cutoff, and a store counts as "not
yet open" if it had no sales at all before the cutoff.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from promo_forecast import config  # noqa: E402
from promo_forecast.config import Paths  # noqa: E402
from promo_forecast.data.validate import demand_class  # noqa: E402
from promo_forecast.folds import make_folds, select_folds  # noqa: E402
from promo_forecast.metrics import score  # noqa: E402
from promo_forecast.results_io import load_runs, runs_frame  # noqa: E402
from promo_forecast.selection import leaderboard  # noqa: E402

FAMILY_COLORS = {
    "baseline": "#9aa0a6",
    "statistical": "#4c78a8",
    "ml": "#f58518",
    "deep_learning": "#54a24b",
    "foundation": "#b279a2",
    "ensemble": "#e45756",
}


def fold_subsets(panel: pd.DataFrame, fold) -> pd.DataFrame:
    """Per-series labels for one fold using only data up to its cutoff."""
    hist = panel[
        (panel["ds"] <= fold.cutoff) & (panel["ds"] > fold.cutoff - pd.Timedelta(days=365))
    ]
    cls = hist.groupby("unique_id")["y"].apply(lambda s: demand_class(s.to_numpy()))
    before = panel[panel["ds"] <= fold.cutoff]
    store_sales = before.groupby("store_nbr")["y"].sum()
    out = cls.rename("demand_class").reset_index()
    out["store_nbr"] = out["unique_id"].str.split("__").str[0].astype(int)
    out["store_open"] = out["store_nbr"].map(store_sales).gt(0)
    return out[["unique_id", "demand_class", "store_open"]]


def scored_points(paths: Paths, panel: pd.DataFrame, stage: str = "benchmark") -> pd.DataFrame:
    """Every saved forecast joined to actuals and subset labels."""
    runs = load_runs(paths.results, stage)
    folds = {f.number: f for f in make_folds(panel["ds"].max())}
    subsets = {}
    frames = []
    for r in runs:
        f = folds[r["fold"]]
        if f.number not in subsets:
            subsets[f.number] = fold_subsets(panel, f)
        pred = pd.read_parquet(paths.results / r["predictions_file"])
        win = panel[(panel["ds"] >= f.start) & (panel["ds"] <= f.end)]
        df = win[["unique_id", "ds", "family", "y", "onpromotion", "is_closed"]].merge(
            pred, on=["unique_id", "ds"]
        )
        df = df[df["is_closed"] == 0].merge(subsets[f.number], on="unique_id")
        df["model"] = r["model"]
        df["fold"] = r["fold"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def subset_table(points: pd.DataFrame) -> pd.DataFrame:
    """Mean over folds of RMSLE/WAPE per model on named subsets."""
    subsets = {
        "all": points,
        "normal_days": points[points["onpromotion"] == 0],
        "promo_days": points[points["onpromotion"] > 0],
        "smooth_or_erratic": points[points["demand_class"].isin(["smooth", "erratic"])],
        "intermittent_or_lumpy": points[points["demand_class"].isin(["intermittent", "lumpy"])],
        "all_zero_last_year": points[points["demand_class"] == "all_zero"],
        "open_stores_only": points[points["store_open"]],
    }
    rows = []
    for name, sub in subsets.items():
        for (model, fold), g in sub.groupby(["model", "fold"]):
            s = score(g["y"], g["yhat"])
            rows.append({"subset": name, "model": model, "fold": fold, **s})
    t = pd.DataFrame(rows)
    return (
        t.groupby(["subset", "model"])
        .agg(rmsle=("rmsle", "mean"), wape=("wape", "mean"), bias=("bias", "mean"), n=("n", "sum"))
        .reset_index()
    )


def family_table(points: pd.DataFrame) -> pd.DataFrame:
    """Mean over folds of RMSLE per model and product family."""
    rows = []
    for (model, fold, fam), g in points.groupby(["model", "fold", "family"]):
        rows.append(
            {
                "model": model,
                "fold": fold,
                "family": fam,
                "rmsle": score(g["y"], g["yhat"])["rmsle"],
            }
        )
    t = pd.DataFrame(rows)
    return t.groupby(["family", "model"])["rmsle"].mean().unstack("model")


def promo_within_series(points: pd.DataFrame) -> pd.DataFrame:
    """Promotion vs normal days inside the same series and fold.

    Pooled promotion-day scores mix in which series get promoted (busier ones,
    whose log errors are smaller). Here each (series, fold) with both kinds of
    day is compared with itself, then averaged per model.
    """
    p = points.assign(
        sle=(np.log1p(points["yhat"]) - np.log1p(points["y"])) ** 2,
        promo=points["onpromotion"] > 0,
    )
    g = p.groupby(["model", "fold", "unique_id", "promo"])["sle"].mean().unstack("promo").dropna()
    g.columns = ["normal", "promo"]
    g = np.sqrt(g)
    return (
        g.groupby("model")
        .agg(
            n_series_folds=("normal", "size"),
            normal_rmsle_within=("normal", "mean"),
            promo_rmsle_within=("promo", "mean"),
        )
        .assign(share_promo_worse=(g["promo"] > g["normal"]).groupby("model").mean())
        .sort_values("promo_rmsle_within")
        .reset_index()
    )


def _fig_leaderboard(board: pd.DataFrame, runs: pd.DataFrame, out: Path) -> None:
    b = board.sort_values("mean_rmsle", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(b) + 1.2))
    colors = [FAMILY_COLORS.get(f, "#666") for f in b["model_family"]]
    ax.barh(b["model"], b["mean_rmsle"], color=colors)
    for i, m in enumerate(b["model"]):
        vals = runs.loc[runs["model"] == m, "overall_rmsle"]
        ax.plot([vals.min(), vals.max()], [i, i], color="#222", lw=1)
        ax.text(vals.max() + 0.006, i, f"{b['mean_rmsle'].iloc[i]:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Mean RMSLE over selection folds 1-6 (line: fold range). Lower is better.")
    ax.set_title("Model leaderboard on the selection folds")
    present = [f for f in FAMILY_COLORS if f in set(b["model_family"])]
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[f]) for f in present]
    ax.legend(
        handles,
        present,
        fontsize=7,
        ncol=len(present),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
    )
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _fig_normal_vs_promo(subsets: pd.DataFrame, order: list[str], out: Path) -> None:
    piv = subsets.pivot(index="model", columns="subset", values="rmsle").loc[order[::-1]]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(piv) + 1.2))
    y = np.arange(len(piv))
    ax.hlines(y, piv["promo_days"], piv["normal_days"], color="#bbb")
    ax.scatter(piv["normal_days"], y, color="#4c78a8", label="Normal days (no promotion)", zorder=3)
    ax.scatter(piv["promo_days"], y, color="#e45756", label="Promotion days", zorder=3)
    ax.set_yticks(y, piv.index)
    ax.set_xlabel("Mean RMSLE over selection folds 1-6")
    ax.set_title("Accuracy on normal days vs promotion days")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _fig_family_heatmap(fam: pd.DataFrame, models: list[str], out: Path) -> None:
    t = fam[models].sort_values(models[0], ascending=False)
    fig, ax = plt.subplots(figsize=(1.4 * len(models) + 3, 0.3 * len(t) + 1.5))
    im = ax.imshow(t.to_numpy(), aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(models)), models, rotation=30, ha="right")
    ax.set_yticks(range(len(t)), t.index, fontsize=7)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f"{t.iat[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white")
    fig.colorbar(im, ax=ax, label="Mean RMSLE")
    ax.set_title("RMSLE by product family (top models)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _fig_runtime(board: pd.DataFrame, out: Path) -> None:
    b = board.sort_values("total_runtime_seconds")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(b) + 1.2))
    colors = [FAMILY_COLORS.get(f, "#666") for f in b["model_family"]]
    ax.barh(b["model"] + " (" + b["platform"] + ")", b["total_runtime_seconds"] / 60, color=colors)
    ax.set_xscale("log")
    ax.set_xlabel(
        "Total runtime for 6 folds, minutes (log scale). Mac and Colab are not comparable."
    )
    ax.set_title("Runtime by model and platform")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def build(paths: Paths | None = None) -> dict:
    """Write benchmark tables, figures and a summary JSON."""
    paths = paths or Paths()
    panel = pd.read_parquet(paths.panel_file)
    sel_numbers = [
        f.number for f in select_folds(make_folds(panel["ds"].max()), config.SELECTION_FOLDS)
    ]
    runs = runs_frame(load_runs(paths.results, "benchmark"))
    runs = runs[runs["fold"].isin(sel_numbers)]
    board = leaderboard(runs)
    points = scored_points(paths, panel, "benchmark")
    points = points[points["model"].isin(board["model"])]
    subsets = subset_table(points)
    fam = family_table(points)

    tables = paths.results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    paths.figures.mkdir(parents=True, exist_ok=True)
    board.to_csv(tables / "leaderboard_selection.csv", index=False)
    runs.to_csv(tables / "runs_selection.csv", index=False)
    subsets.to_csv(tables / "subsets_selection.csv", index=False)
    fam.to_csv(tables / "family_rmsle_selection.csv")
    promo_within_series(points).to_csv(tables / "promo_within_series_selection.csv", index=False)

    order = board["model"].tolist()
    _fig_leaderboard(board, runs, paths.figures / "leaderboard_selection.png")
    _fig_normal_vs_promo(subsets, order, paths.figures / "normal_vs_promo_selection.png")
    _fig_family_heatmap(
        fam, order[: min(5, len(order))], paths.figures / "family_rmsle_top_models.png"
    )
    _fig_runtime(board, paths.figures / "runtime_by_platform.png")

    summary = {
        "folds": sel_numbers,
        "n_models": int(len(board)),
        "leaderboard": board.round(5).to_dict("records"),
        "subsets": subsets.round(5).to_dict("records"),
    }
    (paths.results / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    return summary


def fig_critical_difference(avg_rank: dict, cd: float, out: Path) -> None:
    """Average ranks with the Nemenyi critical difference drawn as a bar."""
    items = sorted(avg_rank.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(items) + 1.4))
    y = np.arange(len(items))[::-1]
    ranks = [r for _, r in items]
    ax.scatter(ranks, y, color="#4c78a8", zorder=3)
    best = ranks[0]
    ax.axvspan(best, best + cd, color="#e45756", alpha=0.12, lw=0)
    ax.set_yticks(y, [m for m, _ in items])
    for yi, r in zip(y, ranks, strict=True):
        ax.text(r + 0.12, yi, f"{r:.2f}", va="center", fontsize=8)
    ax.set_xlabel(
        f"Average rank over (fold, family) blocks, 1 = best. Shaded: within the "
        f"Nemenyi critical difference ({cd:.2f}) of the best."
    )
    ax.set_title("Friedman ranks on the selection folds")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def build_holdout(paths: Paths | None = None) -> dict:
    """Holdout (folds 7-8) table: overall, normal and promotion-day accuracy."""
    paths = paths or Paths()
    runs = runs_frame(load_runs(paths.results, "holdout"))
    t = (
        runs.groupby("model")
        .agg(
            platform=("platform", "first"),
            n_folds=("fold", "nunique"),
            mean_rmsle=("overall_rmsle", "mean"),
            mean_wape=("overall_wape", "mean"),
            mean_normal_rmsle=("normal_rmsle", "mean"),
            mean_promo_rmsle=("promo_rmsle", "mean"),
            mean_promo_wape=("promo_wape", "mean"),
            mean_bias=("overall_bias", "mean"),
        )
        .sort_values("mean_rmsle")
        .reset_index()
    )
    tables = paths.results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    t.to_csv(tables / "holdout.csv", index=False)
    runs.to_csv(tables / "runs_holdout.csv", index=False)
    summary = {"folds": list(config.HOLDOUT_FOLDS), "table": t.round(5).to_dict("records")}
    (paths.results / "holdout_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def fig_conformal(ev: pd.DataFrame, out: Path) -> None:
    """Holdout coverage by day type for pooled vs promotion-aware intervals."""
    days = ["normal", "promo"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    colors = {"pooled": "#9aa0a6", "promo_aware": "#4c78a8"}
    for ax, lv in zip(axes, sorted(ev["level"].unique()), strict=True):
        sub = ev[(ev["level"] == lv) & ev["day"].isin(days)]
        x = np.arange(len(days))
        for i, m in enumerate(["pooled", "promo_aware"]):
            vals = sub[sub["method"] == m].set_index("day").loc[days, "coverage"]
            ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, color=colors[m], label=m.replace("_", "-"))
            for xi, v in zip(x, vals, strict=True):
                ax.text(xi + (i - 0.5) * 0.38, v + 0.005, f"{v:.0%}", ha="center", fontsize=8)
        ax.axhline(lv, color="#e45756", lw=1, ls="--")
        ax.set_xticks(x, ["Normal days", "Promotion days"])
        ax.set_ylim(lv - 0.15, min(1.01, sub["coverage"].max() + 0.03))
        ax.set_title(f"{lv:.0%} intervals (dashed: target)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Holdout coverage, folds 7-8")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
