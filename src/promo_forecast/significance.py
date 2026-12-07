"""Significance tests reported next to the selection decision.

They describe how sure we can be about the ranking; they never change the
decision, which follows the fixed rule in ``selection``.

Diebold-Mariano (chosen model vs each other model)
    The loss for a model on a day is the mean squared log error over all open
    series that day. The test uses the 96 daily loss differences from folds
    1-6 (6 folds x 16 days). Days within a fold share a training cutoff, so
    the differences are autocorrelated; the variance uses a Newey-West
    (Bartlett) estimator with ``HORIZON - 1`` lags and a Student t reference
    with ``n - 1`` degrees of freedom. p-values are two-sided and Holm-adjusted
    across the comparisons.

Friedman and Nemenyi (all models)
    Blocks are (fold, product family) pairs: 6 x 33 = 198 blocks, each scored
    by RMSLE. Models are ranked within each block (1 = best). The Friedman
    test asks whether any model ranks differently from the others; the
    Nemenyi critical difference (Demsar, 2006) says which average ranks are
    far enough apart. Blocks share stores and dates, so they are not fully
    independent and the tests are somewhat optimistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from promo_forecast import config


def daily_losses(points: pd.DataFrame) -> pd.DataFrame:
    """Mean squared log error per model, fold and date (columns: models)."""
    p = points.assign(sle=(np.log1p(points["yhat"]) - np.log1p(points["y"])) ** 2)
    return p.pivot_table(index=["fold", "ds"], columns="model", values="sle", aggfunc="mean")


def newey_west_var(d: np.ndarray, lags: int) -> float:
    """Long-run variance of ``d`` with Bartlett weights."""
    d = np.asarray(d, dtype=float) - np.mean(d)
    n = len(d)
    v = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return float(v)


def diebold_mariano(loss_a, loss_b, lags: int = config.HORIZON - 1) -> dict:
    """DM test of equal expected loss. Negative stat: ``a`` has lower loss."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    var = newey_west_var(d, lags)
    if var <= 0:
        return {"n": n, "mean_diff": float(d.mean()), "stat": 0.0, "p_value": 1.0}
    stat = d.mean() / np.sqrt(var / n)
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"n": n, "mean_diff": float(d.mean()), "stat": float(stat), "p_value": float(p)}


def holm(pvalues: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values."""
    order = pvalues.sort_values()
    m = len(order)
    adj = np.maximum.accumulate([(m - i) * p for i, p in enumerate(order.to_numpy())])
    return pd.Series(np.minimum(adj, 1.0), index=order.index).reindex(pvalues.index)


def dm_table(losses: pd.DataFrame, chosen: str) -> pd.DataFrame:
    """DM test of ``chosen`` against every other model."""
    rows = []
    for m in losses.columns:
        if m == chosen:
            continue
        r = diebold_mariano(losses[chosen], losses[m])
        rows.append({"chosen": chosen, "other": m, **r})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.set_index("other")["p_value"]).to_numpy()
    t["chosen_better"] = t["stat"] < 0
    return t.sort_values("p_value").reset_index(drop=True)


def block_scores(points: pd.DataFrame) -> pd.DataFrame:
    """RMSLE per (fold, family) block (rows) and model (columns)."""
    p = points.assign(sle=(np.log1p(points["yhat"]) - np.log1p(points["y"])) ** 2)
    t = p.groupby(["fold", "family", "model"])["sle"].mean().pow(0.5)
    return t.unstack("model")


def nemenyi_cd(k: int, n_blocks: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference for ``k`` models over ``n_blocks`` blocks."""
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * n_blocks)))


def friedman_nemenyi(blocks: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Friedman test and Nemenyi critical difference on block scores."""
    blocks = blocks.dropna()
    ranks = blocks.rank(axis=1, method="average")
    avg = ranks.mean().sort_values()
    stat, p = stats.friedmanchisquare(*[blocks[c].to_numpy() for c in blocks.columns])
    cd = nemenyi_cd(blocks.shape[1], len(blocks), alpha)
    return {
        "n_blocks": int(len(blocks)),
        "n_models": int(blocks.shape[1]),
        "friedman_stat": float(stat),
        "friedman_p": float(p),
        "alpha": alpha,
        "critical_difference": cd,
        "average_rank": avg.round(4).to_dict(),
    }


def nemenyi_groups(avg_rank: dict, cd: float) -> list[list[str]]:
    """Maximal runs of models (in rank order) whose ranks lie within ``cd``."""
    items = sorted(avg_rank.items(), key=lambda kv: kv[1])
    groups = []
    for i, (_, r0) in enumerate(items):
        g = [m for m, r in items[i:] if r - r0 <= cd]
        if len(g) > 1 and not any(set(g) <= set(h) for h in groups):
            groups.append(g)
    return groups
