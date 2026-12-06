"""The model selection rule, fixed before any benchmark result exists.

Rule (from the project brief, committed in Phase 1):

1. Only models with results on all six selection folds (1-6) are eligible.
2. Rank by mean RMSLE across folds 1-6 (each fold weighted equally).
3. Tie-break: every model within 1% (relative) of the leader's mean RMSLE is
   in the tie group. Inside that group, the lowest mean promotion-day WAPE
   wins.
4. If two models in the tie group are also within 1% of each other on
   promotion-day WAPE, the faster one (total runtime) goes first, but only if
   both ran on the same platform. Mac and Colab runtimes are never compared.
5. The runner-up is the second model in the resulting order.

Significance tests (Diebold-Mariano, Friedman/Nemenyi) are reported next to
the decision but do not change it. The holdout folds are not read here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cmp_to_key

import pandas as pd

from promo_forecast import config

RULE_VERSION = 1
TIE_TOLERANCE = 0.01  # 1% relative

RULE_TEXT = (
    "Lowest mean RMSLE across selection folds 1-6. Models within 1% of the "
    "leader are ordered by mean promotion-day WAPE; if those are also within "
    "1%, by total runtime, only when both ran on the same platform."
)


@dataclass
class SelectionDecision:
    """Output of the rule, saved to results/selection.json."""

    chosen: str
    runner_up: str | None
    order: list[str]
    tie_group: list[str]
    table: list[dict] = field(default_factory=list)
    rule_version: int = RULE_VERSION
    rule_text: str = RULE_TEXT
    folds: list[int] = field(default_factory=lambda: list(config.SELECTION_FOLDS))

    def to_dict(self) -> dict:
        return asdict(self)


def leaderboard(runs: pd.DataFrame, folds=config.SELECTION_FOLDS) -> pd.DataFrame:
    """Aggregate per-fold runs (from ``results_io.runs_frame``) per model.

    Drops models that miss any selection fold, and refuses holdout rows.
    """
    if (runs["role"] != "selection").any() or runs["fold"].isin(config.HOLDOUT_FOLDS).any():
        raise ValueError("Selection may only read selection-fold results")
    runs = runs[runs["fold"].isin(folds)]
    complete = runs.groupby("model")["fold"].nunique() == len(folds)
    runs = runs[runs["model"].isin(complete[complete].index)]
    agg = (
        runs.groupby("model")
        .agg(
            model_family=("model_family", "first"),
            platform=("platform", "first"),
            mean_rmsle=("overall_rmsle", "mean"),
            std_rmsle=("overall_rmsle", "std"),
            mean_promo_wape=("promo_wape", "mean"),
            mean_normal_rmsle=("normal_rmsle", "mean"),
            mean_promo_rmsle=("promo_rmsle", "mean"),
            mean_wape=("overall_wape", "mean"),
            mean_bias=("overall_bias", "mean"),
            total_runtime_seconds=("runtime_seconds", "sum"),
            n_folds=("fold", "nunique"),
        )
        .reset_index()
    )
    return agg.sort_values("mean_rmsle", kind="stable").reset_index(drop=True)


def _within(a: float, b: float, tol: float = TIE_TOLERANCE) -> bool:
    return abs(a - b) <= tol * min(abs(a), abs(b))


def apply_rule(board: pd.DataFrame) -> SelectionDecision:
    """Apply the fixed rule to a leaderboard from :func:`leaderboard`."""
    if board.empty:
        raise ValueError("No eligible models")
    board = board.sort_values("mean_rmsle", kind="stable").reset_index(drop=True)
    leader = board.iloc[0]["mean_rmsle"]
    in_tie = board["mean_rmsle"] <= leader * (1 + TIE_TOLERANCE)
    tie = board[in_tie].to_dict("records")
    rest = board[~in_tie].to_dict("records")

    def cmp(a: dict, b: dict) -> int:
        pa, pb = a["mean_promo_wape"], b["mean_promo_wape"]
        if not _within(pa, pb):
            return -1 if pa < pb else 1
        if (
            a["platform"] == b["platform"]
            and a["total_runtime_seconds"] != b["total_runtime_seconds"]
        ):
            return -1 if a["total_runtime_seconds"] < b["total_runtime_seconds"] else 1
        # still tied (or different platforms): keep RMSLE order
        return -1 if a["mean_rmsle"] <= b["mean_rmsle"] else 1

    tie_sorted = sorted(tie, key=cmp_to_key(cmp))
    order = [r["model"] for r in tie_sorted] + [r["model"] for r in rest]
    return SelectionDecision(
        chosen=order[0],
        runner_up=order[1] if len(order) > 1 else None,
        order=order,
        tie_group=[r["model"] for r in tie_sorted],
        table=board.to_dict("records"),
    )
