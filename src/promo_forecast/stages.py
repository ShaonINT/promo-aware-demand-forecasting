"""Phase 3 stages: lock the selection, then run the holdout.

``select`` applies the fixed rule to folds 1-6, runs the significance tests,
and writes ``results/selection.json``. The file is written once: a second run
refuses, so the decision cannot be redone after the holdout has been seen.

``holdout`` runs the models that ``selection.json`` names on folds 7-8. Only
those models are unlocked by the harness. GPU models run in Colab with the
same harness; the ensemble is built last from its members' holdout forecasts.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pandas as pd

from promo_forecast import config, report, significance
from promo_forecast.config import Paths
from promo_forecast.folds import make_folds, select_folds
from promo_forecast.results_io import git_commit, load_runs, runs_frame
from promo_forecast.selection import apply_rule, leaderboard

#: always scored on the holdout as a floor for comparison
HOLDOUT_REFERENCE = ("seasonal_naive",)


class SelectionLockedError(RuntimeError):
    """selection.json already exists and must not be rewritten."""


def ensemble_members(paths: Paths, name: str = "ensemble") -> list[str]:
    """Members recorded in the ensemble's selection-fold results."""
    rec = json.loads((paths.benchmark / name / "fold1.json").read_text())
    return list(rec["params"]["members"])


def holdout_models(decision, paths: Paths) -> list[str]:
    """Chosen model, runner-up, ensemble members if needed, and the reference."""
    names = [decision.chosen, decision.runner_up]
    for n in (decision.chosen, decision.runner_up):
        if n == "ensemble":
            names += ensemble_members(paths)
    names += list(HOLDOUT_REFERENCE)
    out = []
    for n in names:
        if n and n not in out:
            out.append(n)
    return out


def select(paths: Paths | None = None, force: bool = False) -> dict:
    """Apply the rule, run the tests, and write selection.json (once)."""
    paths = paths or Paths()
    if paths.selection_file.exists() and not force:
        raise SelectionLockedError(
            f"{paths.selection_file} already exists; the selection is locked. "
            "Delete it by hand only if no holdout result has been produced yet."
        )
    if paths.holdout.exists() and any(paths.holdout.glob("*/fold*.json")):
        raise SelectionLockedError("Holdout results exist; selection cannot be redone.")

    runs = runs_frame(load_runs(paths.results, "benchmark"))
    runs = runs[runs["fold"].isin(config.SELECTION_FOLDS)]
    board = leaderboard(runs)
    decision = apply_rule(board)

    panel = pd.read_parquet(paths.panel_file)
    points = report.scored_points(paths, panel, "benchmark")
    points = points[points["model"].isin(board["model"])]
    losses = significance.daily_losses(points)
    dm = significance.dm_table(losses, decision.chosen)
    fn = significance.friedman_nemenyi(significance.block_scores(points))
    groups = significance.nemenyi_groups(fn["average_rank"], fn["critical_difference"])

    tables = paths.results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    dm.to_csv(tables / "diebold_mariano_selection.csv", index=False)
    pd.Series(fn["average_rank"], name="average_rank").rename_axis("model").to_csv(
        tables / "friedman_ranks_selection.csv"
    )
    paths.figures.mkdir(parents=True, exist_ok=True)
    report.fig_critical_difference(
        fn["average_rank"], fn["critical_difference"], paths.figures / "nemenyi_ranks.png"
    )

    out = decision.to_dict()
    out.update(
        {
            "holdout_models": holdout_models(decision, paths),
            "ensemble_members": ensemble_members(paths)
            if "ensemble" in board["model"].values
            else None,
            "holdout_folds": list(config.HOLDOUT_FOLDS),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "significance": {
                "diebold_mariano": dm.round(6).to_dict("records"),
                "friedman_nemenyi": fn,
                "nemenyi_groups": groups,
                "note": "Reported for context; the decision follows the rule only.",
            },
        }
    )
    paths.selection_file.write_text(json.dumps(out, indent=2, default=str))
    return out


def run_holdout(paths: Paths | None = None) -> list[str]:
    """Run the Mac models named in selection.json, then the ensemble if ready.

    Returns the names that still need running elsewhere (Colab).
    """
    from promo_forecast.harness import run_model  # noqa: PLC0415
    from promo_forecast.models.ensemble import Ensemble  # noqa: PLC0415
    from promo_forecast.models.registry import MAC_MODELS  # noqa: PLC0415

    paths = paths or Paths()
    sel = json.loads(paths.selection_file.read_text())
    panel = pd.read_parquet(paths.panel_file)
    oil = pd.read_parquet(paths.oil_file)
    folds = select_folds(make_folds(panel["ds"].max()), config.HOLDOUT_FOLDS)
    pending = []
    for name in sel["holdout_models"]:
        if name == "ensemble":
            continue
        if name in MAC_MODELS:
            run_model(MAC_MODELS[name](), panel, folds, paths.results, oil=oil)
        elif not all((paths.holdout / name / f"fold{f.number}.json").exists() for f in folds):
            pending.append(name)
    if "ensemble" in sel["holdout_models"]:
        members = sel["ensemble_members"]
        ready = all(
            (paths.holdout / m / f"fold{f.number}.json").exists() for m in members for f in folds
        )
        if ready:
            ens = Ensemble(members, paths.results, panel["ds"].max())
            run_model(ens, panel, folds, paths.results)
        else:
            pending.append("ensemble (after its members)")
    return pending
