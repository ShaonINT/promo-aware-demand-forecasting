import pandas as pd
import pytest

from promo_forecast.selection import apply_rule, leaderboard


def _board(rows):
    cols = ["model", "platform", "mean_rmsle", "mean_promo_wape", "total_runtime_seconds"]
    return pd.DataFrame(rows, columns=cols)


def test_clear_winner_by_rmsle():
    d = apply_rule(_board([["a", "mac", 0.50, 0.3, 10], ["b", "mac", 0.40, 0.9, 99]]))
    assert d.chosen == "b"
    assert d.runner_up == "a"
    assert d.tie_group == ["b"]


def test_tie_within_one_percent_goes_to_promo_wape():
    d = apply_rule(_board([["a", "mac", 0.400, 0.30, 10], ["b", "mac", 0.403, 0.20, 10]]))
    assert d.chosen == "b"
    assert set(d.tie_group) == {"a", "b"}


def test_runtime_breaks_tie_only_on_same_platform():
    same = apply_rule(_board([["a", "mac", 0.400, 0.300, 50], ["b", "mac", 0.401, 0.301, 5]]))
    assert same.chosen == "b"
    cross = apply_rule(_board([["a", "mac", 0.400, 0.300, 50], ["b", "colab", 0.401, 0.301, 5]]))
    assert cross.chosen == "a"  # falls back to RMSLE order


def test_outside_tolerance_is_not_a_tie():
    d = apply_rule(_board([["a", "mac", 0.400, 0.9, 10], ["b", "mac", 0.405, 0.1, 10]]))
    assert d.chosen == "a"
    assert d.tie_group == ["a"]


def _runs(model, folds, rmsle, role="selection"):
    return pd.DataFrame(
        {
            "model": model,
            "model_family": "x",
            "platform": "mac",
            "fold": folds,
            "role": role,
            "runtime_seconds": 1.0,
            "overall_rmsle": rmsle,
            "promo_wape": 0.5,
            "normal_rmsle": rmsle,
            "promo_rmsle": rmsle,
            "overall_wape": 0.5,
            "overall_bias": 0.0,
        }
    )


def test_leaderboard_drops_incomplete_models_and_refuses_holdout():
    runs = pd.concat([_runs("full", [1, 2, 3, 4, 5, 6], 0.5), _runs("part", [1, 2], 0.1)])
    board = leaderboard(runs)
    assert board["model"].tolist() == ["full"]
    with pytest.raises(ValueError):
        leaderboard(pd.concat([runs, _runs("full", [7], 0.5, role="holdout")]))
