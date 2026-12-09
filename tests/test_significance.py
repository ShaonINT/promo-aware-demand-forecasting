import json

import numpy as np
import pandas as pd
import pytest

from promo_forecast.config import Paths
from promo_forecast.harness import HoldoutLockedError, run_model
from promo_forecast.models.baselines import MovingAverage, Naive, SeasonalNaive
from promo_forecast.models.ensemble import Ensemble
from promo_forecast.significance import (
    diebold_mariano,
    friedman_nemenyi,
    holm,
    nemenyi_cd,
    nemenyi_groups,
)


def test_dm_equal_losses_is_not_significant():
    a = np.random.default_rng(0).gamma(2, size=96)
    r = diebold_mariano(a, a)
    assert r["stat"] == 0.0 and r["p_value"] == 1.0


def test_dm_detects_clearly_lower_loss():
    rng = np.random.default_rng(1)
    b = rng.gamma(2, size=96)
    a = b - 0.5 + rng.normal(0, 0.05, 96)
    r = diebold_mariano(a, b)
    assert r["stat"] < 0 and r["p_value"] < 1e-6


def test_holm_matches_hand_computation():
    p = pd.Series({"x": 0.01, "y": 0.04, "z": 0.03})
    adj = holm(p)
    assert adj["x"] == pytest.approx(0.03)
    assert adj["z"] == pytest.approx(0.06)
    assert adj["y"] == pytest.approx(0.06)  # monotone: not below z's


def test_nemenyi_cd_matches_demsar_table():
    # Demsar (2006), Table 5: q_0.05 = 2.569 for k = 4
    assert nemenyi_cd(4, 1) == pytest.approx(2.569 * np.sqrt(4 * 5 / 6), rel=1e-3)


def test_friedman_ranks_and_groups():
    rng = np.random.default_rng(2)
    base = rng.uniform(0.3, 0.6, 60)
    blocks = pd.DataFrame(
        {
            "good": base,
            "same": base + rng.normal(0, 0.01, 60),
            "bad": base + 0.2 + rng.normal(0, 0.01, 60),
        }
    )
    out = friedman_nemenyi(blocks)
    assert out["friedman_p"] < 1e-6
    assert max(out["average_rank"], key=out["average_rank"].get) == "bad"
    groups = nemenyi_groups(out["average_rank"], out["critical_difference"])
    assert [{"good", "same"}] == [set(g) for g in groups] and not any("bad" in g for g in groups)


def _paths(tmp_path, panel):
    root = tmp_path / "proj"
    p = Paths(root)
    p.interim.mkdir(parents=True)
    panel.to_parquet(p.panel_file, index=False)
    return p


def test_select_locks_and_unlocks_only_named_models(panel, folds, oil, tmp_path):
    from promo_forecast import stages

    paths = _paths(tmp_path, panel)
    oil.to_parquet(paths.oil_file, index=False)
    sel = [f for f in folds if f.role == "selection"]
    hold = [f for f in folds if f.role == "holdout"]
    for m in (Naive(), SeasonalNaive(), MovingAverage(28)):
        run_model(m, panel, sel, paths.results, verbose=False)
    with pytest.raises(HoldoutLockedError):
        run_model(Naive(), panel, hold, paths.results, verbose=False)

    out = stages.select(paths)
    assert out["chosen"] == "seasonal_naive"
    assert set(out["holdout_models"]) == {"seasonal_naive", out["runner_up"]}
    with pytest.raises(stages.SelectionLockedError):
        stages.select(paths)

    loser = ({"naive", "moving_average_28"} - {out["runner_up"]}).pop()
    with pytest.raises(HoldoutLockedError):
        run_model(Naive() if loser == "naive" else MovingAverage(28), panel, hold, paths.results)
    assert stages.run_holdout(paths) == []
    assert (paths.holdout / "seasonal_naive" / "fold8.json").exists()
    with pytest.raises(stages.SelectionLockedError):
        stages.select(paths, force=True)


def test_ensemble_records_member_cost_and_platform(panel, folds, tmp_path):
    sel = [f for f in folds if f.role == "selection"][:1]
    run_model(Naive(), panel, sel, tmp_path, verbose=False)
    run_model(SeasonalNaive(), panel, sel, tmp_path, verbose=False)
    # pretend one member ran in Colab
    jp = tmp_path / "benchmark" / "naive" / "fold1.json"
    rec = json.loads(jp.read_text())
    rec["environment"]["platform"] = "colab"
    rec["runtime_seconds"] = 100.0
    jp.write_text(json.dumps(rec))
    [r] = run_model(
        Ensemble(["naive", "seasonal_naive"], tmp_path, panel["ds"].max()),
        panel,
        sel,
        tmp_path,
        verbose=False,
    )
    here = json.loads((tmp_path / "benchmark" / "seasonal_naive" / "fold1.json").read_text())
    expected = "+".join(sorted({"colab", here["environment"]["platform"]}))
    assert r["environment"]["platform"] == expected
    assert r["runtime_seconds"] >= 100.0
    assert r["own_runtime_seconds"] < 100.0
