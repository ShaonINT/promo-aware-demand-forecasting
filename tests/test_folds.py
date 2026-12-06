import pandas as pd

from promo_forecast import config
from promo_forecast.folds import make_folds, select_folds


def test_real_calendar_matches_plan():
    folds = make_folds("2017-08-15")
    assert [f.cutoff.date().isoformat() for f in folds] == [
        "2017-01-15",
        "2017-02-12",
        "2017-03-12",
        "2017-04-09",
        "2017-05-07",
        "2017-06-04",
        "2017-07-02",
        "2017-07-30",
    ]
    assert folds[-1].end == pd.Timestamp("2017-08-15")


def test_fold_shape_and_roles():
    folds = make_folds("2017-08-15")
    assert len(folds) == config.N_FOLDS
    for f in folds:
        assert len(f.dates) == config.HORIZON
        assert f.start == f.cutoff + pd.Timedelta(days=1)
    for a, b in zip(folds, folds[1:], strict=False):
        assert (b.cutoff - a.cutoff).days == config.FOLD_STEP_DAYS
        assert a.end < b.start  # windows never overlap
    assert [f.number for f in folds if f.role == "holdout"] == [7, 8]
    assert [f.number for f in folds if f.role == "selection"] == [1, 2, 3, 4, 5, 6]


def test_holdout_comes_after_every_selection_window():
    folds = make_folds("2017-08-15")
    last_sel = max(f.end for f in folds if f.role == "selection")
    first_hold = min(f.start for f in folds if f.role == "holdout")
    assert last_sel < first_hold


def test_select_folds():
    folds = make_folds("2017-08-15")
    assert [f.number for f in select_folds(folds, config.SELECTION_FOLDS)] == [1, 2, 3, 4, 5, 6]
