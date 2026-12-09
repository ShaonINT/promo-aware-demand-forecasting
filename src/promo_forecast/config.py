"""Project-wide constants and paths.

Everything that defines the experiment (horizon, fold spacing, which folds are
locked) lives here so the Mac runs, the Colab notebook and the tests all agree.
"""

from __future__ import annotations

import os
from pathlib import Path

HORIZON = 16  # days forecast after each cutoff (matches the Kaggle test window)
N_FOLDS = 8  # walk-forward cutoffs
FOLD_STEP_DAYS = 28  # spacing between consecutive cutoffs
SELECTION_FOLDS = (1, 2, 3, 4, 5, 6)  # model choice may only look at these
HOLDOUT_FOLDS = (7, 8)  # locked: touched only after selection.json exists
SEED = 42

COMPETITION = "store-sales-time-series-forecasting"
RAW_FILES = (
    "train.csv",
    "test.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
)

ATTRIBUTION = (
    "Data: Corporación Favorita, via the Kaggle competition "
    "'Store Sales - Time Series Forecasting' "
    "(https://www.kaggle.com/competitions/store-sales-time-series-forecasting). "
    "Used for non-commercial, educational purposes."
)


def project_root() -> Path:
    """Return the repository root.

    Uses ``PF_ROOT`` if set (handy in Colab), otherwise walks up from the
    current directory until it finds ``pyproject.toml``.
    """
    env = os.environ.get("PF_ROOT")
    if env:
        return Path(env).resolve()
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if (p / "pyproject.toml").exists():
            return p
    return here


class Paths:
    """Standard locations, all relative to the project root."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else project_root()
        self.raw = self.root / "data" / "raw"
        self.interim = self.root / "data" / "interim"
        self.results = self.root / "results"
        self.benchmark = self.results / "benchmark"
        self.holdout = self.results / "holdout"
        self.predictions = self.results / "predictions"
        self.figures = self.results / "figures"
        self.selection_file = self.results / "selection.json"
        self.app_data = self.root / "serving" / "data"
        self.docs = self.root / "docs"

    @property
    def panel_file(self) -> Path:
        return self.interim / "panel.parquet"

    @property
    def oil_file(self) -> Path:
        return self.interim / "oil.parquet"
