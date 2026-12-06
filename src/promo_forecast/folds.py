"""Walk-forward folds.

Fold ``k`` (1-based) trains on every day up to and including its cutoff and
forecasts the ``horizon`` days after it. The last fold's window ends on the
last date in the data. Folds 1-6 are for selection; 7-8 are a locked holdout.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from promo_forecast import config


@dataclass(frozen=True)
class Fold:
    """One walk-forward split."""

    number: int
    cutoff: pd.Timestamp  # last training day
    start: pd.Timestamp  # first forecast day
    end: pd.Timestamp  # last forecast day
    role: str  # "selection" or "holdout"

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.date_range(self.start, self.end, freq="D")


def make_folds(
    last_date: str | pd.Timestamp,
    horizon: int = config.HORIZON,
    n_folds: int = config.N_FOLDS,
    step: int = config.FOLD_STEP_DAYS,
    holdout_folds: tuple[int, ...] = config.HOLDOUT_FOLDS,
) -> list[Fold]:
    """Build the folds so the final window ends exactly on ``last_date``."""
    last = pd.Timestamp(last_date).normalize()
    folds = []
    for k in range(1, n_folds + 1):
        cutoff = last - pd.Timedelta(days=horizon + step * (n_folds - k))
        folds.append(
            Fold(
                number=k,
                cutoff=cutoff,
                start=cutoff + pd.Timedelta(days=1),
                end=cutoff + pd.Timedelta(days=horizon),
                role="holdout" if k in holdout_folds else "selection",
            )
        )
    return folds


def select_folds(folds: list[Fold], numbers: tuple[int, ...] | list[int]) -> list[Fold]:
    """Return the folds whose numbers are listed, in order."""
    wanted = set(numbers)
    out = [f for f in folds if f.number in wanted]
    missing = wanted - {f.number for f in out}
    if missing:
        raise ValueError(f"Unknown fold numbers: {sorted(missing)}")
    return out


def folds_frame(folds: list[Fold]) -> pd.DataFrame:
    """Folds as a small table, for docs and the app."""
    return pd.DataFrame(
        [
            {
                "fold": f.number,
                "role": f.role,
                "cutoff": f.cutoff.date().isoformat(),
                "start": f.start.date().isoformat(),
                "end": f.end.date().isoformat(),
            }
            for f in folds
        ]
    )
