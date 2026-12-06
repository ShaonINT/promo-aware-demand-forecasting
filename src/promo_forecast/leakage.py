"""Leakage checks.

The idea: anything computed for a forecast made at ``cutoff`` must not change
when every value that is *not* known at the cutoff (sales after it, oil after
it) is replaced with junk. Promotions and holidays are known in advance, so
they are left alone.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


class LeakageError(AssertionError):
    """A feature or forecast changed when post-cutoff data was corrupted."""


def corrupt_after_cutoff(
    panel: pd.DataFrame,
    oil: pd.DataFrame | None,
    cutoff: pd.Timestamp,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Copies of ``panel`` and ``oil`` with every post-cutoff sale and oil
    price replaced by large random values."""
    rng = np.random.default_rng(seed)
    p = panel.copy()
    after = p["ds"] > cutoff
    p.loc[after, "y"] = rng.uniform(1e5, 1e6, after.sum())
    o = None
    if oil is not None:
        o = oil.copy()
        oa = o["ds"] > cutoff
        o.loc[oa, "oil"] = rng.uniform(1e5, 1e6, oa.sum())
    return p, o


def assert_no_leak(
    fn: Callable[[pd.DataFrame, pd.DataFrame | None], pd.DataFrame],
    panel: pd.DataFrame,
    oil: pd.DataFrame | None,
    cutoff: pd.Timestamp,
) -> None:
    """Raise :class:`LeakageError` if ``fn(panel, oil)`` depends on
    post-cutoff sales or oil.

    ``fn`` should return a frame describing forecast dates (features or
    forecasts). It is called once on clean data and once on corrupted data.
    """
    clean = fn(panel, oil).reset_index(drop=True)
    dirty_panel, dirty_oil = corrupt_after_cutoff(panel, oil, cutoff)
    dirty = fn(dirty_panel, dirty_oil).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(clean, dirty, check_exact=False, rtol=1e-9)
    except AssertionError as e:
        raise LeakageError(f"Output changed when post-cutoff data changed:\n{e}") from e
