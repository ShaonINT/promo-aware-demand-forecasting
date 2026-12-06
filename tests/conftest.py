import pandas as pd
import pytest

from promo_forecast.folds import make_folds
from promo_forecast.synthetic import synthetic_oil, synthetic_panel


@pytest.fixture
def panel() -> pd.DataFrame:
    return synthetic_panel()


@pytest.fixture
def oil() -> pd.DataFrame:
    return synthetic_oil()


@pytest.fixture
def folds(panel):
    return make_folds(panel["ds"].max())
