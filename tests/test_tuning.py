from promo_forecast.models.registry import MAC_MODELS
from promo_forecast.tuning import DEFAULTS, make_model

# Values the libraries use when a parameter is left unset (None).
LIBRARY_DEFAULTS = {
    "lightgbm": {"reg_lambda": 0.0},
    "xgboost": {"min_child_weight": 1.0, "reg_lambda": 1.0},
}


def test_default_tuning_settings_match_the_benchmark_models():
    for kind in ("lightgbm", "xgboost"):
        bench = MAC_MODELS[kind]().estimator().get_params()
        tuned = make_model(kind, DEFAULTS[kind]).estimator().get_params()
        for k in DEFAULTS[kind]:
            b = bench[k] if bench[k] is not None else LIBRARY_DEFAULTS[kind][k]
            assert b == tuned[k], (kind, k)
