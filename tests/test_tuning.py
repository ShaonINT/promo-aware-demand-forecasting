from promo_forecast.models.registry import MAC_MODELS
from promo_forecast.tuning import DEFAULTS, make_model


def test_default_tuning_settings_match_the_benchmark_models():
    for kind in ("lightgbm", "xgboost"):
        bench = MAC_MODELS[kind]().estimator().get_params()
        tuned = make_model(kind, DEFAULTS[kind]).estimator().get_params()
        for k in DEFAULTS[kind]:
            if k == "reg_lambda" and kind == "lightgbm":
                assert bench[k] in (None, 0.0) and tuned[k] == 0.0
            else:
                assert bench[k] == tuned[k], (kind, k)
