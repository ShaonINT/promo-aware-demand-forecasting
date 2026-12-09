"""Command-line entry point: ``promo-forecast <stage>``.

Each stage matches a ``make`` target, so ``make all`` is just these in order.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from promo_forecast import config
from promo_forecast.config import Paths


def cmd_download(args: argparse.Namespace) -> None:
    """Download and unzip the competition files into data/raw."""
    paths = Paths()
    paths.raw.mkdir(parents=True, exist_ok=True)
    if all((paths.raw / f).exists() for f in config.RAW_FILES) and not args.force:
        print("Raw files already present; use --force to download again.")
        return
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", config.COMPETITION, "-p", str(paths.raw)],
        check=True,
    )
    zip_path = paths.raw / f"{config.COMPETITION}.zip"
    subprocess.run(["unzip", "-o", "-q", str(zip_path), "-d", str(paths.raw)], check=True)
    zip_path.unlink()


def cmd_validate(args: argparse.Namespace) -> None:
    """Validate raw data and write docs/data_notes.md."""
    from promo_forecast.data import validate

    s = validate.run()
    print(
        f"Validated: {s['train']['n_series']} series, {s['train']['first_date']} to "
        f"{s['train']['last_date']}. Notes in docs/data_notes.md"
    )


def cmd_panel(args: argparse.Namespace) -> None:
    """Build data/interim/panel.parquet and oil.parquet."""
    from promo_forecast.data import panel

    p = panel.build_and_save()
    print(f"Panel: {len(p):,} rows, {p['unique_id'].nunique():,} series")


def cmd_folds(args: argparse.Namespace) -> None:
    """Print the walk-forward folds."""
    from promo_forecast.data.panel import load_panel
    from promo_forecast.folds import folds_frame, make_folds

    p = load_panel()
    print(folds_frame(make_folds(p["ds"].max())).to_string(index=False))


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run Mac models on the selection folds."""
    import pandas as pd

    from promo_forecast.data.panel import load_panel
    from promo_forecast.folds import make_folds, select_folds
    from promo_forecast.harness import run_model
    from promo_forecast.models.registry import get_models

    paths = Paths()
    panel = load_panel(paths)
    oil = pd.read_parquet(paths.oil_file)
    folds = select_folds(make_folds(panel["ds"].max()), config.SELECTION_FOLDS)
    for model in get_models(args.models):
        run_model(model, panel, folds, paths.results, oil=oil, overwrite=args.overwrite)


def cmd_ensemble(args: argparse.Namespace) -> None:
    """Average the top 3 models on the selection folds (needs Colab results copied in)."""
    from promo_forecast.data.panel import load_panel
    from promo_forecast.folds import make_folds, select_folds
    from promo_forecast.harness import run_model
    from promo_forecast.models.ensemble import Ensemble, top_members

    paths = Paths()
    panel = load_panel(paths)
    members = args.members or top_members(paths.results, k=3)
    print(f"Ensemble members: {members}")
    folds = select_folds(make_folds(panel["ds"].max()), config.SELECTION_FOLDS)
    ens = Ensemble(members, paths.results, panel["ds"].max())
    run_model(ens, panel, folds, paths.results, overwrite=True)


def cmd_report(args: argparse.Namespace) -> None:
    """Write benchmark tables and figures from saved results."""
    from promo_forecast import report

    s = report.build()
    print(f"Report: {s['n_models']} models; tables in results/tables, figures in results/figures")


def cmd_select(args: argparse.Namespace) -> None:
    """Apply the selection rule to folds 1-6 and lock it in results/selection.json."""
    from promo_forecast import stages

    out = stages.select(force=args.force)
    fn = out["significance"]["friedman_nemenyi"]
    print(f"Chosen: {out['chosen']} (runner-up {out['runner_up']}); tie group {out['tie_group']}")
    print(f"Holdout models: {out['holdout_models']}")
    print(
        f"Friedman p={fn['friedman_p']:.3g} over {fn['n_blocks']} blocks; "
        f"Nemenyi CD={fn['critical_difference']:.3f}"
    )


def cmd_holdout(args: argparse.Namespace) -> None:
    """Run the models selection.json names on the locked holdout folds 7-8."""
    from promo_forecast import report, stages

    pending = stages.run_holdout()
    if pending:
        print(f"Still to run (Colab notebook, STAGE='holdout'): {pending}")
    else:
        s = report.build_holdout()
        print(f"Holdout complete: {len(s['table'])} models; see results/tables/holdout.csv")


def cmd_calibrate(args: argparse.Namespace) -> None:
    """Conformal intervals for the chosen model: calibrate on folds 1-6, test on 7-8."""
    import pandas as pd

    from promo_forecast import conformal

    out = conformal.run()
    ev = pd.DataFrame(out["holdout"])
    print(f"Conformal intervals for {out['model']}; holdout coverage:")
    print(ev.pivot_table(index=["method", "level"], columns="day", values="coverage").round(3))


def cmd_final(args: argparse.Namespace) -> None:
    """Retrain the chosen model's Mac members on all data and forecast 16 days."""
    from promo_forecast import final
    from promo_forecast.models.registry import MAC_MODELS

    paths = Paths()
    names = args.models or final.final_members(paths)
    for n in names:
        if n in MAC_MODELS:
            final.run_final(MAC_MODELS[n](), paths)
        else:
            print(f"{n}: run in Colab (notebook STAGE='final')")


def cmd_scenario(args: argparse.Namespace) -> None:
    """Promotion what-if: refit the Mac members and forecast with no promotions."""
    from promo_forecast import final
    from promo_forecast.models.registry import MAC_MODELS

    paths = Paths()
    names = [n for n in final.final_members(paths) if n in MAC_MODELS]
    out = final.promo_scenario({n: MAC_MODELS[n]() for n in names}, paths)
    lift = final.promo_lift(out)
    total = lift["scenario_with_promo"].sum() / lift["scenario_no_promo"].sum() - 1
    print(f"Model-implied promotion lift over the 16 days: {total:+.1%} ({', '.join(names)})")


def cmd_export(args: argparse.Namespace) -> None:
    """Write serving/data from the final forecasts, history and saved results."""
    from promo_forecast import final

    meta = final.export()
    print(
        f"Exported {meta['n_series']} series, {meta['forecast_start']} to "
        f"{meta['forecast_end']} ({meta['chosen_model']}) to serving/data"
    )


def cmd_tune(args: argparse.Namespace) -> None:
    """Tuning addendum for LightGBM/XGBoost (needs: uv sync --extra tuning)."""
    from promo_forecast import tuning

    s = tuning.run(n_trials=args.trials)
    print(f"Adopted: {s['adopted']}; details in results/tuning/")
    print(tuning.addendum_table().round(4).to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="promo-forecast")
    sub = parser.add_subparsers(dest="stage", required=True)
    d = sub.add_parser("download", help=cmd_download.__doc__)
    d.add_argument("--force", action="store_true")
    d.set_defaults(func=cmd_download)
    sub.add_parser("validate", help=cmd_validate.__doc__).set_defaults(func=cmd_validate)
    sub.add_parser("panel", help=cmd_panel.__doc__).set_defaults(func=cmd_panel)
    sub.add_parser("folds", help=cmd_folds.__doc__).set_defaults(func=cmd_folds)
    b = sub.add_parser("benchmark", help=cmd_benchmark.__doc__)
    b.add_argument("--models", nargs="*", default=None, help="model names (default: all Mac)")
    b.add_argument("--overwrite", action="store_true")
    b.set_defaults(func=cmd_benchmark)
    e = sub.add_parser("ensemble", help=cmd_ensemble.__doc__)
    e.add_argument("--members", nargs="*", default=None)
    e.set_defaults(func=cmd_ensemble)
    sub.add_parser("report", help=cmd_report.__doc__).set_defaults(func=cmd_report)
    s = sub.add_parser("select", help=cmd_select.__doc__)
    s.add_argument("--force", action="store_true", help="rewrite only if no holdout exists")
    s.set_defaults(func=cmd_select)
    sub.add_parser("holdout", help=cmd_holdout.__doc__).set_defaults(func=cmd_holdout)
    sub.add_parser("calibrate", help=cmd_calibrate.__doc__).set_defaults(func=cmd_calibrate)
    fi = sub.add_parser("final", help=cmd_final.__doc__)
    fi.add_argument("--models", nargs="*", default=None)
    fi.set_defaults(func=cmd_final)
    sub.add_parser("scenario", help=cmd_scenario.__doc__).set_defaults(func=cmd_scenario)
    sub.add_parser("export", help=cmd_export.__doc__).set_defaults(func=cmd_export)
    tu = sub.add_parser("tune", help=cmd_tune.__doc__)
    tu.add_argument("--trials", type=int, default=30)
    tu.set_defaults(func=cmd_tune)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
