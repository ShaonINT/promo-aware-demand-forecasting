"""One results format for every run, on the Mac or in Colab.

Each (model, fold) run writes:

- ``results/{benchmark|holdout}/<model>/fold<k>.json``: metadata and metrics
- ``results/predictions/<model>/fold<k>.parquet``: ``unique_id, ds, yhat``

Selection reads every JSON the same way, whatever platform wrote it.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = 1

TRACKED_PACKAGES = (
    "promo-forecast",
    "numpy",
    "pandas",
    "scikit-learn",
    "statsforecast",
    "mlforecast",
    "lightgbm",
    "xgboost",
    "neuralforecast",
    "chronos-forecasting",
    "torch",
)


def detect_platform() -> str:
    """'colab', 'mac', or the OS name. Override with ``PF_PLATFORM``."""
    if os.environ.get("PF_PLATFORM"):
        return os.environ["PF_PLATFORM"]
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    if sys.platform == "darwin":
        return "mac"
    return platform.system().lower()


def gpu_name() -> str | None:
    """Name of the CUDA GPU if torch is already installed and sees one."""
    try:
        import torch  # noqa: PLC0415  (optional, Colab only)
    except ImportError:
        return None
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return None


def package_versions() -> dict[str, str]:
    """Installed versions of the packages that can change results."""
    out = {}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue
    return out


def git_commit() -> str:
    """Current git commit.

    Order: ``PF_GIT_COMMIT``, then ``git``, then a ``COMMIT`` file at the project
    root (written into the Colab source bundle), else 'unknown'.
    """
    if os.environ.get("PF_GIT_COMMIT"):
        return os.environ["PF_GIT_COMMIT"]
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except (OSError, subprocess.CalledProcessError):
        pass
    from promo_forecast.config import project_root  # noqa: PLC0415

    commit_file = project_root() / "COMMIT"
    return commit_file.read_text().strip() if commit_file.exists() else "unknown"


def environment_info() -> dict:
    """Where and with what a run happened."""
    return {
        "platform": detect_platform(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu_name(),
        "packages": package_versions(),
        "git_commit": git_commit(),
    }


def run_paths(results_dir: Path, model: str, fold: int, role: str) -> tuple[Path, Path]:
    """(json path, predictions path) for one run."""
    stage = "holdout" if role == "holdout" else "benchmark"
    json_path = Path(results_dir) / stage / model / f"fold{fold}.json"
    pred_path = Path(results_dir) / "predictions" / model / f"fold{fold}.parquet"
    return json_path, pred_path


def write_run(record: dict, preds: pd.DataFrame, json_path: Path, pred_path: Path) -> dict:
    """Write predictions first, then the JSON, so a JSON means a finished run.

    Returns the record as written (with schema version and timestamp).
    """
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    preds[["unique_id", "ds", "yhat"]].to_parquet(pred_path, index=False)
    record = {"schema_version": SCHEMA_VERSION, **record}
    record["created_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, default=str))
    tmp.replace(json_path)
    return record


def run_done(json_path: Path, pred_path: Path) -> bool:
    """A run counts as done only when both files exist."""
    return json_path.exists() and pred_path.exists()


def load_runs(results_dir: Path, stage: str = "benchmark") -> list[dict]:
    """All run records for a stage ('benchmark' or 'holdout')."""
    base = Path(results_dir) / stage
    return [json.loads(p.read_text()) for p in sorted(base.glob("*/fold*.json"))]


def runs_frame(records: list[dict]) -> pd.DataFrame:
    """Flatten run records to one row per (model, fold) with headline metrics."""
    rows = []
    for r in records:
        row = {
            "model": r["model"],
            "model_family": r["model_family"],
            "platform": r["environment"]["platform"],
            "fold": r["fold"],
            "role": r["role"],
            "runtime_seconds": r["runtime_seconds"],
            "n_series": r["n_series"],
            "subset": r.get("subset"),
        }
        for stratum in ("overall", "normal", "promo"):
            m = r["metrics"].get(stratum) or {}
            for k in ("rmsle", "mae", "wape", "bias"):
                row[f"{stratum}_{k}"] = m.get(k)
        rows.append(row)
    return pd.DataFrame(rows)
