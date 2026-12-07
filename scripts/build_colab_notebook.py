"""Generate notebooks/colab_heavy_models.ipynb.

The notebook is generated so its logic stays in the package: it only installs
the repo, downloads the data and calls the same harness the Mac uses.
Run: ``uv run python scripts/build_colab_notebook.py``
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NEURALFORECAST = "3.4.0"
CHRONOS = "3.0.0"
KAGGLE = "2.2.5"
REPO = "https://github.com/ShaonINT/promo-aware-demand-forecasting.git"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md(
        """# Heavy models in Colab: N-HiTS, TFT and Chronos-Bolt

This notebook runs the GPU models with **the same package, folds, features,
metrics and results format** as the Mac. It contains no modelling logic of its
own.

**Before you start**

1. *Runtime > Change runtime type > GPU* (a T4 is enough).
2. On the Mac, run `make colab-bundle data-bundle`. This makes two files in
   `dist/`: `promo-forecast-src.zip` (the code) and `favorita-raw-data.zip`
   (the competition CSVs, about 21 MB). You will upload both when asked.
   No Kaggle token is needed. (Optional: set `DATA = "kaggle"` and add a
   Colab secret `KAGGLE_API_TOKEN` to download inside Colab instead.)
   If the upload button in a cell does not work for you, drag the files into
   Colab's Files panel (into `/content`) before running; the cells look there
   first.
3. Run the cells in order. Results are checkpointed to Google Drive after
   every model and fold, so if the session drops, reconnect and run all cells
   again: finished (model, fold) pairs are skipped.

**Stages.** `STAGE = "final"` retrains on all data and forecasts the 16
test days (Phase 5). `STAGE = "selection"` runs folds 1-6. `STAGE = "holdout"` runs
folds 7-8 and only works after Phase 3: upload `results/selection.json` when
asked, and only models it names will run.

Data: Corporación Favorita via the Kaggle competition *Store Sales - Time
Series Forecasting*, non-commercial use. Raw files stay in this Colab session
and are never saved to Drive or put in the results zip. If the session drops,
upload the data zip again."""
    ),
    code(
        f"""# --- Settings ---------------------------------------------------------
STAGE = "selection"  # "selection" (folds 1-6), "holdout" (folds 7-8) or "final" (all data)
MODELS = ["nhits", "tft", "chronos_bolt"]  # fallbacks: "tide", "chronos_bolt_small"
SOURCE = "zip"                 # "zip" (upload the source bundle) or "git" (public repo)
DATA = "upload"                # "upload" (favorita-raw-data.zip) or "kaggle" (needs a secret)
REPO_URL = "{REPO}"
DRIVE_DIR = "/content/drive/MyDrive/promo-forecast"  # checkpoints live here"""
    ),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv || echo 'No GPU found'"),
    code(
        """from google.colab import drive
drive.mount("/content/drive")
import os
os.makedirs(DRIVE_DIR, exist_ok=True)"""
    ),
    md(
        '## Get the code\n\nWith `SOURCE = "zip"`, upload `promo-forecast-src.zip` '
        "made on the Mac with `make colab-bundle`."
    ),
    code(
        """import os, shutil, subprocess, zipfile
REPO_DIR = "/content/repo"
if not os.path.exists(os.path.join(REPO_DIR, "pyproject.toml")):
    if SOURCE == "git":
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
    elif os.path.exists("/content/promo-forecast-src.zip"):  # dropped in the Files panel
        with zipfile.ZipFile("/content/promo-forecast-src.zip") as z:
            z.extractall(REPO_DIR)
    else:
        from google.colab import files
        uploaded = files.upload()
        name = next(iter(uploaded))
        with zipfile.ZipFile(name) as z:
            z.extractall(REPO_DIR)
print(sorted(os.listdir(REPO_DIR)))"""
    ),
    md(
        "## Install pinned dependencies\n\nIf Colab asks to restart the session after "
        "this cell, restart and run all cells again (the finished steps are skipped)."
    ),
    code(
        f'%pip install -q -e /content/repo "neuralforecast=={NEURALFORECAST}" '
        f'"chronos-forecasting=={CHRONOS}" "kaggle=={KAGGLE}"'
    ),
    md(
        '## Load the data\n\nWith `DATA = "upload"`, upload `favorita-raw-data.zip` '
        "made on the Mac with `make data-bundle`."
    ),
    code(
        """import glob, os, subprocess, zipfile
os.environ["PF_ROOT"] = "/content/repo"
os.chdir("/content/repo")
RAW = "/content/repo/data/raw"
NEEDED = ["train.csv", "test.csv", "stores.csv", "oil.csv",
          "holidays_events.csv", "transactions.csv"]
os.makedirs(RAW, exist_ok=True)
if not all(os.path.exists(os.path.join(RAW, f)) for f in NEEDED):
    if DATA == "kaggle":
        from google.colab import userdata
        os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")  # never printed
        subprocess.run(["promo-forecast", "download"], check=True)
    elif glob.glob("/content/favorita-raw-data.zip*"):  # dropped in the Files panel
        parts = sorted(glob.glob("/content/favorita-raw-data.zip.part-*"))
        name = "/content/favorita-raw-data.zip"
        if parts:
            with open(name, "wb") as out:
                for n in parts:
                    out.write(open(n, "rb").read())
        with zipfile.ZipFile(name) as z:
            z.extractall(RAW)
    else:
        from google.colab import files
        print("Upload favorita-raw-data.zip, or all of its .part-* files at once")
        up = files.upload()
        names = sorted(up)
        if len(names) > 1 or ".part-" in names[0]:  # rejoin a split zip
            with open("favorita-raw-data.zip", "wb") as out:
                for n in names:
                    out.write(up[n])
            for n in names:
                if os.path.exists(n) and n != "favorita-raw-data.zip":
                    os.remove(n)
            name = "favorita-raw-data.zip"
        else:
            name = names[0]
        with zipfile.ZipFile(name) as z:
            z.extractall(RAW)
        os.remove(name)
missing = [f for f in NEEDED if not os.path.exists(os.path.join(RAW, f))]
assert not missing, f"Missing raw files: {missing}"
subprocess.run(["promo-forecast", "panel"], check=True)"""
    ),
    md("## Run the models"),
    code(
        """import json, os, shutil, sys, time, warnings, logging
from pathlib import Path
# A fresh editable install is only on sys.path after a restart; add it now.
if "/content/repo/src" not in sys.path:
    sys.path.insert(0, "/content/repo/src")
import pandas as pd
warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)
logging.getLogger("lightning.pytorch").setLevel(logging.WARNING)

from promo_forecast import config
from promo_forecast.config import Paths
from promo_forecast.folds import make_folds, select_folds
from promo_forecast.harness import run_model
from promo_forecast.models.neural import colab_models

paths = Paths()
RESULTS = Path(DRIVE_DIR) / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
panel = pd.read_parquet(paths.panel_file)
oil = pd.read_parquet(paths.oil_file)
fold_numbers = config.SELECTION_FOLDS if STAGE == "selection" else config.HOLDOUT_FOLDS
folds = select_folds(make_folds(panel["ds"].max()), fold_numbers)

if STAGE == "holdout":
    if os.path.exists("/content/selection.json"):  # dropped in the Files panel
        shutil.copy("/content/selection.json", RESULTS / "selection.json")
    elif not (RESULTS / "selection.json").exists():
        from google.colab import files
        print("Upload results/selection.json from the Mac")
        up = files.upload()
        (RESULTS / "selection.json").write_bytes(up[next(iter(up))])
    # only the GPU models that the locked selection names
    named = json.loads((RESULTS / "selection.json").read_text())["holdout_models"]
    MODELS = [m for m in named if m in colab_models()]
    print(f"Holdout models to run here: {MODELS}")

if STAGE == "final":  # retrain on all data, forecast the 16 test days
    from promo_forecast import final
    src = "/content/selection.json" if os.path.exists("/content/selection.json") else (
        RESULTS / "selection.json")
    shutil.copy(src, paths.selection_file)
    for name in [m for m in final.final_members(paths) if m in colab_models()]:
        final.run_final(colab_models()[name](), paths)
        shutil.copytree(paths.results / "final" / name, RESULTS / "final" / name,
                        dirs_exist_ok=True)
    MODELS = []  # nothing left for the fold loop below

for name in MODELS:
    model = colab_models()[name]()
    t0 = time.perf_counter()
    try:
        run_model(model, panel, folds, RESULTS, oil=oil)
    except Exception as e:  # keep going with the other models, report at the end
        print(f"!! {name} failed: {type(e).__name__}: {e}")
        continue
    mins = (time.perf_counter() - t0) / 60
    print(f"== {name}: {mins:.1f} min this session")
    if mins > 30:
        print(f"!! {name} took over 30 minutes; consider the fallback model")"""
    ),
    md("## Summary and download"),
    code(
        """from promo_forecast.results_io import load_runs, runs_frame
bundle = Path("/content/colab_results")
shutil.rmtree(bundle, ignore_errors=True)
if STAGE == "final":
    shutil.copytree(RESULTS / "final", bundle / "final", dirs_exist_ok=True)
    done = []
else:
    stage_dir = "benchmark" if STAGE == "selection" else "holdout"
    runs = runs_frame(load_runs(RESULTS, stage_dir))
    runs = runs[runs["model"].isin([colab_models()[m]().name for m in MODELS])]
    display(runs.groupby("model")[["overall_rmsle", "promo_wape", "runtime_seconds"]].agg(
        ["mean", "sum"]).round(4))
    done = runs["model"].unique()
for m in done:
    for sub in (stage_dir, "predictions"):
        src = RESULTS / sub / m
        if src.exists():
            shutil.copytree(src, bundle / sub / m, dirs_exist_ok=True)
zip_path = shutil.make_archive(f"/content/colab_results_{STAGE}", "zip", bundle)
from google.colab import files
files.download(zip_path)
print("Unzip into the repo's results/ folder on the Mac.")"""
    ),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["accelerator"] = "GPU"
nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "colab_heavy_models.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print(f"Wrote {out}")
