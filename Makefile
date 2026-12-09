PF := uv run promo-forecast

.PHONY: all setup download validate panel benchmark ensemble report select holdout calibrate final scenario export app docker-app test lint notebook colab-bundle data-bundle

## Full local pipeline from raw data (later phases add select, holdout, calibrate, export)
all: download validate panel benchmark

setup:
	uv sync

download:
	$(PF) download

validate:
	$(PF) validate

panel:
	$(PF) panel

benchmark:
	$(PF) benchmark

ensemble:
	$(PF) ensemble

report:
	$(PF) report

## Lock the model choice (folds 1-6 only), then score it on holdout folds 7-8
select:
	$(PF) select

holdout:
	$(PF) holdout

## Conformal 80%/95% intervals: calibrated on folds 1-6, checked on 7-8
calibrate:
	$(PF) calibrate

## Retrain on all data, forecast the 16 test days, write app/data
final:
	$(PF) final

## Promotion what-if: refit the Mac members and forecast again with no promotions
scenario:
	$(PF) scenario

export:
	$(PF) export

## Run the read-only app locally (needs: uv sync --extra app)
app:
	cd app && uv run streamlit run streamlit_app.py --server.address 127.0.0.1

## Build and run the app image as deployed (needs Docker, e.g. Colima)
docker-app:
	docker build -t promo-forecast-app:local app
	docker run --rm -p 7860:7860 promo-forecast-app:local

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

## Colab: rebuild the notebook, and zip the source (no data) for upload
notebook:
	uv run python scripts/build_colab_notebook.py

colab-bundle:
	mkdir -p dist
	git archive --format=zip --add-virtual-file=COMMIT:$$(git rev-parse --short HEAD) -o dist/promo-forecast-src.zip HEAD -- . ':!results'
	@echo "Upload dist/promo-forecast-src.zip in the Colab notebook"

## Colab: zip the raw competition CSVs for a private upload (never committed)
data-bundle:
	mkdir -p dist
	rm -f dist/favorita-raw-data.zip dist/favorita-raw-data.zip.part-*
	cd data/raw && zip -q -j ../../dist/favorita-raw-data.zip train.csv test.csv stores.csv oil.csv holidays_events.csv transactions.csv
	cd dist && split -b 9m favorita-raw-data.zip favorita-raw-data.zip.part-
	@echo "Upload dist/favorita-raw-data.zip (or all its .part-* files together) in the Colab notebook"
