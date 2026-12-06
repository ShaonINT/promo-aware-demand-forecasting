PF := uv run promo-forecast

.PHONY: all setup download validate panel benchmark test lint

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

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .
