# Convenience commands. On Windows, run these from Git Bash (make is optional).
PY ?= python

.PHONY: setup run test report clean

setup:
	$(PY) -m venv .venv
	./.venv/Scripts/python.exe -m pip install --upgrade pip || .venv/bin/python -m pip install --upgrade pip
	./.venv/Scripts/python.exe -m pip install -r requirements.txt || .venv/bin/python -m pip install -r requirements.txt
	@echo "Copy .env.example to .env and add APIFY_TOKEN and EXA_API_KEY"

run:
	$(PY) run_pipeline.py --exchange all

test:
	$(PY) -m pytest -q

report:
	$(PY) run_pipeline.py --exchange all --stages report

clean:
	rm -rf data/processed/*.parquet data/processed/*.csv reports/*.html
