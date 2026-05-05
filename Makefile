.PHONY: install data train eval serve ui test lint format clean help

PYTHON ?= python3

help:
	@echo "Common targets:"
	@echo "  make install    Editable install with [mlx,ui,dev] extras"
	@echo "  make data       Download + format the training corpus"
	@echo "  make train      LoRA fine-tune (Apple Silicon only)"
	@echo "  make eval       Run the three-mode eval harness"
	@echo "  make serve      Launch the FastAPI server on :8000"
	@echo "  make ui         Launch the Streamlit playground on :8501"
	@echo "  make test       Run the test suite"
	@echo "  make lint       Run ruff + mypy"
	@echo "  make format     Run ruff format"
	@echo "  make clean      Remove caches and build artefacts"

install:
	$(PYTHON) -m pip install -e ".[mlx,ui,dev]"

data:
	$(PYTHON) -m data.prepare

train:
	$(PYTHON) -m tinysql.train --config configs/lora.yaml

eval:
	tinysql eval --test-file data/processed/test.jsonl --adapter adapters/tinysql

serve:
	bash scripts/serve.sh

ui:
	streamlit run app/streamlit_app.py

test:
	pytest

lint:
	ruff check src tests data
	mypy src/tinysql

format:
	ruff format src tests data app

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
