PYTHON ?= python3
RUFF ?= ruff

.PHONY: run test lint check

run:
	$(PYTHON) charnet_studio.py

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(RUFF) check .

check: lint test
