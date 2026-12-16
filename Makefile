PYTHON ?= python3
RUFF ?= ruff

.PHONY: test lint check train bridge app-test app-run app-build

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(RUFF) check .

check: lint test

train:
	$(PYTHON) -m ink2text.inknet.train --epochs 4 --batch-size 256 --output inknet_byclass.pth

bridge:
	$(PYTHON) -m ink2text.bridge --serve --checkpoint inknet_byclass.pth

app-test:
	$(MAKE) -C apps/Ink2Text test

app-build:
	$(MAKE) -C apps/Ink2Text build

app-run:
	$(MAKE) -C apps/Ink2Text run
