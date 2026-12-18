PYTHON ?= python3
RUFF ?= ruff
FIXTURES ?=
CHECKPOINT ?= inknet_byclass.pth
EVAL_ARGS ?=

.PHONY: test lint check train bridge export export-coreml eval app-test app-smoke app-run app-build app-bundle app-package app-dev app-dev-install app-xcode

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(RUFF) check .

check: lint test

train:
	$(PYTHON) -m ink2text.inknet.train --epochs 4 --batch-size 256 --output inknet_byclass.pth

bridge:
	$(PYTHON) -m ink2text.bridge --serve --checkpoint inknet_byclass.pth

export:
	$(PYTHON) -m ink2text.inknet.model --checkpoint inknet_byclass.pth --onnx inknet_byclass.onnx

export-coreml:
	$(PYTHON) -m ink2text.inknet.model --checkpoint inknet_byclass.pth --coreml inknet_byclass.mlpackage

# Offline evaluation on local JSONL fixtures. Set CHECKPOINT= to skip Python,
# e.g. EVAL_ARGS="--native-eval auto --model inknet_byclass.mlpackage".
eval:
	@test -n "$(FIXTURES)" || { echo "usage: make eval FIXTURES=path/to/fixtures.jsonl [CHECKPOINT=inknet_byclass.pth] [EVAL_ARGS='...']" >&2; exit 2; }
	$(PYTHON) -m ink2text.evaluation "$(FIXTURES)" $(if $(CHECKPOINT),--checkpoint "$(CHECKPOINT)") $(EVAL_ARGS)

app-test:
	$(MAKE) -C apps/Ink2Text test

app-smoke:
	$(MAKE) -C apps/Ink2Text smoke

app-build:
	$(MAKE) -C apps/Ink2Text build

app-run:
	$(MAKE) -C apps/Ink2Text run

app-bundle:
	$(MAKE) -C apps/Ink2Text bundle

app-package:
	$(MAKE) -C apps/Ink2Text package

app-dev:
	$(MAKE) -C apps/Ink2Text dev

app-dev-install:
	$(MAKE) -C apps/Ink2Text dev-install

app-xcode:
	$(MAKE) -C apps/Ink2Text xcode
