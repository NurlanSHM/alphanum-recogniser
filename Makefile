PYTHON ?= python3
RUFF ?= ruff

.PHONY: test lint check train bridge export export-coreml app-test app-smoke app-run app-build app-bundle app-package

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
