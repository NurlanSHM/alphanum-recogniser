XCODE_DEVELOPER := /Applications/Xcode.app/Contents/Developer
# Xcode's Developer dir has xctest; CommandLineTools does not. Use Xcode when
# it is installed unless DEVELOPER_DIR already points at a full Xcode.
ifneq ($(wildcard $(DEVELOPER_DIR)/usr/bin/xctest),)
else ifneq ($(wildcard $(XCODE_DEVELOPER)/usr/bin/xctest),)
export DEVELOPER_DIR := $(XCODE_DEVELOPER)
endif

CONFIGURATION ?= release
ALLOW_MISSING_MODEL ?= 0
CODESIGN_IDENTITY ?= -
NOTARY_PROFILE ?=
NOTARY_KEY ?=
NOTARY_KEY_ID ?=
NOTARY_ISSUER ?=
BUILD_NUMBER ?=
MODEL ?=
PACKAGER := ./Packaging/package-app.sh
PACKAGE_ARGS = --configuration "$(CONFIGURATION)" $(if $(MODEL),--model "$(MODEL)")

.PHONY: build test test-all smoke run clean bundle package dev dev-install xcode

bundle package: export CONFIGURATION := $(CONFIGURATION)
bundle package: export ALLOW_MISSING_MODEL := $(ALLOW_MISSING_MODEL)
bundle package: export CODESIGN_IDENTITY := $(CODESIGN_IDENTITY)
bundle package: export NOTARY_PROFILE := $(NOTARY_PROFILE)
bundle package: export NOTARY_KEY := $(NOTARY_KEY)
bundle package: export NOTARY_KEY_ID := $(NOTARY_KEY_ID)
bundle package: export NOTARY_ISSUER := $(NOTARY_ISSUER)
bundle package: export BUILD_NUMBER := $(BUILD_NUMBER)

build:
	swift build

test:
	swift test

test-all:
	INK2TEXT_INTEGRATION=1 swift test

smoke:
	INK2TEXT_INTEGRATION=1 swift test --filter BridgeIntegrationTests

run:
	swift run Ink2Text

bundle:
	$(PACKAGER) $(PACKAGE_ARGS)

package:
	$(PACKAGER) $(PACKAGE_ARGS) --zip

# Fast local debug build. Writes to dist/dev so it does not replace a release
# bundle, and allows a missing model so the Python bridge can be used while
# iterating on UI code.
dev:
	$(PACKAGER) --configuration debug --allow-missing-model $(if $(MODEL),--model "$(MODEL)") --output "$(CURDIR)/dist/dev"
	open "$(CURDIR)/dist/dev/Ink2Text.app"

# Build, install, and open a standalone debug app in ~/Applications.
dev-install:
	./Packaging/install-dev-app.sh

# Open the Swift package in Xcode for breakpoints and the view debugger.
xcode:
	open "$(CURDIR)/Package.swift"

clean:
	swift package clean
	rm -rf dist
