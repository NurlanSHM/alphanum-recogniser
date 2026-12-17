XCODE_DEVELOPER := /Applications/Xcode.app/Contents/Developer
# Xcode's Developer dir has xctest; CommandLineTools does not. Use Xcode when
# it is installed unless DEVELOPER_DIR already points at a full Xcode.
ifneq ($(wildcard $(DEVELOPER_DIR)/usr/bin/xctest),)
else ifneq ($(wildcard $(XCODE_DEVELOPER)/usr/bin/xctest),)
export DEVELOPER_DIR := $(XCODE_DEVELOPER)
endif

.PHONY: build test test-all smoke run clean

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

clean:
	swift package clean
