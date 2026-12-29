import AppKit
import Ink2TextStudio
import SwiftUI
import XCTest
@testable import Ink2Text

@MainActor
final class OffscreenStudioHarnessTests: XCTestCase {
    private func isolatedDefaults() -> (UserDefaults, String) {
        let suite = "OffscreenStudioHarnessTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return (defaults, suite)
    }

    private func makeOffscreenWindow<Content: View>(
        hosting: NSHostingView<Content>
    ) -> NSWindow {
        hosting.frame = NSRect(x: 0, y: 0, width: 1180, height: 760)
        let window = NSWindow(
            contentRect: hosting.frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        window.isReleasedWhenClosed = false
        window.contentView = hosting
        hosting.layoutSubtreeIfNeeded()
        return window
    }

    private func spinUntil(_ condition: () -> Bool, timeout: TimeInterval = 0.5) {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition(), Date() < deadline {
            RunLoop.main.run(until: Date().addingTimeInterval(0.005))
        }
    }

    func testStudioViewHostsOffscreenWithWindowTitleAndCloseGuard() {
        let application = NSApplication.shared
        application.setActivationPolicy(.prohibited)
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = StudioModel(defaults: defaults)
        let recent = RecentDrawingStore(defaults: defaults)
        let hosting = NSHostingView(
            rootView: StudioView()
                .environment(studio)
                .environment(recent)
        )
        let window = makeOffscreenWindow(hosting: hosting)
        defer {
            window.delegate = nil
            window.close()
        }
        spinUntil { window.title == studio.windowTitle }

        XCTAssertEqual(window.title, studio.windowTitle)
        XCTAssertTrue(window.delegate is WindowCloseGuard)
        XCTAssertGreaterThan(hosting.bounds.width, 0)
        XCTAssertFalse(hosting.subviews.isEmpty)
        let guardDelegate = window.delegate as? WindowCloseGuard
        XCTAssertEqual(guardDelegate?.windowShouldClose(window), true)
    }

    func testStudioViewBuildsOffscreenWithDropOverlayTargeted() {
        let application = NSApplication.shared
        application.setActivationPolicy(.prohibited)
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = StudioModel(defaults: defaults)
        studio.setTextOverride("Drop target")
        let recent = RecentDrawingStore(defaults: defaults)
        let hosting = NSHostingView(
            rootView: StudioView(initialDropTargeted: true)
                .environment(studio)
                .environment(recent)
        )
        let window = makeOffscreenWindow(hosting: hosting)
        defer {
            window.delegate = nil
            window.close()
        }
        spinUntil { window.title == studio.windowTitle }

        XCTAssertEqual(window.title, studio.windowTitle)
        XCTAssertTrue(window.delegate is WindowCloseGuard)
        XCTAssertFalse(hosting.subviews.isEmpty)
        XCTAssertEqual(
            StudioDropOverlay.accessibilityLabel,
            "Drop a local Ink2Text drawing to open it"
        )
        XCTAssertEqual(StudioDropOverlay.hint, "Drop .ink2text drawing to open")

        let renderer = ImageRenderer(
            content: StudioDropOverlay().frame(width: 320, height: 130)
        )
        renderer.scale = 1
        XCTAssertNotNil(renderer.nsImage)
    }
}
