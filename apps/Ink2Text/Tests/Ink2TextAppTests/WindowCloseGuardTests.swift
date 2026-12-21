import AppKit
import XCTest
@testable import Ink2Text

@MainActor
private final class RecordingWindowDelegate: NSObject, NSWindowDelegate {
    var shouldCloseResult = true
    var closeRequests = 0
    var willCloseNotifications = 0

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        closeRequests += 1
        return shouldCloseResult
    }

    func windowWillClose(_ notification: Notification) {
        willCloseNotifications += 1
    }
}

@MainActor
final class WindowCloseGuardTests: XCTestCase {
    func testGuardPromptsAndHonorsCancel() {
        let window = NSWindow()
        let original = RecordingWindowDelegate()
        var allowClose = false
        var prompts = 0
        let guardDelegate = WindowCloseGuard(originalDelegate: original) {
            prompts += 1
            return allowClose
        }

        XCTAssertFalse(guardDelegate.windowShouldClose(window))
        XCTAssertEqual(prompts, 1)
        XCTAssertEqual(original.closeRequests, 0)

        allowClose = true
        XCTAssertTrue(guardDelegate.windowShouldClose(window))
        XCTAssertEqual(prompts, 2)
        XCTAssertEqual(original.closeRequests, 1)
        XCTAssertEqual(original.shouldCloseResult, true)
    }

    func testGuardHonorsOriginalDelegateVetoAfterPrompt() {
        let window = NSWindow()
        let original = RecordingWindowDelegate()
        original.shouldCloseResult = false
        let guardDelegate = WindowCloseGuard(originalDelegate: original) { true }

        XCTAssertFalse(guardDelegate.windowShouldClose(window))
        XCTAssertEqual(original.closeRequests, 1)
    }

    func testGuardForwardsOtherDelegateCallbacksToOriginal() {
        let window = NSWindow()
        let original = RecordingWindowDelegate()
        let guardDelegate = WindowCloseGuard(originalDelegate: original) { true }
        let notification = Notification(
            name: NSWindow.willCloseNotification,
            object: window
        )

        XCTAssertTrue(
            guardDelegate.responds(to: #selector(NSWindowDelegate.windowWillClose(_:)))
        )
        XCTAssertTrue(
            guardDelegate.forwardingTarget(
                for: #selector(NSWindowDelegate.windowWillClose(_:))
            ) as AnyObject === original
        )
        guardDelegate.perform(
            #selector(NSWindowDelegate.windowWillClose(_:)),
            with: notification
        )
        XCTAssertEqual(original.willCloseNotifications, 1)
    }

    func testCoordinatorInstallsGuardAndKeepsForwarding() {
        let window = NSWindow()
        let original = RecordingWindowDelegate()
        window.delegate = original
        let coordinator = WindowCloseGuardView.Coordinator { true }

        coordinator.attach(to: window)
        XCTAssertTrue(window.delegate is WindowCloseGuard)
        guard let installed = window.delegate as? WindowCloseGuard else {
            return XCTFail("expected WindowCloseGuard to be installed")
        }

        let notification = Notification(
            name: NSWindow.willCloseNotification,
            object: window
        )
        installed.perform(
            #selector(NSWindowDelegate.windowWillClose(_:)),
            with: notification
        )
        XCTAssertEqual(original.willCloseNotifications, 1)

        let sameGuard = window.delegate
        coordinator.attach(to: window)
        XCTAssertTrue(window.delegate === sameGuard)
        XCTAssertEqual(original.willCloseNotifications, 1)
    }
}
