import AppKit
import SwiftUI

/// Protects the main drawing window from closing with unsaved changes.
///
/// SwiftUI owns the window delegate, so this proxy forwards every delegate
/// callback to SwiftUI's delegate and only intercepts `windowShouldClose(_:)`.
/// AppKit calls that method for the red close button, the Close Window menu
/// item, and programmatic `performClose(_:)`, so all close routes share the
/// same Save / Don't Save / Cancel prompt.
@MainActor
final class WindowCloseGuard: NSObject, NSWindowDelegate {
    private weak var originalDelegate: NSWindowDelegate?
    private let shouldClose: () -> Bool

    init(originalDelegate: NSWindowDelegate?, shouldClose: @escaping () -> Bool) {
        self.originalDelegate = originalDelegate
        self.shouldClose = shouldClose
        super.init()
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        guard shouldClose() else { return false }
        guard let originalDelegate,
              let originalShouldClose = originalDelegate.windowShouldClose else {
            return true
        }
        return originalShouldClose(sender)
    }

    override func responds(to aSelector: Selector!) -> Bool {
        if super.responds(to: aSelector) { return true }
        return (originalDelegate as AnyObject?)?.responds?(to: aSelector) ?? false
    }

    override func forwardingTarget(for aSelector: Selector!) -> Any? {
        if super.responds(to: aSelector) { return nil }
        if let originalDelegate,
           (originalDelegate as AnyObject).responds?(to: aSelector) == true {
            return originalDelegate
        }
        return nil
    }
}

/// Installs a `WindowCloseGuard` on the SwiftUI window that hosts this view.
struct WindowCloseGuardView: NSViewRepresentable {
    let shouldClose: () -> Bool

    func makeCoordinator() -> Coordinator {
        Coordinator(shouldClose: shouldClose)
    }

    func makeNSView(context: Context) -> HostView {
        let view = HostView()
        view.onWindowChange = { [weak coordinator = context.coordinator] window in
            coordinator?.attach(to: window)
        }
        return view
    }

    func updateNSView(_ nsView: HostView, context: Context) {
        context.coordinator.shouldClose = shouldClose
        if let window = nsView.window {
            context.coordinator.attach(to: window)
        }
    }

    @MainActor
    final class Coordinator {
        var shouldClose: () -> Bool
        private weak var window: NSWindow?
        private var guardDelegate: WindowCloseGuard?

        init(shouldClose: @escaping () -> Bool) {
            self.shouldClose = shouldClose
        }

        func attach(to window: NSWindow?) {
            guard let window else { return }
            if self.window !== window {
                self.window = window
                guardDelegate = nil
            }
            if guardDelegate == nil || window.delegate !== guardDelegate {
                let existing = window.delegate === guardDelegate ? nil : window.delegate
                let guardDelegate = WindowCloseGuard(
                    originalDelegate: existing,
                    shouldClose: { [weak self] in self?.shouldClose() ?? true }
                )
                self.guardDelegate = guardDelegate
                window.delegate = guardDelegate
            }
        }
    }

    final class HostView: NSView {
        var onWindowChange: ((NSWindow?) -> Void)?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            onWindowChange?(window)
        }
    }
}
