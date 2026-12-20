import AppKit
import Ink2TextCore
import Ink2TextStudio
import UniformTypeIdentifiers

/// File-menu behavior for local `.ink2text` drawings. All panels and alerts
/// run on the main actor; files never leave the machine.
@MainActor
enum DocumentActions {
    static func newDocument(_ studio: StudioModel) {
        guard confirmDiscardChanges(studio) else { return }
        studio.newDocument()
    }

    static func open(_ studio: StudioModel) {
        guard confirmDiscardChanges(studio) else { return }

        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.ink2TextDocument]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.message = "Open a local Ink2Text drawing"

        guard panel.runModal() == .OK, let url = panel.url else { return }
        load(url, in: studio)
    }

    /// Open one local drawing URL, prompting first if the current drawing has
    /// unsaved changes. Also used when macOS delivers a file-open event.
    static func open(_ url: URL, in studio: StudioModel) {
        guard confirmDiscardChanges(studio) else { return }
        load(url, in: studio)
        bringDrawingWindowForward()
    }

    private static func bringDrawingWindowForward() {
        NSApp.activate(ignoringOtherApps: true)
        NSApp.windows
            .first { $0.isVisible && !($0 is NSPanel) }?
            .makeKeyAndOrderFront(nil)
    }

    private static func load(_ url: URL, in studio: StudioModel) {
        do {
            let file = try InkDocumentFile.load(from: url)
            try studio.load(file, from: url)
        } catch {
            presentError(error, title: "Could not open drawing")
        }
    }

    @discardableResult
    static func save(_ studio: StudioModel) -> Bool {
        if let url = studio.documentURL {
            return write(studio, to: url)
        }
        return saveAs(studio)
    }

    @discardableResult
    static func saveAs(_ studio: StudioModel) -> Bool {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.ink2TextDocument]
        panel.nameFieldStringValue = "\(studio.documentName).\(InkDocumentFile.fileExtension)"
        panel.isExtensionHidden = false
        panel.canCreateDirectories = true
        panel.message = "Save this drawing on this Mac"

        guard panel.runModal() == .OK, let url = panel.url else { return false }
        return write(studio, to: url)
    }

    /// Ask before replacing or quitting a drawing with unsaved changes.
    /// Returns false only when the user cancels or cancelling a save fails.
    static func confirmDiscardChanges(_ studio: StudioModel) -> Bool {
        guard studio.hasUnsavedChanges else { return true }

        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Save changes to “\(studio.documentName)”?"
        alert.informativeText = "Your changes will be lost if you don’t save them."
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Don’t Save")
        alert.addButton(withTitle: "Cancel")

        switch alert.runModal() {
        case .alertFirstButtonReturn:
            return save(studio)
        case .alertSecondButtonReturn:
            return true
        default:
            return false
        }
    }

    private static func write(_ studio: StudioModel, to url: URL) -> Bool {
        let destination = normalizedURL(url)
        do {
            try studio.documentFile().write(to: destination)
            studio.markSaved(to: destination)
            return true
        } catch {
            presentError(error, title: "Could not save drawing")
            return false
        }
    }

    private static func normalizedURL(_ url: URL) -> URL {
        guard url.pathExtension.lowercased() != InkDocumentFile.fileExtension else {
            return url
        }
        return url.appendingPathExtension(InkDocumentFile.fileExtension)
    }

    private static func presentError(_ error: Error, title: String) {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = title
        alert.informativeText = error.localizedDescription
        alert.addButton(withTitle: "OK")
        alert.runModal()
    }
}
