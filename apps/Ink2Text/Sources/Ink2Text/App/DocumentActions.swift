import AppKit
import Ink2TextCore
import Ink2TextNative
import Ink2TextStudio
import UniformTypeIdentifiers

/// File-menu behavior for local `.ink2text` drawings. All panels and alerts
/// run on the main actor; files never leave the machine.
@MainActor
enum DocumentActions {
    enum UnsavedChangesDecision: Equatable {
        case proceed
        case discard
        case cancel
    }

    enum UnsavedChangesChoice: Equatable {
        case save
        case discard
        case cancel
    }

    static func newDocument(_ studio: StudioModel, recent: RecentDrawingStore) {
        guard confirmDiscardChanges(studio, recent: recent) else { return }
        studio.newDocument()
    }

    static func open(_ studio: StudioModel, recent: RecentDrawingStore) {
        guard confirmDiscardChanges(studio, recent: recent) else { return }

        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.ink2TextDocument]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.message = "Open a local Ink2Text drawing"

        guard panel.runModal() == .OK, let url = panel.url else { return }
        load(url, in: studio, recent: recent)
    }

    /// Open one local drawing URL, prompting first if the current drawing has
    /// unsaved changes. Also used for recent items and macOS file-open events.
    static func open(_ url: URL, in studio: StudioModel, recent: RecentDrawingStore) {
        guard confirmDiscardChanges(studio, recent: recent) else { return }
        load(url, in: studio, recent: recent)
        bringDrawingWindowForward()
    }

    /// Open the first local `.ink2text` file from a Finder drag. Other dropped
    /// URLs are ignored so the system keeps its normal drop behaviour for them.
    @discardableResult
    static func openDropped(
        _ urls: [URL],
        in studio: StudioModel,
        recent: RecentDrawingStore
    ) -> Bool {
        openDropped(urls) { url in
            open(url, in: studio, recent: recent)
        }
    }

    /// Choose the first dropped local drawing URL and schedule its opener.
    /// Kept separate from window activation so tests can verify acceptance
    /// and rejection without launching the app UI.
    @discardableResult
    static func openDropped(
        _ urls: [URL],
        open: @escaping @MainActor (URL) -> Void
    ) -> Bool {
        guard let url = urls.first(where: InkDocumentFile.isDrawingFileURL) else {
            return false
        }
        Task { @MainActor in
            open(url)
        }
        return true
    }

    private static func bringDrawingWindowForward() {
        NSApp.activate(ignoringOtherApps: true)
        NSApp.windows
            .first { $0.isVisible && !($0 is NSPanel) }?
            .makeKeyAndOrderFront(nil)
    }

    private static func load(
        _ url: URL,
        in studio: StudioModel,
        recent: RecentDrawingStore
    ) {
        if case let .failure(error) = loadDrawing(url, in: studio, recent: recent) {
            presentError(error, title: "Could not open drawing")
        }
    }

    /// Load a local drawing without presenting an alert. A file that no longer
    /// exists is removed from Open Recent; validation and I/O errors on an
    /// existing file leave the recent entry untouched.
    @discardableResult
    static func loadDrawing(
        _ url: URL,
        in studio: StudioModel,
        recent: RecentDrawingStore
    ) -> Result<Void, Error> {
        do {
            let file = try InkDocumentFile.load(from: url)
            try studio.load(file, from: url)
            recent.record(url)
            return .success(())
        } catch {
            if !FileManager.default.fileExists(atPath: url.path) {
                recent.remove(url)
            }
            return .failure(error)
        }
    }

    @discardableResult
    static func save(_ studio: StudioModel, recent: RecentDrawingStore) -> Bool {
        if let url = studio.documentURL {
            return write(studio, to: url, recent: recent)
        }
        return saveAs(studio, recent: recent)
    }

    @discardableResult
    static func saveAs(_ studio: StudioModel, recent: RecentDrawingStore) -> Bool {
        saveAs(studio, recent: recent) {
            chooseSaveURL(
                allowedContentType: .ink2TextDocument,
                name: "\(studio.documentName).\(InkDocumentFile.fileExtension)",
                message: "Save this drawing on this Mac"
            )
        }
    }

    @discardableResult
    static func saveAs(
        _ studio: StudioModel,
        recent: RecentDrawingStore,
        chooseURL: () -> URL?
    ) -> Bool {
        guard let url = chooseURL() else { return false }
        return write(studio, to: url, recent: recent)
    }

    /// Write a snapshot of the current drawing to a separate local file.
    /// The current document keeps its file association, unsaved marker, and
    /// undo history; the copy is still recorded in Open Recent.
    @discardableResult
    static func writeCopy(
        _ studio: StudioModel,
        to url: URL,
        recent: RecentDrawingStore
    ) -> Bool {
        let destination = normalizedURL(url)
        do {
            try studio.documentFile().write(to: destination)
            recent.record(destination)
            return true
        } catch {
            presentError(error, title: "Could not save a copy")
            return false
        }
    }

    static func saveCopy(_ studio: StudioModel, recent: RecentDrawingStore) {
        saveCopy(studio, recent: recent) {
            chooseSaveURL(
                allowedContentType: .ink2TextDocument,
                name: "\(studio.documentName) copy.\(InkDocumentFile.fileExtension)",
                message: "Save a copy of this drawing on this Mac"
            )
        }
    }

    @discardableResult
    static func saveCopy(
        _ studio: StudioModel,
        recent: RecentDrawingStore,
        chooseURL: () -> URL?
    ) -> Bool {
        guard let url = chooseURL() else { return false }
        return writeCopy(studio, to: url, recent: recent)
    }

    /// Reload the current local drawing from disk after confirming that any
    /// unsaved edits can be discarded. The saved file is authoritative.
    static func revertToSaved(_ studio: StudioModel, recent: RecentDrawingStore) {
        revertToSaved(studio, recent: recent) {
            confirmDiscardChanges(studio, recent: recent)
        }
    }

    /// Revert after an explicit confirmation decision; returns false for an
    /// untitled drawing or when the caller cancels, without changing state.
    @discardableResult
    static func revertToSaved(
        _ studio: StudioModel,
        recent: RecentDrawingStore,
        confirm: () -> Bool
    ) -> Bool {
        guard let url = studio.documentURL else { return false }
        guard confirm() else { return false }
        load(url, in: studio, recent: recent)
        return true
    }

    /// Write the displayed text (live recognition or local edit) to a local
    /// plain-text file. This does not alter the drawing or its unsaved state.
    static func exportText(_ studio: StudioModel) {
        let text = studio.text
        guard !text.isEmpty else {
            presentMessage(
                "Recognise or enter text before exporting.",
                title: "Nothing to export"
            )
            return
        }

        guard let url = chooseSaveURL(
            allowedContentType: .plainText,
            name: "\(studio.documentName).txt",
            message: "Export the displayed text on this Mac"
        ) else {
            return
        }
        writeText(text, to: url)
    }

    @discardableResult
    static func writeText(_ text: String, to url: URL) -> Bool {
        let destination = normalizedURL(url, withExtension: "txt")
        do {
            try Data(text.utf8).write(to: destination, options: .atomic)
            return true
        } catch {
            presentError(error, title: "Could not export text")
            return false
        }
    }

    /// Save the current drawing and displayed text as one labelled JSON Lines
    /// fixture for the offline evaluation harness. The file stays local.
    static func exportEvaluationFixture(_ studio: StudioModel) {
        guard !studio.strokes.isEmpty else {
            presentMessage(
                "Draw a handwriting sample before exporting an evaluation fixture.",
                title: "Nothing to export"
            )
            return
        }
        guard !studio.text.isEmpty else {
            presentMessage(
                "Wait for recognition or enter the expected text before exporting an evaluation fixture.",
                title: "No expected text"
            )
            return
        }

        let fixture = InkEvaluationFixture(
            id: "app-\(UUID().uuidString.lowercased())",
            expected: studio.text,
            document: studio.documentFile().document,
            tags: ["app-export"],
            source: "Ink2Text macOS app"
        )
        let data: Data
        do {
            data = try fixture.encodedJSONLine()
        } catch {
            presentError(error, title: "Could not export evaluation fixture")
            return
        }

        guard let url = chooseSaveURL(
            allowedContentType: .ink2TextEvaluationFixture,
            name: "\(studio.documentName)-evaluation.jsonl",
            message: "Export a labelled fixture for local evaluation"
        ) else {
            return
        }
        do {
            try data.write(to: normalizedURL(url, withExtension: "jsonl"), options: .atomic)
        } catch {
            presentError(error, title: "Could not export evaluation fixture")
        }
    }

    /// Whether File > Revert to Saved applies to the current drawing.
    static func canRevertToSaved(_ studio: StudioModel) -> Bool {
        studio.documentURL != nil
    }

    /// Whether File > Export Text… has text to write.
    static func canExportText(_ studio: StudioModel) -> Bool {
        !studio.text.isEmpty
    }

    /// Ask before replacing or quitting a drawing with unsaved changes.
    /// Returns false only when the user cancels or cancelling a save fails.
    static func confirmDiscardChanges(
        _ studio: StudioModel,
        recent: RecentDrawingStore
    ) -> Bool {
        confirmDiscardChanges(
            studio,
            prompt: { promptUnsavedChanges(for: studio) },
            save: { save(studio, recent: recent) }
        )
    }

    static func confirmDiscardChanges(
        _ studio: StudioModel,
        prompt: () -> UnsavedChangesChoice,
        save: () -> Bool
    ) -> Bool {
        decisionForUnsavedChanges(
            hasUnsavedChanges: studio.hasUnsavedChanges,
            prompt: prompt,
            save: save
        ) != .cancel
    }

    /// Ask before closing the drawing window. A discarded document is reset to
    /// a blank untitled drawing so re-opening the window does not resurrect
    /// the changes the user chose not to save.
    static func confirmCloseWindow(
        _ studio: StudioModel,
        recent: RecentDrawingStore
    ) -> Bool {
        confirmCloseWindow(
            studio,
            prompt: { promptUnsavedChanges(for: studio) },
            save: { save(studio, recent: recent) }
        )
    }

    static func confirmCloseWindow(
        _ studio: StudioModel,
        prompt: () -> UnsavedChangesChoice,
        save: () -> Bool
    ) -> Bool {
        let decision = decisionForUnsavedChanges(
            hasUnsavedChanges: studio.hasUnsavedChanges,
            prompt: prompt,
            save: save
        )
        return applyCloseWindowDecision(decision, to: studio)
    }

    /// Reset a discarded document before allowing close; cancelled documents
    /// keep their unsaved changes.
    static func applyCloseWindowDecision(
        _ decision: UnsavedChangesDecision,
        to studio: StudioModel
    ) -> Bool {
        switch decision {
        case .proceed:
            return true
        case .discard:
            studio.newDocument()
            return true
        case .cancel:
            return false
        }
    }

    /// Resolve Save / Don't Save / Cancel without presenting an alert.
    static func decisionForUnsavedChanges(
        hasUnsavedChanges: Bool,
        prompt: () -> UnsavedChangesChoice,
        save: () -> Bool
    ) -> UnsavedChangesDecision {
        guard hasUnsavedChanges else { return .proceed }
        switch prompt() {
        case .save:
            return save() ? .proceed : .cancel
        case .discard:
            return .discard
        case .cancel:
            return .cancel
        }
    }

    private static func promptUnsavedChanges(for studio: StudioModel) -> UnsavedChangesChoice {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Save changes to “\(studio.documentName)”?"
        alert.informativeText = "Your changes will be lost if you don’t save them."
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Don’t Save")
        alert.addButton(withTitle: "Cancel")

        switch alert.runModal() {
        case .alertFirstButtonReturn:
            return .save
        case .alertSecondButtonReturn:
            return .discard
        default:
            return .cancel
        }
    }

    private static func chooseSaveURL(
        allowedContentType: UTType,
        name: String,
        message: String
    ) -> URL? {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [allowedContentType]
        panel.nameFieldStringValue = name
        panel.isExtensionHidden = false
        panel.canCreateDirectories = true
        panel.message = message
        guard panel.runModal() == .OK else { return nil }
        return panel.url
    }

    private static func write(
        _ studio: StudioModel,
        to url: URL,
        recent: RecentDrawingStore
    ) -> Bool {
        let destination = normalizedURL(url)
        do {
            try studio.documentFile().write(to: destination)
            studio.markSaved(to: destination)
            recent.record(destination)
            return true
        } catch {
            presentError(error, title: "Could not save drawing")
            return false
        }
    }

    private static func normalizedURL(
        _ url: URL,
        withExtension fileExtension: String = InkDocumentFile.fileExtension
    ) -> URL {
        guard url.pathExtension.lowercased() != fileExtension else {
            return url
        }
        return url.appendingPathExtension(fileExtension)
    }

    private static func presentMessage(_ message: String, title: String) {
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        alert.runModal()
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
