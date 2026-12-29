import XCTest
import Ink2TextCore
import Ink2TextStudio
@testable import Ink2Text

@MainActor
final class DocumentActionsTests: XCTestCase {
    private func isolatedDefaults() -> (UserDefaults, String) {
        let suite = "Ink2TextAppTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return (defaults, suite)
    }

    private func document() -> InkCanvasDocument {
        InkCanvasDocument(
            documentID: "disk-doc",
            width: 900,
            height: 700,
            brushSize: 5,
            strokes: [
                InkStroke(
                    id: "s1",
                    width: 5,
                    points: [InkPoint(x: 10, y: 10), InkPoint(x: 40, y: 50)]
                )
            ]
        )
    }

    func testWriteTextWritesDisplayedTextExactlyAndNormalizesExtension() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let requestedURL = directory.appendingPathComponent("notes")
        let expectedURL = requestedURL.appendingPathExtension("txt")
        let text = "Hi, Ink2Text!\nLine two — café.\n"

        XCTAssertTrue(DocumentActions.writeText(text, to: requestedURL))

        XCTAssertTrue(FileManager.default.fileExists(atPath: expectedURL.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: requestedURL.path))
        XCTAssertEqual(try String(contentsOf: expectedURL, encoding: .utf8), text)
    }

    func testWriteTextOverwritesExistingTxtFile() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("notes.TXT")
        try Data("old".utf8).write(to: url)

        XCTAssertTrue(DocumentActions.writeText("new", to: url))

        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), "new")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: directory.path), ["notes.TXT"])
    }

    func testWriteCopyWritesSnapshotWithoutChangingCurrentDocument() throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let originalURL = directory.appendingPathComponent("original.ink2text")
        let copyURL = directory.appendingPathComponent("copy.ink2text")

        let studio = StudioModel()
        studio.addStroke(points: [InkPoint(x: 1, y: 2), InkPoint(x: 3, y: 4)])
        try studio.documentFile().write(to: originalURL)
        studio.markSaved(to: originalURL)
        studio.setTextOverride("Edited after save")
        XCTAssertTrue(studio.hasUnsavedChanges)
        let recent = RecentDrawingStore(defaults: defaults)

        XCTAssertTrue(DocumentActions.writeCopy(studio, to: copyURL, recent: recent))

        let copy = try InkDocumentFile.load(from: copyURL)
        XCTAssertEqual(copy.textOverride, "Edited after save")
        XCTAssertEqual(copy.document.strokes.count, 1)
        XCTAssertEqual(studio.documentURL?.standardizedFileURL.path, originalURL.standardizedFileURL.path)
        XCTAssertTrue(studio.hasUnsavedChanges)
        XCTAssertEqual(studio.text, "Edited after save")
        XCTAssertEqual(recent.urls.map(\.path), [copyURL.standardizedFileURL.path])
    }

    func testWriteCopyNormalizesExtensionAndLeavesUntitledDocumentUntitled() throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let requestedURL = directory.appendingPathComponent("snapshot")
        let expectedURL = requestedURL.appendingPathExtension(InkDocumentFile.fileExtension)

        let studio = StudioModel()
        studio.addStroke(points: [InkPoint(x: 5, y: 6), InkPoint(x: 7, y: 8)])
        let recent = RecentDrawingStore(defaults: defaults)

        XCTAssertTrue(DocumentActions.writeCopy(studio, to: requestedURL, recent: recent))

        XCTAssertNil(studio.documentURL)
        XCTAssertTrue(studio.hasUnsavedChanges)
        XCTAssertTrue(FileManager.default.fileExists(atPath: expectedURL.path))
        XCTAssertEqual(recent.urls.map(\.path), [expectedURL.standardizedFileURL.path])
        let copy = try InkDocumentFile.load(from: expectedURL)
        XCTAssertEqual(copy.document.strokes.count, 1)
    }

    func testRevertToSavedReloadsDiskFileWhenClean() throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("drawing.ink2text")

        let original = InkDocumentFile(
            document: document(),
            textOverride: "Original"
        )
        try original.write(to: url)
        let studio = StudioModel()
        try studio.load(original, from: url)
        let recent = RecentDrawingStore(defaults: defaults)

        let external = InkDocumentFile(
            document: document(),
            textOverride: "Changed on disk",
            options: InkRecognitionOptions(topK: 7)
        )
        try external.write(to: url)
        XCTAssertFalse(studio.hasUnsavedChanges)

        DocumentActions.revertToSaved(studio, recent: recent)

        XCTAssertEqual(studio.text, "Changed on disk")
        XCTAssertEqual(studio.options.topK, 7)
        XCTAssertFalse(studio.hasUnsavedChanges)
        XCTAssertEqual(studio.documentURL?.standardizedFileURL.path, url.standardizedFileURL.path)
        XCTAssertEqual(recent.urls.map(\.path), [url.standardizedFileURL.path])
    }

    func testRevertToSavedDoesNothingForUntitledDrawing() {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = StudioModel()
        studio.addStroke(points: [InkPoint(x: 1, y: 2), InkPoint(x: 3, y: 4)])
        let recent = RecentDrawingStore(defaults: defaults)
        let originalID = studio.documentID

        DocumentActions.revertToSaved(studio, recent: recent)

        XCTAssertEqual(studio.documentID, originalID)
        XCTAssertEqual(studio.strokes.count, 1)
        XCTAssertTrue(studio.hasUnsavedChanges)
        XCTAssertTrue(recent.urls.isEmpty)
    }

    func testDroppedDrawingURLRequiresLocalInk2TextFile() {
        let directory = URL(fileURLWithPath: "/tmp/drawings", isDirectory: true)
        let remote = URL(string: "https://example.com/remote.ink2text")!
        let textFile = directory.appendingPathComponent("notes.txt")
        let drawing = directory.appendingPathComponent("sketch.INK2TEXT")

        XCTAssertFalse(DocumentActions.openDropped([remote, textFile]) { _ in
            XCTFail("non-drawing URLs must not be opened")
        })
        XCTAssertTrue(DocumentActions.openDropped([textFile, remote, drawing]) { _ in })

        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = StudioModel(defaults: defaults)
        let recent = RecentDrawingStore(defaults: defaults)
        XCTAssertFalse(
            DocumentActions.openDropped([remote, textFile], in: studio, recent: recent)
        )
    }

    func testDroppedDrawingOpensFirstLocalDrawingAsynchronously() async {
        let directory = URL(fileURLWithPath: "/tmp/drawings", isDirectory: true)
        let textFile = directory.appendingPathComponent("notes.txt")
        let remote = URL(string: "https://example.com/remote.ink2text")!
        let firstDrawing = directory.appendingPathComponent("first.ink2text")
        let secondDrawing = directory.appendingPathComponent("second.ink2text")
        let opened = expectation(description: "opened dropped drawing")

        let accepted = DocumentActions.openDropped(
            [textFile, remote, firstDrawing, secondDrawing]
        ) { url in
            XCTAssertEqual(url.standardizedFileURL, firstDrawing.standardizedFileURL)
            opened.fulfill()
        }

        XCTAssertTrue(accepted)
        await fulfillment(of: [opened], timeout: 1)
    }

    func testLoadDrawingLoadsFileAndRecordsRecent() throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("drawing.ink2text")
        let file = InkDocumentFile(
            document: document(),
            textOverride: "Loaded",
            options: InkRecognitionOptions(topK: 7)
        )
        try file.write(to: url)
        let studio = StudioModel(defaults: defaults)
        let recent = RecentDrawingStore(defaults: defaults)

        let result = DocumentActions.loadDrawing(url, in: studio, recent: recent)

        guard case .success = result else {
            return XCTFail("expected drawing to load")
        }
        XCTAssertEqual(studio.text, "Loaded")
        XCTAssertEqual(studio.options.topK, 7)
        XCTAssertEqual(studio.documentURL?.standardizedFileURL.path, url.standardizedFileURL.path)
        XCTAssertFalse(studio.hasUnsavedChanges)
        XCTAssertEqual(recent.urls.map(\.path), [url.standardizedFileURL.path])
    }

    func testLoadDrawingRemovesMissingRecentFileWithoutChangingStudio() throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(UUID().uuidString).ink2text")
        let studio = StudioModel(defaults: defaults)
        studio.addStroke(points: [InkPoint(x: 1, y: 2), InkPoint(x: 3, y: 4)])
        let originalID = studio.documentID
        let originalStrokes = studio.strokes
        let recent = RecentDrawingStore(defaults: defaults)
        recent.record(missing)
        XCTAssertEqual(recent.urls.map(\.path), [missing.standardizedFileURL.path])

        let result = DocumentActions.loadDrawing(missing, in: studio, recent: recent)

        guard case .failure = result else {
            return XCTFail("expected missing drawing to fail")
        }
        XCTAssertTrue(recent.urls.isEmpty)
        XCTAssertTrue(RecentDrawingStore(defaults: defaults).urls.isEmpty)
        XCTAssertEqual(studio.documentID, originalID)
        XCTAssertEqual(studio.strokes, originalStrokes)
        XCTAssertTrue(studio.hasUnsavedChanges)
        XCTAssertNil(studio.documentURL)
    }

    func testLoadDrawingKeepsRecentEntryForExistingInvalidFile() throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("broken.ink2text")
        try Data("not a drawing".utf8).write(to: url)
        let studio = StudioModel(defaults: defaults)
        let recent = RecentDrawingStore(defaults: defaults)
        recent.record(url)

        let result = DocumentActions.loadDrawing(url, in: studio, recent: recent)

        guard case .failure = result else {
            return XCTFail("expected invalid drawing to fail")
        }
        XCTAssertEqual(recent.urls.map(\.path), [url.standardizedFileURL.path])
        XCTAssertNil(studio.documentURL)
        XCTAssertFalse(studio.hasUnsavedChanges)
    }

    func testUnsavedChangesDecisionCoversProceedDiscardCancelAndFailedSave() {
        var prompts = 0
        var saves = 0

        let clean = DocumentActions.decisionForUnsavedChanges(
            hasUnsavedChanges: false,
            prompt: {
                prompts += 1
                return .cancel
            },
            save: {
                saves += 1
                return false
            }
        )
        XCTAssertEqual(clean, .proceed)
        XCTAssertEqual(prompts, 0)
        XCTAssertEqual(saves, 0)

        let saved = DocumentActions.decisionForUnsavedChanges(
            hasUnsavedChanges: true,
            prompt: { .save },
            save: {
                saves += 1
                return true
            }
        )
        XCTAssertEqual(saved, .proceed)
        XCTAssertEqual(saves, 1)

        let failedSave = DocumentActions.decisionForUnsavedChanges(
            hasUnsavedChanges: true,
            prompt: { .save },
            save: {
                saves += 1
                return false
            }
        )
        XCTAssertEqual(failedSave, .cancel)
        XCTAssertEqual(saves, 2)

        let discarded = DocumentActions.decisionForUnsavedChanges(
            hasUnsavedChanges: true,
            prompt: { .discard },
            save: {
                saves += 1
                return true
            }
        )
        XCTAssertEqual(discarded, .discard)
        XCTAssertEqual(saves, 2)

        let cancelled = DocumentActions.decisionForUnsavedChanges(
            hasUnsavedChanges: true,
            prompt: { .cancel },
            save: {
                saves += 1
                return true
            }
        )
        XCTAssertEqual(cancelled, .cancel)
        XCTAssertEqual(saves, 2)
    }

    func testConfirmDiscardChangesOnlyAllowsProceedOrDiscard() {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = StudioModel(defaults: defaults)
        let recent = RecentDrawingStore(defaults: defaults)
        studio.addStroke(points: [InkPoint(x: 1, y: 2), InkPoint(x: 3, y: 4)])

        XCTAssertFalse(
            DocumentActions.confirmDiscardChanges(
                studio,
                prompt: { .cancel },
                save: { XCTFail("cancel must not save"); return false }
            )
        )
        XCTAssertTrue(
            DocumentActions.confirmDiscardChanges(
                studio,
                prompt: { .discard },
                save: { XCTFail("discard must not save"); return false }
            )
        )
        XCTAssertFalse(
            DocumentActions.confirmDiscardChanges(
                studio,
                prompt: { .save },
                save: { false }
            )
        )
        XCTAssertTrue(
            DocumentActions.confirmDiscardChanges(
                studio,
                prompt: { .save },
                save: { true }
            )
        )
        XCTAssertEqual(studio.strokes.count, 1)
        XCTAssertTrue(studio.hasUnsavedChanges)
        XCTAssertTrue(recent.urls.isEmpty)
    }

    func testConfirmCloseWindowResetsDiscardedDrawingButKeepsCancelled() {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let recent = RecentDrawingStore(defaults: defaults)

        let discarded = StudioModel(defaults: defaults)
        discarded.addStroke(points: [InkPoint(x: 1, y: 2), InkPoint(x: 3, y: 4)])
        discarded.setTextOverride("Unsaved")
        let discardedID = discarded.documentID
        XCTAssertTrue(
            DocumentActions.confirmCloseWindow(
                discarded,
                prompt: { .discard },
                save: { XCTFail("discard must not save"); return false }
            )
        )
        XCTAssertNotEqual(discarded.documentID, discardedID)
        XCTAssertTrue(discarded.strokes.isEmpty)
        XCTAssertTrue(discarded.text.isEmpty)
        XCTAssertNil(discarded.documentURL)
        XCTAssertNil(discarded.textOverride)
        XCTAssertFalse(discarded.hasUnsavedChanges)

        let cancelled = StudioModel(defaults: defaults)
        cancelled.addStroke(points: [InkPoint(x: 1, y: 2), InkPoint(x: 3, y: 4)])
        cancelled.setTextOverride("Keep me")
        let cancelledID = cancelled.documentID
        XCTAssertFalse(
            DocumentActions.confirmCloseWindow(
                cancelled,
                prompt: { .cancel },
                save: { XCTFail("cancel must not save"); return false }
            )
        )
        XCTAssertEqual(cancelled.documentID, cancelledID)
        XCTAssertEqual(cancelled.strokes.count, 1)
        XCTAssertEqual(cancelled.text, "Keep me")
        XCTAssertTrue(cancelled.hasUnsavedChanges)

        var saves = 0
        XCTAssertTrue(
            DocumentActions.confirmCloseWindow(
                cancelled,
                prompt: { .save },
                save: {
                    saves += 1
                    cancelled.markSaved(to: URL(fileURLWithPath: "/tmp/kept.ink2text"))
                    return true
                }
            )
        )
        XCTAssertEqual(saves, 1)
        XCTAssertFalse(cancelled.hasUnsavedChanges)
        XCTAssertEqual(cancelled.text, "Keep me")

        cancelled.setTextOverride("Changed again")
        XCTAssertTrue(cancelled.hasUnsavedChanges)
        XCTAssertFalse(
            DocumentActions.confirmCloseWindow(
                cancelled,
                prompt: { .save },
                save: { false }
            )
        )
        XCTAssertTrue(cancelled.hasUnsavedChanges)
        XCTAssertEqual(cancelled.text, "Changed again")
        XCTAssertTrue(recent.urls.isEmpty)
    }

    func testConfirmCloseWindowCleanDocumentSkipsPrompt() {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = StudioModel(defaults: defaults)
        let originalID = studio.documentID

        XCTAssertTrue(
            DocumentActions.confirmCloseWindow(
                studio,
                prompt: { XCTFail("clean document must not prompt"); return .cancel },
                save: { XCTFail("clean document must not save"); return false }
            )
        )
        XCTAssertEqual(studio.documentID, originalID)
        XCTAssertTrue(studio.strokes.isEmpty)
        XCTAssertFalse(studio.hasUnsavedChanges)
    }

    func testRevertToSavedCancelKeepsDirtyDrawingAndDiscardReloadsDisk() throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("drawing.ink2text")
        try InkDocumentFile(document: document(), textOverride: "Original").write(to: url)
        let studio = StudioModel(defaults: defaults)
        try studio.load(InkDocumentFile.load(from: url), from: url)
        let recent = RecentDrawingStore(defaults: defaults)
        recent.record(url)
        studio.setTextOverride("Dirty")
        try InkDocumentFile(document: document(), textOverride: "Changed on disk").write(to: url)

        XCTAssertFalse(
            DocumentActions.revertToSaved(studio, recent: recent, confirm: { false })
        )
        XCTAssertEqual(studio.text, "Dirty")
        XCTAssertTrue(studio.hasUnsavedChanges)

        XCTAssertTrue(
            DocumentActions.revertToSaved(studio, recent: recent, confirm: { true })
        )
        XCTAssertEqual(studio.text, "Changed on disk")
        XCTAssertFalse(studio.hasUnsavedChanges)
        XCTAssertEqual(studio.documentURL?.standardizedFileURL.path, url.standardizedFileURL.path)
        XCTAssertEqual(recent.urls.map(\.path), [url.standardizedFileURL.path])
    }

    func testRevertToSavedUntitledDoesNotAskForConfirmation() {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = StudioModel(defaults: defaults)
        studio.addStroke(points: [InkPoint(x: 1, y: 2), InkPoint(x: 3, y: 4)])
        let recent = RecentDrawingStore(defaults: defaults)
        let originalID = studio.documentID

        XCTAssertFalse(
            DocumentActions.revertToSaved(studio, recent: recent) {
                XCTFail("untitled revert must not confirm")
                return true
            }
        )
        XCTAssertEqual(studio.documentID, originalID)
        XCTAssertEqual(studio.strokes.count, 1)
        XCTAssertTrue(studio.hasUnsavedChanges)
    }

    func testMenuEnablementTracksSavedDocumentAndDisplayedText() throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = StudioModel(defaults: defaults)

        XCTAssertFalse(DocumentActions.canRevertToSaved(studio))
        XCTAssertFalse(DocumentActions.canExportText(studio))

        studio.setTextOverride("Hello")
        XCTAssertFalse(DocumentActions.canRevertToSaved(studio))
        XCTAssertTrue(DocumentActions.canExportText(studio))

        studio.markSaved(to: URL(fileURLWithPath: "/tmp/menu.ink2text"))
        XCTAssertTrue(DocumentActions.canRevertToSaved(studio))
        XCTAssertTrue(DocumentActions.canExportText(studio))

        studio.clearText()
        XCTAssertTrue(DocumentActions.canRevertToSaved(studio))
        XCTAssertFalse(DocumentActions.canExportText(studio))
    }

    func testSaveAsUsesChosenURLAndSaveUpdatesExistingFile() throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let studio = StudioModel(defaults: defaults)
        studio.addStroke(points: [InkPoint(x: 1, y: 2), InkPoint(x: 3, y: 4)])
        studio.setTextOverride("First")
        let recent = RecentDrawingStore(defaults: defaults)

        XCTAssertFalse(
            DocumentActions.saveAs(studio, recent: recent, chooseURL: { nil })
        )
        XCTAssertNil(studio.documentURL)
        XCTAssertTrue(studio.hasUnsavedChanges)
        XCTAssertTrue(recent.urls.isEmpty)

        let requested = directory.appendingPathComponent("saved")
        let expected = requested.appendingPathExtension(InkDocumentFile.fileExtension)
        XCTAssertTrue(
            DocumentActions.saveAs(studio, recent: recent, chooseURL: { requested })
        )
        XCTAssertEqual(studio.documentURL?.standardizedFileURL.path, expected.standardizedFileURL.path)
        XCTAssertFalse(studio.hasUnsavedChanges)
        XCTAssertEqual(recent.urls.map(\.path), [expected.standardizedFileURL.path])
        XCTAssertTrue(FileManager.default.fileExists(atPath: expected.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: requested.path))

        studio.setTextOverride("Second")
        XCTAssertTrue(studio.hasUnsavedChanges)
        XCTAssertTrue(DocumentActions.save(studio, recent: recent))
        XCTAssertFalse(studio.hasUnsavedChanges)
        let saved = try InkDocumentFile.load(from: expected)
        XCTAssertEqual(saved.textOverride, "Second")
        XCTAssertEqual(saved.document.strokes.count, 1)
    }

    func testSaveCopyPanelCancelAndChosenURLCopySnapshot() throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let studio = StudioModel(defaults: defaults)
        studio.addStroke(points: [InkPoint(x: 1, y: 2), InkPoint(x: 3, y: 4)])
        studio.setTextOverride("Snapshot")
        let recent = RecentDrawingStore(defaults: defaults)

        XCTAssertFalse(
            DocumentActions.saveCopy(studio, recent: recent, chooseURL: { nil })
        )
        XCTAssertTrue(recent.urls.isEmpty)
        XCTAssertTrue(studio.hasUnsavedChanges)
        XCTAssertNil(studio.documentURL)

        let requested = directory.appendingPathComponent("copy")
        let expected = requested.appendingPathExtension(InkDocumentFile.fileExtension)
        XCTAssertTrue(
            DocumentActions.saveCopy(studio, recent: recent, chooseURL: { requested })
        )
        XCTAssertTrue(FileManager.default.fileExists(atPath: expected.path))
        XCTAssertNil(studio.documentURL)
        XCTAssertTrue(studio.hasUnsavedChanges)
        XCTAssertEqual(studio.text, "Snapshot")
        XCTAssertEqual(recent.urls.map(\.path), [expected.standardizedFileURL.path])
        let copied = try InkDocumentFile.load(from: expected)
        XCTAssertEqual(copied.textOverride, "Snapshot")
        XCTAssertEqual(copied.document.strokes.count, 1)
    }
}
