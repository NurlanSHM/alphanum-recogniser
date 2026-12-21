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
}
