import XCTest
@testable import Ink2TextCore

final class DocumentFileTests: XCTestCase {
    private func sampleDocument() -> InkCanvasDocument {
        InkCanvasDocument(
            documentID: "saved-doc",
            width: 900,
            height: 700,
            brushSize: 5,
            strokes: [
                InkStroke(
                    id: "s1",
                    width: 5,
                    points: [InkPoint(x: 10, y: 20), InkPoint(x: 30, y: 40, t: 0.5)]
                )
            ]
        )
    }

    func testRoundTripPreservesDocumentTextAndOptions() throws {
        let file = InkDocumentFile(
            document: sampleDocument(),
            textOverride: "Hello, world!",
            options: InkRecognitionOptions(topK: 7, context: false, spaceRatio: 0.7)
        )

        let data = try file.encoded()
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        XCTAssertEqual(object["format"] as? String, InkDocumentFile.formatIdentifier)
        XCTAssertEqual(object["version"] as? Int, InkDocumentFile.currentVersion)
        XCTAssertEqual(object["text_override"] as? String, "Hello, world!")

        let decoded = try InkDocumentFile.decode(data)
        XCTAssertEqual(decoded, file)
        XCTAssertEqual(decoded.document.strokes, file.document.strokes)
        XCTAssertEqual(decoded.options?.topK, 7)
        XCTAssertEqual(decoded.options?.spaceRatio, 0.7)
    }

    func testDrawingFileURLAcceptsLocalInk2TextFilesOnly() {
        XCTAssertTrue(
            InkDocumentFile.isDrawingFileURL(
                URL(fileURLWithPath: "/tmp/drawing.ink2text")
            )
        )
        XCTAssertTrue(
            InkDocumentFile.isDrawingFileURL(
                URL(fileURLWithPath: "/tmp/drawing.INK2TEXT")
            )
        )
        XCTAssertFalse(
            InkDocumentFile.isDrawingFileURL(
                URL(fileURLWithPath: "/tmp/drawing.txt")
            )
        )
        XCTAssertFalse(
            InkDocumentFile.isDrawingFileURL(
                URL(fileURLWithPath: "/tmp/drawing.ink2text.txt")
            )
        )
        XCTAssertFalse(
            InkDocumentFile.isDrawingFileURL(
                URL(string: "https://example.com/drawing.ink2text")!
            )
        )
    }

    func testDecodeRejectsUnknownFormat() throws {
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try sampleFile().encoded()) as? [String: Any]
        )
        object["format"] = "not-ink2text"
        let data = try JSONSerialization.data(withJSONObject: object)

        XCTAssertThrowsError(try InkDocumentFile.decode(data)) { error in
            XCTAssertTrue(error.localizedDescription.contains("Unsupported drawing format"))
        }
    }

    func testDecodeRejectsUnsupportedVersion() throws {
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try sampleFile().encoded()) as? [String: Any]
        )
        object["version"] = 99
        let data = try JSONSerialization.data(withJSONObject: object)

        XCTAssertThrowsError(try InkDocumentFile.decode(data)) { error in
            XCTAssertTrue(error.localizedDescription.contains("Unsupported drawing version"))
        }
    }

    func testDecodeValidatesTheCanvasDocument() throws {
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try sampleFile().encoded()) as? [String: Any]
        )
        var document = try XCTUnwrap(object["document"] as? [String: Any])
        var canvas = try XCTUnwrap(document["canvas"] as? [String: Any])
        canvas["width"] = 0
        document["canvas"] = canvas
        object["document"] = document
        let data = try JSONSerialization.data(withJSONObject: object)

        XCTAssertThrowsError(try InkDocumentFile.decode(data)) { error in
            XCTAssertTrue(error.localizedDescription.contains("canvas.width"))
        }
    }

    func testRoundTripKeepsFreeFormEditDistinctFromManualLocks() throws {
        let file = InkDocumentFile(
            document: sampleDocument(),
            textOverride: "Hello, world!",
            manualLocks: ["c:s1": "H"]
        )
        let data = try file.encoded()
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        XCTAssertEqual(object["text_override"] as? String, "Hello, world!")
        XCTAssertEqual(object["manual_locks"] as? [String: String], ["c:s1": "H"])

        let decoded = try InkDocumentFile.decode(data)
        XCTAssertEqual(decoded.textOverride, "Hello, world!")
        XCTAssertEqual(decoded.manualLocks, ["c:s1": "H"])
        XCTAssertEqual(decoded, file)
    }

    func testRoundTripPreservesManualLocksAndOmitsThemWhenUnset() throws {
        let file = InkDocumentFile(
            document: sampleDocument(),
            manualLocks: ["c:s1": "H", "c:s1,s2": "!"]
        )
        let data = try file.encoded()
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        XCTAssertEqual(
            object["manual_locks"] as? [String: String],
            ["c:s1": "H", "c:s1,s2": "!"]
        )

        let decoded = try InkDocumentFile.decode(data)
        XCTAssertEqual(decoded.manualLocks, ["c:s1": "H", "c:s1,s2": "!"])

        let plain = sampleFile()
        let plainObject = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try plain.encoded()) as? [String: Any]
        )
        XCTAssertNil(plainObject["manual_locks"])
        XCTAssertNil(try InkDocumentFile.decode(plain.encoded()).manualLocks)
    }

    func testDecodeRejectsInvalidManualLocks() throws {
        let base = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try sampleFile().encoded()) as? [String: Any]
        )
        let invalidValues: [[String: String]] = [
            ["": "A"],
            ["c:s1": " "],
            ["c:s1": "AB"],
            ["c:s1": "é"],
            ["c:s1": "\n"],
            ["c:s1": "\t"],
        ]
        for locks in invalidValues {
            var object = base
            object["manual_locks"] = locks
            let data = try JSONSerialization.data(withJSONObject: object)
            XCTAssertThrowsError(try InkDocumentFile.decode(data)) { error in
                XCTAssertTrue(
                    error.localizedDescription.contains("manual_locks"),
                    "unexpected error for \(locks): \(error.localizedDescription)"
                )
            }
        }

        var tooMany: [String: String] = [:]
        for index in 0...InkDocumentFile.maxManualLocks {
            tooMany["c:\(index)"] = "A"
        }
        var object = base
        object["manual_locks"] = tooMany
        let data = try JSONSerialization.data(withJSONObject: object)
        XCTAssertThrowsError(try InkDocumentFile.decode(data)) { error in
            XCTAssertTrue(error.localizedDescription.contains("too many entries"))
        }
    }

    func testDecodeRejectsOversizedPayload() {
        let data = Data(repeating: 0, count: InkDocumentFile.maxFileBytes + 1)
        XCTAssertThrowsError(try InkDocumentFile.decode(data)) { error in
            XCTAssertTrue(error.localizedDescription.contains("too large"))
        }
    }

    func testWriteAndLoadRoundTrip() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension(InkDocumentFile.fileExtension)
        defer { try? FileManager.default.removeItem(at: url) }

        let file = sampleFile()
        try file.write(to: url)
        XCTAssertEqual(try InkDocumentFile.load(from: url), file)
    }

    private func sampleFile() -> InkDocumentFile {
        InkDocumentFile(
            document: sampleDocument(),
            textOverride: "Saved",
            options: .studio
        )
    }
}
