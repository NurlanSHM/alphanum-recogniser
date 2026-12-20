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
