import XCTest
@testable import Ink2TextCore

final class DocumentTests: XCTestCase {
    func testDocumentEncodesTheBridgeShape() throws {
        let document = InkCanvasDocument(
            documentID: "doc-1",
            width: 1600,
            height: 1000,
            brushSize: 6,
            strokes: [
                InkStroke(
                    id: "s1",
                    width: 6,
                    points: [
                        InkPoint(x: 10, y: 20),
                        InkPoint(x: 11, y: 21.5, t: 0.25),
                    ]
                )
            ]
        )

        let options = InkRecognitionOptions(topK: 3, context: false)
        let data = try document.encodedJSON(options: options)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )

        XCTAssertEqual(object["protocol"] as? Int, 1)
        XCTAssertEqual(object["document_id"] as? String, "doc-1")
        let canvas = try XCTUnwrap(object["canvas"] as? [String: Any])
        XCTAssertEqual(canvas["width"] as? Double, 1600)
        XCTAssertEqual(canvas["height"] as? Double, 1000)
        let brush = try XCTUnwrap(object["brush"] as? [String: Any])
        XCTAssertEqual(brush["size"] as? Double, 6)

        let strokes = try XCTUnwrap(object["strokes"] as? [[String: Any]])
        XCTAssertEqual(strokes.count, 1)
        XCTAssertEqual(strokes[0]["id"] as? String, "s1")
        XCTAssertEqual(strokes[0]["width"] as? Double, 6)
        let points = try XCTUnwrap(strokes[0]["points"] as? [[Double]])
        XCTAssertEqual(points[0], [10, 20])
        XCTAssertEqual(points[1], [11, 21.5, 0.25])

        let encodedOptions = try XCTUnwrap(object["options"] as? [String: Any])
        XCTAssertEqual(encodedOptions["top_k"] as? Int, 3)
        XCTAssertEqual(encodedOptions["context"] as? Bool, false)
        XCTAssertNil(encodedOptions["lock_threshold"])
    }

    func testDocumentRoundTrips() throws {
        let document = InkCanvasDocument(
            documentID: "round-trip",
            width: 900,
            height: 700,
            brushSize: 4,
            strokes: [InkStroke(id: "a", width: 4, points: [InkPoint(x: 1, y: 2)])]
        )
        let data = try JSONEncoder().encode(document)
        let decoded = try JSONDecoder().decode(InkCanvasDocument.self, from: data)

        XCTAssertEqual(decoded.documentID, "round-trip")
        XCTAssertEqual(decoded.width, 900)
        XCTAssertEqual(decoded.height, 700)
        XCTAssertEqual(decoded.brushSize, 4)
        XCTAssertEqual(decoded.strokes, document.strokes)
    }

    func testEmptyDocumentOmitsDocumentID() throws {
        let data = try InkCanvasDocument().encodedJSON()
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertNil(object["document_id"])
        XCTAssertNil(object["options"])
    }

    func testValidationRejectsBadCanvases() {
        XCTAssertThrowsError(try InkCanvasDocument(width: 0, height: 100).validate())
        XCTAssertThrowsError(try InkCanvasDocument(width: 100, height: -1).validate())
        XCTAssertThrowsError(try InkCanvasDocument(width: 100_001, height: 100).validate())
        XCTAssertThrowsError(try InkCanvasDocument(brushSize: 0).validate())
        XCTAssertThrowsError(try InkCanvasDocument(brushSize: 5_000).validate())
    }

    func testValidationRejectsBadStrokes() {
        let emptyPoints = InkCanvasDocument(strokes: [InkStroke(id: "a", width: 4, points: [])])
        XCTAssertThrowsError(try emptyPoints.validate())

        let duplicate = InkCanvasDocument(strokes: [
            InkStroke(id: "a", width: 4, points: [InkPoint(x: 0, y: 0)]),
            InkStroke(id: "a", width: 4, points: [InkPoint(x: 1, y: 1)]),
        ])
        XCTAssertThrowsError(try duplicate.validate())

        let blankID = InkCanvasDocument(strokes: [InkStroke(id: "", width: 4, points: [InkPoint(x: 0, y: 0)])])
        XCTAssertThrowsError(try blankID.validate())

        let badWidth = InkCanvasDocument(strokes: [InkStroke(id: "a", width: 0, points: [InkPoint(x: 0, y: 0)])])
        XCTAssertThrowsError(try badWidth.validate())

        let infinite = InkCanvasDocument(strokes: [
            InkStroke(id: "a", width: 4, points: [InkPoint(x: .infinity, y: 0)])
        ])
        XCTAssertThrowsError(try infinite.validate())
    }

    func testValidationRejectsTooManyStrokes() {
        let strokes = (0...InkLimits.maxStrokes).map {
            InkStroke(id: "s\($0)", width: 1, points: [InkPoint(x: 0, y: 0)])
        }
        XCTAssertThrowsError(try InkCanvasDocument(strokes: strokes).validate())
    }

    func testStrokeBoundsIncludeBrushWidth() throws {
        let stroke = InkStroke(
            id: "a",
            width: 10,
            points: [InkPoint(x: 20, y: 30), InkPoint(x: 60, y: 50)]
        )
        let bounds = try XCTUnwrap(stroke.bounds)
        XCTAssertEqual(bounds.x, 15)
        XCTAssertEqual(bounds.y, 25)
        XCTAssertEqual(bounds.width, 50)
        XCTAssertEqual(bounds.height, 30)
    }
}

final class OptionTests: XCTestCase {
    func testDefaultsOmitEveryField() throws {
        let data = try JSONEncoder().encode(InkRecognitionOptions())
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertTrue(object.isEmpty)
    }

    func testUnknownRangesAreRejected() {
        XCTAssertThrowsError(try InkRecognitionOptions(topK: 0).validate())
        XCTAssertThrowsError(try InkRecognitionOptions(topK: 21).validate())
        XCTAssertThrowsError(try InkRecognitionOptions(lockThreshold: 1.1).validate())
        XCTAssertThrowsError(try InkRecognitionOptions(stableFrames: 0).validate())
        XCTAssertThrowsError(try InkRecognitionOptions(spaceRatio: 2.1).validate())
    }
}

final class RecognitionDecodingTests: XCTestCase {
    private let response = """
    {
      "protocol": 1,
      "version": "0.14.0",
      "text": "Hi",
      "lines": [
        {
          "bbox": [10, 12, 80, 90],
          "characters": [
            {
              "id": "c:s1",
              "char": "H",
              "bbox": [10, 12, 30, 90],
              "candidates": [{"char": "H", "confidence": 0.99}],
              "confidence": 0.99,
              "locked": true,
              "stale": false
            }
          ]
        }
      ],
      "latency_ms": 12.4,
      "warnings": []
    }
    """

    func testDecodesSpecExample() throws {
        let result = try JSONDecoder().decode(InkRecognition.self, from: Data(response.utf8))

        XCTAssertEqual(result.protocolVersion, 1)
        XCTAssertEqual(result.version, "0.14.0")
        XCTAssertEqual(result.text, "Hi")
        XCTAssertEqual(result.latencyMS, 12.4)
        XCTAssertEqual(result.lines.count, 1)

        let character = try XCTUnwrap(result.characters.first)
        XCTAssertEqual(character.char, "H")
        XCTAssertEqual(character.id, "c:s1")
        XCTAssertEqual(character.bbox, InkBBox(x: 10, y: 12, width: 30, height: 90))
        XCTAssertEqual(character.candidates, [InkCandidate(char: "H", confidence: 0.99)])
        XCTAssertTrue(character.locked)
        XCTAssertFalse(character.stale)
        XCTAssertEqual(result.character(withID: "c:s1"), character)
    }

    func testDecodesHealthAndHandshake() throws {
        let health = try JSONDecoder().decode(
            BridgeHealth.self,
            from: Data(#"{"status":"ok","version":"0.14.0","protocol":1,"model":false}"#.utf8)
        )
        XCTAssertEqual(health.status, "ok")
        XCTAssertEqual(health.protocolVersion, 1)
        XCTAssertFalse(health.modelLoaded)

        let handshake = try JSONDecoder().decode(
            BridgeHandshake.self,
            from: Data(
                #"{"host":"127.0.0.1","port":8123,"token":"abc","token_file":"/tmp/token","version":"0.14.0"}"#.utf8
            )
        )
        XCTAssertEqual(handshake.port, 8123)
        XCTAssertEqual(handshake.tokenFile, "/tmp/token")
        XCTAssertEqual(handshake.baseURL.absoluteString, "http://127.0.0.1:8123")
    }

    func testLocatorFindsCheckpointInRepository() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2text-locator-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        XCTAssertNil(BridgeLocator.checkpointURL(in: root, environment: [:]))

        let bundled = root.appendingPathComponent("inknet_byclass.pth")
        try Data().write(to: bundled)
        XCTAssertEqual(
            BridgeLocator.checkpointURL(in: root, environment: [:])?.path,
            bundled.path
        )

        let override = root.appendingPathComponent("custom.pth")
        try Data().write(to: override)
        XCTAssertEqual(
            BridgeLocator.checkpointURL(
                in: root,
                environment: ["INK2TEXT_CHECKPOINT": override.path]
            )?.path,
            override.path
        )

        // A missing override falls back to the repository checkpoint.
        XCTAssertEqual(
            BridgeLocator.checkpointURL(
                in: root,
                environment: ["INK2TEXT_CHECKPOINT": root.appendingPathComponent("missing.pth").path]
            )?.path,
            bundled.path
        )
    }

    func testIPv6HandshakeIsBracketed() {
        let handshake = BridgeHandshake(host: "::1", port: 9000, token: "t", version: "0.14.0")
        XCTAssertEqual(handshake.baseURL.absoluteString, "http://[::1]:9000")
    }
}

final class BridgeIntegrationTests: XCTestCase {
    private func launch(
        checkpoint: URL?
    ) async throws -> (BridgeProcess, BridgeHandshake) {
        let base = try BridgeLocator.defaultConfiguration()
        let configuration = BridgeProcess.Configuration(
            pythonExecutable: base.pythonExecutable,
            workingDirectory: base.workingDirectory,
            checkpoint: checkpoint
        )
        let process = BridgeProcess(configuration: configuration)
        let handshake = try await process.start()
        return (process, handshake)
    }

    private func sampleDocument() -> InkCanvasDocument {
        InkCanvasDocument(
            documentID: "swift-integration",
            strokes: [
                InkStroke(
                    id: "s1",
                    width: 6,
                    points: [InkPoint(x: 10, y: 10), InkPoint(x: 40, y: 60)]
                )
            ]
        )
    }

    func testBridgeWithoutModelServesHealthAndRecognition() async throws {
        guard ProcessInfo.processInfo.environment["INK2TEXT_INTEGRATION"] == "1" else {
            throw XCTSkip("Set INK2TEXT_INTEGRATION=1 to run the Python bridge test.")
        }

        let (process, handshake) = try await launch(checkpoint: nil)
        defer { process.stop() }

        let client = LoopbackBridgeClient(handshake: handshake)
        let health = try await client.health()
        XCTAssertEqual(health.status, "ok")
        XCTAssertEqual(health.protocolVersion, Ink2TextVersion.protocolVersion)
        XCTAssertFalse(health.modelLoaded)

        let result = try await client.recognize(sampleDocument(), options: .studio)
        XCTAssertEqual(result.protocolVersion, 1)
        XCTAssertEqual(result.lines.count, 1)
        XCTAssertTrue(result.warnings.contains { $0.contains("model is not loaded") })
    }

    func testBridgeWithCheckpointLoadsModel() async throws {
        guard ProcessInfo.processInfo.environment["INK2TEXT_INTEGRATION"] == "1" else {
            throw XCTSkip("Set INK2TEXT_INTEGRATION=1 to run the Python bridge test.")
        }
        let base = try BridgeLocator.defaultConfiguration()
        guard let checkpoint = base.checkpoint else {
            throw XCTSkip("No inknet_byclass.pth in the repository; run the trainer first.")
        }

        let (process, handshake) = try await launch(checkpoint: checkpoint)
        defer { process.stop() }

        let client = LoopbackBridgeClient(handshake: handshake)
        let health = try await client.health()
        XCTAssertEqual(health.status, "ok")
        XCTAssertTrue(health.modelLoaded)

        let result = try await client.recognize(sampleDocument(), options: .studio)
        XCTAssertEqual(result.lines.count, 1)
        XCTAssertEqual(result.lines[0].characters.count, 1)
        XCTAssertFalse(result.warnings.contains { $0.contains("model is not loaded") })
    }
}
