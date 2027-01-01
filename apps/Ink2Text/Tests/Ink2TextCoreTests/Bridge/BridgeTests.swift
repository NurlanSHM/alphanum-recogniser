import XCTest
@testable import Ink2TextCore

final class BridgeContractTests: XCTestCase {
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

    func testIPv6HandshakeIsBracketed() throws {
        let handshake = BridgeHandshake(host: "::1", port: 9000, token: "t", version: "0.41.0")
        XCTAssertEqual(try handshake.baseURL.absoluteString, "http://[::1]:9000")
    }

    func testHandshakeWireCodingOmitsNilTokenFileAndRoundTrips() throws {
        let handshake = BridgeHandshake(
            host: "localhost",
            port: 65_535,
            token: "secret",
            version: "0.41.0"
        )
        let data = try JSONEncoder().encode(handshake)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        XCTAssertEqual(Set(object.keys), ["host", "port", "token", "version"])
        XCTAssertEqual(try JSONDecoder().decode(BridgeHandshake.self, from: data), handshake)
        XCTAssertEqual(try handshake.baseURL.absoluteString, "http://localhost:65535")

        let withFile = BridgeHandshake(
            host: "127.0.0.1",
            port: 1,
            token: "secret",
            tokenFile: "/tmp/bridge-token",
            version: "0.41.0"
        )
        let fileData = try JSONEncoder().encode(withFile)
        let fileObject = try XCTUnwrap(
            JSONSerialization.jsonObject(with: fileData) as? [String: Any]
        )
        XCTAssertEqual(fileObject["token_file"] as? String, "/tmp/bridge-token")
        XCTAssertEqual(
            try JSONDecoder().decode(BridgeHandshake.self, from: fileData),
            withFile
        )
        XCTAssertEqual(try withFile.baseURL.absoluteString, "http://127.0.0.1:1")
        XCTAssertEqual(
            BridgeError.httpStatus(500, "").localizedDescription,
            "The local engine returned HTTP 500."
        )
        XCTAssertEqual(
            BridgeError.httpStatus(400, "bad request").localizedDescription,
            "bad request"
        )
    }

    func testMalformedHandshakeIsRejected() throws {
        let invalid = [
            BridgeHandshake(host: "example.com", port: 9000, token: "t", version: "0.41.0"),
            BridgeHandshake(host: "127.0.0.1/evil", port: 9000, token: "t", version: "0.41.0"),
            BridgeHandshake(host: "127.0.0.1", port: 0, token: "t", version: "0.41.0"),
            BridgeHandshake(host: "127.0.0.1", port: 70_000, token: "t", version: "0.41.0"),
        ]
        for handshake in invalid {
            XCTAssertThrowsError(try handshake.baseURL)
            XCTAssertThrowsError(try LoopbackBridgeClient(handshake: handshake))
        }
        let valid = BridgeHandshake(host: "localhost", port: 1, token: "t", version: "0.41.0")
        XCTAssertNoThrow(try LoopbackBridgeClient(handshake: valid))
    }
}

final class BridgeIntegrationTests: XCTestCase {
    private func launch(
        checkpoint: URL?,
        corrections: URL? = nil
    ) async throws -> (BridgeProcess, BridgeHandshake) {
        let base = try BridgeLocator.defaultConfiguration()
        var extraArguments: [String] = []
        if let corrections {
            extraArguments = ["--corrections", corrections.path]
        }
        let configuration = BridgeProcess.Configuration(
            pythonExecutable: base.pythonExecutable,
            workingDirectory: base.workingDirectory,
            checkpoint: checkpoint,
            extraArguments: extraArguments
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

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2text-bridge-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let correctionsFile = directory.appendingPathComponent("corrections.json")

        let (process, handshake) = try await launch(
            checkpoint: nil,
            corrections: correctionsFile
        )
        defer { process.stop() }

        let client = try LoopbackBridgeClient(handshake: handshake)
        let health = try await client.health()
        XCTAssertEqual(health.status, "ok")
        XCTAssertEqual(health.protocolVersion, Ink2TextVersion.protocolVersion)
        XCTAssertFalse(health.modelLoaded)

        let result = try await client.recognize(sampleDocument(), options: .studio)
        XCTAssertEqual(result.protocolVersion, 1)
        XCTAssertEqual(result.lines.count, 1)
        XCTAssertTrue(result.warnings.contains { $0.contains("model is not loaded") })
        let initialCorrections = try await client.corrections()
        XCTAssertEqual(initialCorrections.count, 0)

        try await client.lockCharacter(
            documentID: "swift-integration",
            characterID: "c:s1",
            char: "A"
        )
        let locked = try await client.recognize(sampleDocument(), options: .studio)
        XCTAssertEqual(locked.text, "A")
        XCTAssertTrue(locked.lines[0].characters[0].locked)
        XCTAssertFalse(locked.lines[0].characters[0].stale)

        let learned = try await client.corrections()
        XCTAssertEqual(learned.count, 1)
        XCTAssertEqual(learned.characters.first?.char, "A")

        try await client.clearCorrections()
        let cleared = try await client.corrections()
        XCTAssertEqual(cleared.count, 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: correctionsFile.path))

        try await client.unlockCharacter(
            documentID: "swift-integration",
            characterID: "c:s1"
        )
        let unlocked = try await client.recognize(sampleDocument(), options: .studio)
        XCTAssertEqual(unlocked.text, "?")
        XCTAssertFalse(unlocked.lines[0].characters[0].locked)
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

        let client = try LoopbackBridgeClient(handshake: handshake)
        let health = try await client.health()
        XCTAssertEqual(health.status, "ok")
        XCTAssertTrue(health.modelLoaded)

        let result = try await client.recognize(sampleDocument(), options: .studio)
        XCTAssertEqual(result.lines.count, 1)
        XCTAssertEqual(result.lines[0].characters.count, 1)
        XCTAssertFalse(result.warnings.contains { $0.contains("model is not loaded") })
    }
}
