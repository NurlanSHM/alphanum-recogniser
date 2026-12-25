import XCTest
@testable import Ink2TextCore

final class RecognitionDecodingTests: XCTestCase {
    private let response = """
    {
      "protocol": 1,
      "version": "0.39.0",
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
        XCTAssertEqual(result.version, "0.39.0")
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
            from: Data(#"{"status":"ok","version":"0.39.0","protocol":1,"model":false}"#.utf8)
        )
        XCTAssertEqual(health.status, "ok")
        XCTAssertEqual(health.protocolVersion, 1)
        XCTAssertFalse(health.modelLoaded)

        let handshake = try JSONDecoder().decode(
            BridgeHandshake.self,
            from: Data(
                #"{"host":"127.0.0.1","port":8123,"token":"abc","token_file":"/tmp/token","version":"0.39.0"}"#.utf8
            )
        )
        XCTAssertEqual(handshake.port, 8123)
        XCTAssertEqual(handshake.tokenFile, "/tmp/token")
        XCTAssertEqual(try handshake.baseURL.absoluteString, "http://127.0.0.1:8123")
    }

    func testDecodesCorrectionSummary() throws {
        let summary = try JSONDecoder().decode(
            CorrectionSummary.self,
            from: Data(
                #"{"count":2,"characters":[{"char":"0","count":2},{"char":"O","count":1}]}"#.utf8
            )
        )
        XCTAssertEqual(summary.count, 2)
        XCTAssertEqual(
            summary.characters,
            [
                CorrectionCount(char: "0", count: 2),
                CorrectionCount(char: "O", count: 1),
            ]
        )
        XCTAssertEqual(summary.characters.first?.id, "0")
    }
}
