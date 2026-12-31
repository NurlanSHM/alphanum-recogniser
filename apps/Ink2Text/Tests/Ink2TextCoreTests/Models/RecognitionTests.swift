import XCTest
@testable import Ink2TextCore

final class RecognitionDecodingTests: XCTestCase {
    private let response = """
    {
      "protocol": 1,
      "version": "0.41.0",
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
        XCTAssertEqual(result.version, "0.41.0")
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

    func testBBoxNormalizesCornersAndRequiresStrictIntersection() {
        let box = InkBBox(x1: 30, y1: 40, x2: 10, y2: 20)
        XCTAssertEqual(box, InkBBox(x: 10, y: 20, width: 20, height: 20))
        XCTAssertEqual(box.minX, 10)
        XCTAssertEqual(box.minY, 20)
        XCTAssertEqual(box.maxX, 30)
        XCTAssertEqual(box.maxY, 40)
        XCTAssertEqual(box.centerX, 20)
        XCTAssertEqual(box.centerY, 30)

        XCTAssertTrue(box.intersects(InkBBox(x: 29, y: 39, width: 2, height: 2)))
        XCTAssertFalse(box.intersects(InkBBox(x: 30, y: 20, width: 5, height: 5)))
        XCTAssertFalse(box.intersects(InkBBox(x: 0, y: 0, width: 10, height: 100)))
        XCTAssertFalse(box.intersects(InkBBox(x: 0, y: 0, width: 5, height: 5)))
    }

    func testBBoxRoundTripsAsFourElementArray() throws {
        let box = InkBBox(x: 1.5, y: -2, width: 3, height: 4.25)
        let encoded = try JSONEncoder().encode(box)
        let array = try JSONDecoder().decode([Double].self, from: encoded)
        XCTAssertEqual(array, [1.5, -2, 3, 4.25])
        let decoded = try JSONDecoder().decode(
            InkBBox.self,
            from: Data("[1.5,-2,3,4.25]".utf8)
        )
        XCTAssertEqual(decoded, box)
        XCTAssertThrowsError(
            try JSONDecoder().decode(InkBBox.self, from: Data("[1,2,3]".utf8))
        )
    }

    func testRecognitionFlattensCharactersAndLooksUpIDsAcrossLines() throws {
        let box = InkBBox(x: 0, y: 0, width: 10, height: 10)
        let recognition = InkRecognition(
            text: "AB\nC",
            lines: [
                InkLine(
                    bbox: box,
                    characters: [
                        InkCharacter(char: "A", id: "c:1", bbox: box),
                        InkCharacter(char: "B", id: "c:2", bbox: box),
                    ]
                ),
                InkLine(
                    bbox: box,
                    characters: [InkCharacter(char: "C", id: "c:3", bbox: box)]
                ),
            ]
        )
        XCTAssertEqual(recognition.characters.map(\.id), ["c:1", "c:2", "c:3"])
        XCTAssertEqual(recognition.character(withID: "c:2")?.char, "B")
        XCTAssertNil(recognition.character(withID: "missing"))

        let data = try JSONEncoder().encode(recognition)
        let decoded = try JSONDecoder().decode(InkRecognition.self, from: data)
        XCTAssertEqual(decoded, recognition)
    }

    func testVersionInfoDecodesWireKeysAndRoundTrips() throws {
        let info = try JSONDecoder().decode(
            BridgeVersionInfo.self,
            from: Data(
                #"{"display":"Ink2Text - Beta 0.41","version":"0.41.0","protocol":1}"#.utf8
            )
        )
        XCTAssertEqual(info.display, "Ink2Text - Beta 0.41")
        XCTAssertEqual(info.version, "0.41.0")
        XCTAssertEqual(info.protocolVersion, 1)

        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(info)) as? [String: Any]
        )
        XCTAssertEqual(Set(object.keys), ["display", "version", "protocol"])
        XCTAssertEqual(object["protocol"] as? Int, 1)
    }

    func testDecodesHealthAndHandshake() throws {
        let health = try JSONDecoder().decode(
            BridgeHealth.self,
            from: Data(#"{"status":"ok","version":"0.41.0","protocol":1,"model":false}"#.utf8)
        )
        XCTAssertEqual(health.status, "ok")
        XCTAssertEqual(health.protocolVersion, 1)
        XCTAssertFalse(health.modelLoaded)

        let handshake = try JSONDecoder().decode(
            BridgeHandshake.self,
            from: Data(
                #"{"host":"127.0.0.1","port":8123,"token":"abc","token_file":"/tmp/token","version":"0.41.0"}"#.utf8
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
