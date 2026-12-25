import XCTest
@testable import Ink2TextCore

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
        XCTAssertThrowsError(try InkRecognitionOptions(charGapRatio: -0.1).validate())
        XCTAssertThrowsError(try InkRecognitionOptions(lineGapRatio: 2.1).validate())
    }

    func testDecodeRejectsUnknownOptions() {
        let data = Data(#"{"zeta":true,"top_k":3,"alpha":1}"#.utf8)
        XCTAssertThrowsError(try JSONDecoder().decode(InkRecognitionOptions.self, from: data)) { error in
            XCTAssertEqual(
                error.localizedDescription,
                "unknown option(s): alpha, zeta"
            )
        }
    }

    func testDecodeRejectsExplicitNulls() throws {
        for key in [
            "top_k", "lock_threshold", "stable_frames", "context",
            "space_ratio", "char_gap_ratio", "line_gap_ratio",
        ] {
            let data = Data("{\"\(key)\":null}".utf8)
            XCTAssertThrowsError(
                try JSONDecoder().decode(InkRecognitionOptions.self, from: data),
                "explicit null for \(key) should be rejected"
            )
        }
    }

    func testDecodeValidatesRanges() {
        let data = Data(#"{"top_k":0}"#.utf8)
        XCTAssertThrowsError(try JSONDecoder().decode(InkRecognitionOptions.self, from: data)) { error in
            XCTAssertEqual(error.localizedDescription, "top_k must be between 1 and 20")
        }
    }

    func testSegmentationOptionsRoundTrip() throws {
        let options = InkRecognitionOptions(
            spaceRatio: 0.75,
            charGapRatio: 0.25,
            lineGapRatio: 0.50
        )
        let data = try JSONEncoder().encode(options)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])

        XCTAssertEqual(object["space_ratio"] as? Double, 0.75)
        XCTAssertEqual(object["char_gap_ratio"] as? Double, 0.25)
        XCTAssertEqual(object["line_gap_ratio"] as? Double, 0.50)
        XCTAssertEqual(try JSONDecoder().decode(InkRecognitionOptions.self, from: data), options)
    }
}
