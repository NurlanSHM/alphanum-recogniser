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

    func testDecodeRejectsWrongTypesWithFieldSpecificMessages() {
        let cases: [(String, String)] = [
            (#"{"top_k":1.5}"#, "top_k must be an integer"),
            (#"{"lock_threshold":"high"}"#, "lock_threshold must be a number"),
            (#"{"stable_frames":true}"#, "stable_frames must be an integer"),
            (#"{"context":1}"#, "context must be a boolean"),
            (#"{"space_ratio":"wide"}"#, "space_ratio must be a number"),
            (#"{"char_gap_ratio":[]}"#, "char_gap_ratio must be a number"),
            (#"{"line_gap_ratio":false}"#, "line_gap_ratio must be a number"),
        ]
        for (json, message) in cases {
            XCTAssertThrowsError(
                try JSONDecoder().decode(InkRecognitionOptions.self, from: Data(json.utf8)),
                "expected failure for \(json)"
            ) { error in
                XCTAssertEqual(error.localizedDescription, message)
            }
        }
    }

    func testEncodingValidatesOptionsAndRejectsNonFiniteValues() {
        XCTAssertThrowsError(try JSONEncoder().encode(InkRecognitionOptions(topK: 0))) { error in
            XCTAssertEqual(error.localizedDescription, "top_k must be between 1 and 20")
        }
        XCTAssertThrowsError(try JSONEncoder().encode(InkRecognitionOptions(lockThreshold: .nan)))
        XCTAssertThrowsError(try JSONEncoder().encode(InkRecognitionOptions(spaceRatio: .infinity)))
    }

    func testBoundaryValuesAndStudioDefaultsAreValid() throws {
        let maximum = InkRecognitionOptions(
            topK: 20,
            lockThreshold: 1.0,
            stableFrames: 10,
            context: false,
            spaceRatio: 2.0,
            charGapRatio: 2.0,
            lineGapRatio: 2.0
        )
        XCTAssertNoThrow(try maximum.validate())
        let data = try JSONEncoder().encode(maximum)
        XCTAssertEqual(
            try JSONDecoder().decode(InkRecognitionOptions.self, from: data),
            maximum
        )

        let minimum = InkRecognitionOptions(
            topK: 1,
            lockThreshold: 0.0,
            stableFrames: 1,
            context: true,
            spaceRatio: 0.0,
            charGapRatio: 0.0,
            lineGapRatio: 0.0
        )
        XCTAssertNoThrow(try minimum.validate())
        XCTAssertThrowsError(try InkRecognitionOptions(lockThreshold: .nan).validate())
        XCTAssertThrowsError(try InkRecognitionOptions(spaceRatio: .infinity).validate())

        XCTAssertEqual(
            InkRecognitionOptions.studio,
            InkRecognitionOptions(topK: 5, context: true)
        )
        XCTAssertEqual(InkRecognitionOptions.defaultSpaceRatio, 0.60)
        XCTAssertEqual(InkRecognitionOptions.defaultCharGapRatio, 0.06)
        XCTAssertEqual(InkRecognitionOptions.defaultLineGapRatio, 0.45)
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
