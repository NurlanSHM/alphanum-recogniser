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
    }
}
