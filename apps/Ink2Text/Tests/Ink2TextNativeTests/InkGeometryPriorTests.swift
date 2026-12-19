import XCTest
import Ink2TextCore
@testable import Ink2TextNative

private func box(_ x: Double, _ height: Double) -> InkBBox {
    InkBBox(x: x, y: 0, width: 12, height: height)
}

private func geomCandidates(_ pairs: [(String, Double)]) -> [InkCandidate] {
    pairs.map { InkCandidate(char: $0.0, confidence: $0.1) }
}

final class InkGeometryPriorTests: XCTestCase {
    func testSingleUniformAndTinyLinesAreNeutral() {
        let tall = box(0, 80)
        let equal = box(20, 80)
        let small = box(40, 8)
        XCTAssertEqual(InkGeometryPrior.adjustments(for: [tall]), [[:]])
        XCTAssertEqual(
            InkGeometryPrior.adjustments(for: [tall, equal]),
            [[:], [:]]
        )
        let mixed = InkGeometryPrior.adjustments(for: [tall, small])
        XCTAssertEqual(mixed[1], [:])
        let xheight = InkGeometryPrior.adjustments(for: [box(0, 40), box(20, 80)])
        XCTAssertFalse(xheight[0].isEmpty)
    }

    func testShortAndTallAdjustmentsMatchPythonRules() {
        let adjustments = InkGeometryPrior.adjustments(for: [
            box(0, 80),
            box(20, 40),
            box(40, 72),
            box(60, 10),
            box(80, 62),
        ])
        XCTAssertEqual(
            Set(adjustments[0].keys),
            Set(InkGeometryPrior.xHeightLowercase)
        )
        XCTAssertEqual(
            adjustments[0]["o"],
            -InkGeometryPrior.lowercaseTallPenalty
        )
        XCTAssertNil(adjustments[0]["O"])
        XCTAssertEqual(
            adjustments[1]["C"],
            -InkGeometryPrior.uppercaseShortPenalty
        )
        XCTAssertEqual(
            adjustments[1]["0"],
            -InkGeometryPrior.digitShortPenalty
        )
        XCTAssertEqual(
            adjustments[1]["c"],
            InkGeometryPrior.lowercaseShortBonus
        )
        XCTAssertNil(adjustments[1]["l"])
        XCTAssertEqual(
            adjustments[2]["e"],
            -InkGeometryPrior.lowercaseTallPenalty
        )
        XCTAssertEqual(adjustments[3], [:])
        XCTAssertEqual(
            adjustments[4]["o"],
            InkGeometryPrior.lowercaseShortBonus
        )
        XCTAssertLessThan(
            InkGeometryPrior.shortRatio,
            InkGeometryPrior.tallRatio
        )
        XCTAssertGreaterThanOrEqual(InkGeometryPrior.shortRatio, 0.78)
    }

    func testDecoderAppliesGeometryWithoutChangingRawCandidates() {
        let rawCandidates = [
            geomCandidates([("C", 0.55), ("c", 0.50)]),
            geomCandidates([("l", 0.99)]),
        ]
        let geometry = InkGeometryPrior.adjustments(for: [
            box(0, 40),
            box(20, 80),
        ])
        XCTAssertEqual(
            InkCandidateDecoder.decode(rawCandidates),
            ["C", "l"]
        )
        XCTAssertEqual(
            InkCandidateDecoder.decode(
                rawCandidates,
                geometry: geometry
            ),
            ["c", "l"]
        )
        XCTAssertEqual(
            InkCandidateDecoder.decode(
                rawCandidates,
                locked: [0: "C"],
                geometry: geometry
            ),
            ["C", "l"]
        )
        XCTAssertEqual(
            InkCandidateDecoder.normalize(
                rawCandidates[0],
                topK: 2
            ),
            geomCandidates([("C", 0.55), ("c", 0.50)])
        )
    }
}
