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
        // 62/80 = 0.775 sits in the weak short band above the 0.60 gate.
        XCTAssertEqual(
            adjustments[4]["C"],
            -InkGeometryPrior.uppercaseWeakShortPenalty
        )
        XCTAssertEqual(
            adjustments[4]["0"],
            -InkGeometryPrior.digitWeakShortPenalty
        )
        XCTAssertEqual(
            adjustments[4]["c"],
            InkGeometryPrior.lowercaseWeakShortBonus
        )
        XCTAssertNil(adjustments[4]["l"])
        XCTAssertLessThan(
            InkGeometryPrior.strongShortRatio,
            InkGeometryPrior.shortRatio
        )
        XCTAssertLessThan(
            InkGeometryPrior.shortRatio,
            InkGeometryPrior.tallRatio
        )
        XCTAssertGreaterThanOrEqual(InkGeometryPrior.shortRatio, 0.78)
        XCTAssertGreaterThan(InkGeometryPrior.uppercaseShortPenalty, 1.0)
        XCTAssertGreaterThan(InkGeometryPrior.lowercaseShortBonus, 0.0)
    }

    func testStrongShortBandUsesTheStrongerGateAtSixtyPercent() {
        // 48/80 = 0.60 belongs to the strong band; 49/80 = 0.6125 is weak.
        let adjustments = InkGeometryPrior.adjustments(for: [
            box(0, 80),
            box(20, 48),
            box(40, 49),
        ])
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
        XCTAssertEqual(
            adjustments[2]["C"],
            -InkGeometryPrior.uppercaseWeakShortPenalty
        )
        XCTAssertEqual(
            adjustments[2]["0"],
            -InkGeometryPrior.digitWeakShortPenalty
        )
        XCTAssertEqual(
            adjustments[2]["c"],
            InkGeometryPrior.lowercaseWeakShortBonus
        )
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

    func testPreservedCaseAlternativeCanWinGeometryAfterTopK() {
        let rawFirst = geomCandidates([
            ("C", 0.55), ("X", 0.54), ("Y", 0.53),
            ("Z", 0.52), ("Q", 0.51), ("c", 0.50),
        ])
        let rawSecond = geomCandidates([("l", 0.99)])
        let base = InkCandidateDecoder.normalize(rawFirst, topK: 5)
        XCTAssertEqual(base.map(\.char), ["C", "X", "Y", "Z", "Q"])

        let candidates = InkCandidateDecoder.preserveCaseAlternatives(
            base,
            raw: rawFirst,
            topK: 5
        )
        XCTAssertEqual(Array(candidates.prefix(5)), base)
        XCTAssertEqual(candidates[5], InkCandidate(char: "c", confidence: 0.50))

        let geometry = InkGeometryPrior.adjustments(for: [
            box(0, 40),
            box(20, 80),
        ])
        XCTAssertEqual(
            InkCandidateDecoder.decode(
                [candidates, rawSecond],
                geometry: geometry
            ),
            ["c", "l"]
        )
    }
}
