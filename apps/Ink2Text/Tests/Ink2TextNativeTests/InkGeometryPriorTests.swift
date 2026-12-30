import XCTest
import Ink2TextCore
@testable import Ink2TextNative

private func box(_ x: Double, _ height: Double) -> InkBBox {
    InkBBox(x: x, y: 0, width: 12, height: height)
}

private func geomCandidates(_ pairs: [(String, Double)]) -> [InkCandidate] {
    pairs.map { InkCandidate(char: $0.0, confidence: $0.1) }
}

private func priorStroke(
    _ id: String,
    points: [(Double, Double)],
    width: Double = 6
) -> InkStroke {
    InkStroke(
        id: id,
        width: width,
        points: points.map { InkPoint(x: $0.0, y: $0.1) }
    )
}

private func priorStroke(
    _ id: String,
    _ x1: Double,
    _ y1: Double,
    _ x2: Double,
    _ y2: Double,
    width: Double = 6
) -> InkStroke {
    priorStroke(
        id,
        points: [(x1, y1), (x2, y2)],
        width: width
    )
}

private func priorLine(_ strokes: InkStroke...) -> InkLineCluster {
    let document = InkCanvasDocument(
        documentID: "",
        width: 400,
        height: 300,
        brushSize: 6,
        strokes: strokes
    )
    return InkSegmenter.segment(document)[0]
}

private func priorOLoop() -> InkStroke {
    priorStroke("o", points: [
        (10, 62), (17, 47), (26, 44), (34, 54),
        (32, 74), (20, 85), (7, 76), (10, 62),
    ])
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

    func testEmptyAndDegenerateInputsStayNeutral() {
        XCTAssertEqual(InkGeometryPrior.adjustments(for: []), [])
        XCTAssertEqual(
            InkGeometryPrior.adjustments(for: [box(0, 0), box(20, 0)]),
            [[:], [:]]
        )
        XCTAssertEqual(
            InkGeometryPrior.adjustments(for: [
                InkBBox(x: 0, y: 0, width: 12, height: -10),
                box(20, 0),
            ]),
            [[:], [:]]
        )
        XCTAssertEqual(
            InkGeometryPrior.punctuationHints(
                for: [],
                lineBox: InkBBox(x: 0, y: 0, width: 100, height: 100)
            ),
            []
        )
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

    func testPunctuationHintsDetectDotCommaTickAndQuotePair() {
        var line = priorLine(
            priorOLoop(),
            priorStroke("dot", 45, 86, 45, 86)
        )
        var hints = InkGeometryPrior.punctuationHints(
            for: line.characters,
            lineBox: line.bbox
        )
        XCTAssertEqual(hints.count, 2)
        XCTAssertEqual(hints[0], InkGeometryPrior.PunctuationHint())
        XCTAssertEqual(
            hints[1],
            InkGeometryPrior.PunctuationHint(
                adjustments: [
                    ".": InkGeometryPrior.lowerDotBonus,
                    ",": InkGeometryPrior.lowerDotCommaBonus,
                ],
                rescue: [".", ","]
            )
        )

        line = priorLine(
            priorOLoop(),
            priorStroke(
                "comma",
                points: [(45, 82), (44, 86), (43, 90)],
                width: 4
            )
        )
        hints = InkGeometryPrior.punctuationHints(
            for: line.characters,
            lineBox: line.bbox
        )
        XCTAssertEqual(
            hints[1],
            InkGeometryPrior.PunctuationHint(
                adjustments: [
                    ".": InkGeometryPrior.lowerMarkDotBonus,
                    ",": InkGeometryPrior.lowerMarkCommaBonus,
                ],
                rescue: [".", ","]
            )
        )

        line = priorLine(
            priorStroke("l", 10, 10, 10, 80),
            priorStroke("tick", 17, 25, 17, 38, width: 4)
        )
        XCTAssertEqual(line.characters.map(\.id), ["c:l", "c:tick"])
        hints = InkGeometryPrior.punctuationHints(
            for: line.characters,
            lineBox: line.bbox
        )
        XCTAssertEqual(
            hints[1],
            InkGeometryPrior.PunctuationHint(
                adjustments: ["'": InkGeometryPrior.upperTickBonus],
                rescue: ["'"]
            )
        )

        line = priorLine(
            priorStroke("q1", 60, 20, 60, 40, width: 6),
            priorStroke("q2", 74, 20, 74, 40, width: 6)
        )
        XCTAssertEqual(line.characters.map(\.id), ["c:q1,q2"])
        hints = InkGeometryPrior.punctuationHints(
            for: line.characters,
            lineBox: line.bbox
        )
        XCTAssertEqual(
            hints[0],
            InkGeometryPrior.PunctuationHint(
                adjustments: ["\"": InkGeometryPrior.quotePairBonus],
                rescue: ["\""]
            )
        )
    }

    func testStandaloneDotHintAndLetterShapesStayNeutral() {
        var line = priorLine(priorStroke("dot", 50, 50, 50, 50))
        XCTAssertEqual(
            InkGeometryPrior.punctuationHints(
                for: line.characters,
                lineBox: line.bbox
            ),
            [
                InkGeometryPrior.PunctuationHint(
                    adjustments: [
                        ".": InkGeometryPrior.standaloneDotBonus,
                        ",": InkGeometryPrior.standaloneDotCommaBonus,
                    ],
                    rescue: [".", ","]
                )
            ]
        )

        line = priorLine(
            priorStroke("h-stem", 10, 10, 10, 90),
            priorStroke("c", points: [(28, 50), (18, 60), (28, 80)]),
            priorStroke("u", points: [(42, 50), (42, 75), (52, 80), (62, 50)])
        )
        let hints = InkGeometryPrior.punctuationHints(
            for: line.characters,
            lineBox: line.bbox
        )
        XCTAssertTrue(
            hints.allSatisfy { $0 == InkGeometryPrior.PunctuationHint() }
        )
    }

    func testMergeAdjustmentsAddsHintWeights() {
        let base: [[String: Double]] = [["c": 1.0], [:], [".": 0.5]]
        let hints = [
            InkGeometryPrior.PunctuationHint(),
            InkGeometryPrior.PunctuationHint(
                adjustments: ["'": InkGeometryPrior.upperTickBonus],
                rescue: ["'"]
            ),
            InkGeometryPrior.PunctuationHint(
                adjustments: [".": InkGeometryPrior.lowerDotBonus],
                rescue: ["."]
            ),
        ]
        XCTAssertEqual(
            InkGeometryPrior.mergeAdjustments(base, hints: hints),
            [
                ["c": 1.0],
                ["'": InkGeometryPrior.upperTickBonus],
                [".": 0.5 + InkGeometryPrior.lowerDotBonus],
            ]
        )
    }
}
