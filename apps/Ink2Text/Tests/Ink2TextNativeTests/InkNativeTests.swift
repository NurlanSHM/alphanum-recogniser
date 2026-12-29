import XCTest
import Ink2TextCore
@testable import Ink2TextNative

private func makeStroke(
    _ id: String,
    _ x1: Double,
    _ y1: Double,
    _ x2: Double,
    _ y2: Double,
    width: Double = 6
) -> InkStroke {
    InkStroke(
        id: id,
        width: width,
        points: [InkPoint(x: x1, y: y1), InkPoint(x: x2, y: y2)]
    )
}

private func makeStroke(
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

private func makeHiStrokes() -> [InkStroke] {
    [
        makeStroke("h-stem", 23, 10, 23, 92),
        makeStroke(
            "h-hump",
            points: [(23, 56), (31, 44), (41, 40), (52, 45), (57, 58), (57, 92)]
        ),
        makeStroke("i-stem", 77, 48, 77, 92),
        makeStroke("i-dot", 77, 28, 77, 30),
    ]
}

private func makeHelloStrokes() -> [InkStroke] {
    [
        makeStroke("h-stem", 23, 10, 23, 92),
        makeStroke(
            "h-hump",
            points: [(23, 56), (31, 44), (41, 40), (52, 45), (57, 58), (57, 92)]
        ),
        makeStroke(
            "e",
            points: [
                (76, 66), (94, 66), (94, 50), (86, 41),
                (77, 46), (76, 63), (84, 80), (94, 76),
            ]
        ),
        makeStroke("l1", 114, 10, 114, 92),
        makeStroke("l2", 134, 10, 134, 92),
        makeStroke(
            "o",
            points: [
                (154, 62), (161, 47), (170, 44), (178, 54),
                (176, 74), (164, 85), (151, 76), (154, 62),
            ]
        ),
    ]
}

private func makeDocument(
    _ strokes: InkStroke...,
    documentID: String = ""
) -> InkCanvasDocument {
    InkCanvasDocument(
        documentID: documentID,
        width: 400,
        height: 300,
        brushSize: 6,
        strokes: strokes
    )
}

private func makeDocument(
    contentsOf strokes: [InkStroke],
    documentID: String = ""
) -> InkCanvasDocument {
    InkCanvasDocument(
        documentID: documentID,
        width: 400,
        height: 300,
        brushSize: 6,
        strokes: strokes
    )
}

private final class FakeClassifier: InkGlyphClassifier, @unchecked Sendable {
    let available: Bool
    private let lock = NSLock()
    private var rounds: [[InkCandidate]]
    private var index = 0
    private var counts: [Int] = []

    init(
        available: Bool = true,
        cachePredictions: Bool = false,
        rounds: [[InkCandidate]] = []
    ) {
        self.available = available
        self.cachePredictions = cachePredictions
        self.rounds = rounds
    }

    let cachePredictions: Bool

    var cachesPredictions: Bool { cachePredictions }

    var calls: Int {
        lock.lock()
        defer { lock.unlock() }
        return counts.count
    }

    var imageCounts: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return counts
    }

    func setRounds(_ newRounds: [[InkCandidate]]) {
        lock.lock()
        rounds = newRounds
        lock.unlock()
    }

    func predict(_ glyph: InkGlyph, topK: Int) throws -> [InkCandidate] {
        lock.lock()
        defer { lock.unlock() }
        counts.append(1)
        guard !rounds.isEmpty else { return [] }
        let round = rounds[min(index, rounds.count - 1)]
        index += 1
        return Array(round.prefix(max(1, topK)))
    }
}

private func candidates(_ pairs: [(String, Double)]) -> [InkCandidate] {
    pairs.map { InkCandidate(char: $0.0, confidence: $0.1) }
}

final class InkSegmenterTests: XCTestCase {
    func testTwoCharactersWithoutSpace() {
        let document = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            makeStroke("b", 50, 10, 50, 90)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(lines[0].characters.count, 2)
        XCTAssertFalse(lines[0].characters[1].spaceBefore)
    }

    func testWideGapBecomesSpace() {
        let document = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            makeStroke("b", 100, 10, 100, 90)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines[0].characters.count, 2)
        XCTAssertTrue(lines[0].characters[1].spaceBefore)
    }

    func testDotAboveStemStaysOneCharacter() {
        let document = makeDocument(
            makeStroke("stem", 10, 40, 10, 90),
            makeStroke("dot", 10, 22, 10, 22)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(lines[0].characters.count, 1)
    }

    func testCrossbarJoinsTwoStems() {
        let document = makeDocument(
            makeStroke("left", 10, 10, 10, 90),
            makeStroke("right", 50, 10, 50, 90),
            makeStroke("bar", 10, 50, 50, 50)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(lines[0].characters.count, 1)
    }

    func testTwoLinesSortedTopToBottom() {
        let document = makeDocument(
            makeStroke("top", 10, 10, 10, 90),
            makeStroke("bottom", 10, 200, 10, 280)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 2)
        XCTAssertLessThan(lines[0].bbox.minY, lines[1].bbox.minY)
    }

    func testTinySlantedOverlapDoesNotMerge() {
        let document = makeDocument(
            makeStroke("first", 10, 90, 40, 10),
            makeStroke("second", 42, 90, 72, 10)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(lines[0].characters.count, 2)
    }

    func testTouchingDiagonalsFormOneCharacter() {
        let document = makeDocument(
            makeStroke("v-left", 10, 10, 30, 80),
            makeStroke("v-right", 30, 80, 50, 10)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(lines[0].characters.count, 1)
    }

    func testCrossingStrokesFormOneCharacter() {
        let document = makeDocument(
            makeStroke("slash", 10, 90, 40, 10),
            makeStroke("backslash", 40, 90, 10, 10)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(lines[0].characters.count, 1)
    }

    func testOffsetDotStillJoinsStem() {
        let document = makeDocument(
            makeStroke("stem", 10, 40, 10, 90),
            makeStroke("dot", 14, 22, 14, 22)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(lines[0].characters.count, 1)
    }

    func testCloselySpacedLinesDoNotChain() {
        let document = makeDocument(
            makeStroke("line1", 10, 10, 10, 90),
            makeStroke("line2", 10, 100, 10, 180),
            makeStroke("line3", 10, 190, 10, 270)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 3)
        XCTAssertLessThan(lines[0].bbox.maxY, lines[1].bbox.minY)
        XCTAssertLessThan(lines[1].bbox.maxY, lines[2].bbox.minY)
    }

    func testAscenderDescenderNearMissDoesNotMergeLines() {
        let document = makeDocument(
            makeStroke("l1-main", 10, 10, 10, 90),
            makeStroke("l1-descender", 10, 60, 10, 110),
            makeStroke("l2-ascender", 10, 114, 10, 180),
            makeStroke("l2-main", 10, 120, 10, 200)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 2)
        XCTAssertEqual(lines[0].characters.count, 1)
        XCTAssertEqual(lines[1].characters.count, 1)
    }

    func testCloseLettersSegmentSeparatelyByDefault() {
        let document = makeDocument(
            contentsOf: makeHelloStrokes()
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(
            lines[0].characters.map(\.id),
            [
                "c:h-hump,h-stem",
                "c:e",
                "c:l1",
                "c:l2",
                "c:o",
            ]
        )
        XCTAssertTrue(lines[0].characters.allSatisfy { !$0.spaceBefore })
    }

    func testMultiStrokeLettersJoinWhileNeighboursSplit() {
        let document = makeDocument(contentsOf: makeHiStrokes())
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        let characters = lines[0].characters
        XCTAssertEqual(
            characters.map(\.id),
            ["c:h-hump,h-stem", "c:i-dot,i-stem"]
        )
        XCTAssertEqual(characters[1].gapBefore, 14.0, accuracy: 0.001)
    }

    func testQuotePairStrokesGroupIntoOneCluster() {
        for centerGap in [12.0, 20.0] {
            let document = makeDocument(
                makeStroke("q1", 200, 100, 200, 124, width: 6),
                makeStroke("q2", 200 + centerGap, 100, 200 + centerGap, 124, width: 6)
            )
            let lines = InkSegmenter.segment(document)
            XCTAssertEqual(lines.count, 1)
            XCTAssertEqual(lines[0].characters.map(\.id), ["c:q1,q2"])
        }
    }

    func testFullHeightStemsAreNotGroupedAsQuotes() {
        let document = makeDocument(
            makeStroke("l1", 200, 10, 200, 90, width: 6),
            makeStroke("l2", 212, 10, 212, 90, width: 6)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(lines[0].characters.map(\.id), ["c:l1", "c:l2"])
    }

    func testPeriodDoesNotMergeIntoPrecedingLetterOrDescender() {
        for (label, y1, y2) in [("letter", 40.0, 90.0), ("descender", 50.0, 120.0)] {
            let document = makeDocument(
                makeStroke(label, 100, y1, 100, y2),
                makeStroke("dot", 109, 89, 109, 89)
            )
            let lines = InkSegmenter.segment(document)
            XCTAssertEqual(lines.count, 1)
            XCTAssertEqual(
                lines[0].characters.map(\.id),
                ["c:\(label)", "c:dot"]
            )
        }
    }

    func testOffsetDotAboveStemStillJoins() {
        let document = makeDocument(
            makeStroke("i-stem", 100, 45, 100, 90),
            makeStroke("i-dot", 109, 30, 109, 30)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(
            lines[0].characters.map(\.id),
            ["c:i-dot,i-stem"]
        )
    }

    func testApostropheBesideAscenderStaysSeparate() {
        let document = makeDocument(
            makeStroke("l", 100, 10, 100, 90),
            makeStroke("tick", 109, 35, 109, 47, width: 6)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(lines[0].characters.map(\.id), ["c:l", "c:tick"])
    }

    func testClusterIDsStayUniqueWhenStrokeIDsContainDelimiters() {
        let document = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            makeStroke("b", 16, 10, 16, 90),
            makeStroke("a,b", 80, 10, 80, 90),
            makeStroke("a%2Cb", 150, 10, 150, 90),
            makeStroke("a:b", 220, 10, 220, 90)
        )
        let lines = InkSegmenter.segment(document)
        XCTAssertEqual(lines.count, 1)
        XCTAssertEqual(
            lines[0].characters.map(\.id),
            ["c:a,b", "c:a%2Cb", "c:a%252Cb", "c:a%3Ab"]
        )
    }

    func testSegmentationDefaultsStayAligned() {
        XCTAssertEqual(
            InkSegmenter.defaultSpaceRatio,
            InkRecognitionOptions.defaultSpaceRatio
        )
        XCTAssertEqual(
            InkSegmenter.defaultCharGapRatio,
            InkRecognitionOptions.defaultCharGapRatio
        )
        XCTAssertEqual(
            InkSegmenter.defaultLineGapRatio,
            InkRecognitionOptions.defaultLineGapRatio
        )
        XCTAssertEqual(InkSegmenter.defaultCharGapRatio, 0.06)
    }

    func testEmptyDocument() {
        XCTAssertTrue(InkSegmenter.segment(makeDocument()).isEmpty)
    }

    func testInvalidRatiosReturnNoLines() {
        let document = makeDocument(makeStroke("a", 10, 10, 10, 90))
        let invalidValues: [Double] = [-0.01, .nan, .infinity, -.infinity]
        for value in invalidValues {
            XCTAssertTrue(InkSegmenter.segment(document, spaceRatio: value).isEmpty)
            XCTAssertTrue(InkSegmenter.segment(document, charGapRatio: value).isEmpty)
            XCTAssertTrue(InkSegmenter.segment(document, lineGapRatio: value).isEmpty)
        }
        XCTAssertEqual(
            InkSegmenter.segment(
                document,
                spaceRatio: 0,
                charGapRatio: 0,
                lineGapRatio: 0
            ).count,
            1
        )
    }
}

final class InkASCIIHelpersTests: XCTestCase {
    func testPrintableASCIIHelpersRejectMultiScalarGraphemes() {
        XCTAssertTrue(InkASCII.isPredictable("A"))
        XCTAssertTrue(InkASCII.isPredictable("!"))
        XCTAssertFalse(InkASCII.isPredictable(" "))
        XCTAssertFalse(InkASCII.isPredictable("a\u{0301}"))
        XCTAssertFalse(InkASCII.isPredictable("é"))
        XCTAssertNil(InkASCII.swapCase("a\u{0301}"))
        XCTAssertNil(InkASCII.swapCase("A\u{0301}"))
        XCTAssertEqual(InkASCII.swapCase("a"), "A")
        XCTAssertEqual(InkASCII.swapCase("Z"), "z")
        XCTAssertNil(InkASCII.swapCase("0"))
    }
}

final class InkGlyphRendererTests: XCTestCase {
    func testRendererPreservesTopDownOrientation() {
        let cluster = InkSegmenter.segment(
            makeDocument(makeStroke("diag", 20, 10, 60, 90))
        )[0].characters[0]
        let glyph = InkGlyphRenderer.render(cluster)
        var topLeft = 0
        var topRight = 0
        for y in 0..<(InkGlyph.size / 2) {
            for x in 0..<InkGlyph.size {
                let value = Int(glyph.pixels[y * InkGlyph.size + x])
                if x < InkGlyph.size / 2 {
                    topLeft += value
                } else {
                    topRight += value
                }
            }
        }
        XCTAssertGreaterThan(topLeft, 0)
        XCTAssertGreaterThan(topLeft, topRight)
    }

    func testRendererRejectsSizesAndPaddingOutsideFixedBuffer() {
        let cluster = InkSegmenter.segment(
            makeDocument(makeStroke("a", 10, 10, 10, 90))
        )[0].characters[0]
        let blank = InkGlyph(pixels: [UInt8](repeating: 0, count: InkGlyph.pixelCount))

        XCTAssertTrue(InkGlyphRenderer.render(cluster).pixels.contains { $0 > 0 })
        XCTAssertEqual(InkGlyphRenderer.render(cluster, size: 32), blank)
        XCTAssertEqual(InkGlyphRenderer.render(cluster, size: 128), blank)
        XCTAssertEqual(InkGlyphRenderer.render(cluster, padding: -4), blank)
        XCTAssertEqual(InkGlyphRenderer.render(cluster, padding: 40), blank)
        XCTAssertTrue(InkGlyphRenderer.render(cluster, padding: 0).pixels.contains { $0 > 0 })
    }

    func testTinyHorizontalDabUsesRoundCaps() {
        let cluster = InkSegmenter.segment(
            makeDocument(makeStroke("dot", 50, 50, 52, 50, width: 6))
        )[0].characters[0]
        let glyph = InkGlyphRenderer.render(cluster)
        var minX = InkGlyph.size
        var minY = InkGlyph.size
        var maxX = -1
        var maxY = -1
        for y in 0..<InkGlyph.size {
            for x in 0..<InkGlyph.size where glyph.pixels[y * InkGlyph.size + x] > 0 {
                minX = min(minX, x)
                minY = min(minY, y)
                maxX = max(maxX, x)
                maxY = max(maxY, y)
            }
        }
        XCTAssertGreaterThan(maxX - minX, maxY - minY)
    }

    func testRendererRoundsHalvesToEvenLikePython() {
        XCTAssertEqual(InkGlyphRenderer.pythonRounded(22.5), 22)
        XCTAssertEqual(InkGlyphRenderer.pythonRounded(23.5), 24)
        XCTAssertEqual(InkGlyphRenderer.pythonRounded(2.5), 2)
        XCTAssertEqual(InkGlyphRenderer.pythonRounded(3.5), 4)
        XCTAssertEqual(InkGlyphRenderer.pythonRounded(-0.5), 0)
        XCTAssertEqual(InkGlyphRenderer.pythonRounded(-1.5), -2)
        XCTAssertEqual(InkGlyphRenderer.pythonRounded(-2.5), -2)
        XCTAssertEqual(InkGlyphRenderer.pythonRounded(.nan), 0)
    }

    func testRendererRejectsNonFiniteAndOversizedGeometry() {
        let blank = InkGlyph(pixels: [UInt8](repeating: 0, count: InkGlyph.pixelCount))
        let validBox = InkBBox(x: 0, y: 0, width: 20, height: 20)
        func cluster(
            _ strokes: [InkStroke],
            bbox: InkBBox = validBox
        ) -> InkCharCluster {
            InkCharCluster(id: "c:test", strokes: strokes, bbox: bbox)
        }

        let nanPoint = InkStroke(
            id: "nan",
            width: 6,
            points: [InkPoint(x: .nan, y: 10), InkPoint(x: 10, y: 20)]
        )
        XCTAssertEqual(InkGlyphRenderer.render(cluster([nanPoint])), blank)

        let nanWidth = InkStroke(
            id: "width",
            width: .nan,
            points: [InkPoint(x: 10, y: 10), InkPoint(x: 10, y: 20)]
        )
        XCTAssertEqual(InkGlyphRenderer.render(cluster([nanWidth])), blank)

        let validStroke = makeStroke("valid", 0, 0, 10, 10)
        let infiniteBox = InkBBox(x: 0, y: 0, width: .infinity, height: 20)
        XCTAssertEqual(
            InkGlyphRenderer.render(cluster([validStroke], bbox: infiniteBox)),
            blank
        )

        let hugeStroke = makeStroke("huge", 0, 0, 1_000_000, 1_000_000)
        let hugeBox = InkBBox(x: 0, y: 0, width: 1_000_000, height: 1_000_000)
        XCTAssertEqual(
            InkGlyphRenderer.render(cluster([hugeStroke], bbox: hugeBox)),
            blank
        )

        let hugePoint = makeStroke("huge-point", 0, 0, 1e300, 1e300)
        XCTAssertEqual(
            InkGlyphRenderer.render(cluster([hugePoint], bbox: validBox)),
            blank
        )

        let tooManyPoints = InkStroke(
            id: "points",
            width: 6,
            points: [InkPoint](
                repeating: InkPoint(x: 0, y: 0),
                count: InkLimits.maxPointsPerStroke + 1
            )
        )
        XCTAssertEqual(InkGlyphRenderer.render(cluster([tooManyPoints])), blank)
    }
}

final class InkDecoderTests: XCTestCase {
    func testNormalizeFiltersAndDeduplicates() {
        let normalized = InkCandidateDecoder.normalize(
            candidates([
                ("O", 0.6), ("0", 0.4), (" ", 0.99),
                ("O", 0.7), ("!", 0.2),
            ]),
            topK: 3
        )
        XCTAssertEqual(
            normalized,
            candidates([("O", 0.7), ("0", 0.4), ("!", 0.2)])
        )
    }

    func testPreserveCaseAlternativesKeepsTopKAndAppendsRawPairs() {
        let raw = candidates([
            ("W", 0.9), ("A", 0.8), ("B", 0.7), ("C", 0.6),
            ("D", 0.5), ("w", 0.02), ("a", 0.03),
        ])
        let base = InkCandidateDecoder.normalize(raw, topK: 5)
        XCTAssertEqual(base.map(\.char), ["W", "A", "B", "C", "D"])

        let preserved = InkCandidateDecoder.preserveCaseAlternatives(
            base,
            raw: raw,
            topK: 5
        )
        XCTAssertEqual(
            preserved.map(\.char),
            ["W", "A", "B", "C", "D", "a", "w"]
        )
        XCTAssertEqual(Array(preserved.prefix(5)), base)
        XCTAssertEqual(preserved[5].confidence, 0.03, accuracy: 1e-12)
        XCTAssertEqual(preserved[6].confidence, 0.02, accuracy: 1e-12)

        let already = candidates([("C", 0.6), ("c", 0.5), ("a", 0.4)])
        XCTAssertEqual(
            InkCandidateDecoder.preserveCaseAlternatives(
                InkCandidateDecoder.normalize(already, topK: 3),
                raw: already,
                topK: 3
            ),
            already
        )
        let missing = candidates([("C", 0.6), ("a", 0.1), ("b", 0.09)])
        XCTAssertEqual(
            InkCandidateDecoder.preserveCaseAlternatives(
                InkCandidateDecoder.normalize(missing, topK: 3),
                raw: missing,
                topK: 3
            ),
            missing
        )
    }

    func testPreserveLookalikeAlternativesAppendsRawConfusionPartners() {
        let raw = candidates([
            ("1", 0.70), ("X", 0.10), ("Y", 0.09), ("Z", 0.08),
            ("Q", 0.07), ("l", 0.06), ("I", 0.05), ("|", 0.04),
            ("x", 0.03),
        ])
        let base = InkCandidateDecoder.normalize(raw, topK: 5)
        XCTAssertEqual(base.map(\.char), ["1", "X", "Y", "Z", "Q"])

        let preserved = InkCandidateDecoder.preserveLookalikeAlternatives(
            base,
            raw: raw,
            topK: 5
        )
        XCTAssertEqual(
            preserved.map(\.char),
            ["1", "X", "Y", "Z", "Q", "l", "I", "|", "x"]
        )
        XCTAssertEqual(Array(preserved.prefix(5)), base)
        XCTAssertEqual(preserved[5].confidence, 0.06, accuracy: 1e-12)
        XCTAssertEqual(preserved[6].confidence, 0.05, accuracy: 1e-12)
        XCTAssertEqual(preserved[7].confidence, 0.04, accuracy: 1e-12)
        XCTAssertEqual(preserved[8].confidence, 0.03, accuracy: 1e-12)

        let digitRaw = candidates([("0", 0.60), ("O", 0.50), ("o", 0.11)])
        let digitBase = InkCandidateDecoder.normalize(digitRaw, topK: 1)
        XCTAssertEqual(
            InkCandidateDecoder.preserveCaseAlternatives(
                digitBase,
                raw: digitRaw,
                topK: 1
            ),
            digitBase
        )
        XCTAssertEqual(
            InkCandidateDecoder.preserveLookalikeAlternatives(
                digitBase,
                raw: digitRaw,
                topK: 1
            ),
            candidates([("0", 0.60), ("O", 0.50), ("o", 0.11)])
        )

        let already = candidates([
            ("0", 0.60), ("O", 0.50), ("A", 0.40), ("B", 0.30),
            ("C", 0.20), ("o", 0.11),
        ])
        let baseAlready = InkCandidateDecoder.normalize(already, topK: 5)
        XCTAssertEqual(
            InkCandidateDecoder.preserveLookalikeAlternatives(
                baseAlready,
                raw: already,
                topK: 5
            ),
            baseAlready + candidates([("o", 0.11)])
        )
        let missing = candidates([("0", 0.60), ("X", 0.10), ("x", 0.09)])
        let baseMissing = InkCandidateDecoder.normalize(missing, topK: 1)
        XCTAssertEqual(
            InkCandidateDecoder.preserveLookalikeAlternatives(
                baseMissing,
                raw: missing,
                topK: 1
            ),
            baseMissing
        )
    }

    func testLookalikeRescueLetsWordContextCorrectZeroForO() {
        let rawRows = [
            candidates([("h", 0.99)]),
            candidates([("e", 0.99)]),
            candidates([("l", 0.99)]),
            candidates([("l", 0.99)]),
            candidates([("0", 0.60), ("O", 0.12), ("o", 0.07)]),
        ]
        let lattice = rawRows.map { raw in
            InkCandidateDecoder.preserveLookalikeAlternatives(
                InkCandidateDecoder.normalize(raw, topK: 1),
                raw: raw,
                topK: 1
            )
        }
        XCTAssertNotEqual(lattice.last?.first?.char, "o")

        let result = InkCandidateDecoder.decode(
            lattice,
            context: InkContextModel(words: ["hello"])
        )
        XCTAssertEqual(result, ["h", "e", "l", "l", "o"])
    }

    func testRescueCandidatesAppendsRawSupportedTargetsOnly() {
        let raw = candidates([
            ("H", 0.9), ("N", 0.08), ("\"", 0.01), ("m", 0.005),
        ])
        let base = InkCandidateDecoder.normalize(raw, topK: 2)
        XCTAssertEqual(base.map(\.char), ["H", "N"])

        let rescued = InkCandidateDecoder.rescueCandidates(
            base,
            raw: raw,
            chars: ["\"", "\"", ".", "m"],
            topK: 2
        )
        XCTAssertEqual(Array(rescued.prefix(2)), base)
        XCTAssertEqual(rescued[2], InkCandidate(char: "\"", confidence: 0.01))
        XCTAssertEqual(rescued[3], InkCandidate(char: "m", confidence: 0.005))
        XCTAssertEqual(rescued.count, 4)
        XCTAssertFalse(rescued.contains { $0.char == "." })
        XCTAssertEqual(
            InkCandidateDecoder.rescueCandidates(
                base,
                raw: [],
                chars: [".", ","],
                topK: 2
            ),
            base
        )
        XCTAssertEqual(
            InkCandidateDecoder.rescueCandidates(
                [],
                raw: raw,
                chars: [".", ","],
                topK: 2
            ),
            []
        )
    }

    func testDigitContextPrefersZero() {
        let result = InkCandidateDecoder.decode(
            [
                candidates([("O", 0.6), ("0", 0.4)]),
                candidates([("1", 0.99)]),
            ],
            context: InkContextModel()
        )
        XCTAssertEqual(result, ["0", "1"])
    }

    func testWordContextPrefersDictionary() {
        let result = InkCandidateDecoder.decode(
            [
                candidates([("e", 0.55), ("c", 0.50)]),
                candidates([("a", 0.9)]),
                candidates([("t", 0.9)]),
            ],
            context: InkContextModel(words: ["cat"])
        )
        XCTAssertEqual(result, ["c", "a", "t"])
    }

    func testTrigramsIgnoreCaseAndTokenBoundaries() {
        let context = InkContextModel(
            trigrams: ["the": 0.5],
            uppercasePenalty: 0,
            initialUppercasePenalty: 0,
            midSentenceInitialUppercasePenalty: 0
        )
        XCTAssertEqual(context.scoreSequence(["T", "H", "E"]), 0.5)
        XCTAssertEqual(
            context.scoreSequence(
                ["t", "h", "e"],
                spacesBefore: [false, false, true]
            ),
            0.0
        )
    }

    func testClassPriorRespectsTokenBoundaries() {
        let context = InkContextModel(
            classPenalty: 0.5,
            uppercasePenalty: 0,
            initialUppercasePenalty: 0,
            midSentenceInitialUppercasePenalty: 0,
            mixedCasePenalty: 0
        )
        XCTAssertEqual(context.scoreSequence(["A", "1"]), -0.5)
        XCTAssertEqual(
            context.scoreSequence(
                ["A", "1"],
                spacesBefore: [false, true]
            ),
            0.0
        )
    }

    func testCasePriorPrefersConsistentCase() {
        let context = InkContextModel(
            casePenalty: 0.5,
            uppercasePenalty: 0,
            initialUppercasePenalty: 0,
            midSentenceInitialUppercasePenalty: 0,
            mixedCasePenalty: 0
        )
        XCTAssertEqual(context.scoreSequence(["H", "e", "l", "l", "o"]), 0.0)
        XCTAssertEqual(context.scoreSequence(["h", "e", "l", "l", "o"]), 0.0)
        XCTAssertEqual(context.scoreSequence(["H", "E", "l", "l", "o"]), -0.5)
        XCTAssertEqual(context.scoreSequence(["h", "e", "L", "L", "o"]), -1.0)
        XCTAssertEqual(
            context.scoreSequence(
                ["a", "B"],
                spacesBefore: [false, true]
            ),
            0.0
        )
    }

    func testCasePriorSeparatesConfusableLAndI() {
        let result = InkCandidateDecoder.decode(
            [
                candidates([("h", 0.99)]),
                candidates([("e", 0.99)]),
                candidates([("I", 0.55), ("l", 0.50)]),
                candidates([("l", 0.99)]),
                candidates([("o", 0.99)]),
            ],
            context: InkContextModel(
                casePenalty: 0.5,
                uppercasePenalty: 0,
                initialUppercasePenalty: 0,
                midSentenceInitialUppercasePenalty: 0,
                mixedCasePenalty: 0
            )
        )
        XCTAssertEqual(result, ["h", "e", "l", "l", "o"])
    }

    func testLowercaseContextOverridesUppercaseModelBias() {
        let result = InkCandidateDecoder.decode(
            [
                candidates([("C", 0.8), ("c", 0.5)]),
                candidates([("A", 0.8), ("a", 0.5)]),
                candidates([("T", 0.8), ("t", 0.5)]),
            ],
            context: InkContextModel(words: ["cat"])
        )
        XCTAssertEqual(result, ["c", "a", "t"])
    }

    func testTitlecaseWordSurvivesCasePrior() {
        let result = InkCandidateDecoder.decode(
            [
                candidates([("H", 0.99), ("h", 0.01)]),
                candidates([("e", 0.8), ("E", 0.5)]),
                candidates([("l", 0.8), ("L", 0.5)]),
                candidates([("l", 0.8), ("L", 0.5)]),
                candidates([("o", 0.8), ("O", 0.5)]),
            ],
            context: InkContextModel(words: ["hello"])
        )
        XCTAssertEqual(result, ["H", "e", "l", "l", "o"])
    }

    func testAllCapsWordSurvivesCasePrior() {
        let result = InkCandidateDecoder.decode(
            [
                candidates([("H", 0.99), ("h", 0.01)]),
                candidates([("E", 0.99), ("e", 0.01)]),
                candidates([("L", 0.99), ("l", 0.01)]),
                candidates([("L", 0.99), ("l", 0.01)]),
                candidates([("O", 0.99), ("o", 0.01)]),
            ],
            context: InkContextModel(words: ["hello"])
        )
        XCTAssertEqual(result, ["H", "E", "L", "L", "O"])
    }

    func testMidSentenceCapitalIsPenalised() {
        let context = InkContextModel(
            words: ["hello", "world"],
            trigrams: ["zzz": 0.0]
        )
        let spaces = Array(repeating: false, count: 5) + [true]
            + Array(repeating: false, count: 4)
        let lower = context.scoreSequence(
            ["h", "e", "l", "l", "o", "w", "o", "r", "l", "d"],
            spacesBefore: spaces
        )
        let title = context.scoreSequence(
            ["h", "e", "l", "l", "o", "W", "o", "r", "l", "d"],
            spacesBefore: spaces
        )
        XCTAssertEqual(
            lower - title,
            context.midSentenceInitialUppercasePenalty,
            accuracy: 1e-9
        )
    }

    func testSentenceInitialCapitalIsCheaperThanMidSentence() {
        let context = InkContextModel(
            words: ["hello"],
            trigrams: ["zzz": 0.0]
        )
        let spaces = [false, true, false, false, false, false]
        let start = context.scoreSequence(["H", "e", "l", "l", "o"])
        let mid = context.scoreSequence(
            ["x", "H", "e", "l", "l", "o"],
            spacesBefore: spaces
        )
        XCTAssertEqual(
            start - mid,
            context.midSentenceInitialUppercasePenalty
                - context.initialUppercasePenalty,
            accuracy: 1e-9
        )
    }

    func testStandaloneSentencePunctuationResetsSentenceStart() {
        let context = InkContextModel(
            trigrams: ["zzz": 0.0],
            classPenalty: 0,
            casePenalty: 0,
            uppercasePenalty: 0,
            initialUppercasePenalty: 0,
            midSentenceInitialUppercasePenalty: 1.0,
            mixedCasePenalty: 0
        )
        let spaces = Array(repeating: false, count: 5) + [true, true]
            + Array(repeating: false, count: 4)
        let standalone = context.scoreSequence(
            ["H", "e", "l", "l", "o", "!", "W", "o", "r", "l", "d"],
            spacesBefore: spaces
        )
        let resumed = context.scoreSequence(
            ["H", "e", "l", "l", "o", "x", "W", "o", "r", "l", "d"],
            spacesBefore: spaces
        )
        let comma = context.scoreSequence(
            ["H", "e", "l", "l", "o", ",", "W", "o", "r", "l", "d"],
            spacesBefore: spaces
        )

        XCTAssertEqual(standalone, 0.0, accuracy: 1e-9)
        XCTAssertEqual(
            resumed,
            -context.midSentenceInitialUppercasePenalty,
            accuracy: 1e-9
        )
        XCTAssertEqual(comma, resumed, accuracy: 1e-9)
    }

    func testPrefixBonusGuidesPartialWords() {
        let context = InkContextModel(
            words: ["hello"],
            trigrams: ["zzz": 0.0]
        )
        let prefix = context.scoreSequence(["h", "e", "l"])
        let other = context.scoreSequence(["h", "e", "x"])
        XCTAssertEqual(prefix - other, 6.0, accuracy: 1e-9)
    }

    func testStandaloneIBonusSeparatesIFromOne() {
        let result = InkCandidateDecoder.decode(
            [candidates([("1", 0.6), ("I", 0.5)])],
            context: InkContextModel(trigrams: ["zzz": 0.0])
        )
        XCTAssertEqual(result, ["I"])

        let withoutBonus = InkCandidateDecoder.decode(
            [candidates([("1", 0.6), ("I", 0.5)])],
            context: InkContextModel(
                trigrams: ["zzz": 0.0],
                standaloneI: false
            )
        )
        XCTAssertEqual(withoutBonus, ["1"])
    }

    func testWordsAreNormalisedToLowercase() {
        let context = InkContextModel(words: ["Cat"])
        XCTAssertTrue(context.words.contains("cat"))
        XCTAssertGreaterThan(
            context.scoreSequence(["c", "a", "t"]),
            context.scoreSequence(["C", "A", "T"])
        )
    }

    func testContextScoringMatchesPythonReference() {
        let context = InkContextModel(
            words: ["hello", "world", "cat", "don't"]
        )
        let sentenceSpace = [false, false, false, false, false, true]
            + [false, false, false, false]
        let punctuationSpace = [false, false, false, false, false, false, true]
            + [false, false, false, false]

        XCTAssertEqual(
            context.scoreSequence(["H", "e", "l", "l", "o"]),
            7.769861,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            context.scoreSequence(
                ["h", "e", "l", "l", "o", "W", "o", "r", "l", "d"],
                spacesBefore: sentenceSpace
            ),
            15.539722,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            context.scoreSequence(
                ["h", "e", "l", "l", "o", ".", "W", "o", "r", "l", "d"],
                spacesBefore: punctuationSpace
            ),
            16.289722,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            context.scoreSequence(
                ["h", "e", "l", "l", "o", ",", "W", "o", "r", "l", "d"],
                spacesBefore: punctuationSpace
            ),
            15.539722,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            context.scoreSequence(
                ["H", "e", "l", "l", "o", "!", "w", "o", "r", "l", "d"],
                spacesBefore: punctuationSpace
            ),
            16.289722,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            context.scoreSequence(["d", "o", "n", "'", "t"]),
            8.519861,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            context.scoreSequence(["h", "e", "l"]),
            6.173287,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            context.scoreSequence(["c", "A", "t"]),
            2.673287,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            context.scoreSequence(["I"]),
            1.0,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            context.scoreSequence(["(", "c", "a", "t", ")"]),
            8.173287,
            accuracy: 1e-6
        )
    }

    func testLockedCandidateIsForced() {
        let result = InkCandidateDecoder.decode(
            [candidates([("O", 0.99)])],
            locked: [0: "0"]
        )
        XCTAssertEqual(result, ["0"])
    }

    func testLockStoreLocksThenReportsStale() {
        var store = InkLockStore(threshold: 0.95, stableFrames: 2)
        var observation = store.observe("c1", "H", confidence: 0.99)
        XCTAssertEqual(observation.char, "H")
        XCTAssertFalse(observation.locked)
        XCTAssertFalse(observation.stale)

        observation = store.observe("c1", "H", confidence: 0.99)
        XCTAssertTrue(observation.locked)
        XCTAssertEqual(store.lockedChar("c1"), "H")

        observation = store.observe(
            "c1",
            "H",
            confidence: 0.0,
            evidenceChar: "A",
            evidenceConfidence: 0.99
        )
        XCTAssertEqual(observation.char, "H")
        XCTAssertTrue(observation.locked)
        XCTAssertTrue(observation.stale)

        store.release("c1")
        XCTAssertFalse(store.isLocked("c1"))
    }

    func testLockStoreRequiresStabilityAndThreshold() {
        var store = InkLockStore(threshold: 0.95, stableFrames: 2)
        _ = store.observe("c1", "H", confidence: 0.99)
        _ = store.observe("c1", "A", confidence: 0.99)
        XCTAssertTrue(store.observe("c1", "A", confidence: 0.99).locked)

        var single = InkLockStore(threshold: 0.95, stableFrames: 1)
        XCTAssertFalse(single.observe("c1", "H", confidence: 0.94).locked)
    }

    func testManualLockIsAuthoritativeAndNeverStale() throws {
        var store = InkLockStore(threshold: 0.95, stableFrames: 2)
        try store.forceLock("c1", "0")
        XCTAssertEqual(store.lockedChar("c1"), "0")
        XCTAssertTrue(store.isLocked("c1"))

        let observation = store.observe(
            "c1",
            "O",
            confidence: 0.0,
            evidenceChar: "O",
            evidenceConfidence: 0.99
        )
        XCTAssertEqual(observation.char, "0")
        XCTAssertTrue(observation.locked)
        XCTAssertFalse(observation.stale)
        XCTAssertEqual(store.snapshot()["c1"]?.manual, true)

        store.release("c1")
        XCTAssertFalse(store.isLocked("c1"))
    }

    func testManualLockRejectsUnpredictableCharsAndBlankIDs() {
        var store = InkLockStore()
        for (id, char) in [("", "A"), ("c1", " "), ("c1", "\n"), ("c1", "AB"), ("c1", "")] {
            XCTAssertThrowsError(try store.forceLock(id, char))
        }
    }
}

final class InkCorrectionMemoryTests: XCTestCase {
    private func feature(active: Int = 0) -> [Double] {
        var values = [Double](repeating: 0, count: InkCorrectionMemory.featureSize)
        values[active % values.count] = 1.0
        return values
    }

    func testGlyphFeatureIsCompactAndUnitRange() {
        var pixels = [UInt8](repeating: 0, count: InkGlyph.pixelCount)
        for y in 8...56 {
            for x in 12...50 {
                pixels[y * InkGlyph.size + x] = 255
            }
        }
        let feature = InkGlyph(pixels: pixels).feature()
        XCTAssertEqual(feature.count, InkCorrectionMemory.featureSize)
        XCTAssertGreaterThan(feature.max() ?? 0, 0.5)
        XCTAssertGreaterThanOrEqual(feature.min() ?? 0, 0.0)
        XCTAssertLessThanOrEqual(feature.max() ?? 1, 1.0)
    }

    func testGlyphFeatureMatchesPillowBoxQuantisation() {
        var pixels = [UInt8](repeating: 0, count: InkGlyph.pixelCount)
        for y in 0..<InkGlyph.size {
            for x in 0..<32 {
                pixels[y * InkGlyph.size + x] = 255
            }
        }
        let feature = InkGlyph(pixels: pixels).feature()
        for row in 0..<12 {
            for column in 0..<12 {
                XCTAssertEqual(
                    feature[row * 12 + column],
                    column < 6 ? 1.0 : 0.0,
                    "cell \(row),\(column)"
                )
            }
        }
    }

    func testGlyphFeatureRejectsInvalidGridDimensions() {
        let glyph = InkGlyph(
            pixels: [UInt8](repeating: 255, count: InkGlyph.pixelCount)
        )
        XCTAssertTrue(glyph.feature(grid: 0).isEmpty)
        XCTAssertTrue(glyph.feature(grid: -1).isEmpty)
        XCTAssertTrue(glyph.feature(grid: InkGlyph.maxFeatureGrid + 1).isEmpty)
        XCTAssertEqual(glyph.feature(grid: 8).count, 64)
    }

    func testInitializerNormalizesNonFiniteMinSimilarity() {
        let nanMemory = InkCorrectionMemory(minSimilarity: .nan)
        XCTAssertEqual(nanMemory.minSimilarity, InkCorrectionMemory.defaultMinSimilarity)
        XCTAssertTrue(nanMemory.minSimilarity.isFinite)
        XCTAssertEqual(InkCorrectionMemory(minSimilarity: .infinity).minSimilarity, 1)
        XCTAssertEqual(InkCorrectionMemory(minSimilarity: -.infinity).minSimilarity, 0)
    }

    func testRendererProducesNonEmpty64x64Crop() {
        let cluster = InkSegmenter.segment(
            makeDocument(makeStroke("a", 10, 10, 10, 90))
        )[0].characters[0]
        let glyph = InkGlyphRenderer.render(cluster)
        XCTAssertEqual(glyph.pixels.count, InkGlyph.pixelCount)
        XCTAssertTrue(glyph.pixels.contains { $0 > 0 })
    }

    func testRecordStatsRemoveAndClear() throws {
        var memory = InkCorrectionMemory()
        try memory.record(source: "doc:c1", feature: feature(active: 0), char: "0", created: 10)
        try memory.record(source: "doc:c2", feature: feature(active: 1), char: "0", created: 11)
        try memory.record(source: "doc:c3", feature: feature(active: 2), char: "O", created: 12)

        XCTAssertEqual(memory.count, 3)
        XCTAssertEqual(
            memory.stats(),
            CorrectionSummary(
                count: 3,
                characters: [
                    CorrectionCount(char: "0", count: 2),
                    CorrectionCount(char: "O", count: 1),
                ]
            )
        )

        XCTAssertTrue(memory.remove(source: "doc:c1"))
        XCTAssertFalse(memory.remove(source: "doc:missing"))
        XCTAssertEqual(memory.stats().count, 2)

        memory.clear()
        XCTAssertEqual(memory.count, 0)
        XCTAssertEqual(memory.stats(), CorrectionSummary())
    }

    func testRecordValidatesValues() {
        var memory = InkCorrectionMemory()
        XCTAssertThrowsError(try memory.record(source: "", feature: feature(active: 0), char: "0"))
        XCTAssertThrowsError(try memory.record(source: "doc:c", feature: feature(active: 0), char: " "))
        XCTAssertThrowsError(try memory.record(source: "doc:c", feature: feature(active: 0), char: "AB"))
        XCTAssertThrowsError(
            try memory.record(
                source: "doc:c",
                feature: [Double](repeating: 0, count: InkCorrectionMemory.featureSize),
                char: "0"
            )
        )
        XCTAssertThrowsError(
            try memory.record(
                source: "doc:c",
                feature: [Double](repeating: 0.5, count: InkCorrectionMemory.featureSize - 1),
                char: "0"
            )
        )
        var invalid = [Double](repeating: 0, count: InkCorrectionMemory.featureSize)
        invalid[0] = 2.0
        XCTAssertThrowsError(try memory.record(source: "doc:c", feature: invalid, char: "0"))
        XCTAssertThrowsError(
            try memory.record(source: "doc:c", feature: feature(active: 0), char: "0", created: .nan)
        )
        XCTAssertEqual(memory.count, 0)
    }

    func testReplacesSameSourceAndPrunesOldest() throws {
        var memory = InkCorrectionMemory(maxPrototypes: 2)
        try memory.record(source: "doc:c1", feature: feature(active: 0), char: "O")
        try memory.record(source: "doc:c2", feature: feature(active: 1), char: "O")
        try memory.record(source: "doc:c1", feature: feature(active: 2), char: "0")

        XCTAssertEqual(memory.count, 2)
        XCTAssertEqual(
            memory.rerank(candidates([("O", 0.9)]), feature: feature(active: 2), topK: 3).first?.char,
            "0"
        )
        XCTAssertEqual(
            memory.rerank(candidates([("O", 0.9)]), feature: feature(active: 0), topK: 3).first?.char,
            "O"
        )

        try memory.record(source: "doc:c3", feature: feature(active: 3), char: "8")
        XCTAssertEqual(
            memory.rerank(candidates([("O", 0.9)]), feature: feature(active: 1), topK: 3).first?.char,
            "O"
        )
        XCTAssertEqual(
            memory.rerank(candidates([("O", 0.9)]), feature: feature(active: 0), topK: 3).first?.char,
            "O"
        )
    }

    func testPersistsAndReloadsAtomically() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2text-native-memory-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let path = directory.appendingPathComponent("nested/corrections.json")

        var memory = InkCorrectionMemory(path: path)
        try memory.record(source: "doc-1:c:a", feature: feature(active: 5), char: "0", created: 123)

        XCTAssertTrue(FileManager.default.fileExists(atPath: path.path))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: path)) as? [String: Any]
        )
        XCTAssertEqual(object["version"] as? Int, 1)
        let prototypes = try XCTUnwrap(object["prototypes"] as? [[String: Any]])
        XCTAssertEqual(prototypes.first?["source"] as? String, "doc-1:c:a")
        let savedFeature = try XCTUnwrap(prototypes.first?["feature"] as? [Int])
        XCTAssertEqual(savedFeature[5], 255)

        var reloaded = InkCorrectionMemory(path: path)
        XCTAssertEqual(reloaded.count, 1)
        let ranked = reloaded.rerank(
            candidates([("O", 0.55)]),
            feature: feature(active: 5),
            topK: 3
        )
        XCTAssertEqual(ranked.first?.char, "0")
        XCTAssertGreaterThan(ranked.first?.confidence ?? 0, 0.9)

        reloaded.remove(source: "doc-1:c:a")
        XCTAssertEqual(InkCorrectionMemory(path: path).stats().count, 0)
    }

    func testCorruptFileIsIgnoredWithoutCrashing() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2text-native-memory-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let path = directory.appendingPathComponent("corrections.json")

        try Data("{not json".utf8).write(to: path)
        let memory = InkCorrectionMemory(path: path)
        XCTAssertEqual(memory.count, 0)
        XCTAssertNotNil(memory.loadError)

        try Data(#"{"version":99,"prototypes":[]}"#.utf8).write(to: path)
        XCTAssertEqual(InkCorrectionMemory(path: path).count, 0)

        for version in ["1.0", "true", "\"1\""] {
            try Data("{\"version\":\(version),\"prototypes\":[]}".utf8).write(to: path)
            let loaded = InkCorrectionMemory(path: path)
            XCTAssertEqual(loaded.count, 0)
            XCTAssertNotNil(loaded.loadError, "version \(version)")
        }
    }

    func testLoadSkipsNullCreatedButDefaultsMissingCreated() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2text-native-memory-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let path = directory.appendingPathComponent("corrections.json")

        var feature = [Int](repeating: 0, count: InkCorrectionMemory.featureSize)
        feature[2] = 255
        let missingCreated: [String: Any] = [
            "source": "missing-created",
            "char": "0",
            "feature": feature,
        ]
        var nullCreated = missingCreated
        nullCreated["source"] = "null-created"
        nullCreated["char"] = "1"
        nullCreated["created"] = NSNull()
        var boolCreated = missingCreated
        boolCreated["source"] = "bool-created"
        boolCreated["char"] = "2"
        boolCreated["created"] = true
        var stringCreated = missingCreated
        stringCreated["source"] = "string-created"
        stringCreated["char"] = "3"
        stringCreated["created"] = "5"
        let payload: [String: Any] = [
            "version": 1,
            "prototypes": [nullCreated, boolCreated, stringCreated, missingCreated],
        ]
        try JSONSerialization.data(withJSONObject: payload).write(to: path)

        let loaded = InkCorrectionMemory(path: path)

        XCTAssertNil(loaded.loadError)
        XCTAssertEqual(loaded.count, 1)
        XCTAssertEqual(
            loaded.stats().characters,
            [CorrectionCount(char: "0", count: 1)]
        )
    }

    func testLoadSkipsIndividualMalformedPrototypes() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2text-native-memory-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let path = directory.appendingPathComponent("corrections.json")

        var memory = InkCorrectionMemory(path: path)
        try memory.record(
            source: "doc:valid1",
            feature: feature(active: 1),
            char: "0",
            created: 1
        )
        try memory.record(
            source: "doc:valid2",
            feature: feature(active: 2),
            char: "1",
            created: 2
        )
        let raw = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: path)) as? [String: Any]
        )
        let valid = try XCTUnwrap(raw["prototypes"] as? [[String: Any]])
        XCTAssertEqual(valid.count, 2)
        var badSource = valid[0]
        badSource["source"] = 123
        var badCreated = valid[1]
        badCreated["created"] = "not-a-number"
        var payload = raw
        payload["prototypes"] = [valid[0], badSource, "not an object", valid[1], badCreated]
        try JSONSerialization.data(withJSONObject: payload).write(to: path)

        let loaded = InkCorrectionMemory(path: path)

        XCTAssertNil(loaded.loadError)
        XCTAssertEqual(loaded.count, 2)
        XCTAssertEqual(loaded.stats().characters.map(\.char), ["0", "1"])
    }

    func testRerankBoostsMatchingPrototypeAndHonoursTopK() throws {
        var memory = InkCorrectionMemory()
        try memory.record(source: "doc:c", feature: feature(active: 7), char: "0")
        let input = candidates([("O", 0.55), ("Q", 0.20), ("o", 0.10)])

        let ranked = memory.rerank(input, feature: feature(active: 7), topK: 3)
        XCTAssertEqual(ranked.first?.char, "0")
        XCTAssertGreaterThan(ranked.first?.confidence ?? 0, 0.9)
        XCTAssertEqual(ranked.map(\.char), ["0", "O", "Q"])
        XCTAssertEqual(memory.rerank(input, feature: feature(active: 7), topK: 2).count, 2)

        XCTAssertEqual(
            memory.rerank(candidates([("0", 0.995), ("O", 0.004)]), feature: feature(active: 7), topK: 3).first,
            InkCandidate(char: "0", confidence: 0.995)
        )
    }

    func testRerankConfidenceIsCappedBelowAutoLockThreshold() throws {
        var memory = InkCorrectionMemory()
        try memory.record(source: "doc:c", feature: feature(active: 7), char: "0")
        let ranked = memory.rerank(candidates([("O", 0.55)]), feature: feature(active: 7), topK: 3)
        XCTAssertEqual(ranked.first?.char, "0")
        XCTAssertGreaterThan(ranked.first?.confidence ?? 0, 0.9)
        XCTAssertLessThan(ranked.first?.confidence ?? 1, 0.95)
    }

    func testRerankPrefersRepeatedMatchingPrototypes() throws {
        var memory = InkCorrectionMemory()
        try memory.record(source: "doc:other", feature: feature(active: 7), char: "O")
        try memory.record(source: "doc:c1", feature: feature(active: 7), char: "0")
        try memory.record(source: "doc:c2", feature: feature(active: 7), char: "0")
        let ranked = memory.rerank(
            candidates([("O", 0.55), ("0", 0.40)]),
            feature: feature(active: 7),
            topK: 3
        )
        XCTAssertEqual(ranked.first?.char, "0")
        XCTAssertLessThan(ranked.first?.confidence ?? 1, 0.95)
    }

    func testRerankIgnoresUnmatchedFeaturesAndEmptyMemory() throws {
        let empty = InkCorrectionMemory()
        let input = candidates([("O", 0.55), ("Q", 0.20)])
        XCTAssertEqual(empty.rerank(input, feature: feature(active: 0), topK: 5), input)

        var memory = InkCorrectionMemory()
        try memory.record(source: "doc:c", feature: feature(active: 0), char: "0")
        XCTAssertEqual(memory.rerank(input, feature: feature(active: 10), topK: 5), input)
        XCTAssertEqual(memory.rerank(input, feature: nil, topK: 5), input)
    }
}

final class InkNativeEngineTests: XCTestCase {
    private func recognition(_ pairs: [(String, Double)]) -> [InkCandidate] {
        candidates(pairs)
    }

    func testSingleCharacterStaysUnlockedWhileWordIsActive() async throws {
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [recognition([("H", 0.99)])]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )
        let document = makeDocument(makeStroke("a", 10, 10, 10, 90))

        let result = try await engine.recognize(
            document,
            options: InkRecognitionOptions(stableFrames: 1)
        )
        XCTAssertEqual(result.text, "H")
        XCTAssertFalse(result.lines[0].characters[0].locked)
        XCTAssertEqual(result.protocolVersion, 1)
        XCTAssertEqual(result.version, Ink2TextVersion.semantic)
        XCTAssertFalse(result.lines[0].characters[0].candidates.isEmpty)
    }

    func testEarlierWordsLockWhileActiveWordStaysUnlocked() async throws {
        let firstDocument = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            makeStroke("b", 100, 10, 100, 90)
        )
        let secondDocument = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            makeStroke("b", 100, 10, 100, 90),
            makeStroke("c", 10, 200, 10, 280)
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([("H", 0.99)]),
                recognition([("i", 0.98)]),
                recognition([("H", 0.99)]),
                recognition([("i", 0.98)]),
                recognition([("!", 0.97)]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )

        let first = try await engine.recognize(
            firstDocument,
            options: InkRecognitionOptions(stableFrames: 1)
        )
        XCTAssertEqual(first.text, "H i")
        XCTAssertTrue(first.lines[0].characters[0].locked)
        XCTAssertFalse(first.lines[0].characters[1].locked)

        let second = try await engine.recognize(
            secondDocument,
            options: InkRecognitionOptions(stableFrames: 1)
        )
        XCTAssertEqual(second.text, "H i\n!")
        XCTAssertTrue(second.lines[0].characters[0].locked)
        XCTAssertTrue(second.lines[0].characters[1].locked)
        XCTAssertFalse(second.lines[1].characters[0].locked)
    }

    func testSpaceAndLineBreaks() async throws {
        let document = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            makeStroke("b", 100, 10, 100, 90),
            makeStroke("c", 10, 200, 10, 280)
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([("H", 0.99)]),
                recognition([("i", 0.98)]),
                recognition([("!", 0.97)]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )
        let result = try await engine.recognize(
            document,
            options: InkRecognitionOptions(stableFrames: 1)
        )
        XCTAssertEqual(result.text, "H i\n!")
    }

    func testLockedCharacterSurvivesNewEvidenceAndGoesStale() async throws {
        let document = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            makeStroke("b", 100, 10, 100, 90)
        )
        let classifier = FakeClassifier(rounds: [
            recognition([("H", 0.99)]),
            recognition([("i", 0.98)]),
            recognition([("A", 0.99)]),
            recognition([("i", 0.98)]),
            recognition([("A", 0.99)]),
            recognition([("i", 0.98)]),
        ])
        let engine = try InkNativeEngine(
            classifier: classifier,
            context: InkContextModel(),
            corrections: InkCorrectionMemory(),
            lockThreshold: 0.95,
            stableFrames: 1
        )

        let first = try await engine.recognize(document)
        let second = try await engine.recognize(document)
        XCTAssertEqual(first.text, "H i")
        XCTAssertTrue(first.lines[0].characters[0].locked)
        XCTAssertEqual(second.text, "H i")
        XCTAssertTrue(second.lines[0].characters[0].stale)
    }

    func testDocumentIDsIsolateLocks() async throws {
        let firstDocument = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            makeStroke("b", 100, 10, 100, 90),
            documentID: "first"
        )
        let secondDocument = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            makeStroke("b", 100, 10, 100, 90),
            documentID: "second"
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([("H", 0.99)]),
                recognition([("i", 0.98)]),
                recognition([("A", 0.99)]),
                recognition([("i", 0.98)]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory(),
            lockThreshold: 0.95,
            stableFrames: 1
        )

        let first = try await engine.recognize(firstDocument)
        let second = try await engine.recognize(secondDocument)
        XCTAssertEqual(first.text, "H i")
        XCTAssertEqual(first.lines[0].characters[0].char, "H")
        XCTAssertEqual(second.text, "A i")
        XCTAssertEqual(second.lines[0].characters[0].char, "A")
        XCTAssertFalse(second.lines[0].characters[0].stale)
    }

    func testCaseAlternativeOutsideTopKIsPreservedForGeometry() async throws {
        let document = makeDocument(
            makeStroke("c", 10, 52, 10, 90),
            makeStroke("l", 50, 10, 50, 90)
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([
                    ("C", 0.55), ("X", 0.54), ("Y", 0.53),
                    ("Z", 0.52), ("Q", 0.51), ("c", 0.50),
                ]),
                recognition([("l", 0.99)]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )

        let result = try await engine.recognize(
            document,
            options: InkRecognitionOptions(topK: 5, stableFrames: 1)
        )
        XCTAssertEqual(result.text, "cl")
        let first = result.lines[0].characters[0]
        XCTAssertEqual(first.char, "c")
        XCTAssertEqual(first.candidates[0].char, "C")
        XCTAssertTrue(
            first.candidates.dropFirst(5).contains {
                $0.char == "c" && abs($0.confidence - 0.50) < 1e-9
            }
        )
        XCTAssertEqual(first.confidence, 0.50, accuracy: 1e-9)
    }

    func testLookalikeDigitOutsideTopKIsPreservedForGeometry() async throws {
        let document = makeDocument(
            makeStroke("z", 10, 52, 10, 90),
            makeStroke("l", 50, 10, 50, 90)
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([("Z", 0.55), ("2", 0.05)]),
                recognition([("l", 0.99)]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )

        let result = try await engine.recognize(
            document,
            options: InkRecognitionOptions(topK: 1, stableFrames: 1)
        )
        XCTAssertEqual(result.text, "2l")
        let first = result.lines[0].characters[0]
        XCTAssertEqual(first.char, "2")
        XCTAssertEqual(first.candidates[0].char, "Z")
        XCTAssertTrue(
            first.candidates.contains {
                $0.char == "2" && abs($0.confidence - 0.05) < 1e-9
            }
        )
        XCTAssertEqual(first.confidence, 0.05, accuracy: 1e-9)
    }

    private func wordWithDot() -> InkCanvasDocument {
        makeDocument(
            makeStroke("o", points: [
                (10, 62), (17, 47), (26, 44), (34, 54),
                (32, 74), (20, 85), (7, 76), (10, 62),
            ]),
            makeStroke("dot", 45, 86, 45, 86)
        )
    }

    func testPunctuationRescueUsesRawProbabilityAndKeepsLocksOpen() async throws {
        let rawDot = recognition([
            ("x", 0.50), ("H", 0.30), ("N", 0.10),
            ("m", 0.05), ("k", 0.03), (".", 0.01), (",", 0.005),
        ])
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([("o", 0.99)]),
                rawDot,
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )

        let result = try await engine.recognize(
            wordWithDot(),
            options: InkRecognitionOptions(stableFrames: 1)
        )
        XCTAssertEqual(result.text, "o.")
        let dot = result.lines[0].characters[1]
        XCTAssertEqual(dot.char, ".")
        XCTAssertEqual(dot.confidence, 0.01, accuracy: 1e-12)
        XCTAssertEqual(dot.candidates[0], InkCandidate(char: "x", confidence: 0.50))
        XCTAssertTrue(
            dot.candidates.dropFirst(5).contains {
                $0.char == "." && abs($0.confidence - 0.01) < 1e-12
            }
        )
        XCTAssertFalse(dot.locked)
    }

    func testContextFalseDisablesPunctuationRescue() async throws {
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([("o", 0.99)]),
                recognition([
                    ("x", 0.50), ("H", 0.30), ("N", 0.10),
                    ("m", 0.05), ("k", 0.03), (".", 0.01),
                ]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )

        let result = try await engine.recognize(
            wordWithDot(),
            options: InkRecognitionOptions(stableFrames: 1, context: false)
        )
        XCTAssertEqual(result.text, "ox")
        XCTAssertFalse(result.lines[0].characters[1].candidates.contains { $0.char == "." })
    }

    func testPunctuationRescueNeverFabricatesMissingRawTarget() async throws {
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([("o", 0.99)]),
                recognition([
                    ("x", 0.50), ("H", 0.30), ("N", 0.10),
                    ("m", 0.05), ("k", 0.03),
                ]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )

        let result = try await engine.recognize(
            wordWithDot(),
            options: InkRecognitionOptions(stableFrames: 1)
        )
        XCTAssertEqual(result.text, "ox")
        XCTAssertFalse(result.lines[0].characters[1].candidates.contains { $0.char == "." })
    }

    func testQuotePairRescueRecoversDoubleQuoteFromRawSupport() async throws {
        let document = makeDocument(
            makeStroke("q1", 60, 20, 60, 40, width: 6),
            makeStroke("q2", 74, 20, 74, 40, width: 6)
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([
                    ("H", 0.50), ("N", 0.30), ("W", 0.10),
                    ("]", 0.05), ("\"", 0.02),
                ]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )

        let result = try await engine.recognize(
            document,
            options: InkRecognitionOptions(topK: 2, stableFrames: 1)
        )
        XCTAssertEqual(result.text, "\"")
        let quote = result.lines[0].characters[0]
        XCTAssertEqual(quote.char, "\"")
        XCTAssertEqual(quote.confidence, 0.02, accuracy: 1e-12)
        XCTAssertEqual(quote.candidates[0], InkCandidate(char: "H", confidence: 0.50))
        XCTAssertTrue(
            quote.candidates.dropFirst(2).contains {
                $0.char == "\"" && abs($0.confidence - 0.02) < 1e-12
            }
        )
    }

    func testUnavailableClassifierWarns() async throws {
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(available: false),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )
        let result = try await engine.recognize(makeDocument(makeStroke("a", 10, 10, 10, 90)))
        XCTAssertTrue(result.warnings.contains("recognition model is not loaded"))
        XCTAssertTrue(result.warnings.joined(separator: " ").contains("no model candidates"))
        XCTAssertEqual(result.text, "?")
    }

    func testManualOverrideLocksAndReleases() async throws {
        let document = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            documentID: "doc-1"
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([("O", 0.99)]),
                recognition([("O", 0.99)]),
                recognition([("O", 0.99)]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory(),
            lockThreshold: 0.95,
            stableFrames: 2
        )

        try await engine.lockCharacter(documentID: "doc-1", characterID: "c:a", char: "0")
        let first = try await engine.recognize(document)
        let second = try await engine.recognize(document)
        XCTAssertEqual(first.text, "0")
        XCTAssertTrue(first.lines[0].characters[0].locked)
        XCTAssertFalse(first.lines[0].characters[0].stale)
        XCTAssertEqual(second.text, "0")
        XCTAssertFalse(second.lines[0].characters[0].stale)

        try await engine.unlockCharacter(documentID: "doc-1", characterID: "c:a")
        let third = try await engine.recognize(document)
        XCTAssertEqual(third.text, "O")
        XCTAssertFalse(third.lines[0].characters[0].locked)
    }

    func testManualOverrideIsScopedByDocumentID() async throws {
        let document = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            documentID: "doc-2"
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [recognition([("O", 0.99)])]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory(),
            lockThreshold: 0.95,
            stableFrames: 1
        )
        try await engine.lockCharacter(documentID: "doc-1", characterID: "c:a", char: "0")
        let result = try await engine.recognize(document)
        XCTAssertEqual(result.text, "O")
    }

    func testManualLockValidatesCharacters() async throws {
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )
        do {
            try await engine.lockCharacter(documentID: "doc", characterID: "c:a", char: " ")
            XCTFail("expected invalid char to throw")
        } catch {}
        do {
            try await engine.lockCharacter(documentID: "doc", characterID: "", char: "A")
            XCTFail("expected blank id to throw")
        } catch {}
        do {
            try await engine.unlockCharacter(documentID: "doc", characterID: "")
            XCTFail("expected blank id to throw")
        } catch {}
    }

    func testManualLockLearnsCorrectionForLaterDocuments() async throws {
        let first = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            documentID: "doc-1"
        )
        let later = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            documentID: "doc-2"
        )
        let third = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            documentID: "doc-3"
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([("O", 0.99)]),
                recognition([("O", 0.55), ("Q", 0.20)]),
                recognition([("O", 0.55), ("Q", 0.20)]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory(),
            lockThreshold: 0.95,
            stableFrames: 2
        )

        let initial = try await engine.recognize(first)
        XCTAssertEqual(initial.text, "O")
        try await engine.lockCharacter(documentID: "doc-1", characterID: "c:a", char: "0")
        let stats = try await engine.corrections()
        XCTAssertEqual(stats.count, 1)

        let remembered = try await engine.recognize(later)
        XCTAssertEqual(remembered.text, "0")
        XCTAssertGreaterThan(remembered.lines[0].characters[0].confidence, 0.9)

        try await engine.unlockCharacter(documentID: "doc-1", characterID: "c:a")
        let afterUnlock = try await engine.corrections()
        XCTAssertEqual(afterUnlock.count, 0)
        let thirdResult = try await engine.recognize(third)
        XCTAssertEqual(thirdResult.text, "O")
    }

    func testLockWithoutPriorCropDoesNotLearn() async throws {
        let document = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            documentID: "doc-1"
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [recognition([("O", 0.99)])]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )

        try await engine.lockCharacter(documentID: "doc-2", characterID: "c:a", char: "0")
        let stats = try await engine.corrections()
        XCTAssertEqual(stats.count, 0)
        let result = try await engine.recognize(document)
        XCTAssertEqual(result.text, "O")
    }

    func testClearCorrectionsForgetsLearningButKeepsLocks() async throws {
        let document = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            documentID: "doc-1"
        )
        let later = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            documentID: "doc-2"
        )
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [
                recognition([("O", 0.99)]),
                recognition([("O", 0.55), ("Q", 0.20)]),
                recognition([("O", 0.55), ("Q", 0.20)]),
            ]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )
        _ = try await engine.recognize(document)
        try await engine.lockCharacter(documentID: "doc-1", characterID: "c:a", char: "0")
        let learned = try await engine.corrections()
        XCTAssertEqual(learned.count, 1)

        try await engine.clearCorrections()
        let cleared = try await engine.corrections()
        XCTAssertEqual(cleared, CorrectionSummary())
        let lockedResult = try await engine.recognize(document)
        XCTAssertEqual(lockedResult.text, "0")
        let laterResult = try await engine.recognize(later)
        XCTAssertEqual(laterResult.text, "O")
    }

    func testLockKeysEscapeDelimitersWithoutCollisions() {
        XCTAssertEqual(
            InkNativeEngine.lockKey(documentID: "doc-1", clusterID: "c:a"),
            "doc-1:c:a"
        )
        XCTAssertEqual(
            InkNativeEngine.lockKey(
                documentID: "doc-1",
                clusterID: "c:h-hump,h-stem"
            ),
            "doc-1:c:h-hump,h-stem"
        )
        XCTAssertEqual(
            InkNativeEngine.lockKey(documentID: "", clusterID: "c:a"),
            "c:a"
        )
        XCTAssertNotEqual(
            InkNativeEngine.lockKey(documentID: "a", clusterID: "c:b:c:d"),
            InkNativeEngine.lockKey(documentID: "a:c:b", clusterID: "c:d")
        )
        XCTAssertNotEqual(
            InkNativeEngine.lockKey(documentID: "", clusterID: "c:x"),
            InkNativeEngine.lockKey(documentID: "c", clusterID: "x")
        )
        XCTAssertNotEqual(
            InkNativeEngine.lockKey(documentID: "a%3Ab", clusterID: "c:x"),
            InkNativeEngine.lockKey(documentID: "a:b", clusterID: "c:x")
        )
    }

    func testOptionsValidationAndHealthVersion() async throws {
        let engine = try InkNativeEngine(
            classifier: FakeClassifier(rounds: [recognition([("A", 0.99)])]),
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )
        let health = try await engine.health()
        XCTAssertEqual(health.status, "ok")
        XCTAssertTrue(health.modelLoaded)
        XCTAssertEqual(health.protocolVersion, 1)
        let version = try await engine.version()
        XCTAssertEqual(version.protocolVersion, 1)
        XCTAssertEqual(version.display, Ink2TextVersion.displayName)

        do {
            _ = try await engine.recognize(
                makeDocument(makeStroke("a", 10, 10, 10, 90)),
                options: InkRecognitionOptions(topK: 0)
            )
            XCTFail("expected invalid options to throw")
        } catch {}
    }

    func testPredictionCacheReusesUnchangedCharacters() async throws {
        let classifier = FakeClassifier(
            cachePredictions: true,
            rounds: [
                recognition([("H", 0.99)]),
                recognition([("i", 0.98)]),
            ]
        )
        let engine = try InkNativeEngine(
            classifier: classifier,
            context: InkContextModel(),
            corrections: InkCorrectionMemory(),
            predictionCacheSize: 8
        )
        let first = makeDocument(makeStroke("a", 10, 10, 10, 90))
        let second = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            makeStroke("b", 100, 10, 120, 90)
        )

        let firstResult = try await engine.recognize(
            first,
            options: InkRecognitionOptions(stableFrames: 1)
        )
        XCTAssertEqual(firstResult.text, "H")
        XCTAssertEqual(classifier.imageCounts, [1])

        let repeated = try await engine.recognize(
            first,
            options: InkRecognitionOptions(stableFrames: 1)
        )
        XCTAssertEqual(repeated.text, "H")
        XCTAssertEqual(classifier.imageCounts, [1])

        let extended = try await engine.recognize(
            second,
            options: InkRecognitionOptions(stableFrames: 1)
        )
        XCTAssertEqual(extended.text, "H i")
        XCTAssertEqual(classifier.calls, 2)
        XCTAssertEqual(classifier.imageCounts, [1, 1])
    }

    func testPredictionCacheIsOptInAndBounded() async throws {
        let first = makeDocument(makeStroke("a", 10, 10, 10, 90))
        let second = makeDocument(makeStroke("b", 100, 10, 100, 50))
        let third = makeDocument(makeStroke("c", 200, 10, 230, 90))
        let options = InkRecognitionOptions(stableFrames: 10)

        let plain = FakeClassifier(rounds: [
            recognition([("H", 0.99)]),
            recognition([("A", 0.99)]),
        ])
        let plainEngine = try InkNativeEngine(
            classifier: plain,
            context: InkContextModel(),
            corrections: InkCorrectionMemory()
        )
        let plainFirst = try await plainEngine.recognize(first, options: options)
        let plainSecond = try await plainEngine.recognize(first, options: options)
        XCTAssertEqual(plainFirst.text, "H")
        XCTAssertEqual(plainSecond.text, "A")
        XCTAssertEqual(plain.calls, 2)

        let classifier = FakeClassifier(
            cachePredictions: true,
            rounds: [
                recognition([("H", 0.99)]),
                recognition([("i", 0.98)]),
                recognition([("!", 0.97)]),
            ]
        )
        let bounded = try InkNativeEngine(
            classifier: classifier,
            context: InkContextModel(),
            corrections: InkCorrectionMemory(),
            predictionCacheSize: 1
        )
        let boundedFirst = try await bounded.recognize(first, options: options)
        let boundedSecond = try await bounded.recognize(second, options: options)
        let boundedThird = try await bounded.recognize(third, options: options)
        let boundedFourth = try await bounded.recognize(first, options: options)
        XCTAssertEqual(boundedFirst.text, "H")
        XCTAssertEqual(boundedSecond.text, "i")
        XCTAssertEqual(boundedThird.text, "!")
        XCTAssertEqual(boundedFourth.text, "!")
        XCTAssertEqual(classifier.imageCounts, [1, 1, 1, 1])

        let disabledClassifier = FakeClassifier(
            cachePredictions: true,
            rounds: [
                recognition([("H", 0.99)]),
                recognition([("A", 0.99)]),
            ]
        )
        let disabled = try InkNativeEngine(
            classifier: disabledClassifier,
            context: InkContextModel(),
            corrections: InkCorrectionMemory(),
            predictionCacheSize: 0
        )
        let firstDisabled = try await disabled.recognize(first, options: options)
        let secondDisabled = try await disabled.recognize(first, options: options)
        XCTAssertEqual(firstDisabled.text, "H")
        XCTAssertEqual(secondDisabled.text, "A")
        XCTAssertEqual(disabledClassifier.calls, 2)
    }
}

final class InkNativeEvaluationTests: XCTestCase {
    func testDecodesFixtureAndDefaultsID() throws {
        let document = makeDocument(makeStroke("a", 10, 10, 10, 90))
        let documentJSON = String(
            data: try JSONEncoder().encode(document),
            encoding: .utf8
        )!
        let line = #"{"expected":"H","tags":["unit"],"source":"local","notes":"note","document":\#(documentJSON)}"#

        let (id, fixture) = try InkNativeEvaluation.decodeFixture(
            Data(line.utf8),
            recordIndex: 0
        )

        XCTAssertEqual(id, "fixture-0001")
        XCTAssertEqual(fixture.expected, "H")
        XCTAssertEqual(fixture.document.strokes.count, 1)
        XCTAssertEqual(fixture.tags, ["unit"])
        XCTAssertEqual(fixture.source, "local")
        XCTAssertEqual(fixture.notes, "note")
    }

    func testDecodeFixtureRejectsUnknownFieldsAndInvalidExpected() throws {
        let document = makeDocument(makeStroke("a", 10, 10, 10, 90))
        let documentJSON = String(
            data: try JSONEncoder().encode(document),
            encoding: .utf8
        )!

        let unknown = #"{"expected":"H","unexpected":true,"document":\#(documentJSON)}"#
        XCTAssertThrowsError(
            try InkNativeEvaluation.decodeFixture(Data(unknown.utf8), recordIndex: 0)
        ) { error in
            XCTAssertTrue(error.localizedDescription.contains("unknown fixture field"))
        }

        for invalid in ["Hi\tthere", "café", "line\rbreak"] {
            let expectedJSON = String(
                data: try JSONEncoder().encode(invalid),
                encoding: .utf8
            )!
            let line = #"{"expected":\#(expectedJSON),"document":\#(documentJSON)}"#
            XCTAssertThrowsError(
                try InkNativeEvaluation.decodeFixture(Data(line.utf8), recordIndex: 0)
            ) { error in
                XCTAssertTrue(error.localizedDescription.contains("expected"))
            }
        }
    }

    func testRunRejectsEmptyFixtureFile() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2text-eval-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let input = directory.appendingPathComponent("fixtures.jsonl")
        let output = directory.appendingPathComponent("native.jsonl")
        try "\n\n".write(to: input, atomically: true, encoding: .utf8)

        do {
            _ = try await InkNativeEvaluation.run(
                inputURL: input,
                outputURL: output,
                classifier: FakeClassifier(rounds: []),
                context: InkContextModel(),
                options: InkRecognitionOptions(stableFrames: 1)
            )
            XCTFail("expected empty fixture file to be rejected")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("no fixtures"))
        }
    }

    func testEncodesEvaluationFixtureAsSingleJSONLine() throws {
        let document = makeDocument(makeStroke("a", 10, 10, 10, 90))
        let fixture = InkEvaluationFixture(
            id: "sample-1",
            expected: "Hi\nthere!",
            document: document,
            tags: ["app-export"],
            source: "Ink2Text macOS app",
            notes: "local note"
        )

        let data = try fixture.encodedJSONLine()

        XCTAssertEqual(data.last, 0x0A)
        let text = try XCTUnwrap(String(data: data, encoding: .utf8))
        XCTAssertEqual(text.split(whereSeparator: \.isNewline).count, 1)
        let decoded = try JSONDecoder().decode(InkEvaluationFixture.self, from: data)
        XCTAssertEqual(decoded, fixture)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        XCTAssertEqual(
            Set(object.keys),
            ["id", "expected", "document", "tags", "source", "notes"]
        )
    }

    func testEncodedFixtureOmitsNilMetadataAndRejectsInvalidExpected() throws {
        let document = makeDocument(makeStroke("a", 10, 10, 10, 90))
        let fixture = InkEvaluationFixture(
            id: "sample-2",
            expected: "H",
            document: document
        )
        let data = try fixture.encodedJSONLine()
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        XCTAssertEqual(Set(object.keys), ["id", "expected", "document"])

        for invalid in ["Hi\tthere", "café", "line\rbreak"] {
            let bad = InkEvaluationFixture(
                id: "bad",
                expected: invalid,
                document: document
            )
            XCTAssertThrowsError(try bad.encodedJSONLine()) { error in
                XCTAssertTrue(error.localizedDescription.contains("expected"))
            }
        }
    }

    func testRunsFixturesThroughNativeEngineWithFakeClassifier() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2text-eval-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let document = makeDocument(makeStroke("a", 10, 10, 10, 90))
        let documentJSON = String(
            data: try JSONEncoder().encode(document),
            encoding: .utf8
        )!
        let input = directory.appendingPathComponent("fixtures.jsonl")
        let output = directory.appendingPathComponent("native.jsonl")
        let contents = [
            #"{"expected":"H","document":\#(documentJSON)}"#,
            #"{"id":"second","expected":"H","document":\#(documentJSON)}"#,
        ].joined(separator: "\n") + "\n"
        try contents.write(to: input, atomically: true, encoding: .utf8)

        let classifier = FakeClassifier(
            rounds: [[InkCandidate(char: "H", confidence: 0.99)]]
        )
        let count = try await InkNativeEvaluation.run(
            inputURL: input,
            outputURL: output,
            classifier: classifier,
            context: InkContextModel(),
            options: InkRecognitionOptions(stableFrames: 1)
        )

        XCTAssertEqual(count, 2)
        let lines = try String(contentsOf: output, encoding: .utf8)
            .split(whereSeparator: \.isNewline)
        XCTAssertEqual(lines.count, 2)
        let predictions = try lines.map {
            try JSONDecoder().decode(InkNativePrediction.self, from: Data($0.utf8))
        }
        XCTAssertEqual(predictions.map(\.id), ["fixture-0001", "second"])
        XCTAssertEqual(predictions.map(\.text), ["H", "H"])
    }
}

final class InkNativePathsTests: XCTestCase {
    private let home = URL(fileURLWithPath: "/Users/example", isDirectory: true)

    func testMacOSUsesApplicationSupportAndIgnoresEnvironment() {
        let directory = InkNativePaths.appDataDirectory(
            platform: .macOS,
            environment: [
                "APPDATA": "/ignored",
                "XDG_DATA_HOME": "/ignored",
            ],
            homeDirectory: home
        )
        XCTAssertEqual(
            directory.path,
            "/Users/example/Library/Application Support/Ink2Text"
        )
    }

    func testWindowsUsesAbsoluteAppData() {
        let raw = #"C:\Users\example\AppData\Roaming"#
        XCTAssertEqual(
            InkNativePaths.absoluteEnvironmentPath(raw, platform: .windows),
            raw
        )
        XCTAssertEqual(
            InkNativePaths.absoluteEnvironmentPath(
                #"\\server\share\AppData\Roaming"#,
                platform: .windows
            ),
            #"\\server\share\AppData\Roaming"#
        )
        XCTAssertEqual(
            InkNativePaths.appDataPath(
                platform: .windows,
                environment: ["APPDATA": raw],
                homeDirectory: home
            ),
            #"C:\Users\example\AppData\Roaming\Ink2Text"#
        )
        XCTAssertEqual(
            InkNativePaths.appDataPath(
                platform: .windows,
                environment: ["APPDATA": #"\\server\share\AppData\Roaming"#],
                homeDirectory: home
            ),
            #"\\server\share\AppData\Roaming\Ink2Text"#
        )
        XCTAssertEqual(
            InkNativePaths.appDataPath(
                platform: .windows,
                environment: ["APPDATA": #"D:\"#],
                homeDirectory: home
            ),
            #"D:\Ink2Text"#
        )
    }

    func testWindowsIgnoresEmptyAndRelativeAppData() {
        for value in [
            "", ".", "relative/appdata", #"~\appdata"#, #"C:relative"#, #"\rooted"#,
        ] {
            XCTAssertNil(
                InkNativePaths.absoluteEnvironmentPath(value, platform: .windows),
                "APPDATA=\(value)"
            )
            let directory = InkNativePaths.appDataDirectory(
                platform: .windows,
                environment: ["APPDATA": value],
                homeDirectory: home
            )
            XCTAssertEqual(
                directory.path,
                "/Users/example/AppData/Roaming/Ink2Text",
                "APPDATA=\(value)"
            )
        }
    }

    func testLinuxUsesAbsoluteXdgDataHome() {
        let directory = InkNativePaths.appDataDirectory(
            platform: .linux,
            environment: ["XDG_DATA_HOME": "/var/xdg"],
            homeDirectory: home
        )
        XCTAssertEqual(directory.path, "/var/xdg/Ink2Text")
    }

    func testLinuxIgnoresEmptyAndRelativeXdgDataHome() {
        for value in ["", ".", "relative/data", "~/data"] {
            XCTAssertNil(
                InkNativePaths.absoluteEnvironmentPath(value, platform: .linux),
                "XDG_DATA_HOME=\(value)"
            )
            let directory = InkNativePaths.appDataDirectory(
                platform: .linux,
                environment: ["XDG_DATA_HOME": value],
                homeDirectory: home
            )
            XCTAssertEqual(
                directory.path,
                "/Users/example/.local/share/Ink2Text",
                "XDG_DATA_HOME=\(value)"
            )
        }
    }
}

final class InkCoreMLClassifierTests: XCTestCase {
    private func modelURL() -> URL? {
        InkCoreMLModelLocator.defaultModelURL()
    }

    func testLocatorFindsNamedModelAndExplicitOverride() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2text-locator-\(UUID().uuidString)")
        let model = directory.appendingPathComponent("InkNet.mlpackage")
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        XCTAssertEqual(
            InkCoreMLModelLocator.modelURL(in: directory)?.standardizedFileURL,
            model.standardizedFileURL
        )
        XCTAssertEqual(
            InkCoreMLModelLocator.modelURL(at: model.path)?.standardizedFileURL,
            model.standardizedFileURL
        )
        XCTAssertEqual(
            InkCoreMLModelLocator.defaultModelURL(
                environment: [InkCoreMLContract.environmentVariable: model.path]
            )?.standardizedFileURL,
            model.standardizedFileURL
        )
    }

    func testLocatorFindsCompiledModelInAppBundleResources() throws {
        let app = FileManager.default.temporaryDirectory
            .appendingPathComponent("Ink2Text-\(UUID().uuidString).app")
        let contents = app.appendingPathComponent("Contents")
        let resources = contents.appendingPathComponent("Resources")
        let model = resources.appendingPathComponent("inknet_byclass.mlmodelc")
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: app) }

        let plist = """
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" \
        "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
        <plist version="1.0">
        <dict>
            <key>CFBundleIdentifier</key>
            <string>com.ink2text.locator-test</string>
            <key>CFBundleExecutable</key>
            <string>Ink2Text</string>
            <key>CFBundleName</key>
            <string>Ink2Text</string>
            <key>CFBundlePackageType</key>
            <string>APPL</string>
        </dict>
        </plist>
        """
        try plist.write(
            to: contents.appendingPathComponent("Info.plist"),
            atomically: true,
            encoding: .utf8
        )
        guard let bundle = Bundle(url: app) else {
            XCTFail("could not open temporary app bundle")
            return
        }

        XCTAssertEqual(
            InkCoreMLModelLocator.defaultModelURL(
                environment: [:],
                additionalStarts: [],
                bundles: [bundle]
            )?.standardizedFileURL,
            model.standardizedFileURL
        )
    }

    func testBundledWordsLoadContext() {
        let context = InkContextModel.loadBundled()
        XCTAssertTrue(context.words.contains("the"))
        XCTAssertTrue(context.words.contains("computer"))
        XCTAssertTrue(context.words.contains("iphone"))
        XCTAssertTrue(context.words.contains("don't"))
        XCTAssertGreaterThan(context.words.count, 100_000)
        XCTAssertGreaterThan(context.trigrams["the"] ?? 0, 0)
    }

    func testCoreMLModelProducesCandidateDistribution() throws {
        guard let url = modelURL() else {
            throw XCTSkip("No exported .mlpackage. Run `make export-coreml` to enable.")
        }
        let classifier = try InkCoreMLClassifier(modelURL: url)
        let cluster = InkSegmenter.segment(
            makeDocument(makeStroke("a", 10, 10, 10, 90))
        )[0].characters[0]
        let glyph = InkGlyphRenderer.render(cluster)
        let candidates = try classifier.predict(glyph)
        XCTAssertFalse(candidates.isEmpty)
        XCTAssertTrue(
            candidates.allSatisfy { InkASCII.isPredictable($0.char) }
        )
        XCTAssertEqual(
            candidates.map(\.confidence),
            candidates.map(\.confidence).sorted(by: >)
        )
        XCTAssertGreaterThan(candidates.first?.confidence ?? 0, 0)
    }

    func testNativeEngineRecognizesWithLocalCoreMLModel() async throws {
        guard let url = modelURL() else {
            throw XCTSkip("No exported .mlpackage. Run `make export-coreml` to enable.")
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2text-coreml-engine-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let engine = try InkNativeEngine(
            modelURL: url,
            correctionsURL: directory.appendingPathComponent("corrections.json")
        )
        let document = makeDocument(
            makeStroke("a", 10, 10, 10, 90),
            documentID: "native-smoke"
        )
        let result = try await engine.recognize(document, options: .studio)
        XCTAssertEqual(result.protocolVersion, 1)
        XCTAssertEqual(result.lines.count, 1)
        XCTAssertEqual(result.lines[0].characters.count, 1)
        XCTAssertFalse(result.text.isEmpty)
        XCTAssertFalse(
            result.warnings.contains { $0.contains("model is not loaded") }
        )
        let health = try await engine.health()
        XCTAssertTrue(health.modelLoaded)
        XCTAssertEqual(health.protocolVersion, 1)
    }

    func testMissingModelFailsCleanly() {
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("missing-\(UUID().uuidString).mlpackage")
        XCTAssertThrowsError(try InkCoreMLClassifier(modelURL: missing))
    }
}
