import XCTest
@testable import Ink2TextCore

final class DocumentTests: XCTestCase {
    func testDocumentEncodesTheBridgeShape() throws {
        let document = InkCanvasDocument(
            documentID: "doc-1",
            width: 1600,
            height: 1000,
            brushSize: 6,
            strokes: [
                InkStroke(
                    id: "s1",
                    width: 6,
                    points: [
                        InkPoint(x: 10, y: 20),
                        InkPoint(x: 11, y: 21.5, t: 0.25),
                    ]
                )
            ]
        )

        let options = InkRecognitionOptions(topK: 3, context: false)
        let data = try document.encodedJSON(options: options)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )

        XCTAssertEqual(object["protocol"] as? Int, 1)
        XCTAssertEqual(object["document_id"] as? String, "doc-1")
        let canvas = try XCTUnwrap(object["canvas"] as? [String: Any])
        XCTAssertEqual(canvas["width"] as? Double, 1600)
        XCTAssertEqual(canvas["height"] as? Double, 1000)
        let brush = try XCTUnwrap(object["brush"] as? [String: Any])
        XCTAssertEqual(brush["size"] as? Double, 6)

        let strokes = try XCTUnwrap(object["strokes"] as? [[String: Any]])
        XCTAssertEqual(strokes.count, 1)
        XCTAssertEqual(strokes[0]["id"] as? String, "s1")
        XCTAssertEqual(strokes[0]["width"] as? Double, 6)
        let points = try XCTUnwrap(strokes[0]["points"] as? [[Double]])
        XCTAssertEqual(points[0], [10, 20])
        XCTAssertEqual(points[1], [11, 21.5, 0.25])

        let encodedOptions = try XCTUnwrap(object["options"] as? [String: Any])
        XCTAssertEqual(encodedOptions["top_k"] as? Int, 3)
        XCTAssertEqual(encodedOptions["context"] as? Bool, false)
        XCTAssertNil(encodedOptions["lock_threshold"])
    }

    func testDocumentRoundTrips() throws {
        let document = InkCanvasDocument(
            documentID: "round-trip",
            width: 900,
            height: 700,
            brushSize: 4,
            strokes: [InkStroke(id: "a", width: 4, points: [InkPoint(x: 1, y: 2)])]
        )
        let data = try JSONEncoder().encode(document)
        let decoded = try JSONDecoder().decode(InkCanvasDocument.self, from: data)

        XCTAssertEqual(decoded.documentID, "round-trip")
        XCTAssertEqual(decoded.width, 900)
        XCTAssertEqual(decoded.height, 700)
        XCTAssertEqual(decoded.brushSize, 4)
        XCTAssertEqual(decoded.strokes, document.strokes)
    }

    func testEmptyDocumentOmitsDocumentID() throws {
        let data = try InkCanvasDocument().encodedJSON()
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertNil(object["document_id"])
        XCTAssertNil(object["options"])
    }

    func testValidationRejectsBadCanvases() {
        XCTAssertThrowsError(try InkCanvasDocument(width: 0, height: 100).validate())
        XCTAssertThrowsError(try InkCanvasDocument(width: 100, height: -1).validate())
        XCTAssertThrowsError(try InkCanvasDocument(width: 100_001, height: 100).validate())
        XCTAssertThrowsError(try InkCanvasDocument(brushSize: 0).validate())
        XCTAssertThrowsError(try InkCanvasDocument(brushSize: 5_000).validate())
    }

    func testValidationRejectsBadStrokes() {
        let emptyPoints = InkCanvasDocument(strokes: [InkStroke(id: "a", width: 4, points: [])])
        XCTAssertThrowsError(try emptyPoints.validate())

        let duplicate = InkCanvasDocument(strokes: [
            InkStroke(id: "a", width: 4, points: [InkPoint(x: 0, y: 0)]),
            InkStroke(id: "a", width: 4, points: [InkPoint(x: 1, y: 1)]),
        ])
        XCTAssertThrowsError(try duplicate.validate())

        let blankID = InkCanvasDocument(strokes: [InkStroke(id: "", width: 4, points: [InkPoint(x: 0, y: 0)])])
        XCTAssertThrowsError(try blankID.validate())

        let badWidth = InkCanvasDocument(strokes: [InkStroke(id: "a", width: 0, points: [InkPoint(x: 0, y: 0)])])
        XCTAssertThrowsError(try badWidth.validate())

        let infinite = InkCanvasDocument(strokes: [
            InkStroke(id: "a", width: 4, points: [InkPoint(x: .infinity, y: 0)])
        ])
        XCTAssertThrowsError(try infinite.validate())
    }

    func testValidationRejectsTooManyStrokes() {
        let strokes = (0...InkLimits.maxStrokes).map {
            InkStroke(id: "s\($0)", width: 1, points: [InkPoint(x: 0, y: 0)])
        }
        XCTAssertThrowsError(try InkCanvasDocument(strokes: strokes).validate())
    }

    func testDocumentIDLengthIsLimited() {
        let maxID = String(repeating: "a", count: InkLimits.maxDocumentIDLength)
        XCTAssertNoThrow(try InkCanvasDocument(documentID: maxID).validate())

        let tooLong = InkCanvasDocument(documentID: maxID + "a")
        XCTAssertThrowsError(try tooLong.validate()) { error in
            XCTAssertEqual(
                error.localizedDescription,
                "document_id must be at most 200 characters"
            )
        }

        let data = Data(
            "{\"document_id\":\"\(maxID)a\",\"canvas\":{\"width\":10,\"height\":10}}".utf8
        )
        XCTAssertThrowsError(try JSONDecoder().decode(InkCanvasDocument.self, from: data))
    }

    func testDecodeUsesDocumentBrushForMissingStrokeWidth() throws {
        let data = Data(
            #"{"canvas":{"width":100,"height":100},"brush":{"size":6.5},"strokes":[{"id":"s1","points":[[1,2]]}]}"#.utf8
        )
        let document = try JSONDecoder().decode(InkCanvasDocument.self, from: data)
        XCTAssertEqual(document.brushSize, 6.5)
        XCTAssertEqual(document.strokes.first?.width, 6.5)
    }

    func testDecodeRejectsExtraPointElements() throws {
        let extra = Data(
            #"{"canvas":{"width":100,"height":100},"strokes":[{"id":"s1","points":[[1,2,3,4]]}]}"#.utf8
        )
        XCTAssertThrowsError(try JSONDecoder().decode(InkCanvasDocument.self, from: extra))

        let valid = Data(
            #"{"canvas":{"width":100,"height":100},"strokes":[{"id":"s1","points":[[1,2],[3,4,5]]}]}"#.utf8
        )
        let document = try JSONDecoder().decode(InkCanvasDocument.self, from: valid)
        XCTAssertEqual(document.strokes.first?.points.count, 2)
        XCTAssertNil(document.strokes.first?.points[0].t)
        XCTAssertEqual(document.strokes.first?.points[1].t, 5)
    }

    func testDecodeRejectsExplicitNullStrokeWidthAndDocumentID() {
        let nullWidth = Data(
            #"{"canvas":{"width":100,"height":100},"strokes":[{"id":"s1","width":null,"points":[[1,2]]}]}"#.utf8
        )
        XCTAssertThrowsError(try JSONDecoder().decode(InkCanvasDocument.self, from: nullWidth))

        let nullDocumentID = Data(
            #"{"document_id":null,"canvas":{"width":100,"height":100}}"#.utf8
        )
        XCTAssertThrowsError(
            try JSONDecoder().decode(InkCanvasDocument.self, from: nullDocumentID)
        )
    }

    func testDecodeRejectsInvalidDocument() {
        let data = Data(#"{"canvas":{"width":0,"height":100}}"#.utf8)
        XCTAssertThrowsError(try JSONDecoder().decode(InkCanvasDocument.self, from: data)) { error in
            XCTAssertTrue(error.localizedDescription.contains("canvas.width"))
        }
    }

    func testDecodeDefaultsMissingBrushAndStrokes() throws {
        let data = Data(#"{"canvas":{"width":100,"height":100}}"#.utf8)
        let document = try JSONDecoder().decode(InkCanvasDocument.self, from: data)
        XCTAssertEqual(document.brushSize, 1)
        XCTAssertTrue(document.strokes.isEmpty)

        let nullBrush = Data(
            #"{"canvas":{"width":100,"height":100},"brush":null}"#.utf8
        )
        XCTAssertEqual(
            try JSONDecoder().decode(InkCanvasDocument.self, from: nullBrush).brushSize,
            1
        )

        let emptyBrush = Data(
            #"{"canvas":{"width":100,"height":100},"brush":{}}"#.utf8
        )
        XCTAssertEqual(
            try JSONDecoder().decode(InkCanvasDocument.self, from: emptyBrush).brushSize,
            1
        )

        let nullStrokes = Data(
            #"{"canvas":{"width":100,"height":100},"strokes":null}"#.utf8
        )
        XCTAssertThrowsError(try JSONDecoder().decode(InkCanvasDocument.self, from: nullStrokes))
    }

    func testValidationAcceptsExactLimitsAndRejectsPointLimits() {
        let maximum = InkCanvasDocument(
            documentID: String(repeating: "a", count: InkLimits.maxDocumentIDLength),
            width: InkLimits.maxCanvas,
            height: InkLimits.maxCanvas,
            brushSize: InkLimits.maxBrush,
            strokes: [
                InkStroke(
                    id: "max",
                    width: InkLimits.maxBrush,
                    points: [InkPoint(x: 1, y: 2, t: 3)]
                )
            ]
        )
        XCTAssertNoThrow(try maximum.validate())

        let tooManyPoints = Array(
            repeating: InkPoint(x: 0, y: 0),
            count: InkLimits.maxPointsPerStroke + 1
        )
        let perStroke = InkCanvasDocument(
            strokes: [InkStroke(id: "s", width: 1, points: tooManyPoints)]
        )
        XCTAssertThrowsError(try perStroke.validate()) { error in
            XCTAssertEqual(
                error.localizedDescription,
                "strokes[0] has too many points (limit \(InkLimits.maxPointsPerStroke))"
            )
        }

        let fullStroke = Array(
            repeating: InkPoint(x: 0, y: 0),
            count: InkLimits.maxPointsPerStroke
        )
        var exactStrokes = (0..<10).map {
            InkStroke(id: "s\($0)", width: 1, points: fullStroke)
        }
        XCTAssertNoThrow(try InkCanvasDocument(strokes: exactStrokes).validate())

        exactStrokes.append(InkStroke(id: "extra", width: 1, points: [InkPoint(x: 0, y: 0)]))
        XCTAssertThrowsError(try InkCanvasDocument(strokes: exactStrokes).validate()) { error in
            XCTAssertEqual(
                error.localizedDescription,
                "too many points in total (limit \(InkLimits.maxTotalPoints))"
            )
        }
    }

    func testValidationRejectsBadBoundsAndNonFiniteTimestamps() {
        let cases: [(InkCanvasDocument, String)] = [
            (
                InkCanvasDocument(width: .nan, height: 100),
                "canvas.width must be greater than zero and at most 100000"
            ),
            (
                InkCanvasDocument(width: 100, height: .infinity),
                "canvas.height must be greater than zero and at most 100000"
            ),
            (
                InkCanvasDocument(brushSize: 1_000.5),
                "brush.size must be greater than zero and at most 1000"
            ),
            (
                InkCanvasDocument(
                    strokes: [
                        InkStroke(
                            id: "s",
                            width: 1_000.5,
                            points: [InkPoint(x: 0, y: 0)]
                        )
                    ]
                ),
                "strokes[0].width must be greater than zero and at most 1000"
            ),
            (
                InkCanvasDocument(
                    strokes: [
                        InkStroke(
                            id: "s",
                            width: 1,
                            points: [InkPoint(x: 0, y: .nan)]
                        )
                    ]
                ),
                "strokes[0].points[0] must be finite"
            ),
            (
                InkCanvasDocument(
                    strokes: [
                        InkStroke(
                            id: "s",
                            width: 1,
                            points: [InkPoint(x: 0, y: 0, t: .infinity)]
                        )
                    ]
                ),
                "strokes[0].points[0].t must be finite"
            ),
        ]
        for (document, message) in cases {
            XCTAssertThrowsError(try document.validate()) { error in
                XCTAssertEqual(error.localizedDescription, message)
            }
            XCTAssertThrowsError(try document.encodedJSON()) { error in
                XCTAssertEqual(error.localizedDescription, message)
            }
        }
    }

    func testStrokeBoundsIncludeBrushWidth() throws {
        let stroke = InkStroke(
            id: "a",
            width: 10,
            points: [InkPoint(x: 20, y: 30), InkPoint(x: 60, y: 50)]
        )
        let bounds = try XCTUnwrap(stroke.bounds)
        XCTAssertEqual(bounds.x, 15)
        XCTAssertEqual(bounds.y, 25)
        XCTAssertEqual(bounds.width, 50)
        XCTAssertEqual(bounds.height, 30)
    }
}
