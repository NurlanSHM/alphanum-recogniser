import Foundation

/// Hard limits mirrored from `ink2text/recognition/strokes.py`.
public enum InkLimits {
    public static let maxCanvas: Double = 100_000
    public static let maxStrokes = 10_000
    public static let maxPointsPerStroke = 20_000
    public static let maxTotalPoints = 200_000
    public static let maxBrush: Double = 1_000
    public static let maxDocumentIDLength = 200
}

/// A malformed stroke document. The message matches the server wording where
/// possible so the UI can surface it unchanged.
public struct InkDocumentError: Error, LocalizedError, Equatable, Sendable {
    public let message: String

    public init(_ message: String) {
        self.message = message
    }

    public var errorDescription: String? { message }
}

/// One sample of a stroke.
///
/// The JSON contract represents points as `[x, y]` or `[x, y, t]`, not as an
/// object, so the encoder and decoder are hand-written.
public struct InkPoint: Equatable, Sendable {
    public var x: Double
    public var y: Double
    public var t: Double?

    public init(x: Double, y: Double, t: Double? = nil) {
        self.x = x
        self.y = y
        self.t = t
    }
}

extension InkPoint: Codable {
    public init(from decoder: Decoder) throws {
        var container = try decoder.unkeyedContainer()
        let x = try container.decode(Double.self)
        let y = try container.decode(Double.self)
        let t = container.isAtEnd ? nil : try container.decodeIfPresent(Double.self)
        guard container.isAtEnd else {
            throw DecodingError.dataCorrupted(
                DecodingError.Context(
                    codingPath: container.codingPath,
                    debugDescription: "point must be [x, y] or [x, y, t]"
                )
            )
        }
        self.init(x: x, y: y, t: t)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.unkeyedContainer()
        try container.encode(x)
        try container.encode(y)
        if let t {
            try container.encode(t)
        }
    }
}

/// A single pen stroke in canvas coordinates.
public struct InkStroke: Identifiable, Equatable, Sendable {
    public var id: String
    public var width: Double
    public var points: [InkPoint]

    public init(id: String = UUID().uuidString, width: Double, points: [InkPoint]) {
        self.id = id
        self.width = width
        self.points = points
    }

    /// Inclusive bounds of the stroke line, expanded by half the brush width.
    public var bounds: InkBBox? {
        guard let first = points.first else { return nil }
        var minX = first.x
        var maxX = first.x
        var minY = first.y
        var maxY = first.y
        for point in points.dropFirst() {
            minX = min(minX, point.x)
            maxX = max(maxX, point.x)
            minY = min(minY, point.y)
            maxY = max(maxY, point.y)
        }
        let half = max(width, 1) / 2
        return InkBBox(
            x: minX - half,
            y: minY - half,
            width: maxX - minX + 2 * half,
            height: maxY - minY + 2 * half
        )
    }
}

extension InkStroke: Codable {
    private enum CodingKeys: String, CodingKey {
        case id
        case width
        case points
    }

    public init(from decoder: Decoder) throws {
        try self.init(from: decoder, defaultWidth: 1)
    }

    init(from decoder: Decoder, defaultWidth: Double) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let width: Double
        if container.contains(.width) {
            guard try !container.decodeNil(forKey: .width) else {
                throw DecodingError.valueNotFound(
                    Double.self,
                    DecodingError.Context(
                        codingPath: container.codingPath + [CodingKeys.width],
                        debugDescription: "stroke width must not be null"
                    )
                )
            }
            width = try container.decode(Double.self, forKey: .width)
        } else {
            width = defaultWidth
        }
        self.init(
            id: try container.decode(String.self, forKey: .id),
            width: width,
            points: try container.decode([InkPoint].self, forKey: .points)
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(width, forKey: .width)
        try container.encode(points, forKey: .points)
    }
}

/// The whole-canvas request payload: `ink2text` protocol version 1.
public struct InkCanvasDocument: Equatable, Sendable {
    public var documentID: String
    public var width: Double
    public var height: Double
    public var brushSize: Double
    public var strokes: [InkStroke]

    public init(
        documentID: String = "",
        width: Double = 2400,
        height: Double = 1600,
        brushSize: Double = 6,
        strokes: [InkStroke] = []
    ) {
        self.documentID = documentID
        self.width = width
        self.height = height
        self.brushSize = brushSize
        self.strokes = strokes
    }

    public var isEmpty: Bool { strokes.isEmpty }

    /// Validate before crossing the bridge so errors surface instantly and in
    /// the same words the server would use.
    public func validate() throws {
        guard documentID.unicodeScalars.count <= InkLimits.maxDocumentIDLength else {
            throw InkDocumentError(
                "document_id must be at most \(InkLimits.maxDocumentIDLength) characters"
            )
        }
        guard width.isFinite, width > 0, width <= InkLimits.maxCanvas else {
            throw InkDocumentError("canvas.width must be greater than zero and at most \(Int(InkLimits.maxCanvas))")
        }
        guard height.isFinite, height > 0, height <= InkLimits.maxCanvas else {
            throw InkDocumentError("canvas.height must be greater than zero and at most \(Int(InkLimits.maxCanvas))")
        }
        guard brushSize.isFinite, brushSize > 0, brushSize <= InkLimits.maxBrush else {
            throw InkDocumentError("brush.size must be greater than zero and at most \(Int(InkLimits.maxBrush))")
        }
        guard strokes.count <= InkLimits.maxStrokes else {
            throw InkDocumentError("too many strokes (limit \(InkLimits.maxStrokes))")
        }

        var seenIDs = Set<String>()
        var totalPoints = 0

        for (index, stroke) in strokes.enumerated() {
            guard !stroke.id.isEmpty else {
                throw InkDocumentError("strokes[\(index)].id must not be empty")
            }
            guard seenIDs.insert(stroke.id).inserted else {
                throw InkDocumentError("duplicate stroke id: \(stroke.id)")
            }
            guard !stroke.points.isEmpty else {
                throw InkDocumentError("strokes[\(index)].points must be a non-empty array")
            }
            guard stroke.points.count <= InkLimits.maxPointsPerStroke else {
                throw InkDocumentError(
                    "strokes[\(index)] has too many points (limit \(InkLimits.maxPointsPerStroke))"
                )
            }
            totalPoints += stroke.points.count
            guard totalPoints <= InkLimits.maxTotalPoints else {
                throw InkDocumentError("too many points in total (limit \(InkLimits.maxTotalPoints))")
            }
            guard stroke.width.isFinite, stroke.width > 0, stroke.width <= InkLimits.maxBrush else {
                throw InkDocumentError(
                    "strokes[\(index)].width must be greater than zero and at most \(Int(InkLimits.maxBrush))"
                )
            }
            for (pointIndex, point) in stroke.points.enumerated() {
                guard point.x.isFinite, point.y.isFinite else {
                    throw InkDocumentError("strokes[\(index)].points[\(pointIndex)] must be finite")
                }
                if let t = point.t, !t.isFinite {
                    throw InkDocumentError("strokes[\(index)].points[\(pointIndex)].t must be finite")
                }
            }
        }
    }

    /// Encode exactly as the bridge expects, with options merged in.
    public func encodedJSON(options: InkRecognitionOptions? = nil) throws -> Data {
        try validate()
        try options?.validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(Body(document: self, options: options))
    }

    private struct Body: Encodable {
        let document: InkCanvasDocument
        let options: InkRecognitionOptions?

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: InkCanvasDocument.CodingKeys.self)
            try document.encodeContents(into: &container, options: options)
        }
    }
}

extension InkCanvasDocument: Codable {
    enum CodingKeys: String, CodingKey {
        case protocolVersion = "protocol"
        case documentID = "document_id"
        case canvas
        case brush
        case strokes
        case options
    }

    struct Canvas: Codable, Equatable, Sendable {
        var width: Double
        var height: Double
    }

    struct Brush: Codable, Equatable, Sendable {
        var size: Double

        init(size: Double = 1) {
            self.size = size
        }

        private enum CodingKeys: String, CodingKey {
            case size
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            if container.contains(.size) {
                guard try !container.decodeNil(forKey: .size) else {
                    throw DecodingError.valueNotFound(
                        Double.self,
                        DecodingError.Context(
                            codingPath: container.codingPath + [CodingKeys.size],
                            debugDescription: "brush.size must not be null"
                        )
                    )
                }
                size = try container.decode(Double.self, forKey: .size)
            } else {
                size = 1
            }
        }
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let documentID: String
        if container.contains(.documentID) {
            guard try !container.decodeNil(forKey: .documentID) else {
                throw DecodingError.valueNotFound(
                    String.self,
                    DecodingError.Context(
                        codingPath: container.codingPath + [CodingKeys.documentID],
                        debugDescription: "document_id must not be null"
                    )
                )
            }
            documentID = try container.decode(String.self, forKey: .documentID)
        } else {
            documentID = ""
        }
        let canvas = try container.decode(Canvas.self, forKey: .canvas)
        let brush = try container.decodeIfPresent(Brush.self, forKey: .brush)
        let brushSize = brush?.size ?? 1
        let strokes: [InkStroke]
        if container.contains(.strokes) {
            var array = try container.nestedUnkeyedContainer(forKey: .strokes)
            var decoded: [InkStroke] = []
            while !array.isAtEnd {
                let strokeDecoder = try array.superDecoder()
                decoded.append(
                    try InkStroke(from: strokeDecoder, defaultWidth: brushSize)
                )
            }
            strokes = decoded
        } else {
            strokes = []
        }
        self.init(
            documentID: documentID,
            width: canvas.width,
            height: canvas.height,
            brushSize: brushSize,
            strokes: strokes
        )
        try validate()
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try encodeContents(into: &container, options: nil)
    }

    func encodeContents(
        into container: inout KeyedEncodingContainer<CodingKeys>,
        options: InkRecognitionOptions?
    ) throws {
        try container.encode(Ink2TextVersion.protocolVersion, forKey: .protocolVersion)
        if !documentID.isEmpty {
            try container.encode(documentID, forKey: .documentID)
        }
        try container.encode(Canvas(width: width, height: height), forKey: .canvas)
        try container.encode(Brush(size: brushSize), forKey: .brush)
        try container.encode(strokes, forKey: .strokes)
        try container.encodeIfPresent(options, forKey: .options)
    }
}
