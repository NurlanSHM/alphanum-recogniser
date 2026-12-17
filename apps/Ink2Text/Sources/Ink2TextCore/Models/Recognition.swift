import Foundation

/// Axis-aligned box, encoded on the wire as `[x, y, width, height]`.
public struct InkBBox: Codable, Equatable, Hashable, Sendable {
    public var x: Double
    public var y: Double
    public var width: Double
    public var height: Double

    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    public var minX: Double { x }
    public var minY: Double { y }
    public var maxX: Double { x + width }
    public var maxY: Double { y + height }
    public var centerX: Double { x + width / 2 }
    public var centerY: Double { y + height / 2 }

    public func intersects(_ other: InkBBox) -> Bool {
        min(maxX, other.maxX) > max(minX, other.minX)
            && min(maxY, other.maxY) > max(minY, other.minY)
    }

    public init(from decoder: Decoder) throws {
        var container = try decoder.unkeyedContainer()
        self.init(
            x: try container.decode(Double.self),
            y: try container.decode(Double.self),
            width: try container.decode(Double.self),
            height: try container.decode(Double.self)
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.unkeyedContainer()
        try container.encode(x)
        try container.encode(y)
        try container.encode(width)
        try container.encode(height)
    }

    public init(x1: Double, y1: Double, x2: Double, y2: Double) {
        self.init(
            x: min(x1, x2),
            y: min(y1, y2),
            width: abs(x2 - x1),
            height: abs(y2 - y1)
        )
    }
}

/// One character guess and its probability.
public struct InkCandidate: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var char: String
    public var confidence: Double

    public init(char: String, confidence: Double) {
        self.char = char
        self.confidence = confidence
    }

    public var id: String { char }
}

/// One recognised character with its position and evidence.
public struct InkCharacter: Codable, Equatable, Identifiable, Sendable {
    public var char: String
    public var id: String
    public var bbox: InkBBox
    public var candidates: [InkCandidate]
    public var confidence: Double
    public var locked: Bool
    public var stale: Bool

    public init(
        char: String,
        id: String,
        bbox: InkBBox,
        candidates: [InkCandidate] = [],
        confidence: Double = 0,
        locked: Bool = false,
        stale: Bool = false
    ) {
        self.char = char
        self.id = id
        self.bbox = bbox
        self.candidates = candidates
        self.confidence = confidence
        self.locked = locked
        self.stale = stale
    }
}

/// One line of characters.
public struct InkLine: Codable, Equatable, Sendable {
    public var bbox: InkBBox
    public var characters: [InkCharacter]

    public init(bbox: InkBBox, characters: [InkCharacter] = []) {
        self.bbox = bbox
        self.characters = characters
    }
}

/// The complete response from `/v1/recognize`.
public struct InkRecognition: Codable, Equatable, Sendable {
    public var protocolVersion: Int
    public var version: String
    public var text: String
    public var lines: [InkLine]
    public var latencyMS: Double
    public var warnings: [String]

    public init(
        protocolVersion: Int = Ink2TextVersion.protocolVersion,
        version: String = Ink2TextVersion.semantic,
        text: String = "",
        lines: [InkLine] = [],
        latencyMS: Double = 0,
        warnings: [String] = []
    ) {
        self.protocolVersion = protocolVersion
        self.version = version
        self.text = text
        self.lines = lines
        self.latencyMS = latencyMS
        self.warnings = warnings
    }

    public var characters: [InkCharacter] {
        lines.flatMap(\.characters)
    }

    public func character(withID id: String) -> InkCharacter? {
        characters.first { $0.id == id }
    }

    private enum CodingKeys: String, CodingKey {
        case protocolVersion = "protocol"
        case version
        case text
        case lines
        case latencyMS = "latency_ms"
        case warnings
    }
}

/// One corrected character and how many local prototypes use that label.
public struct CorrectionCount: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var char: String
    public var count: Int

    public init(char: String, count: Int) {
        self.char = char
        self.count = count
    }

    public var id: String { char }
}

/// Response from `GET /v1/corrections` and `DELETE /v1/corrections`.
public struct CorrectionSummary: Codable, Equatable, Sendable {
    public var count: Int
    public var characters: [CorrectionCount]

    public init(count: Int = 0, characters: [CorrectionCount] = []) {
        self.count = count
        self.characters = characters
    }
}

/// Response from `/v1/health`.
public struct BridgeHealth: Codable, Equatable, Sendable {
    public var status: String
    public var version: String
    public var protocolVersion: Int
    public var modelLoaded: Bool

    public init(status: String, version: String, protocolVersion: Int, modelLoaded: Bool) {
        self.status = status
        self.version = version
        self.protocolVersion = protocolVersion
        self.modelLoaded = modelLoaded
    }

    private enum CodingKeys: String, CodingKey {
        case status
        case version
        case protocolVersion = "protocol"
        case modelLoaded = "model"
    }
}

/// Response from `/v1/version`.
public struct BridgeVersionInfo: Codable, Equatable, Sendable {
    public var display: String
    public var version: String
    public var protocolVersion: Int

    public init(display: String, version: String, protocolVersion: Int) {
        self.display = display
        self.version = version
        self.protocolVersion = protocolVersion
    }

    private enum CodingKeys: String, CodingKey {
        case display
        case version
        case protocolVersion = "protocol"
    }
}
