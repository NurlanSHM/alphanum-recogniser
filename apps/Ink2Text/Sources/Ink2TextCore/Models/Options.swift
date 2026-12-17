import Foundation

/// Recognition tuning, matching `RecognitionOptions` in
/// `ink2text/recognition/engine.py`.
///
/// Every field is optional: the bridge fills in defaults, and omitted fields
/// are not sent. The server rejects unknown keys, so this type stays in sync
/// with the Python option list.
public struct InkRecognitionOptions: Codable, Equatable, Sendable {
    public var topK: Int?
    public var lockThreshold: Double?
    public var stableFrames: Int?
    public var context: Bool?
    public var spaceRatio: Double?
    public var charGapRatio: Double?
    public var lineGapRatio: Double?

    public init(
        topK: Int? = nil,
        lockThreshold: Double? = nil,
        stableFrames: Int? = nil,
        context: Bool? = nil,
        spaceRatio: Double? = nil,
        charGapRatio: Double? = nil,
        lineGapRatio: Double? = nil
    ) {
        self.topK = topK
        self.lockThreshold = lockThreshold
        self.stableFrames = stableFrames
        self.context = context
        self.spaceRatio = spaceRatio
        self.charGapRatio = charGapRatio
        self.lineGapRatio = lineGapRatio
    }

    /// Server-side defaults for the segmentation ratios, mirrored from
    /// `RecognitionOptions` in `ink2text/recognition/engine.py`.
    public static let defaultSpaceRatio = 0.60
    public static let defaultCharGapRatio = 0.30
    public static let defaultLineGapRatio = 0.45

    /// Defaults used by the app: five candidates, context on, server-side
    /// locking at 95% over two stable frames.
    public static let studio = InkRecognitionOptions(topK: 5, context: true)

    public func validate() throws {
        if let topK, !(1...20).contains(topK) {
            throw InkRecognitionOptionsError("top_k must be between 1 and 20")
        }
        if let lockThreshold, !(0.0...1.0).contains(lockThreshold) {
            throw InkRecognitionOptionsError("lock_threshold must be between 0 and 1")
        }
        if let stableFrames, !(1...10).contains(stableFrames) {
            throw InkRecognitionOptionsError("stable_frames must be between 1 and 10")
        }
        for (name, value) in [
            ("space_ratio", spaceRatio),
            ("char_gap_ratio", charGapRatio),
            ("line_gap_ratio", lineGapRatio),
        ] {
            if let value, !(0.0...2.0).contains(value) {
                throw InkRecognitionOptionsError("\(name) must be between 0 and 2")
            }
        }
    }

    private enum CodingKeys: String, CodingKey {
        case topK = "top_k"
        case lockThreshold = "lock_threshold"
        case stableFrames = "stable_frames"
        case context
        case spaceRatio = "space_ratio"
        case charGapRatio = "char_gap_ratio"
        case lineGapRatio = "line_gap_ratio"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            topK: try container.decodeIfPresent(Int.self, forKey: .topK),
            lockThreshold: try container.decodeIfPresent(Double.self, forKey: .lockThreshold),
            stableFrames: try container.decodeIfPresent(Int.self, forKey: .stableFrames),
            context: try container.decodeIfPresent(Bool.self, forKey: .context),
            spaceRatio: try container.decodeIfPresent(Double.self, forKey: .spaceRatio),
            charGapRatio: try container.decodeIfPresent(Double.self, forKey: .charGapRatio),
            lineGapRatio: try container.decodeIfPresent(Double.self, forKey: .lineGapRatio)
        )
    }

    public func encode(to encoder: Encoder) throws {
        try validate()
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(topK, forKey: .topK)
        try container.encodeIfPresent(lockThreshold, forKey: .lockThreshold)
        try container.encodeIfPresent(stableFrames, forKey: .stableFrames)
        try container.encodeIfPresent(context, forKey: .context)
        try container.encodeIfPresent(spaceRatio, forKey: .spaceRatio)
        try container.encodeIfPresent(charGapRatio, forKey: .charGapRatio)
        try container.encodeIfPresent(lineGapRatio, forKey: .lineGapRatio)
    }
}

public struct InkRecognitionOptionsError: Error, LocalizedError, Equatable, Sendable {
    public let message: String

    public init(_ message: String) {
        self.message = message
    }

    public var errorDescription: String? { message }
}
