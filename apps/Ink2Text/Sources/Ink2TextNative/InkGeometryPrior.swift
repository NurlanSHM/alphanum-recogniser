import Ink2TextCore

/// Line-relative glyph geometry cues for soft case and punctuation recovery.
///
/// Mirrors `ink2text/recognition/geometry.py`: a glyph crop is max-fitted to
/// 64x64, erasing how tall it was relative to its neighbours, while real
/// handwriting uses that relative height to separate case pairs such as
/// `c/C` and `o/O`.  Tiny baseline marks, short upper ticks, and two-stroke
/// quote pairs also receive soft punctuation cues because the crop loses
/// their line-relative scale and stroke grouping.  Adjustments are soft
/// log-score nudges only; model probabilities remain primary and
/// locks/confidences are not rewritten.
public enum InkGeometryPrior {
    public static let shortRatio = 0.82
    public static let strongShortRatio = 0.60
    public static let tallRatio = 0.90
    public static let tinyRatio = 0.22

    public static let uppercaseShortPenalty = 7.0
    public static let digitShortPenalty = 1.0
    public static let lowercaseShortBonus = 1.0
    public static let uppercaseWeakShortPenalty = 1.0
    public static let digitWeakShortPenalty = 0.5
    public static let lowercaseWeakShortBonus = 0.25
    public static let lowercaseTallPenalty = 1.3

    public static let xHeightLowercase = Set("acemnorsuvwxz".map(String.init))
    public static let ascenderLowercase = Set("bdfhklt".map(String.init))
    public static let descenderLowercase = Set("gjpqy".map(String.init))
    public static let uppercase = Set(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ".map(String.init)
    )
    public static let digits = Set("0123456789".map(String.init))

    /// Return per-position candidate score adjustments for one line.
    ///
    /// Positions that are geometrically neutral map to an empty dictionary.
    /// A line needs at least two clusters and a real short/full height
    /// contrast; isolated characters and uniform all-caps/all-lowercase lines
    /// stay untouched.
    public static func adjustments(for boxes: [InkBBox]) -> [[String: Double]] {
        guard !boxes.isEmpty else { return [] }
        guard boxes.count >= 2 else {
            return Array(repeating: [:], count: boxes.count)
        }

        let heights = boxes.map { max(0.0, $0.height) }
        guard let reference = heights.max(), reference > 0 else {
            return Array(repeating: [:], count: boxes.count)
        }
        let ratios = heights.map { $0 / reference }
        let hasShort = ratios.contains { $0 >= tinyRatio && $0 <= shortRatio }
        let hasTall = ratios.contains { $0 >= tallRatio }
        guard hasShort && hasTall else {
            return Array(repeating: [:], count: boxes.count)
        }

        return ratios.map { ratio in
            if ratio >= tinyRatio && ratio <= shortRatio {
                let strong = ratio <= strongShortRatio
                let uppercasePenalty = strong
                    ? uppercaseShortPenalty
                    : uppercaseWeakShortPenalty
                let digitPenalty = strong
                    ? digitShortPenalty
                    : digitWeakShortPenalty
                let lowercaseBonus = strong
                    ? lowercaseShortBonus
                    : lowercaseWeakShortBonus
                var mapping: [String: Double] = [:]
                for char in uppercase {
                    mapping[char] = -uppercasePenalty
                }
                for char in digits {
                    mapping[char] = -digitPenalty
                }
                for char in xHeightLowercase {
                    mapping[char] = lowercaseBonus
                }
                return mapping
            }
            if ratio >= tallRatio {
                var mapping: [String: Double] = [:]
                for char in xHeightLowercase {
                    mapping[char] = -lowercaseTallPenalty
                }
                return mapping
            }
            return [:]
        }
    }

    // MARK: Punctuation cues

    public static let punctuationTinyRatio = 0.55
    public static let upperTickMaxPosition = 0.55
    public static let lowerMarkMinPosition = 0.65
    public static let lowerMarkMaxStrokeRatio = 4.5
    public static let lowerMarkMaxWidthHeight = 2.5
    public static let dotMaxStrokeRatio = 1.75
    public static let dotMaxAspect = 2.25
    public static let dotMaxPathFactor = 1.2

    public static let upperTickBonus = 12.0
    public static let quotePairBonus = 12.0
    public static let lowerDotBonus = 12.0
    public static let lowerDotCommaBonus = 8.0
    public static let lowerMarkDotBonus = 8.0
    public static let lowerMarkCommaBonus = 12.0
    public static let standaloneDotBonus = 12.0
    public static let standaloneDotCommaBonus = 6.0

    /// Soft score adjustments and raw-model rescue targets for one cluster.
    public struct PunctuationHint: Equatable, Sendable {
        public var adjustments: [String: Double]
        public var rescue: [String]

        public init(
            adjustments: [String: Double] = [:],
            rescue: [String] = []
        ) {
            self.adjustments = adjustments
            self.rescue = rescue
        }
    }

    private static func strokePathLength(_ stroke: InkStroke) -> Double {
        guard stroke.points.count >= 2 else { return 0.0 }
        var total = 0.0
        for (left, right) in zip(stroke.points, stroke.points.dropFirst()) {
            let dx = right.x - left.x
            let dy = right.y - left.y
            total += (dx * dx + dy * dy).squareRoot()
        }
        return total
    }

    private static func dotLike(_ cluster: InkCharCluster) -> Bool {
        guard cluster.strokes.count == 1 else { return false }
        let stroke = cluster.strokes[0]
        let box = cluster.bbox
        guard box.width > 0, box.height > 0 else { return false }
        let shorter = min(box.width, box.height)
        guard max(box.width, box.height) <= dotMaxAspect * shorter else {
            return false
        }
        let strokeWidth = max(1.0, stroke.width)
        guard strokePathLength(stroke) <= dotMaxPathFactor * strokeWidth else {
            return false
        }
        return box.height <= dotMaxStrokeRatio * strokeWidth
    }

    private static func quotePairLike(
        _ cluster: InkCharCluster,
        lineBox: InkBBox
    ) -> Bool {
        guard cluster.strokes.count == 2 else { return false }
        let leftStroke = cluster.strokes[0]
        let rightStroke = cluster.strokes[1]
        guard let leftBox = leftStroke.bounds,
              let rightBox = rightStroke.bounds else {
            return false
        }
        guard InkSegmenter.quoteMarkBox(leftBox, stroke: leftStroke),
              InkSegmenter.quoteMarkBox(rightBox, stroke: rightStroke),
              InkSegmenter.quotePairCompatible(
                  leftBox,
                  rightBox,
                  lineBox: lineBox
              ) else {
            return false
        }
        let ordered = [leftBox, rightBox].sorted { left, right in
            if left.minX != right.minX { return left.minX < right.minX }
            return left.minY < right.minY
        }
        let gap = max(0.0, ordered[1].minX - ordered[0].maxX)
        let width = max(
            max(1.0, leftStroke.width),
            max(1.0, rightStroke.width)
        )
        return gap <= InkSegmenter.quotePairMaxGapFactor * width
    }

    /// Return per-cluster punctuation cues for one line, in reading order.
    ///
    /// Cues are purely geometric: a two-stroke quote pair, a short upper
    /// single tick, or a tiny baseline mark.  Each hint carries soft score
    /// adjustments and punctuation characters that may be added back from
    /// the raw model output when top-k truncation omitted them.
    public static func punctuationHints(
        for clusters: [InkCharCluster],
        lineBox: InkBBox
    ) -> [PunctuationHint] {
        guard !clusters.isEmpty else { return [] }
        let heights = clusters.map { max(0.0, $0.bbox.height) }
        let reference = heights.max() ?? 0.0
        let lineHeight = max(0.0, lineBox.height)

        return clusters.enumerated().map { index, cluster in
            let height = heights[index]
            let box = cluster.bbox
            if quotePairLike(cluster, lineBox: lineBox) {
                return PunctuationHint(
                    adjustments: ["\"": quotePairBonus],
                    rescue: ["\""]
                )
            }
            guard cluster.strokes.count == 1,
                  box.width > 0,
                  box.height > 0 else {
                return PunctuationHint()
            }
            let stroke = cluster.strokes[0]
            let strokeWidth = max(1.0, stroke.width)
            let hasContext = reference > 1.5 * height
            let tiny = hasContext
                && reference > 0
                && height <= punctuationTinyRatio * reference
            let position = lineHeight > 0
                ? ((box.minY + box.maxY) / 2.0 - lineBox.minY) / lineHeight
                : 0.5

            if tiny,
               position <= upperTickMaxPosition,
               InkSegmenter.quoteMarkBox(box, stroke: stroke) {
                return PunctuationHint(
                    adjustments: ["'": upperTickBonus],
                    rescue: ["'"]
                )
            }
            if tiny,
               position >= lowerMarkMinPosition,
               height <= lowerMarkMaxStrokeRatio * strokeWidth,
               box.width <= lowerMarkMaxWidthHeight * height {
                if dotLike(cluster) {
                    return PunctuationHint(
                        adjustments: [
                            ".": lowerDotBonus,
                            ",": lowerDotCommaBonus,
                        ],
                        rescue: [".", ","]
                    )
                }
                return PunctuationHint(
                    adjustments: [
                        ".": lowerMarkDotBonus,
                        ",": lowerMarkCommaBonus,
                    ],
                    rescue: [".", ","]
                )
            }
            if !hasContext && dotLike(cluster) {
                return PunctuationHint(
                    adjustments: [
                        ".": standaloneDotBonus,
                        ",": standaloneDotCommaBonus,
                    ],
                    rescue: [".", ","]
                )
            }
            return PunctuationHint()
        }
    }

    /// Combine base line-relative adjustments with per-cluster hints.
    public static func mergeAdjustments(
        _ base: [[String: Double]],
        hints: [PunctuationHint]
    ) -> [[String: Double]] {
        base.enumerated().map { index, mapping in
            var combined = mapping
            if index < hints.count {
                for (char, value) in hints[index].adjustments {
                    combined[char, default: 0.0] += value
                }
            }
            return combined
        }
    }

}
