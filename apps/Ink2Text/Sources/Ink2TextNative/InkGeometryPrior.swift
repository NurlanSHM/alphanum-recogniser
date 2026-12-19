import Ink2TextCore

/// Line-relative glyph geometry cues for soft case disambiguation.
///
/// Mirrors `ink2text/recognition/geometry.py`: a glyph crop is max-fitted to
/// 64x64, erasing how tall it was relative to its neighbours, while real
/// handwriting uses that relative height to separate case pairs such as
/// `c/C` and `o/O`.  Adjustments are soft log-score nudges only; model
/// probabilities remain primary and locks/confidences are not rewritten.
public enum InkGeometryPrior {
    public static let shortRatio = 0.82
    public static let tallRatio = 0.90
    public static let tinyRatio = 0.22

    public static let uppercaseShortPenalty = 1.0
    public static let digitShortPenalty = 0.5
    public static let lowercaseShortBonus = 0.25
    public static let lowercaseTallPenalty = 0.6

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
                var mapping: [String: Double] = [:]
                for char in uppercase {
                    mapping[char] = -uppercaseShortPenalty
                }
                for char in digits {
                    mapping[char] = -digitShortPenalty
                }
                for char in xHeightLowercase {
                    mapping[char] = lowercaseShortBonus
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
}
