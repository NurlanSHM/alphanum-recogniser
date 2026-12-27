import CoreFoundation
import Foundation
import Ink2TextCore

/// Local corrected-crop prototypes and soft candidate reranking.
///
/// The JSON file format matches `ink2text/recognition/personalize.py`, so the
/// native and Python engines can share the same correction memory.
public struct InkCorrectionMemory: Sendable {
    public static let featureSize = InkGlyph.featureGrid * InkGlyph.featureGrid
    public static let defaultMinSimilarity = 0.78
    public static let defaultMaxPrototypes = 500
    public static let maxRerankConfidence = 0.94
    public static let voteTolerance = 0.02

    public let path: URL?
    public let minSimilarity: Double
    public let maxPrototypes: Int
    public private(set) var loadError: String?

    private struct Prototype: Sendable {
        var source: String
        var char: String
        var feature: [Double]
        var created: Double
    }

    private var items: [String: Prototype] = [:]
    private var order: [String] = []

    public init(
        path: URL? = nil,
        minSimilarity: Double = defaultMinSimilarity,
        maxPrototypes: Int = defaultMaxPrototypes
    ) {
        self.path = path
        // Keep the non-throwing convenience initializer finite: preserve the
        // existing clamping for out-of-range values, but never retain NaN.
        self.minSimilarity = minSimilarity.isNaN
            ? Self.defaultMinSimilarity
            : min(max(minSimilarity, 0), 1)
        self.maxPrototypes = max(1, maxPrototypes)
        if let path {
            load(from: path)
        }
    }

    public var count: Int { items.count }

    public mutating func record(
        source: String,
        feature: [Double],
        char: String,
        created: Double? = nil
    ) throws {
        guard !source.isEmpty else {
            throw InkNativeError("source must be a non-empty string")
        }
        guard InkASCII.isPredictable(char) else {
            throw InkNativeError("char must be a single printable, non-space character")
        }
        let values = try Self.validatedFeature(feature)
        let timestamp = created ?? Date().timeIntervalSince1970
        guard timestamp.isFinite else {
            throw InkNativeError("created must be a finite number")
        }

        if items[source] != nil {
            order.removeAll { $0 == source }
        }
        items[source] = Prototype(
            source: source,
            char: char,
            feature: values,
            created: timestamp
        )
        order.append(source)
        while order.count > maxPrototypes {
            let oldest = order.removeFirst()
            items.removeValue(forKey: oldest)
        }
        save()
    }

    @discardableResult
    public mutating func remove(source: String) -> Bool {
        guard items.removeValue(forKey: source) != nil else { return false }
        order.removeAll { $0 == source }
        save()
        return true
    }

    public mutating func clear() {
        items.removeAll()
        order.removeAll()
        loadError = nil
        save()
    }

    public func stats() -> CorrectionSummary {
        var counts: [String: Int] = [:]
        for source in order {
            guard let prototype = items[source] else { continue }
            counts[prototype.char, default: 0] += 1
        }
        let characters = counts
            .map { CorrectionCount(char: $0.key, count: $0.value) }
            .sorted {
                if $0.count != $1.count { return $0.count > $1.count }
                return $0.char < $1.char
            }
        return CorrectionSummary(
            count: characters.reduce(0) { $0 + $1.count },
            characters: characters
        )
    }

    public func rerank(
        _ candidates: [InkCandidate],
        feature: [Double]?,
        topK: Int
    ) -> [InkCandidate] {
        let limit = max(1, topK)
        let baseline = Array(candidates.prefix(limit))
        guard let feature, !items.isEmpty else { return baseline }

        // Preserve prototype insertion order so equal-vote ties resolve the
        // same way as Python's insertion-ordered dict.
        var matches: [String: [Double]] = [:]
        var matchOrder: [String] = []
        for source in order {
            guard let prototype = items[source] else { continue }
            let similarity = Self.cosineSimilarity(feature, prototype.feature)
            if similarity >= minSimilarity {
                if matches[prototype.char] == nil {
                    matchOrder.append(prototype.char)
                }
                matches[prototype.char, default: []].append(similarity)
            }
        }
        guard !matches.isEmpty else { return baseline }

        let topSimilarity = matches.values.compactMap { $0.max() }.max() ?? 0
        var contenders: [(char: String, scores: [Double])] = []
        for char in matchOrder {
            guard let scores = matches[char],
                  let best = scores.max(),
                  best >= topSimilarity - Self.voteTolerance else {
                continue
            }
            contenders.append((char, scores))
        }
        guard var best = contenders.first else { return baseline }
        for contender in contenders.dropFirst() {
            let contenderBest = contender.scores.max() ?? 0
            let bestBest = best.scores.max() ?? 0
            if contender.scores.count > best.scores.count
                || (contender.scores.count == best.scores.count && contenderBest > bestBest) {
                best = contender
            }
        }

        let bestSimilarity = best.scores.max() ?? 0
        var weight = (bestSimilarity - minSimilarity) / max(1e-9, 1.0 - minSimilarity)
        weight = min(1.0, max(0.0, weight))
        let memoryConfidence = min(
            Self.maxRerankConfidence,
            weight * (0.80 + 0.19 * bestSimilarity)
        )

        var entries: [(char: String, confidence: Double, index: Int)] = baseline.enumerated().map {
            ($0.element.char, $0.element.confidence, $0.offset)
        }
        if let index = entries.firstIndex(where: { $0.char == best.char }) {
            if memoryConfidence > entries[index].confidence {
                entries[index].confidence = (memoryConfidence * 1_000_000).rounded() / 1_000_000
            }
        } else if memoryConfidence > 0 {
            entries.append(
                (
                    best.char,
                    (memoryConfidence * 1_000_000).rounded() / 1_000_000,
                    entries.count
                )
            )
        }

        entries.sort {
            if $0.confidence == $1.confidence { return $0.index < $1.index }
            return $0.confidence > $1.confidence
        }
        return entries.prefix(limit).map {
            InkCandidate(
                char: $0.char,
                confidence: min(1.0, $0.confidence)
            )
        }
    }

    public static func cosineSimilarity(_ left: [Double], _ right: [Double]) -> Double {
        guard left.count == right.count else { return 0 }
        var dot = 0.0
        var leftNorm = 0.0
        var rightNorm = 0.0
        for index in left.indices {
            dot += left[index] * right[index]
            leftNorm += left[index] * left[index]
            rightNorm += right[index] * right[index]
        }
        guard leftNorm > 0, rightNorm > 0 else { return 0 }
        return dot / (sqrt(leftNorm) * sqrt(rightNorm))
    }

    private static func validatedFeature(_ feature: [Double]) throws -> [Double] {
        guard feature.count == featureSize else {
            throw InkNativeError("feature must contain \(featureSize) values")
        }
        var values: [Double] = []
        values.reserveCapacity(featureSize)
        var hasInk = false
        for value in feature {
            guard value.isFinite, (0.0...1.0).contains(value) else {
                throw InkNativeError("feature values must be between 0 and 1")
            }
            let quantized = Self.pythonRounded(value * 255.0)
            if quantized != 0 { hasInk = true }
            values.append(Double(quantized) / 255.0)
        }
        guard hasInk else {
            throw InkNativeError("feature must contain ink")
        }
        return values
    }

    /// Python rounds halves to even; match it for exact feature parity.
    private static func pythonRounded(_ value: Double) -> Int {
        let lower = Int(value.rounded(.down))
        let fraction = value - Double(lower)
        if fraction > 0.5 { return lower + 1 }
        if fraction < 0.5 { return lower }
        return lower.isMultiple(of: 2) ? lower : lower + 1
    }

    private struct FilePrototype: Codable {
        var source: String
        var char: String
        var feature: [Double]
        var created: Double

        private enum CodingKeys: String, CodingKey {
            case source
            case char
            case feature
            case created
        }

        init(
            source: String,
            char: String,
            feature: [Double],
            created: Double
        ) {
            self.source = source
            self.char = char
            self.feature = feature
            self.created = created
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            source = try container.decode(String.self, forKey: .source)
            char = try container.decode(String.self, forKey: .char)
            feature = try container.decode([Double].self, forKey: .feature)
            // Python uses `item.get("created", 0.0)`: a missing key defaults
            // to zero, while an explicit `null` is invalid and skips the
            // whole prototype.
            if container.contains(.created) {
                guard try !container.decodeNil(forKey: .created) else {
                    throw DecodingError.valueNotFound(
                        Double.self,
                        DecodingError.Context(
                            codingPath: container.codingPath + [CodingKeys.created],
                            debugDescription: "created must be a finite number"
                        )
                    )
                }
                created = try container.decode(Double.self, forKey: .created)
            } else {
                created = 0.0
            }
        }
    }

    /// Decode array elements independently so one malformed prototype does not
    /// discard every other valid entry, matching Python's per-entry skipping.
    private struct LossyDecodable<Value: Decodable>: Decodable {
        var value: Value?

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            value = try? container.decode(Value.self)
        }
    }

    private struct FilePayload: Codable {
        var version: Int
        var prototypes: [FilePrototype]
    }

    private struct LoadedFilePayload: Decodable {
        var version: Int
        var prototypes: [LossyDecodable<FilePrototype>]
    }

    private mutating func load(from path: URL) {
        if !FileManager.default.fileExists(atPath: path.path) {
            return
        }
        guard let data = try? Data(contentsOf: path) else {
            loadError = "could not read correction memory"
            return
        }
        guard let rawObject = try? JSONSerialization.jsonObject(with: data),
              let raw = rawObject as? [String: Any] else {
            loadError = "could not read correction memory"
            return
        }
        // JSONDecoder's Int decoding accepts JSON floats such as `1.0`;
        // Python rejects anything that is not an integer token.
        guard let rawVersion = raw["version"],
              CFGetTypeID(rawVersion as CFTypeRef) == CFNumberGetTypeID(),
              let versionNumber = rawVersion as? NSNumber,
              !CFNumberIsFloatType(versionNumber) else {
            loadError = "unsupported correction memory format"
            return
        }
        guard let payload = try? JSONDecoder().decode(LoadedFilePayload.self, from: data) else {
            loadError = "could not read correction memory"
            return
        }
        guard payload.version == 1 else {
            loadError = "unsupported correction memory format"
            return
        }

        for entry in payload.prototypes {
            guard let prototype = entry.value else { continue }
            let created = prototype.created
            guard !prototype.source.isEmpty,
                  InkASCII.isPredictable(prototype.char),
                  prototype.feature.count == Self.featureSize,
                  created.isFinite else {
                continue
            }
            var scaled: [Double] = []
            scaled.reserveCapacity(Self.featureSize)
            var valid = true
            for value in prototype.feature {
                guard value.isFinite, (0.0...255.0).contains(value) else {
                    valid = false
                    break
                }
                scaled.append(value / 255.0)
            }
            guard valid else { continue }
            guard let values = try? Self.validatedFeature(scaled) else {
                continue
            }
            if items[prototype.source] != nil {
                order.removeAll { $0 == prototype.source }
            }
            items[prototype.source] = Prototype(
                source: prototype.source,
                char: prototype.char,
                feature: values,
                created: created
            )
            order.append(prototype.source)
            while order.count > maxPrototypes {
                let oldest = order.removeFirst()
                items.removeValue(forKey: oldest)
            }
        }
        loadError = nil
    }

    private static func roundMillis(_ value: Double) -> Double {
        guard abs(value) <= Double.greatestFiniteMagnitude / 1000.0 else {
            return value
        }
        return (value * 1000.0).rounded() / 1000.0
    }

    private mutating func save() {
        guard let path else { return }
        let payload = FilePayload(
            version: 1,
            prototypes: order.compactMap { source in
                guard let prototype = items[source] else { return nil }
                return FilePrototype(
                    source: prototype.source,
                    char: prototype.char,
                    feature: prototype.feature.map {
                        (min(1.0, max(0.0, $0)) * 255.0).rounded()
                    },
                    created: Self.roundMillis(prototype.created)
                )
            }
        )
        do {
            try FileManager.default.createDirectory(
                at: path.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(payload)
            try data.write(to: path, options: .atomic)
            loadError = nil
        } catch {
            loadError = error.localizedDescription
        }
    }
}
