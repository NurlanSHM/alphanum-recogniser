import CoreML
import Foundation
import Ink2TextCore

/// Native Core ML implementation of the whole-canvas recognition engine.
///
/// This is a direct port of `ink2text/recognition/engine.py` and its
/// segmentation, rendering, decoding, locking, and correction-memory modules.
/// It conforms to `InkRecognitionEngine` so the SwiftUI shell can swap it in
/// without changing the JSON contract or the UI.
public actor InkNativeEngine: InkRecognitionEngine {
    public static let lockThresholdDefault = 0.95
    public static let stableFramesDefault = 2
    public static let defaultPredictionCacheSize = 512

    private let classifier: any InkGlyphClassifier
    private let context: InkContextModel
    private let predictionCacheSize: Int
    private var locks: InkLockStore
    private var corrections: InkCorrectionMemory

    private var featureStore: [String: [String: [Double]]] = [:]
    private var featureOrder: [String] = []

    private var predictionCache: [InkGlyph: [InkCandidate]] = [:]
    private var predictionOrder: [InkGlyph] = []

    public init(
        classifier: any InkGlyphClassifier,
        context: InkContextModel = .loadBundled(),
        corrections: InkCorrectionMemory = InkCorrectionMemory(),
        predictionCacheSize: Int = InkNativeEngine.defaultPredictionCacheSize,
        lockThreshold: Double = InkNativeEngine.lockThresholdDefault,
        stableFrames: Int = InkNativeEngine.stableFramesDefault
    ) throws {
        try Self.validate(
            predictionCacheSize: predictionCacheSize,
            lockThreshold: lockThreshold,
            stableFrames: stableFrames
        )
        self.classifier = classifier
        self.context = context
        self.corrections = corrections
        self.predictionCacheSize = predictionCacheSize
        self.locks = InkLockStore(
            threshold: lockThreshold,
            stableFrames: stableFrames
        )
    }

    public init(
        modelURL: URL,
        correctionsURL: URL? = InkNativePaths.defaultCorrectionsURL(),
        context: InkContextModel = .loadBundled(),
        predictionCacheSize: Int = InkNativeEngine.defaultPredictionCacheSize,
        lockThreshold: Double = InkNativeEngine.lockThresholdDefault,
        stableFrames: Int = InkNativeEngine.stableFramesDefault,
        computeUnits: MLComputeUnits = .all
    ) throws {
        try Self.validate(
            predictionCacheSize: predictionCacheSize,
            lockThreshold: lockThreshold,
            stableFrames: stableFrames
        )
        self.classifier = try InkCoreMLClassifier(
            modelURL: modelURL,
            computeUnits: computeUnits
        )
        self.context = context
        self.corrections = InkCorrectionMemory(path: correctionsURL)
        self.predictionCacheSize = predictionCacheSize
        self.locks = InkLockStore(
            threshold: lockThreshold,
            stableFrames: stableFrames
        )
    }

    private static func validate(
        predictionCacheSize: Int,
        lockThreshold: Double,
        stableFrames: Int
    ) throws {
        guard predictionCacheSize >= 0 else {
            throw InkNativeError("prediction_cache_size must not be negative")
        }
        guard lockThreshold.isFinite, (0.0...1.0).contains(lockThreshold) else {
            throw InkNativeError("threshold must be between 0 and 1")
        }
        guard stableFrames >= 1 else {
            throw InkNativeError("stable_frames must be at least 1")
        }
    }

    // MARK: InkRecognitionEngine

    public func health() async throws -> BridgeHealth {
        BridgeHealth(
            status: "ok",
            version: Ink2TextVersion.semantic,
            protocolVersion: Ink2TextVersion.protocolVersion,
            modelLoaded: classifier.available
        )
    }

    public func version() async throws -> BridgeVersionInfo {
        BridgeVersionInfo(
            display: Ink2TextVersion.displayName,
            version: Ink2TextVersion.semantic,
            protocolVersion: Ink2TextVersion.protocolVersion
        )
    }

    public func recognize(
        _ document: InkCanvasDocument,
        options: InkRecognitionOptions = .studio
    ) async throws -> InkRecognition {
        try document.validate()
        try options.validate()

        let started = DispatchTime.now().uptimeNanoseconds
        let topK = options.topK ?? 5
        let lockThreshold = options.lockThreshold ?? locks.threshold
        let stableFrames = options.stableFrames ?? locks.stableFrames

        let lines = InkSegmenter.segment(
            document,
            spaceRatio: options.spaceRatio ?? InkRecognitionOptions.defaultSpaceRatio,
            charGapRatio: options.charGapRatio ?? InkRecognitionOptions.defaultCharGapRatio,
            lineGapRatio: options.lineGapRatio ?? InkRecognitionOptions.defaultLineGapRatio
        )
        let clusters = lines.flatMap(\.characters)
        let glyphs = clusters.map { InkGlyphRenderer.render($0) }
        let features = glyphs.map { $0.feature() }

        var documentFeatures: [String: [Double]] = [:]
        for (cluster, feature) in zip(clusters, features) {
            documentFeatures[cluster.id] = feature
        }
        rememberFeatures(
            documentID: document.documentID,
            features: documentFeatures
        )

        let raw = try predict(glyphs)

        var warnings: [String] = []
        if !classifier.available {
            warnings.append("recognition model is not loaded")
        }
        var lineResults: [InkLine] = []
        var offset = 0
        var missing = 0

        let contextEnabled = options.context ?? true
        for (lineIndex, line) in lines.enumerated() {
            let hints: [InkGeometryPrior.PunctuationHint]? = contextEnabled
                ? InkGeometryPrior.punctuationHints(
                    for: line.characters,
                    lineBox: line.bbox
                )
                : nil
            var lineCandidates: [[InkCandidate]] = []
            for index in line.characters.indices {
                let position = offset + index
                let rawCandidates = raw[position]
                var candidates = InkCandidateDecoder.normalize(
                    rawCandidates,
                    topK: topK
                )
                if corrections.count > 0 {
                    candidates = corrections.rerank(
                        candidates,
                        feature: features[position],
                        topK: topK
                    )
                    candidates = InkCandidateDecoder.normalize(
                        candidates,
                        topK: topK
                    )
                }
                candidates = InkCandidateDecoder.preserveLookalikeAlternatives(
                    candidates,
                    raw: rawCandidates,
                    topK: topK
                )
                if let hint = hints?[index], !hint.rescue.isEmpty {
                    candidates = InkCandidateDecoder.rescueCandidates(
                        candidates,
                        raw: rawCandidates,
                        chars: hint.rescue,
                        topK: topK
                    )
                }
                lineCandidates.append(candidates)
            }
            offset += line.characters.count

            // Auto-lock only settled characters: earlier lines and earlier
            // words of the final line are finished, while the active final
            // word stays open so geometry and context can revise its case.
            let settled: [Bool]
            if lineIndex < lines.count - 1 {
                settled = Array(repeating: true, count: line.characters.count)
            } else {
                var lastWordStart = 0
                for (index, cluster) in line.characters.enumerated()
                where cluster.spaceBefore {
                    lastWordStart = index
                }
                settled = line.characters.indices.map { $0 < lastWordStart }
            }

            var locked: [Int: String] = [:]
            for (index, cluster) in line.characters.enumerated() {
                let key = Self.lockKey(
                    documentID: document.documentID,
                    clusterID: cluster.id
                )
                if let char = locks.lockedChar(key) {
                    locked[index] = char
                }
            }

            let spaces = line.characters.map(\.spaceBefore)
            let geometry: [[String: Double]]? = hints.map { hints in
                InkGeometryPrior.mergeAdjustments(
                    InkGeometryPrior.adjustments(
                        for: line.characters.map(\.bbox)
                    ),
                    hints: hints
                )
            }
            let chars = InkCandidateDecoder.decode(
                lineCandidates,
                locked: locked,
                context: contextEnabled ? context : nil,
                spacesBefore: spaces,
                geometry: geometry
            )

            var characters: [InkCharacter] = []
            for (index, cluster) in line.characters.enumerated() {
                let candidates = lineCandidates[index]
                let char = chars[index]
                let confidence = candidates.first(where: { $0.char == char })?
                    .confidence ?? 0.0
                let evidenceChar = candidates.first?.char
                let evidenceConfidence = candidates.first?.confidence ?? 0.0
                if candidates.isEmpty {
                    missing += 1
                }

                let key = Self.lockKey(
                    documentID: document.documentID,
                    clusterID: cluster.id
                )
                let observation: (char: String, locked: Bool, stale: Bool)
                if settled[index] || locks.isLocked(key) {
                    observation = locks.observe(
                        key,
                        char,
                        confidence: confidence,
                        evidenceChar: evidenceChar,
                        evidenceConfidence: evidenceConfidence,
                        threshold: lockThreshold,
                        stableFrames: stableFrames
                    )
                } else {
                    observation = (char, false, false)
                }
                let effective = observation.locked ? observation.char : char

                characters.append(
                    InkCharacter(
                        char: effective,
                        id: cluster.id,
                        bbox: cluster.bbox,
                        candidates: candidates.map {
                            InkCandidate(
                                char: $0.char,
                                confidence: Self.round6($0.confidence)
                            )
                        },
                        confidence: Self.round6(confidence),
                        locked: observation.locked,
                        stale: observation.stale
                    )
                )
            }

            lineResults.append(InkLine(bbox: line.bbox, characters: characters))
        }

        if missing > 0 {
            warnings.append("\(missing) character(s) had no model candidates")
        }

        let text = Self.assembleText(lines: lines, results: lineResults)
        let elapsedNanoseconds = DispatchTime.now().uptimeNanoseconds - started
        let latency = Self.round2(Double(elapsedNanoseconds) / 1_000_000.0)
        return InkRecognition(
            protocolVersion: Ink2TextVersion.protocolVersion,
            version: Ink2TextVersion.semantic,
            text: text,
            lines: lineResults,
            latencyMS: latency,
            warnings: warnings
        )
    }

    public func lockCharacter(
        documentID: String,
        characterID: String,
        char: String
    ) async throws {
        guard !characterID.isEmpty else {
            throw InkNativeError("character id must not be empty")
        }
        guard InkASCII.isPredictable(char) else {
            throw InkNativeError("char must be a single printable, non-space character")
        }
        let key = Self.lockKey(documentID: documentID, clusterID: characterID)
        try locks.forceLock(key, char)
        if let feature = featureStore[documentID]?[characterID] {
            try corrections.record(source: key, feature: feature, char: char)
        }
    }

    public func unlockCharacter(
        documentID: String,
        characterID: String
    ) async throws {
        guard !characterID.isEmpty else {
            throw InkNativeError("character id must not be empty")
        }
        let key = Self.lockKey(documentID: documentID, clusterID: characterID)
        locks.release(key)
        corrections.remove(source: key)
    }

    public func corrections() async throws -> CorrectionSummary {
        self.corrections.stats()
    }

    public func clearCorrections() async throws {
        corrections.clear()
    }

    // MARK: Internals

    private func rememberFeatures(
        documentID: String,
        features: [String: [Double]]
    ) {
        featureOrder.removeAll { $0 == documentID }
        featureStore[documentID] = features
        featureOrder.append(documentID)
        while featureOrder.count > 8 {
            let oldest = featureOrder.removeFirst()
            featureStore.removeValue(forKey: oldest)
        }
    }

    private func predict(_ glyphs: [InkGlyph]) throws -> [[InkCandidate]] {
        guard !glyphs.isEmpty else { return [] }
        guard predictionCacheSize > 0, classifier.cachesPredictions else {
            return try glyphs.map {
                try classifier.predict($0, topK: InkCoreMLContract.classCount)
            }
        }

        var missing: [InkGlyph] = []
        var seen = Set<InkGlyph>()
        for glyph in glyphs {
            if predictionCache[glyph] == nil, seen.insert(glyph).inserted {
                missing.append(glyph)
            }
        }

        var fresh: [InkGlyph: [InkCandidate]] = [:]
        for glyph in missing {
            fresh[glyph] = try classifier.predict(
                glyph,
                topK: InkCoreMLContract.classCount
            )
        }

        var results: [[InkCandidate]] = []
        results.reserveCapacity(glyphs.count)
        for glyph in glyphs {
            guard let row = predictionCache[glyph] ?? fresh[glyph] else {
                throw InkNativeError("prediction cache lost a glyph")
            }
            results.append(row)
        }

        for glyph in glyphs {
            guard let row = predictionCache[glyph] ?? fresh[glyph] else { continue }
            if let index = predictionOrder.firstIndex(of: glyph) {
                predictionOrder.remove(at: index)
            }
            predictionCache[glyph] = row
            predictionOrder.append(glyph)
            while predictionOrder.count > predictionCacheSize {
                let oldest = predictionOrder.removeFirst()
                predictionCache.removeValue(forKey: oldest)
            }
        }
        return results
    }

    private static func escapeLockKeyPart(_ value: String) -> String {
        value
            .replacingOccurrences(of: "%", with: "%25")
            .replacingOccurrences(of: ":", with: "%3A")
    }

    private static func lockKeyComponent(_ characterID: String) -> String {
        if characterID.hasPrefix("c:") {
            return "c:" + escapeLockKeyPart(String(characterID.dropFirst(2)))
        }
        return "x:" + escapeLockKeyPart(characterID)
    }

    static func lockKey(documentID: String, clusterID: String) -> String {
        let component = lockKeyComponent(clusterID)
        if documentID.isEmpty {
            return component
        }
        return "\(escapeLockKeyPart(documentID)):\(component)"
    }

    private static func assembleText(
        lines: [InkLineCluster],
        results: [InkLine]
    ) -> String {
        var rendered: [String] = []
        for (line, lineResult) in zip(lines, results) {
            var parts = ""
            for (cluster, character) in zip(line.characters, lineResult.characters) {
                if cluster.spaceBefore && !parts.isEmpty {
                    parts.append(" ")
                }
                parts.append(character.char)
            }
            rendered.append(parts)
        }
        return rendered.joined(separator: "\n")
    }

    private static func round6(_ value: Double) -> Double {
        guard value.isFinite else { return 0 }
        let clamped = min(1.0, max(0.0, value))
        return (clamped * 1_000_000.0).rounded() / 1_000_000.0
    }

    private static func round2(_ value: Double) -> Double {
        guard value.isFinite else { return 0 }
        return (value * 100.0).rounded() / 100.0
    }
}
