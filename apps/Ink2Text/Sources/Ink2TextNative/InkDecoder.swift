import Foundation
import Ink2TextCore

/// Candidate normalisation and beam-search decoding.
public enum InkCandidateDecoder {
    public static func normalize(
        _ raw: [InkCandidate],
        topK: Int
    ) -> [InkCandidate] {
        var best: [String: Double] = [:]
        var order: [String] = []
        for candidate in raw {
            guard InkASCII.isPredictable(candidate.char) else { continue }
            let confidence = candidate.confidence
            guard confidence.isFinite, confidence > 0 else { continue }
            let value = min(1.0, confidence)
            if best[candidate.char] == nil {
                order.append(candidate.char)
            }
            if value > best[candidate.char, default: -1] {
                best[candidate.char] = value
            }
        }

        let limit = max(1, topK)
        // Python's stable sort preserves first-seen order for equal
        // confidences; rank explicitly by that insertion index.
        let ranked = order.enumerated().compactMap { index, char -> (InkCandidate, Int)? in
            guard let confidence = best[char] else { return nil }
            return (InkCandidate(char: char, confidence: confidence), index)
        }
        return ranked
            .sorted {
                if $0.0.confidence == $1.0.confidence { return $0.1 < $1.1 }
                return $0.0.confidence > $1.0.confidence
            }
            .prefix(limit)
            .map(\.0)
    }

    private static func rankRaw(
        _ raw: [InkCandidate]
    ) -> (best: [String: Double], rank: [String: Int]) {
        var best: [String: Double] = [:]
        var firstSeen: [String: Int] = [:]
        var seenRaw = Set<String>()
        for candidate in raw {
            guard InkASCII.isPredictable(candidate.char) else { continue }
            let confidence = candidate.confidence
            guard confidence.isFinite, confidence > 0 else { continue }
            let value = min(1.0, confidence)
            if seenRaw.insert(candidate.char).inserted {
                firstSeen[candidate.char] = firstSeen.count
                best[candidate.char] = value
            } else if value > (best[candidate.char] ?? -1) {
                best[candidate.char] = value
            }
        }
        guard !best.isEmpty else { return ([:], [:]) }

        // Match Python's stable descending sort over first-seen character
        // insertion order, then use that sorted position for tie-breaks.
        let ranked = best.keys.sorted {
            if best[$0] == best[$1] {
                return (firstSeen[$0] ?? 0) < (firstSeen[$1] ?? 0)
            }
            return (best[$0] ?? 0) > (best[$1] ?? 0)
        }
        var rank: [String: Int] = [:]
        for (index, char) in ranked.enumerated() {
            rank[char] = index
        }
        return (best, rank)
    }

    /// Keep top-k candidates and append model-supported swapcase alternatives.
    ///
    /// Mirrors `preserve_case_alternatives` in `decode.py`: the top-k entries
    /// keep their order and probabilities, while the swapcase twin of each
    /// alphabetic top-k candidate is appended with its real raw confidence
    /// when the classifier predicted it outside the top-k cutoff.
    public static func preserveCaseAlternatives(
        _ candidates: [InkCandidate],
        raw: [InkCandidate],
        topK: Int
    ) -> [InkCandidate] {
        preserveAlternatives(
            candidates,
            raw: raw,
            topK: topK,
            includeConfusables: false
        )
    }

    /// Keep top-k candidates and append raw-supported look-alike partners.
    ///
    /// Mirrors `preserve_lookalike_alternatives` in `decode.py`: extends case
    /// rescue with `InkASCII.confusionPartners` (O/0, 1/l/I/|, Z/2, S/5, ...).
    /// Existing top-k entries keep their order and probabilities; rescued
    /// partners use their actual raw confidence and are never fabricated.
    public static func preserveLookalikeAlternatives(
        _ candidates: [InkCandidate],
        raw: [InkCandidate],
        topK: Int
    ) -> [InkCandidate] {
        preserveAlternatives(
            candidates,
            raw: raw,
            topK: topK,
            includeConfusables: true
        )
    }

    private static func preserveAlternatives(
        _ candidates: [InkCandidate],
        raw: [InkCandidate],
        topK: Int,
        includeConfusables: Bool
    ) -> [InkCandidate] {
        let base = Array(candidates.prefix(max(1, topK)))
        guard !base.isEmpty, !raw.isEmpty else { return base }

        let rankedRaw = rankRaw(raw)
        let best = rankedRaw.best
        guard !best.isEmpty else { return base }
        let rank = rankedRaw.rank
        let fallbackRank = rank.count

        var seen = Set(base.map(\.char))
        var rescued: [(candidate: InkCandidate, rank: Int)] = []
        for candidate in base {
            var partners = Set<String>()
            if let pair = InkASCII.swapCase(candidate.char) {
                partners.insert(pair)
            }
            if includeConfusables {
                partners.formUnion(
                    InkASCII.confusionPartners[candidate.char] ?? []
                )
            }
            for partner in partners {
                guard !seen.contains(partner),
                      let probability = best[partner] else { continue }
                seen.insert(partner)
                rescued.append(
                    (
                        InkCandidate(char: partner, confidence: probability),
                        rank[partner] ?? fallbackRank
                    )
                )
            }
        }
        rescued.sort {
            if $0.candidate.confidence == $1.candidate.confidence {
                return $0.rank < $1.rank
            }
            return $0.candidate.confidence > $1.candidate.confidence
        }
        return base + rescued.map(\.candidate)
    }

    /// Append raw-supported target characters omitted by top-k truncation.
    ///
    /// Mirrors `rescue_candidates` in `decode.py`: punctuation shape cues can
    /// identify a likely period, comma, apostrophe, or double quote even when
    /// the max-fitted crop ranks that class below top-k. Only characters the
    /// raw model actually predicts are appended, with their real confidence.
    public static func rescueCandidates(
        _ candidates: [InkCandidate],
        raw: [InkCandidate],
        chars: [String],
        topK: Int
    ) -> [InkCandidate] {
        let base = Array(candidates.prefix(max(1, topK)))
        guard !base.isEmpty, !chars.isEmpty, !raw.isEmpty else { return base }

        let rankedRaw = rankRaw(raw)
        let best = rankedRaw.best
        guard !best.isEmpty else { return base }
        let rank = rankedRaw.rank
        let fallbackRank = rank.count

        var seen = Set(base.map(\.char))
        var seenRequested = Set<String>()
        var rescued: [(candidate: InkCandidate, rank: Int)] = []
        for char in chars where seenRequested.insert(char).inserted {
            guard !seen.contains(char), let probability = best[char] else {
                continue
            }
            seen.insert(char)
            rescued.append(
                (
                    InkCandidate(char: char, confidence: probability),
                    rank[char] ?? fallbackRank
                )
            )
        }
        rescued.sort {
            if $0.candidate.confidence == $1.candidate.confidence {
                return $0.rank < $1.rank
            }
            return $0.candidate.confidence > $1.candidate.confidence
        }
        return base + rescued.map(\.candidate)
    }

    public static func decode(
        _ candidates: [[InkCandidate]],
        locked: [Int: String] = [:],
        context: InkContextModel? = nil,
        spacesBefore: [Bool]? = nil,
        beamWidth: Int = 8,
        geometry: [[String: Double]]? = nil
    ) -> [String] {
        guard !candidates.isEmpty else { return [] }
        let spaces = spacesBefore ?? Array(repeating: false, count: candidates.count)

        struct Beam {
            var chars: [String]
            var logProbability: Double
            var score: Double
        }

        var beams = [Beam(chars: [], logProbability: 0, score: 0)]

        for (index, options) in candidates.enumerated() {
            let chosen: [InkCandidate]
            if let lockedChar = locked[index] {
                chosen = [InkCandidate(char: lockedChar, confidence: 1.0)]
            } else {
                chosen = options
            }
            let effective = chosen.isEmpty
                ? [InkCandidate(char: "?", confidence: 1e-9)]
                : chosen

            var expanded: [(beam: Beam, order: Int)] = []
            expanded.reserveCapacity(beams.count * effective.count)
            var order = 0
            for beam in beams {
                for candidate in effective {
                    var chars = beam.chars
                    chars.append(candidate.char)
                    let logProbability = beam.logProbability
                        + log(max(candidate.confidence, 1e-9))
                    var score = logProbability
                    if let context {
                        let prefix = Array(spaces.prefix(index + 1))
                        score += context.scoreSequence(chars, spacesBefore: prefix)
                    }
                    if let geometry {
                        for (position, chosenChar) in chars.enumerated() {
                            guard position < geometry.count else { break }
                            if let adjustment = geometry[position][chosenChar] {
                                score += adjustment
                            }
                        }
                    }
                    expanded.append(
                        (
                            Beam(
                                chars: chars,
                                logProbability: logProbability,
                                score: score
                            ),
                            order
                        )
                    )
                    order += 1
                }
            }

            expanded.sort {
                if $0.beam.score == $1.beam.score {
                    return $0.order < $1.order
                }
                return $0.beam.score > $1.beam.score
            }
            beams = expanded.prefix(max(1, beamWidth)).map(\.beam)
        }

        var best = beams[0]
        for beam in beams.dropFirst() where beam.score > best.score {
            best = beam
        }
        return best.chars
    }
}

/// Freezes characters once they are confident and stable across passes.
public struct InkLockStore: Sendable {
    public struct Snapshot: Equatable, Sendable {
        public var char: String
        public var locked: Bool
        public var hits: Int
        public var manual: Bool
    }

    public var threshold: Double
    public var stableFrames: Int
    private var state: [String: LockState] = [:]

    private struct LockState {
        var char = ""
        var hits = 0
        var locked = false
        var manual = false
    }

    public init(threshold: Double = 0.95, stableFrames: Int = 2) {
        self.threshold = min(max(threshold, 0), 1)
        self.stableFrames = max(1, stableFrames)
    }

    public func lockedChar(_ characterID: String) -> String? {
        guard let state = state[characterID], state.locked else { return nil }
        return state.char
    }

    public func isLocked(_ characterID: String) -> Bool {
        lockedChar(characterID) != nil
    }

    public mutating func forceLock(_ characterID: String, _ char: String) throws {
        guard !characterID.isEmpty else {
            throw InkNativeError("character id must not be empty")
        }
        guard InkASCII.isPredictable(char) else {
            throw InkNativeError("char must be a single printable, non-space character")
        }
        state[characterID] = LockState(char: char, hits: 1, locked: true, manual: true)
    }

    public mutating func observe(
        _ characterID: String,
        _ char: String,
        confidence: Double,
        evidenceChar: String? = nil,
        evidenceConfidence: Double? = nil,
        threshold: Double? = nil,
        stableFrames: Int? = nil
    ) -> (char: String, locked: Bool, stale: Bool) {
        let thresholdValue = threshold ?? self.threshold
        let stableValue = max(1, stableFrames ?? self.stableFrames)
        var current = state[characterID] ?? LockState()

        if current.locked {
            if current.manual {
                return (current.char, true, false)
            }
            var stale = confidence < thresholdValue
            if let evidenceChar, evidenceChar != current.char {
                stale = true
            }
            if let evidenceConfidence, evidenceConfidence < thresholdValue {
                stale = true
            }
            return (current.char, true, stale)
        }

        if char.isEmpty {
            current.hits = 0
            state[characterID] = current
            return ("", false, false)
        }

        if char == current.char {
            current.hits += 1
        } else {
            current.char = char
            current.hits = 1
        }

        if confidence >= thresholdValue && current.hits >= stableValue {
            current.locked = true
        }

        state[characterID] = current
        return (current.char, current.locked, false)
    }

    public mutating func release(_ characterID: String) {
        state.removeValue(forKey: characterID)
    }

    public mutating func clear() {
        state.removeAll()
    }

    public func snapshot() -> [String: Snapshot] {
        state.mapValues {
            Snapshot(char: $0.char, locked: $0.locked, hits: $0.hits, manual: $0.manual)
        }
    }
}
