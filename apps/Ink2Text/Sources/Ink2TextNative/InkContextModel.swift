import Foundation

/// Soft word/trigram context used to separate look-alike characters.
///
/// This mirrors `ContextModel` in `ink2text/recognition/decode.py`. Model
/// probabilities remain the primary signal; context is only a tie-breaker.
public struct InkContextModel: Sendable {
    public var words: Set<String>
    public var trigrams: [String: Double]
    public var unknownTrigram: Double
    public var wordBonus: Double
    public var classPenalty: Double
    public var casePenalty: Double

    private static let trigramWeight = 0.25
    private static let punctuation = CharacterSet(
        charactersIn: ".,;:!?\"'()[]{}"
    )

    public init(
        words: Set<String> = [],
        trigrams: [String: Double] = [:],
        unknownTrigram: Double = 0,
        wordBonus: Double = 2.0,
        classPenalty: Double = 0.5,
        casePenalty: Double = 0.25
    ) {
        self.words = words
        self.unknownTrigram = unknownTrigram
        self.wordBonus = wordBonus
        self.classPenalty = classPenalty
        self.casePenalty = casePenalty
        if !trigrams.isEmpty {
            var normalized: [String: Double] = [:]
            for (key, value) in trigrams {
                normalized[key.lowercased()] = value
            }
            self.trigrams = normalized
        } else if !words.isEmpty {
            self.trigrams = Self.deriveTrigrams(words)
        } else {
            self.trigrams = [:]
        }
    }

    public static func load(wordsURL: URL) -> InkContextModel {
        guard let text = try? String(contentsOf: wordsURL, encoding: .utf8) else {
            return InkContextModel()
        }
        var words = Set<String>()
        for line in text.split(whereSeparator: \.isNewline) {
            let word = line.trimmingCharacters(in: .whitespaces).lowercased()
            if !word.isEmpty && !word.hasPrefix("#") {
                words.insert(word)
            }
        }
        return InkContextModel(words: words)
    }

    public static func loadBundled() -> InkContextModel {
        let url = Bundle.module.url(forResource: "words", withExtension: "txt")
            ?? Bundle.module.url(
                forResource: "words",
                withExtension: "txt",
                subdirectory: "Resources"
            )
        guard let url else {
            return InkContextModel()
        }
        return load(wordsURL: url)
    }

    public func scoreSequence(
        _ chars: [String],
        spacesBefore: [Bool]? = nil
    ) -> Double {
        guard !chars.isEmpty else { return 0 }
        let spaces = spacesBefore ?? Array(repeating: false, count: chars.count)
        var score = 0.0

        var run: [String] = []
        for (index, char) in chars.enumerated() {
            if index > 0 && spaces[index] {
                score += wordScore(run.joined())
                run.removeAll(keepingCapacity: true)
            }
            run.append(char)
        }
        score += wordScore(run.joined())

        var tokenStart = 0
        for index in 1..<chars.count {
            if spaces[index] {
                tokenStart = index
                continue
            }
            let previous = chars[index - 1]
            let char = chars[index]
            guard let previousCharacter = previous.first, let character = char.first else {
                continue
            }
            if InkASCII.isDigit(previousCharacter) && character.isLetter {
                score -= classPenalty
            } else if previousCharacter.isLetter && InkASCII.isDigit(character) {
                score -= classPenalty
            } else if previousCharacter.isLowercase && character.isUppercase {
                score -= casePenalty
            } else if previousCharacter.isUppercase
                && character.isLowercase
                && index > tokenStart + 1 {
                score -= casePenalty
            }
        }

        if !trigrams.isEmpty && chars.count >= 3 {
            for index in 2..<chars.count {
                if spaces[index] || spaces[index - 1] { continue }
                let key = chars[(index - 2)...index].joined().lowercased()
                score += trigrams[key] ?? unknownTrigram
            }
        }

        return score
    }

    private func wordScore(_ run: String) -> Double {
        guard !words.isEmpty, run.count >= 2 else { return 0 }
        let stripped = run.trimmingCharacters(in: Self.punctuation)
        guard !stripped.isEmpty else { return 0 }
        let lettersOnly = stripped.replacingOccurrences(of: "'", with: "")
        guard !lettersOnly.isEmpty, lettersOnly.allSatisfy(\.isLetter) else {
            return 0
        }
        return words.contains(stripped.lowercased()) ? wordBonus : 0
    }

    private static func deriveTrigrams(_ words: Set<String>) -> [String: Double] {
        var counts: [String: Int] = [:]
        for word in words {
            let characters = Array(word.lowercased())
            guard characters.count >= 3 else { continue }
            for index in 0..<(characters.count - 2) {
                let key = String(characters[index...index + 2])
                counts[key, default: 0] += 1
            }
        }
        return counts.mapValues { count in
            let value = log1p(Double(count)) * trigramWeight
            return (value * 1_000_000).rounded() / 1_000_000
        }
    }
}
