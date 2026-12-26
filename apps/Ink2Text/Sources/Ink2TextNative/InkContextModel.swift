import Foundation

/// Soft word/trigram context used to separate look-alike characters.
///
/// This mirrors `ContextModel` in `ink2text/recognition/decode.py`. Model
/// probabilities remain the primary signal; context is only a tie-breaker.
/// Case is a soft prior: lowercase is favoured because the recogniser's
/// training set is uppercase-heavy, but token-initial capitals at the start of
/// a line and confident all-caps/titlecase words remain accepted.
public struct InkContextModel: Sendable {
    public private(set) var words: Set<String>
    public var trigrams: [String: Double]
    public var unknownTrigram: Double
    public var wordBonus: Double
    public var classPenalty: Double
    public var casePenalty: Double
    public var prefixBonus: Double
    public var prefixScaled: Bool
    public var uppercasePenalty: Double
    public var initialUppercasePenalty: Double
    public var midSentenceInitialUppercasePenalty: Double
    public var mixedCasePenalty: Double
    public var standaloneI: Bool
    public var standaloneIBonus: Double

    private let sortedWords: [String]

    private static let trigramWeight = 0.25
    private static let punctuation = CharacterSet(
        charactersIn: ".,;:!?\"'()[]{}"
    )
    private static let sentenceMarks: Set<Character> = [".", "!", "?"]
    private static let sentenceTrailers: Set<Character> = [
        "\"", "'", "(", ")", "[", "]", "{", "}", " ", "\t",
    ]

    public init(
        words: Set<String> = [],
        trigrams: [String: Double] = [:],
        unknownTrigram: Double = 0,
        wordBonus: Double = 8.0,
        classPenalty: Double = 1.0,
        casePenalty: Double = 1.0,
        prefixBonus: Double = 3.0,
        prefixScaled: Bool = true,
        uppercasePenalty: Double = 1.5,
        initialUppercasePenalty: Double = 0.75,
        midSentenceInitialUppercasePenalty: Double = 1.5,
        mixedCasePenalty: Double = 2.0,
        standaloneI: Bool = true,
        standaloneIBonus: Double = 1.0
    ) {
        let normalizedWords = Set(
            words
                .map { $0.trimmingCharacters(in: .whitespaces).lowercased() }
                .filter { !$0.isEmpty }
        )
        self.words = normalizedWords
        self.sortedWords = normalizedWords.sorted()
        self.unknownTrigram = unknownTrigram
        self.wordBonus = wordBonus
        self.classPenalty = classPenalty
        self.casePenalty = casePenalty
        self.prefixBonus = prefixBonus
        self.prefixScaled = prefixScaled
        self.uppercasePenalty = uppercasePenalty
        self.initialUppercasePenalty = initialUppercasePenalty
        self.midSentenceInitialUppercasePenalty = midSentenceInitialUppercasePenalty
        self.mixedCasePenalty = mixedCasePenalty
        self.standaloneI = standaloneI
        self.standaloneIBonus = standaloneIBonus
        if !trigrams.isEmpty {
            var normalized: [String: Double] = [:]
            for (key, value) in trigrams {
                normalized[key.lowercased()] = value
            }
            self.trigrams = normalized
        } else if !normalizedWords.isEmpty {
            self.trigrams = Self.deriveTrigrams(normalizedWords)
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
        bundled
    }

    /// Parsing and sorting the bundled list is sizeable; share one immutable
    /// value across engine and self-check instances.
    private static let bundled: InkContextModel = {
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
    }()

    public func scoreSequence(
        _ chars: [String],
        spacesBefore: [Bool]? = nil
    ) -> Double {
        guard !chars.isEmpty else { return 0 }
        var spaces = spacesBefore ?? Array(repeating: false, count: chars.count)
        if spaces.count < chars.count {
            spaces += Array(repeating: false, count: chars.count - spaces.count)
        }

        var score = 0.0
        var start = 0
        var sentenceStart = true
        for index in 1..<chars.count where spaces[index] {
            let token = chars[start..<index]
            score += tokenScore(token, sentenceStart: sentenceStart)
            if token.joined().contains(where: \.isLetter) {
                sentenceStart = endsSentence(token)
            } else if endsSentence(token) {
                sentenceStart = true
            }
            start = index
        }
        score += tokenScore(chars[start...], sentenceStart: sentenceStart)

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

    private func tokenScore(
        _ token: ArraySlice<String>,
        sentenceStart: Bool
    ) -> Double {
        let run = token.joined()
        let characters = Array(run)
        let letters = characters.filter(\.isLetter)
        guard !letters.isEmpty else { return 0 }

        var score = 0.0
        let alphaIndices = characters.indices.filter { characters[$0].isLetter }
        let single = letters.count == 1
        let initialPenalty = sentenceStart
            ? initialUppercasePenalty
            : midSentenceInitialUppercasePenalty
        for (index, character) in characters.enumerated() {
            guard character.isLetter, character.isUppercase else { continue }
            if single && character == "I" && standaloneI {
                continue
            }
            if index == alphaIndices[0] {
                score -= initialPenalty
            } else {
                score -= uppercasePenalty
            }
        }

        if standaloneI && standaloneIBonus != 0 && single && letters[0] == "I" {
            score += standaloneIBonus
        }

        let stripped = run.trimmingCharacters(in: Self.punctuation)
        let letterBase = stripped.replacingOccurrences(of: "'", with: "")
        if stripped.count >= 2, !letterBase.isEmpty, letterBase.allSatisfy(\.isLetter) {
            let lower = stripped.lowercased()
            if words.contains(lower) {
                score += wordBonus
            } else if prefixBonus != 0 && isPrefix(lower) {
                if prefixScaled {
                    score += min(wordBonus, prefixBonus * Double(lower.count - 1))
                } else {
                    score += prefixBonus
                }
            }
        }

        if mixedCasePenalty != 0,
           stripped.count >= 2,
           stripped.allSatisfy(\.isLetter),
           stripped.contains(where: \.isLowercase),
           stripped.contains(where: \.isUppercase),
           !isTitlecase(stripped) {
            score -= mixedCasePenalty
        }

        return score
    }

    private func isPrefix(_ token: String) -> Bool {
        guard !sortedWords.isEmpty else { return false }
        var low = 0
        var high = sortedWords.count
        while low < high {
            let middle = (low + high) / 2
            if sortedWords[middle] < token {
                low = middle + 1
            } else {
                high = middle
            }
        }
        return low < sortedWords.count && sortedWords[low].hasPrefix(token)
    }

    private func isTitlecase(_ text: String) -> Bool {
        var seenLetter = false
        var atStart = true
        for character in text where character.isLetter {
            if atStart {
                guard character.isUppercase else { return false }
                atStart = false
                seenLetter = true
            } else if !character.isLowercase {
                return false
            }
        }
        return seenLetter
    }

    private func endsSentence(_ token: ArraySlice<String>) -> Bool {
        var run = token.joined()
        while let last = run.last, Self.sentenceTrailers.contains(last) {
            _ = run.removeLast()
        }
        guard let last = run.last else { return false }
        return Self.sentenceMarks.contains(last)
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
