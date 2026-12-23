import Foundation
import Ink2TextCore

/// Maps edits typed into the live text panel onto recognised character ids.
///
/// Replacing recognised non-space characters in place preserves the assembled
/// text structure (line breaks and inferred spaces), so those edits are
/// applied as explicit manual locks. Insertions, deletions, or changes to
/// spaces, line breaks, or non-ASCII characters cannot be attached to a
/// recognised character and remain free-form whole-text overrides.
enum CharacterTextEdit {
    enum Outcome: Equatable {
        case unchanged
        case locks([String: String])
        case freeForm
    }

    /// One slot per character in `recognition.text`: the recognised character
    /// id, or `nil` for an inferred space or line break.
    static func slots(for recognition: InkRecognition) -> [String?]? {
        let textCharacters = Array(recognition.text)
        var slots: [String?] = []
        slots.reserveCapacity(textCharacters.count)
        var index = 0
        var seenIDs = Set<String>()

        for (lineIndex, line) in recognition.lines.enumerated() {
            var hasEmittedCharacter = false
            for character in line.characters {
                guard !character.id.isEmpty,
                      seenIDs.insert(character.id).inserted else {
                    return nil
                }
                if index < textCharacters.count, textCharacters[index] == " " {
                    guard hasEmittedCharacter else { return nil }
                    slots.append(nil)
                    index += 1
                }
                guard index < textCharacters.count else { return nil }
                let char = textCharacters[index]
                guard char != " ",
                      char != "\n",
                      String(char) == character.char else {
                    return nil
                }
                slots.append(character.id)
                index += 1
                hasEmittedCharacter = true
            }
            if lineIndex < recognition.lines.count - 1 {
                guard index < textCharacters.count, textCharacters[index] == "\n" else {
                    return nil
                }
                slots.append(nil)
                index += 1
            }
        }

        guard index == textCharacters.count else { return nil }
        return slots
    }

    /// Classify a text-panel edit against the current recognition.
    static func outcome(
        from oldText: String,
        to newText: String,
        recognition: InkRecognition?
    ) -> Outcome {
        guard newText != oldText else { return .unchanged }
        guard let recognition,
              let slots = slots(for: recognition) else {
            return .freeForm
        }

        let oldCharacters = Array(oldText)
        let newCharacters = Array(newText)
        guard oldCharacters.count == slots.count,
              newCharacters.count == slots.count else {
            return .freeForm
        }

        var locks: [String: String] = [:]
        for index in oldCharacters.indices {
            let oldChar = oldCharacters[index]
            let newChar = newCharacters[index]
            guard let characterID = slots[index] else {
                guard newChar == oldChar else { return .freeForm }
                continue
            }
            guard newChar != oldChar else { continue }
            guard isLockable(newChar) else { return .freeForm }
            locks[characterID] = String(newChar)
        }

        return locks.isEmpty ? .unchanged : .locks(locks)
    }

    /// Overlay active manual locks on a recognition result's assembled text.
    ///
    /// Returns `nil` when the result's text and character slots cannot be
    /// aligned, letting callers fall back to the engine-provided text.
    static func applying(
        locks: [String: String],
        to recognition: InkRecognition
    ) -> String? {
        guard !locks.isEmpty else { return recognition.text }
        guard let slots = slots(for: recognition) else { return nil }

        var characters = Array(recognition.text)
        guard characters.count == slots.count else { return nil }

        var changed = false
        for (index, slot) in slots.enumerated() {
            guard let characterID = slot,
                  let replacement = locks[characterID],
                  replacement.count == 1,
                  let char = replacement.first,
                  isLockable(char) else {
                continue
            }
            if characters[index] != char {
                characters[index] = char
                changed = true
            }
        }
        return changed ? String(characters) : recognition.text
    }

    static func isLockable(_ char: Character) -> Bool {
        let scalars = char.unicodeScalars
        guard scalars.count == 1, let scalar = scalars.first else { return false }
        return (0x21...0x7E).contains(scalar.value)
    }
}
