import Foundation

/// The 95 printable ASCII classes used by InkNet.
///
/// The classifier predicts the full 0x20...0x7E range, but space is inserted
/// from stroke geometry and is filtered out of decoded candidates.
public enum InkASCII {
    public static let printable: [String] = (0x20...0x7E).map {
        String(UnicodeScalar($0)!)
    }

    public static let predictable: Set<String> = Set(printable.dropFirst())

    public static func isPredictable(_ char: String) -> Bool {
        let scalars = char.unicodeScalars
        guard scalars.count == 1, let scalar = scalars.first else {
            return false
        }
        return (0x21...0x7E).contains(scalar.value)
    }

    public static func isDigit(_ char: Character) -> Bool {
        char.isASCII && char.isNumber
    }

    /// Return the opposite-case ASCII letter, or nil for non-letters.
    public static func swapCase(_ char: String) -> String? {
        let scalars = char.unicodeScalars
        guard scalars.count == 1, let scalar = scalars.first else {
            return nil
        }
        switch scalar.value {
        case 65...90:
            return String(UnicodeScalar(scalar.value + 32)!)
        case 97...122:
            return String(UnicodeScalar(scalar.value - 32)!)
        default:
            return nil
        }
    }
}
