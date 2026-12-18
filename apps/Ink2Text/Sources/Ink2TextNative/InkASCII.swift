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
        guard char.count == 1, let scalar = char.unicodeScalars.first else {
            return false
        }
        return (0x21...0x7E).contains(scalar.value)
    }

    public static func isDigit(_ char: Character) -> Bool {
        char.isASCII && char.isNumber
    }
}
