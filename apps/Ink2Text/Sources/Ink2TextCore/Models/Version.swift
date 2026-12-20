import Foundation

/// Version constants shared by the app and the tests.
///
/// These mirror `ink2text/version.py`. The app prefers the values reported by
/// the running Python bridge and only falls back to these defaults when the
/// bridge is offline.
public enum Ink2TextVersion {
    public static let semantic = "0.28.1"
    public static let displayName = "Ink2Text - Beta 0.28.1"
    public static let protocolVersion = 1
}
