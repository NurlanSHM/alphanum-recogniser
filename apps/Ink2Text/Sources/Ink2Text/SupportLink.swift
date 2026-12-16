import Foundation

/// Donation link, mirroring `ink2text/support.py`.
///
/// The app never asks for money and never handles payment. When a donation
/// page exists, set `INK2TEXT_SUPPORT_URL` in the environment (or replace the
/// constant) and the quiet Support button appears in Settings.
enum SupportLink {
    static let configuredURL: URL? = {
        if let raw = ProcessInfo.processInfo.environment["INK2TEXT_SUPPORT_URL"],
           let url = URL(string: raw),
           url.scheme == "https" {
            return url
        }
        return nil
    }()

    static var isAvailable: Bool { configuredURL != nil }
}
