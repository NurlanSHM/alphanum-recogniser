import Foundation
import Ink2TextCore
import Observation

/// Most-recently opened or saved local `.ink2text` drawings, newest first.
/// Paths are stored only in this Mac's UserDefaults and never leave the app.
@MainActor
@Observable
public final class RecentDrawingStore {
    public static let defaultsKey = "Ink2Text.recentDocumentPaths"
    public nonisolated static let defaultMaxCount = 10

    public private(set) var urls: [URL]

    private let defaults: UserDefaults
    private let maxCount: Int

    public init(
        defaults: UserDefaults = .standard,
        maxCount: Int = RecentDrawingStore.defaultMaxCount
    ) {
        self.defaults = defaults
        self.maxCount = max(1, maxCount)

        let stored = defaults.stringArray(forKey: Self.defaultsKey) ?? []
        var seen = Set<String>()
        var loaded: [URL] = []
        for path in stored where path.hasPrefix("/") {
            let url = URL(fileURLWithPath: path).standardizedFileURL
            guard url.pathExtension.lowercased() == InkDocumentFile.fileExtension,
                  seen.insert(url.path).inserted else {
                continue
            }
            loaded.append(url)
            if loaded.count == self.maxCount { break }
        }
        self.urls = loaded
    }

    /// Put a local drawing at the front, dropping any older entry for the same
    /// path and trimming entries beyond the cap.
    public func record(_ url: URL) {
        let normalized = url.standardizedFileURL
        guard normalized.isFileURL,
              normalized.pathExtension.lowercased() == InkDocumentFile.fileExtension else {
            return
        }
        urls.removeAll { $0.path == normalized.path }
        urls.insert(normalized, at: 0)
        if urls.count > maxCount {
            urls.removeLast(urls.count - maxCount)
        }
        persist()
    }

    /// Remove an entry, such as a drawing whose local file no longer exists.
    public func remove(_ url: URL) {
        let normalized = url.standardizedFileURL
        let count = urls.count
        urls.removeAll { $0.path == normalized.path }
        if urls.count != count {
            persist()
        }
    }

    /// Forget every recent drawing on this Mac.
    public func clear() {
        guard !urls.isEmpty || defaults.stringArray(forKey: Self.defaultsKey) != nil else {
            return
        }
        urls = []
        defaults.removeObject(forKey: Self.defaultsKey)
    }

    private func persist() {
        defaults.set(urls.map(\.path), forKey: Self.defaultsKey)
    }
}
