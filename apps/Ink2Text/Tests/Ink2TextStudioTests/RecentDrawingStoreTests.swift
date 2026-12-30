import XCTest
@testable import Ink2TextStudio

@MainActor
final class RecentDrawingStoreTests: XCTestCase {
    private func isolatedDefaults() -> (UserDefaults, String) {
        let suite = "RecentDrawingStoreTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return (defaults, suite)
    }

    private func drawingURL(_ name: String) -> URL {
        URL(fileURLWithPath: "/tmp/ink2text-tests/\(name).ink2text")
    }

    func testRecordMovesExistingPathToFrontAndPersists() {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let first = drawingURL("first")
        let second = drawingURL("second")
        let store = RecentDrawingStore(defaults: defaults)
        XCTAssertTrue(store.urls.isEmpty)

        store.record(first)
        store.record(second)
        XCTAssertEqual(store.urls, [second, first])
        XCTAssertEqual(
            defaults.stringArray(forKey: RecentDrawingStore.defaultsKey),
            [second.path, first.path]
        )

        store.record(first)
        XCTAssertEqual(store.urls, [first, second])

        let reloaded = RecentDrawingStore(defaults: defaults)
        XCTAssertEqual(reloaded.urls, [first, second])
    }

    func testRecordCapsEntriesAndIgnoresNonDrawings() {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let store = RecentDrawingStore(defaults: defaults, maxCount: 2)
        store.record(drawingURL("one"))
        store.record(drawingURL("two"))
        store.record(drawingURL("three"))
        XCTAssertEqual(
            store.urls,
            [drawingURL("three"), drawingURL("two")]
        )

        store.record(URL(fileURLWithPath: "/tmp/ink2text-tests/notes.txt"))
        store.record(URL(string: "https://example.com/drawing.ink2text")!)
        XCTAssertEqual(
            store.urls,
            [drawingURL("three"), drawingURL("two")]
        )
    }

    func testLoadFiltersInvalidStoredEntriesAndCapsTheList() {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        defaults.set(
            [
                "/tmp/ink2text-tests/first.ink2text",
                "relative/drawing.ink2text",
                "/tmp/ink2text-tests/notes.txt",
                "/tmp/ink2text-tests/../ink2text-tests/first.ink2text",
                "/tmp/ink2text-tests/second.INK2TEXT",
                "/tmp/ink2text-tests/third.ink2text",
            ],
            forKey: RecentDrawingStore.defaultsKey
        )

        let store = RecentDrawingStore(defaults: defaults, maxCount: 2)
        XCTAssertEqual(
            store.urls,
            [
                URL(fileURLWithPath: "/tmp/ink2text-tests/first.ink2text"),
                URL(fileURLWithPath: "/tmp/ink2text-tests/second.INK2TEXT"),
            ]
        )
    }

    func testNonPositiveLimitClampsToOneAndRecordStandardizesPaths() {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let store = RecentDrawingStore(defaults: defaults, maxCount: 0)
        store.record(
            URL(fileURLWithPath: "/tmp/ink2text-tests/folder/../first.ink2text")
        )
        let normalized = URL(fileURLWithPath: "/tmp/ink2text-tests/first.ink2text")
        XCTAssertEqual(store.urls, [normalized])
        XCTAssertEqual(
            defaults.stringArray(forKey: RecentDrawingStore.defaultsKey),
            [normalized.path]
        )

        let second = drawingURL("second")
        store.record(second)
        XCTAssertEqual(store.urls, [second])
        XCTAssertEqual(
            defaults.stringArray(forKey: RecentDrawingStore.defaultsKey),
            [second.path]
        )
    }

    func testRemoveAndClearUpdateTheStore() {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let first = drawingURL("first")
        let second = drawingURL("second")
        let store = RecentDrawingStore(defaults: defaults)
        store.record(first)
        store.record(second)

        store.remove(first)
        XCTAssertEqual(store.urls, [second])
        XCTAssertEqual(
            defaults.stringArray(forKey: RecentDrawingStore.defaultsKey),
            [second.path]
        )

        store.remove(drawingURL("missing"))
        XCTAssertEqual(store.urls, [second])

        store.clear()
        XCTAssertTrue(store.urls.isEmpty)
        XCTAssertNil(defaults.stringArray(forKey: RecentDrawingStore.defaultsKey))
        XCTAssertTrue(RecentDrawingStore(defaults: defaults).urls.isEmpty)
    }
}
