import XCTest
import Ink2TextCore
import Ink2TextNative
@testable import Ink2TextStudio

private actor StubEngine: InkRecognitionEngine {
    private(set) var calls = 0
    private(set) var lockCalls = 0
    private(set) var unlockCalls = 0
    private(set) var lockDocuments: [String] = []
    private(set) var unlockDocuments: [String] = []
    private(set) var correctionCalls = 0
    private(set) var clearCorrectionCalls = 0
    private(set) var locks: [String: String] = [:]
    private(set) var learnedCorrections: [String: String] = [:]
    private(set) var events: [String] = []
    private(set) var lastOptions: InkRecognitionOptions?
    var result: InkRecognition
    var delay: Duration
    var results: [InkRecognition]
    var delays: [Duration]
    var ignoresCancellation: Bool
    var lockDelay: Duration
    var unlockDelay: Duration
    var correctionsDelay: Duration

    init(
        result: InkRecognition = StubEngine.sample,
        delay: Duration = .zero,
        results: [InkRecognition] = [],
        delays: [Duration] = [],
        ignoresCancellation: Bool = false,
        lockDelay: Duration = .zero,
        unlockDelay: Duration = .zero,
        correctionsDelay: Duration = .zero
    ) {
        self.result = result
        self.delay = delay
        self.results = results
        self.delays = delays
        self.ignoresCancellation = ignoresCancellation
        self.lockDelay = lockDelay
        self.unlockDelay = unlockDelay
        self.correctionsDelay = correctionsDelay
    }

    func setUnlockDelay(_ delay: Duration) {
        unlockDelay = delay
    }

    func health() async throws -> BridgeHealth {
        BridgeHealth(status: "ok", version: "0.40.0", protocolVersion: 1, modelLoaded: true)
    }

    func version() async throws -> BridgeVersionInfo {
        BridgeVersionInfo(display: "Ink2Text - Beta 0.40", version: "0.40.0", protocolVersion: 1)
    }

    func lockCharacter(
        documentID: String,
        characterID: String,
        char: String
    ) async throws {
        lockCalls += 1
        lockDocuments.append(documentID)
        if lockDelay > .zero {
            try await Task.sleep(for: lockDelay)
        }
        locks[characterID] = char
        learnedCorrections[characterID] = char
        events.append("lock:\(characterID)=\(char)")
    }

    func unlockCharacter(documentID: String, characterID: String) async throws {
        unlockCalls += 1
        unlockDocuments.append(documentID)
        if unlockDelay > .zero {
            try await Task.sleep(for: unlockDelay)
        }
        locks.removeValue(forKey: characterID)
        learnedCorrections.removeValue(forKey: characterID)
        events.append("unlock:\(characterID)")
    }

    func corrections() async throws -> CorrectionSummary {
        correctionCalls += 1
        if correctionsDelay > .zero {
            try await Task.sleep(for: correctionsDelay)
        }
        var counts: [String: Int] = [:]
        for char in learnedCorrections.values {
            counts[char, default: 0] += 1
        }
        let characters = counts
            .map { CorrectionCount(char: $0.key, count: $0.value) }
            .sorted {
                if $0.count != $1.count { return $0.count > $1.count }
                return $0.char < $1.char
            }
        return CorrectionSummary(count: learnedCorrections.count, characters: characters)
    }

    func clearCorrections() async throws {
        clearCorrectionCalls += 1
        learnedCorrections.removeAll()
    }

    func recognize(
        _ document: InkCanvasDocument,
        options: InkRecognitionOptions
    ) async throws -> InkRecognition {
        calls += 1
        events.append("recognize")
        lastOptions = options
        let index = calls - 1
        let selectedResult = results.isEmpty
            ? result
            : results[min(index, results.count - 1)]
        let selectedDelay = delays.isEmpty
            ? delay
            : delays[min(index, delays.count - 1)]
        if selectedDelay > .zero {
            if ignoresCancellation {
                await sleepIgnoringCancellation(selectedDelay)
            } else {
                try await Task.sleep(for: selectedDelay)
            }
        }
        return applyingLocks(to: selectedResult)
    }

    private func sleepIgnoringCancellation(_ duration: Duration) async {
        let components = duration.components
        let seconds = Double(components.seconds)
            + Double(components.attoseconds) / 1_000_000_000_000_000_000
        await withCheckedContinuation { continuation in
            DispatchQueue.global().asyncAfter(deadline: .now() + seconds) {
                continuation.resume()
            }
        }
    }

    private func applyingLocks(to recognition: InkRecognition) -> InkRecognition {
        guard !locks.isEmpty else { return recognition }
        var updated = recognition
        if let lockedText = CharacterTextEdit.applying(locks: locks, to: recognition) {
            updated.text = lockedText
        }
        for lineIndex in updated.lines.indices {
            for characterIndex in updated.lines[lineIndex].characters.indices {
                let id = updated.lines[lineIndex].characters[characterIndex].id
                if let char = locks[id] {
                    updated.lines[lineIndex].characters[characterIndex].char = char
                    updated.lines[lineIndex].characters[characterIndex].locked = true
                    updated.lines[lineIndex].characters[characterIndex].stale = false
                }
            }
        }
        return updated
    }

    static let sample = InkRecognition(
        text: "A",
        lines: [
            InkLine(
                bbox: InkBBox(x: 8, y: 10, width: 20, height: 40),
                characters: [
                    InkCharacter(
                        char: "A",
                        id: "c:1",
                        bbox: InkBBox(x: 8, y: 10, width: 20, height: 40),
                        candidates: [
                            InkCandidate(char: "A", confidence: 0.98),
                            InkCandidate(char: "4", confidence: 0.01),
                        ],
                        confidence: 0.98
                    )
                ]
            )
        ],
        latencyMS: 3.2
    )
}

private struct TestFailure: Error, LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

private final class TestRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var events: [String] = []

    func record(_ event: String) {
        lock.lock()
        events.append(event)
        lock.unlock()
    }

    var recorded: [String] {
        lock.lock()
        defer { lock.unlock() }
        return events
    }
}

private final class TestEngineSequence: @unchecked Sendable {
    private let lock = NSLock()
    private let engines: [StubEngine]
    private var index = 0

    init(_ engines: [StubEngine]) {
        self.engines = engines
    }

    func next() -> StubEngine {
        lock.lock()
        defer { lock.unlock() }
        let engine = engines[min(index, engines.count - 1)]
        index += 1
        return engine
    }
}

@MainActor
final class StudioModelTests: XCTestCase {
    private func isolatedDefaults() -> (UserDefaults, String) {
        let suite = "Ink2TextStudioTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return (defaults, suite)
    }

    private func stroke(_ x: Double = 10) -> [InkPoint] {
        [InkPoint(x: x, y: 10), InkPoint(x: x + 20, y: 50)]
    }

    private func structuredRecognition() -> InkRecognition {
        let box = InkBBox(x: 0, y: 0, width: 10, height: 10)
        func character(_ char: String, _ id: String) -> InkCharacter {
            InkCharacter(
                char: char,
                id: id,
                bbox: box,
                candidates: [InkCandidate(char: char, confidence: 0.9)],
                confidence: 0.9
            )
        }
        return InkRecognition(
            text: "A B\nCD",
            lines: [
                InkLine(
                    bbox: box,
                    characters: [character("A", "c:1"), character("B", "c:2")]
                ),
                InkLine(
                    bbox: box,
                    characters: [character("C", "c:3"), character("D", "c:4")]
                ),
            ],
            latencyMS: 2
        )
    }

    func testStrokesProduceUndoAndRedo() {
        let model = StudioModel()
        model.addStroke(points: stroke())
        model.addStroke(points: stroke(40))
        XCTAssertEqual(model.strokes.count, 2)

        model.undo()
        XCTAssertEqual(model.strokes.count, 1)
        XCTAssertTrue(model.canRedo)

        model.redo()
        XCTAssertEqual(model.strokes.count, 2)
    }

    func testClearCanvasKeepsHistory() {
        let model = StudioModel()
        model.addStroke(points: stroke())
        model.clearCanvas()
        XCTAssertTrue(model.strokes.isEmpty)
        XCTAssertTrue(model.canUndo)

        model.undo()
        XCTAssertEqual(model.strokes.count, 1)
    }

    func testNewDocumentChangesIdentityAndClearsHistory() {
        let model = StudioModel()
        let originalID = model.documentID
        model.addStroke(points: stroke())

        model.newDocument()

        XCTAssertNotEqual(model.documentID, originalID)
        XCTAssertTrue(model.strokes.isEmpty)
        XCTAssertFalse(model.canUndo)
        XCTAssertNil(model.recognition)
    }

    func testDebounceCoalescesBursts() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(40)

        model.addStroke(points: stroke())
        model.addStroke(points: stroke(40))
        model.addStroke(points: stroke(80))

        try await Task.sleep(for: .milliseconds(300))

        let calls = await engine.calls
        XCTAssertEqual(calls, 1, "three quick strokes should trigger one recognition")
        XCTAssertEqual(model.recognition?.text, "A")
        XCTAssertEqual(model.phase, .idle)
        XCTAssertEqual(model.selectedCharacter?.char, "A")
    }

    func testResultFromAnOldDocumentIsIgnored() async throws {
        let engine = StubEngine(delay: .milliseconds(250))
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        model.addStroke(points: stroke())

        try await Task.sleep(for: .milliseconds(80))
        model.newDocument()
        try await Task.sleep(for: .milliseconds(400))

        XCTAssertNil(model.recognition)
    }

    func testStaleInFlightResultFromSameDocumentIsIgnored() async throws {
        func recognition(_ char: String) -> InkRecognition {
            InkRecognition(
                text: char,
                lines: [
                    InkLine(
                        bbox: InkBBox(x: 8, y: 10, width: 20, height: 40),
                        characters: [
                            InkCharacter(
                                char: char,
                                id: "c:1",
                                bbox: InkBBox(x: 8, y: 10, width: 20, height: 40),
                                candidates: [InkCandidate(char: char, confidence: 0.99)],
                                confidence: 0.99
                            )
                        ]
                    )
                ],
                latencyMS: 1
            )
        }

        let engine = StubEngine(
            results: [recognition("A"), recognition("B")],
            delays: [.milliseconds(250), .milliseconds(10)],
            ignoresCancellation: true
        )
        let model = StudioModel(engine: engine)
        model.debounce = .zero

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(60))
        model.addStroke(points: stroke(40))
        try await Task.sleep(for: .milliseconds(400))

        XCTAssertEqual(model.recognition?.text, "B")
        XCTAssertEqual(model.phase, .idle)
    }

    func testModelStatusFollowsConfidence() {
        let model = StudioModel()
        let confident = InkCharacter(
            char: "A",
            id: "a",
            bbox: InkBBox(x: 0, y: 0, width: 10, height: 10),
            candidates: [InkCandidate(char: "A", confidence: 0.97)],
            confidence: 0.97
        )
        let unsure = InkCharacter(
            char: "A",
            id: "b",
            bbox: InkBBox(x: 0, y: 0, width: 10, height: 10),
            candidates: [InkCandidate(char: "A", confidence: 0.6)],
            confidence: 0.6
        )
        let blank = InkCharacter(
            char: "?",
            id: "c",
            bbox: InkBBox(x: 0, y: 0, width: 10, height: 10)
        )

        XCTAssertEqual(model.status(for: confident), .confident)
        XCTAssertEqual(model.status(for: unsure), .unsure)
        XCTAssertEqual(model.status(for: blank), .blank)
    }

    func testModelViewCarriesExactRenderedGlyphAndAllCandidates() async throws {
        let allCandidates = [
            InkCandidate(char: "A", confidence: 0.98),
            InkCandidate(char: "4", confidence: 0.01),
            InkCandidate(char: "B", confidence: 0.009),
            InkCandidate(char: "C", confidence: 0.008),
            InkCandidate(char: "Z", confidence: 0.007),
        ]
        let result = InkRecognition(
            text: "A",
            lines: [
                InkLine(
                    bbox: InkBBox(x: 8, y: 10, width: 20, height: 40),
                    characters: [
                        InkCharacter(
                            char: "A",
                            id: "c:a",
                            bbox: InkBBox(x: 8, y: 10, width: 20, height: 40),
                            candidates: allCandidates,
                            confidence: 0.98
                        )
                    ]
                )
            ],
            latencyMS: 1
        )
        let engine = StubEngine(result: result)
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        model.addStroke(
            InkStroke(
                id: "a",
                width: 6,
                points: [InkPoint(x: 10, y: 10), InkPoint(x: 10, y: 90)]
            )
        )
        try await Task.sleep(for: .milliseconds(180))

        let view = try XCTUnwrap(model.modelView)
        XCTAssertEqual(view.character.candidates, allCandidates)
        let cluster = try XCTUnwrap(
            InkSegmenter.segment(model.makeDocument()).first?.characters.first
        )
        let expected = InkGlyphRenderer.render(cluster)
        XCTAssertEqual(view.glyph, expected)

        await model.chooseAlternative(allCandidates[4])
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "Z")
        XCTAssertEqual(model.modelView?.character.candidates, allCandidates)
    }

    func testLockCompletingAfterReconnectStillAppliesToNewEngine() async throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(
            EnginePreference.nativeCoreML.rawValue,
            forKey: StudioModel.enginePreferenceDefaultsKey
        )
        let first = StubEngine(lockDelay: .milliseconds(150))
        let second = StubEngine()
        let sequence = TestEngineSequence([first, second])
        let modelURL = URL(fileURLWithPath: "/tmp/inknet_byclass.mlpackage")
        let model = StudioModel(
            defaults: defaults,
            modelLookup: { _ in modelURL },
            nativeEngineFactory: { _ in sequence.next() },
            bridgeLauncher: { _ in
                throw TestFailure(message: "bridge must not launch")
            }
        )
        model.debounce = .milliseconds(10)
        model.addStroke(points: stroke())
        await model.connectIfNeeded()
        try await Task.sleep(for: .milliseconds(80))
        XCTAssertEqual(model.text, "A")
        let characterID = try XCTUnwrap(model.selectedCharacter?.id)
        let documentID = model.documentID

        let lockTask = Task { await model.chooseCharacter("0") }
        try await Task.sleep(for: .milliseconds(30))
        model.disconnect()
        await model.connectIfNeeded()
        await lockTask.value
        try await Task.sleep(for: .milliseconds(180))

        let secondLocks = await second.lockCalls
        let secondDocuments = await second.lockDocuments
        let secondLockState = await second.locks
        XCTAssertEqual(secondLocks, 1)
        XCTAssertEqual(secondDocuments, [documentID])
        XCTAssertEqual(secondLockState, [characterID: "0"])
        XCTAssertEqual(model.manualLocks, [characterID: "0"])
        XCTAssertEqual(model.text, "0")
        model.shutdown()
    }

    func testLockReleasedDuringReconnectUnlocksNewEngine() async throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(
            EnginePreference.nativeCoreML.rawValue,
            forKey: StudioModel.enginePreferenceDefaultsKey
        )
        let first = StubEngine()
        let second = StubEngine()
        let sequence = TestEngineSequence([first, second])
        let modelURL = URL(fileURLWithPath: "/tmp/inknet_byclass.mlpackage")
        let model = StudioModel(
            defaults: defaults,
            modelLookup: { _ in modelURL },
            nativeEngineFactory: { _ in sequence.next() },
            bridgeLauncher: { _ in
                throw TestFailure(message: "bridge must not launch")
            }
        )
        model.debounce = .milliseconds(10)
        model.addStroke(points: stroke())
        await model.connectIfNeeded()
        try await Task.sleep(for: .milliseconds(80))
        await model.chooseCharacter("0")
        try await Task.sleep(for: .milliseconds(160))
        XCTAssertEqual(model.text, "0")
        let characterID = try XCTUnwrap(model.selectedCharacter?.id)
        let documentID = model.documentID
        await first.setUnlockDelay(.milliseconds(150))

        let releaseTask = Task { await model.releaseLock() }
        try await Task.sleep(for: .milliseconds(30))
        model.disconnect()
        await model.connectIfNeeded()
        try await Task.sleep(for: .milliseconds(80))
        await releaseTask.value
        try await Task.sleep(for: .milliseconds(180))

        let secondLocks = await second.lockCalls
        let secondUnlocks = await second.unlockCalls
        let secondUnlockDocuments = await second.unlockDocuments
        let secondLockState = await second.locks
        XCTAssertEqual(secondLocks, 1)
        XCTAssertEqual(secondUnlocks, 1)
        XCTAssertEqual(secondUnlockDocuments, [documentID])
        XCTAssertTrue(secondLockState.isEmpty)
        XCTAssertTrue(model.manualLocks.isEmpty)
        XCTAssertEqual(model.text, "A")
        XCTAssertEqual(model.selectedCharacter?.id, characterID)
        model.shutdown()
    }

    func testStaleCorrectionRefreshIsIgnoredAfterDisconnect() async throws {
        let engine = StubEngine(correctionsDelay: .milliseconds(150))
        try await engine.lockCharacter(
            documentID: "doc",
            characterID: "c:1",
            char: "0"
        )
        let model = StudioModel(engine: engine)

        let refreshTask = Task { await model.refreshCorrections() }
        try await Task.sleep(for: .milliseconds(30))
        model.disconnect()
        await refreshTask.value

        XCTAssertNil(model.correctionSummary)
        XCTAssertEqual(model.learnedCorrectionCount, 0)
    }

    func testDebounceMillisecondsRoundTrips() {
        let model = StudioModel()
        model.debounceMilliseconds = 420
        XCTAssertEqual(model.debounceMilliseconds, 420)
        XCTAssertEqual(model.debounce, .milliseconds(420))
    }

    func testBrushWidthIsClampedForDocuments() {
        let model = StudioModel()
        model.brushWidth = 500
        XCTAssertEqual(model.clampedBrushWidth, 40)
        model.brushWidth = 0
        XCTAssertEqual(model.clampedBrushWidth, 1)
    }

    func testChoosingAlternativeLocksCharacterAndRefreshesText() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.selectedCharacter?.char, "A")
        XCTAssertTrue(model.canApplyOverrides)

        await model.chooseAlternative(InkCandidate(char: "4", confidence: 0.01))
        try await Task.sleep(for: .milliseconds(180))

        let lockCalls = await engine.lockCalls
        XCTAssertEqual(lockCalls, 1)
        XCTAssertEqual(model.text, "4")
        XCTAssertEqual(model.selectedCharacter?.char, "4")
        XCTAssertTrue(model.selectedCharacter?.locked == true)
        XCTAssertFalse(model.selectedCharacter?.stale == true)
    }

    func testReleaseLockReturnsCharacterToAutomaticDecoding() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        await model.chooseAlternative(InkCandidate(char: "4", confidence: 0.01))
        try await Task.sleep(for: .milliseconds(180))

        await model.releaseLock()
        try await Task.sleep(for: .milliseconds(180))

        let unlockCalls = await engine.unlockCalls
        XCTAssertEqual(unlockCalls, 1)
        XCTAssertEqual(model.text, "A")
        XCTAssertEqual(model.selectedCharacter?.char, "A")
        XCTAssertFalse(model.selectedCharacter?.locked == true)
    }

    func testManualLocksAreSavedMarkDirtyAndReleased() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension(InkDocumentFile.fileExtension)
        defer { try? FileManager.default.removeItem(at: url) }

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "A")
        model.markSaved(to: url)
        XCTAssertFalse(model.hasUnsavedChanges)

        await model.chooseCharacter("0")
        try await Task.sleep(for: .milliseconds(180))

        XCTAssertEqual(model.manualLocks, ["c:1": "0"])
        XCTAssertEqual(model.documentFile().manualLocks, ["c:1": "0"])
        XCTAssertTrue(model.hasUnsavedChanges)
        let saved = try model.documentFile().encoded()
        XCTAssertEqual(try InkDocumentFile.decode(saved).manualLocks, ["c:1": "0"])

        model.markSaved(to: url)
        XCTAssertFalse(model.hasUnsavedChanges)
        await model.releaseLock()
        try await Task.sleep(for: .milliseconds(180))

        XCTAssertTrue(model.manualLocks.isEmpty)
        XCTAssertNil(model.documentFile().manualLocks)
        XCTAssertTrue(model.hasUnsavedChanges)
        XCTAssertEqual(model.text, "A")
        let unlockCalls = await engine.unlockCalls
        XCTAssertEqual(unlockCalls, 1)
        let unlockDocuments = await engine.unlockDocuments
        XCTAssertEqual(unlockDocuments, [model.documentID])
    }

    func testReleasingUnpersistedLockDoesNotMarkDocumentDirty() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension(InkDocumentFile.fileExtension)
        defer { try? FileManager.default.removeItem(at: url) }

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        model.markSaved(to: url)
        XCTAssertFalse(model.hasUnsavedChanges)

        await model.releaseLock()
        try await Task.sleep(for: .milliseconds(180))

        XCTAssertTrue(model.manualLocks.isEmpty)
        XCTAssertFalse(model.hasUnsavedChanges)
        let unlockCalls = await engine.unlockCalls
        XCTAssertEqual(unlockCalls, 1)
    }

    func testLoadRestoresManualLocksIntoFreshDocumentAndAppliesOnce() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        let file = InkDocumentFile(
            document: InkCanvasDocument(
                documentID: "saved-doc",
                width: 900,
                height: 700,
                brushSize: 5,
                strokes: [
                    InkStroke(
                        id: "s1",
                        width: 5,
                        points: [InkPoint(x: 10, y: 20), InkPoint(x: 30, y: 40)]
                    )
                ]
            ),
            manualLocks: ["c:1": "4"]
        )

        try model.load(file)
        let freshID = model.documentID
        XCTAssertNotEqual(freshID, "saved-doc")
        XCTAssertEqual(model.manualLocks, ["c:1": "4"])
        XCTAssertEqual(model.documentFile().manualLocks, ["c:1": "4"])
        XCTAssertFalse(model.hasUnsavedChanges)

        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "4")
        XCTAssertEqual(model.selectedCharacter?.char, "4")
        XCTAssertTrue(model.selectedCharacter?.locked == true)
        XCTAssertFalse(model.selectedCharacter?.stale == true)
        var lockCalls = await engine.lockCalls
        XCTAssertEqual(lockCalls, 1)
        let lockDocuments = await engine.lockDocuments
        XCTAssertEqual(lockDocuments, [freshID])
        let engineLocks = await engine.locks
        XCTAssertEqual(engineLocks["c:1"], "4")
        XCTAssertFalse(model.hasUnsavedChanges)

        model.scheduleRecognition(immediately: true)
        try await Task.sleep(for: .milliseconds(180))
        lockCalls = await engine.lockCalls
        XCTAssertEqual(lockCalls, 1)
        XCTAssertEqual(model.text, "4")
        XCTAssertFalse(model.hasUnsavedChanges)

        await model.releaseLock()
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertTrue(model.manualLocks.isEmpty)
        XCTAssertTrue(model.hasUnsavedChanges)
        XCTAssertEqual(model.text, "A")
        let unlockDocuments = await engine.unlockDocuments
        XCTAssertEqual(unlockDocuments, [freshID])
    }

    func testReconnectReappliesSavedManualLocksOnFreshEngine() async throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let first = StubEngine()
        let second = StubEngine()
        let sequence = TestEngineSequence([first, second])
        let modelURL = URL(fileURLWithPath: "/tmp/inknet_byclass.mlpackage")
        let model = StudioModel(
            defaults: defaults,
            modelLookup: { _ in modelURL },
            nativeEngineFactory: { _ in sequence.next() },
            bridgeLauncher: { _ in
                throw TestFailure(message: "bridge must not launch")
            }
        )
        model.debounce = .milliseconds(10)
        let file = InkDocumentFile(
            document: InkCanvasDocument(
                documentID: "saved-doc",
                width: 900,
                height: 700,
                brushSize: 5,
                strokes: [
                    InkStroke(
                        id: "s1",
                        width: 5,
                        points: [InkPoint(x: 10, y: 20), InkPoint(x: 30, y: 40)]
                    )
                ]
            ),
            manualLocks: ["c:1": "4"]
        )
        try model.load(file)
        let documentID = model.documentID

        await model.connectIfNeeded()
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "4")
        var lockCalls = await first.lockCalls
        XCTAssertEqual(lockCalls, 1)
        let firstDocuments = await first.lockDocuments
        XCTAssertEqual(firstDocuments, [documentID])
        XCTAssertFalse(model.hasUnsavedChanges)

        model.disconnect()
        XCTAssertEqual(model.manualLocks, ["c:1": "4"])
        await model.connectIfNeeded()
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "4")
        lockCalls = await second.lockCalls
        XCTAssertEqual(lockCalls, 1)
        let secondDocuments = await second.lockDocuments
        XCTAssertEqual(secondDocuments, [documentID])
        XCTAssertFalse(model.hasUnsavedChanges)
        model.shutdown()
    }

    func testNewDocumentClearsManualLocksAndUnsavedState() throws {
        let file = InkDocumentFile(
            document: InkCanvasDocument(
                documentID: "saved-doc",
                width: 900,
                height: 700,
                brushSize: 5,
                strokes: [
                    InkStroke(
                        id: "s1",
                        width: 5,
                        points: [InkPoint(x: 10, y: 20), InkPoint(x: 30, y: 40)]
                    )
                ]
            ),
            manualLocks: ["c:1": "4"]
        )
        let model = StudioModel()
        try model.load(file)
        XCTAssertEqual(model.manualLocks, ["c:1": "4"])

        model.newDocument()

        XCTAssertTrue(model.manualLocks.isEmpty)
        XCTAssertNil(model.documentFile().manualLocks)
        XCTAssertFalse(model.hasUnsavedChanges)
    }

    func testSegmentationOptionsAreSentAndCanBeReset() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        XCTAssertFalse(model.hasCustomSegmentation)

        model.options.spaceRatio = 0.8
        model.options.lineGapRatio = 0.7
        XCTAssertTrue(model.hasCustomSegmentation)
        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))

        let customOptions = await engine.lastOptions
        XCTAssertEqual(customOptions?.spaceRatio, 0.8)
        XCTAssertNil(customOptions?.charGapRatio)
        XCTAssertEqual(customOptions?.lineGapRatio, 0.7)
        XCTAssertEqual(customOptions?.topK, 5)

        model.resetSegmentationOptions()
        XCTAssertFalse(model.hasCustomSegmentation)
        model.scheduleRecognition()
        try await Task.sleep(for: .milliseconds(180))

        let defaultOptions = await engine.lastOptions
        XCTAssertNil(defaultOptions?.spaceRatio)
        XCTAssertNil(defaultOptions?.charGapRatio)
        XCTAssertNil(defaultOptions?.lineGapRatio)
        XCTAssertEqual(defaultOptions?.topK, 5)
    }

    func testOverrideRequiresAConnectedEngine() async {
        let model = StudioModel()
        model.addStroke(points: stroke())
        XCTAssertFalse(model.canApplyOverrides)

        await model.chooseAlternative(InkCandidate(char: "A", confidence: 0.99))
        await model.releaseLock()
        XCTAssertNil(model.recognition)
        XCTAssertNil(model.lastError)
    }

    func testTextEditOverridesRecognisedTextUntilRestored() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "A")
        XCTAssertFalse(model.isTextEdited)

        model.setTextOverride("Hello, world!")
        XCTAssertEqual(model.text, "Hello, world!")
        XCTAssertTrue(model.isTextEdited)

        model.scheduleRecognition(immediately: true)
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "Hello, world!")

        model.restoreRecognisedText()
        XCTAssertEqual(model.text, "A")
        XCTAssertFalse(model.isTextEdited)
    }

    func testEditingRecognisedCharacterInPlaceLocksItAndLearnsCorrection() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension(InkDocumentFile.fileExtension)
        defer { try? FileManager.default.removeItem(at: url) }

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "A")
        model.markSaved(to: url)
        XCTAssertFalse(model.hasUnsavedChanges)

        model.editText("A")
        XCTAssertFalse(model.hasUnsavedChanges)
        XCTAssertTrue(model.manualLocks.isEmpty)

        model.editText("4")
        XCTAssertEqual(model.text, "4")
        XCTAssertEqual(model.manualLocks, ["c:1": "4"])
        XCTAssertFalse(model.isTextEdited)
        XCTAssertNil(model.textOverride)
        XCTAssertTrue(model.hasUnsavedChanges)
        XCTAssertEqual(model.documentFile().manualLocks, ["c:1": "4"])
        XCTAssertNil(model.documentFile().textOverride)

        try await Task.sleep(for: .milliseconds(180))
        let lockCalls = await engine.lockCalls
        XCTAssertEqual(lockCalls, 1)
        let lockDocuments = await engine.lockDocuments
        XCTAssertEqual(lockDocuments, [model.documentID])
        let locks = await engine.locks
        XCTAssertEqual(locks, ["c:1": "4"])
        let learned = await engine.learnedCorrections
        XCTAssertEqual(learned, ["c:1": "4"])
        XCTAssertEqual(model.learnedCorrectionCount, 1)
        XCTAssertEqual(model.correctionSummary?.characters.first?.char, "4")
        XCTAssertEqual(model.text, "4")
        XCTAssertEqual(model.selectedCharacter?.char, "4")
        XCTAssertTrue(model.selectedCharacter?.locked == true)
        XCTAssertFalse(model.selectedCharacter?.stale == true)
        XCTAssertNil(model.lastError)

        model.editText("7")
        XCTAssertEqual(model.text, "7")
        XCTAssertEqual(model.manualLocks, ["c:1": "7"])
        try await Task.sleep(for: .milliseconds(180))
        let updatedLockCalls = await engine.lockCalls
        XCTAssertEqual(updatedLockCalls, 2)
        let updatedLocks = await engine.locks
        XCTAssertEqual(updatedLocks, ["c:1": "7"])
        let updatedLearned = await engine.learnedCorrections
        XCTAssertEqual(updatedLearned, ["c:1": "7"])
        XCTAssertEqual(model.learnedCorrectionCount, 1)
        XCTAssertEqual(model.selectedCharacter?.char, "7")
        XCTAssertTrue(model.selectedCharacter?.locked == true)
        XCTAssertFalse(model.selectedCharacter?.stale == true)
    }

    func testEditTextFallsBackToFreeFormWithoutConnectedEngine() {
        let model = StudioModel()
        model.addStroke(points: stroke())

        model.editText("4")

        XCTAssertEqual(model.text, "4")
        XCTAssertTrue(model.isTextEdited)
        XCTAssertEqual(model.textOverride, "4")
        XCTAssertTrue(model.manualLocks.isEmpty)
        XCTAssertNil(model.documentFile().manualLocks)
        XCTAssertEqual(model.documentFile().textOverride, "4")
    }

    func testEditingRangeInPlaceLocksEveryCharacterAndKeepsSpacesAndLines() async throws {
        let engine = StubEngine(result: structuredRecognition())
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "A B\nCD")

        model.editText("X Y\nZW")
        XCTAssertEqual(model.text, "X Y\nZW")
        XCTAssertFalse(model.isTextEdited)
        XCTAssertNil(model.textOverride)
        XCTAssertEqual(
            model.manualLocks,
            ["c:1": "X", "c:2": "Y", "c:3": "Z", "c:4": "W"]
        )

        try await Task.sleep(for: .milliseconds(180))
        let lockCalls = await engine.lockCalls
        XCTAssertEqual(lockCalls, 4)
        let locks = await engine.locks
        XCTAssertEqual(locks, model.manualLocks)
        XCTAssertEqual(model.text, "X Y\nZW")
        XCTAssertEqual(model.selectedCharacter?.char, "W")
        XCTAssertTrue(model.selectedCharacter?.locked == true)
        XCTAssertEqual(model.learnedCorrectionCount, 4)
        XCTAssertTrue(model.hasUnsavedChanges)
    }

    func testStructuralTextEditUsesFreeFormOverrideAndRestoreReturnsToLiveText() async throws {
        let engine = StubEngine(result: structuredRecognition())
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "A B\nCD")

        model.editText("A B\nXCD")
        XCTAssertEqual(model.text, "A B\nXCD")
        XCTAssertTrue(model.isTextEdited)
        XCTAssertEqual(model.textOverride, "A B\nXCD")
        XCTAssertTrue(model.manualLocks.isEmpty)
        XCTAssertEqual(model.documentFile().textOverride, "A B\nXCD")
        XCTAssertNil(model.documentFile().manualLocks)

        model.editText("A B\nYW")
        XCTAssertEqual(model.textOverride, "A B\nYW")
        XCTAssertEqual(model.text, "A B\nYW")
        XCTAssertTrue(model.manualLocks.isEmpty)

        try await Task.sleep(for: .milliseconds(180))
        let lockCalls = await engine.lockCalls
        XCTAssertEqual(lockCalls, 0)

        model.restoreRecognisedText()
        XCTAssertEqual(model.text, "A B\nCD")
        XCTAssertFalse(model.isTextEdited)
        XCTAssertNil(model.textOverride)
        XCTAssertTrue(model.manualLocks.isEmpty)
    }

    func testFreeFormEditCoexistsWithManualLocksAndRestoreShowsLockedText() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        model.editText("4")
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.manualLocks, ["c:1": "4"])

        model.editText("free-form")
        XCTAssertEqual(model.text, "free-form")
        XCTAssertTrue(model.isTextEdited)
        XCTAssertEqual(model.textOverride, "free-form")
        XCTAssertEqual(model.manualLocks, ["c:1": "4"])
        XCTAssertEqual(model.documentFile().textOverride, "free-form")
        XCTAssertEqual(model.documentFile().manualLocks, ["c:1": "4"])

        model.restoreRecognisedText()
        XCTAssertEqual(model.text, "4")
        XCTAssertFalse(model.isTextEdited)
        XCTAssertEqual(model.manualLocks, ["c:1": "4"])
    }

    func testCharacterEditPersistsAsManualLocksAndReloadsBeforeRecognition() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        model.editText("4")
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.text, "4")
        XCTAssertNil(model.textOverride)

        let data = try model.documentFile().encoded()
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        XCTAssertEqual(object["manual_locks"] as? [String: String], ["c:1": "4"])
        XCTAssertNil(object["text_override"])
        let saved = try InkDocumentFile.decode(data)
        XCTAssertNil(saved.textOverride)
        XCTAssertEqual(saved.manualLocks, ["c:1": "4"])

        let reloadedEngine = StubEngine()
        let restored = StudioModel(engine: reloadedEngine)
        restored.debounce = .milliseconds(10)
        try restored.load(saved)
        let freshID = restored.documentID
        XCTAssertNotEqual(freshID, model.documentID)
        XCTAssertEqual(restored.manualLocks, ["c:1": "4"])
        XCTAssertNil(restored.textOverride)
        XCTAssertEqual(restored.documentFile().manualLocks, ["c:1": "4"])
        XCTAssertFalse(restored.hasUnsavedChanges)

        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(restored.text, "4")
        XCTAssertEqual(restored.selectedCharacter?.char, "4")
        XCTAssertTrue(restored.selectedCharacter?.locked == true)
        XCTAssertFalse(restored.selectedCharacter?.stale == true)
        let events = await reloadedEngine.events
        XCTAssertEqual(events, ["lock:c:1=4", "recognize"])
        let lockDocuments = await reloadedEngine.lockDocuments
        XCTAssertEqual(lockDocuments, [freshID])
        XCTAssertFalse(restored.isTextEdited)
        XCTAssertFalse(restored.hasUnsavedChanges)
    }

    func testDocumentResetsDropTextEdit() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))

        model.setTextOverride("draft")
        model.clearText()
        XCTAssertFalse(model.isTextEdited)
        XCTAssertEqual(model.text, "")

        model.addStroke(points: stroke(40))
        try await Task.sleep(for: .milliseconds(180))
        model.setTextOverride("draft")
        model.clearCanvas()
        XCTAssertFalse(model.isTextEdited)
        XCTAssertEqual(model.text, "")

        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        model.setTextOverride("draft")
        model.newDocument()
        XCTAssertFalse(model.isTextEdited)
        XCTAssertEqual(model.text, "")
    }

    func testChooseCustomCharacterLocksSelected() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))

        await model.chooseCharacter("0")
        try await Task.sleep(for: .milliseconds(180))

        let lockCalls = await engine.lockCalls
        XCTAssertEqual(lockCalls, 1)
        XCTAssertEqual(model.text, "0")
        XCTAssertEqual(model.selectedCharacter?.char, "0")
        XCTAssertTrue(model.selectedCharacter?.locked == true)
        XCTAssertFalse(model.selectedCharacter?.stale == true)
    }

    func testChooseCharacterRejectsInvalidInput() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))

        for input in ["", " ", "AB", "é", "a\u{0301}", "\t"] {
            await model.chooseCharacter(input)
            XCTAssertNotNil(model.lastError, "expected rejection for \(input.debugDescription)")
        }
        let lockCalls = await engine.lockCalls
        XCTAssertEqual(lockCalls, 0)
        XCTAssertEqual(model.text, "A")
    }

    func testCorrectionSummaryRefreshesAndClears() async throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.debounce = .milliseconds(10)
        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.learnedCorrectionCount, 0)

        await model.chooseAlternative(InkCandidate(char: "4", confidence: 0.01))
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.learnedCorrectionCount, 1)
        XCTAssertEqual(model.correctionSummary?.characters.first?.char, "4")
        let refreshCalls = await engine.correctionCalls
        XCTAssertGreaterThanOrEqual(refreshCalls, 1)

        await model.clearLearnedCorrections()
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(model.learnedCorrectionCount, 0)
        XCTAssertFalse(model.hasLearnedCorrections)
        let clearCalls = await engine.clearCorrectionCalls
        XCTAssertEqual(clearCalls, 1)
        XCTAssertNil(model.lastError)
        XCTAssertEqual(model.text, "4")
    }

    func testDocumentFileRoundTripsAndLoadRestoresState() throws {
        let engine = StubEngine()
        let model = StudioModel(engine: engine)
        model.addStroke(
            InkStroke(
                id: "saved",
                width: 4,
                points: [InkPoint(x: 1, y: 2), InkPoint(x: 30, y: 40)]
            )
        )
        model.setTextOverride("Edited text")
        model.options.spaceRatio = 0.8
        model.brushWidth = 9

        let file = model.documentFile()
        let decoded = try InkDocumentFile.decode(file.encoded())
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension(InkDocumentFile.fileExtension)
        defer { try? FileManager.default.removeItem(at: url) }

        let loaded = StudioModel(engine: engine)
        try loaded.load(decoded, from: url)

        XCTAssertEqual(loaded.strokes, model.strokes)
        XCTAssertEqual(loaded.text, "Edited text")
        XCTAssertEqual(loaded.options.spaceRatio, 0.8)
        XCTAssertEqual(loaded.brushWidth, 9)
        XCTAssertEqual(loaded.documentURL, url)
        XCTAssertEqual(loaded.documentName, url.deletingPathExtension().lastPathComponent)
        XCTAssertFalse(loaded.hasUnsavedChanges)
        XCTAssertFalse(loaded.canUndo)
        XCTAssertFalse(loaded.canRedo)
        XCTAssertNotEqual(loaded.documentID, model.documentID)
    }

    func testUnsavedMarkerTracksEditsAndSuccessfulSaves() throws {
        let model = StudioModel()
        XCTAssertFalse(model.hasUnsavedChanges)

        model.addStroke(points: stroke())
        XCTAssertTrue(model.hasUnsavedChanges)

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension(InkDocumentFile.fileExtension)
        defer { try? FileManager.default.removeItem(at: url) }
        try model.documentFile().write(to: url)
        model.markSaved(to: url)
        XCTAssertFalse(model.hasUnsavedChanges)

        model.options.spaceRatio = 0.75
        XCTAssertTrue(model.hasUnsavedChanges)
        model.markSaved(to: url)

        model.setTextOverride("draft")
        XCTAssertTrue(model.hasUnsavedChanges)
        model.markSaved(to: url)

        model.restoreRecognisedText()
        XCTAssertTrue(model.hasUnsavedChanges)
    }

    func testNewDocumentClearsFileAndUnsavedState() {
        let model = StudioModel()
        model.addStroke(points: stroke())
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("Ink2Text-\(UUID().uuidString)")
            .appendingPathExtension(InkDocumentFile.fileExtension)
        model.markSaved(to: url)
        model.setTextOverride("draft")
        XCTAssertTrue(model.hasUnsavedChanges)

        model.newDocument()

        XCTAssertNil(model.documentURL)
        XCTAssertFalse(model.hasUnsavedChanges)
        XCTAssertEqual(model.documentName, "Untitled")
        XCTAssertEqual(model.canvasWidth, 2400)
        XCTAssertEqual(model.canvasHeight, 1600)
    }

    func testLoadRejectsInvalidDocumentWithoutReplacingState() {
        let model = StudioModel()
        model.addStroke(points: stroke())
        let originalID = model.documentID
        let invalid = InkDocumentFile(
            document: InkCanvasDocument(documentID: "bad", width: 0, height: 1600)
        )

        XCTAssertThrowsError(try model.load(invalid))
        XCTAssertEqual(model.strokes.count, 1)
        XCTAssertEqual(model.documentID, originalID)
        XCTAssertTrue(model.hasUnsavedChanges)
    }

    func testAutomaticPrefersNativeCoreMLWhenAvailable() async throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let modelURL = URL(fileURLWithPath: "/tmp/inknet_byclass.mlpackage")
        let engine = StubEngine()
        let recorder = TestRecorder()

        let model = StudioModel(
            defaults: defaults,
            modelLookup: { _ in modelURL },
            nativeEngineFactory: { _ in
                recorder.record("native")
                return engine
            },
            bridgeLauncher: { _ in
                recorder.record("bridge")
                throw TestFailure(message: "bridge should not launch")
            }
        )
        await model.connectIfNeeded()

        guard case let .ready(health) = model.connection else {
            return XCTFail("expected a ready native connection, got \(model.connection)")
        }
        XCTAssertTrue(health.modelLoaded)
        XCTAssertEqual(model.activeBackend, .nativeCoreML)
        XCTAssertEqual(model.coreMLModelURL, modelURL)
        XCTAssertNil(model.engineNotice)
        XCTAssertEqual(recorder.recorded, ["native"])

        model.debounce = .milliseconds(10)
        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(120))
        XCTAssertEqual(model.text, "A")
        let calls = await engine.calls
        XCTAssertEqual(calls, 1)
        model.shutdown()
    }

    func testAutomaticFallsBackToBridgeWhenModelMissing() async throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let bridgeEngine = StubEngine()
        let recorder = TestRecorder()

        let model = StudioModel(
            defaults: defaults,
            modelLookup: { _ in
                recorder.record("lookup")
                return nil
            },
            nativeEngineFactory: { _ in
                recorder.record("native")
                throw TestFailure(message: "native should not launch")
            },
            bridgeLauncher: { _ in
                recorder.record("bridge")
                return BridgeLaunch(
                    engine: bridgeEngine,
                    stop: { recorder.record("stop") }
                )
            }
        )
        await model.connectIfNeeded()

        guard case let .ready(health) = model.connection else {
            return XCTFail("expected a ready bridge connection, got \(model.connection)")
        }
        XCTAssertTrue(health.modelLoaded)
        XCTAssertEqual(model.activeBackend, .pythonBridge)
        XCTAssertNil(model.coreMLModelURL)
        XCTAssertNotNil(model.bridgeConfiguration)
        XCTAssertEqual(
            model.engineNotice,
            "No Core ML model was found; using the Python bridge."
        )
        XCTAssertEqual(recorder.recorded, ["lookup", "bridge"])

        model.disconnect()
        XCTAssertEqual(recorder.recorded, ["lookup", "bridge", "stop"])
        XCTAssertNil(model.activeBackend)
        XCTAssertEqual(model.connection, .offline)
    }

    func testAutomaticFallsBackToBridgeWhenNativeFails() async throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let modelURL = URL(fileURLWithPath: "/tmp/inknet_byclass.mlpackage")
        let bridgeEngine = StubEngine()
        let recorder = TestRecorder()

        let model = StudioModel(
            defaults: defaults,
            modelLookup: { _ in modelURL },
            nativeEngineFactory: { _ in
                recorder.record("native")
                throw TestFailure(message: "model is corrupt")
            },
            bridgeLauncher: { _ in
                recorder.record("bridge")
                return BridgeLaunch(engine: bridgeEngine, stop: {})
            }
        )
        await model.connectIfNeeded()

        guard case .ready = model.connection else {
            return XCTFail("expected a ready bridge fallback, got \(model.connection)")
        }
        XCTAssertEqual(model.activeBackend, .pythonBridge)
        XCTAssertEqual(model.coreMLModelURL, modelURL)
        XCTAssertEqual(recorder.recorded, ["native", "bridge"])
        XCTAssertTrue(model.engineNotice?.contains("Native Core ML failed") == true)
        XCTAssertTrue(model.engineNotice?.contains("model is corrupt") == true)
        model.shutdown()
    }

    func testExplicitNativeFailureDoesNotFallBack() async throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(
            EnginePreference.nativeCoreML.rawValue,
            forKey: StudioModel.enginePreferenceDefaultsKey
        )
        let recorder = TestRecorder()

        let model = StudioModel(
            defaults: defaults,
            modelLookup: { _ in
                recorder.record("lookup")
                return nil
            },
            nativeEngineFactory: { _ in
                recorder.record("native")
                throw TestFailure(message: "native should not launch")
            },
            bridgeLauncher: { _ in
                recorder.record("bridge")
                throw TestFailure(message: "bridge must not be used")
            }
        )
        await model.connectIfNeeded()

        guard case let .failed(message) = model.connection else {
            return XCTFail("expected native failure, got \(model.connection)")
        }
        XCTAssertTrue(message.contains("No Core ML model was found"))
        XCTAssertNil(model.activeBackend)
        XCTAssertEqual(recorder.recorded, ["lookup"])
    }

    func testExplicitPythonBridgeSkipsNativeModel() async throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(
            EnginePreference.pythonBridge.rawValue,
            forKey: StudioModel.enginePreferenceDefaultsKey
        )
        let modelURL = URL(fileURLWithPath: "/tmp/inknet_byclass.mlpackage")
        let bridgeEngine = StubEngine()
        let recorder = TestRecorder()

        let model = StudioModel(
            defaults: defaults,
            modelLookup: { _ in
                recorder.record("lookup")
                return modelURL
            },
            nativeEngineFactory: { _ in
                recorder.record("native")
                throw TestFailure(message: "native must not launch")
            },
            bridgeLauncher: { _ in
                recorder.record("bridge")
                return BridgeLaunch(engine: bridgeEngine, stop: {})
            }
        )
        await model.connectIfNeeded()

        guard case .ready = model.connection else {
            return XCTFail("expected a ready bridge connection, got \(model.connection)")
        }
        XCTAssertEqual(model.activeBackend, .pythonBridge)
        XCTAssertEqual(model.coreMLModelURL, modelURL)
        XCTAssertEqual(recorder.recorded, ["lookup", "bridge"])
        model.shutdown()
    }

    func testPreferencePersistsAndSwitchesBackends() async throws {
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        let modelURL = URL(fileURLWithPath: "/tmp/inknet_byclass.mlpackage")
        let nativeEngine = StubEngine()
        let bridgeEngine = StubEngine()
        let recorder = TestRecorder()

        let model = StudioModel(
            defaults: defaults,
            modelLookup: { _ in modelURL },
            nativeEngineFactory: { _ in
                recorder.record("native")
                return nativeEngine
            },
            bridgeLauncher: { _ in
                recorder.record("bridge")
                return BridgeLaunch(
                    engine: bridgeEngine,
                    stop: { recorder.record("stop") }
                )
            }
        )
        await model.connectIfNeeded()
        XCTAssertEqual(model.activeBackend, .nativeCoreML)

        await model.setEnginePreference(.pythonBridge)
        XCTAssertEqual(model.enginePreference, .pythonBridge)
        XCTAssertEqual(
            defaults.string(forKey: StudioModel.enginePreferenceDefaultsKey),
            EnginePreference.pythonBridge.rawValue
        )
        XCTAssertEqual(model.activeBackend, .pythonBridge)
        XCTAssertEqual(recorder.recorded, ["native", "bridge"])

        await model.setEnginePreference(.automatic)
        XCTAssertEqual(model.enginePreference, .automatic)
        XCTAssertEqual(model.activeBackend, .nativeCoreML)
        XCTAssertEqual(recorder.recorded, ["native", "bridge", "stop", "native"])

        let restored = StudioModel(
            defaults: defaults,
            modelLookup: { _ in modelURL },
            nativeEngineFactory: { _ in nativeEngine },
            bridgeLauncher: { _ in
                BridgeLaunch(engine: bridgeEngine, stop: {})
            }
        )
        XCTAssertEqual(restored.enginePreference, .automatic)
        model.shutdown()
    }

    func testRecognizesThroughTheAutomaticEngineWhenEnabled() async throws {
        guard ProcessInfo.processInfo.environment["INK2TEXT_INTEGRATION"] == "1" else {
            throw XCTSkip("Set INK2TEXT_INTEGRATION=1 to run the live engine test.")
        }
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }

        let model = StudioModel(defaults: defaults)
        await model.connectIfNeeded()
        guard model.connection.isReady else {
            return XCTFail("expected a ready connection, got \(model.connection)")
        }
        XCTAssertNotNil(model.activeBackend)

        model.debounce = .milliseconds(10)
        model.addStroke(points: stroke())
        try await Task.sleep(for: .milliseconds(1_500))

        guard case let .ready(health) = model.connection else {
            return XCTFail("expected a ready connection, got \(model.connection)")
        }

        XCTAssertEqual(model.characters.count, 1)
        if health.modelLoaded {
            XCTAssertFalse(model.text.isEmpty)
            XCTAssertFalse(model.text.contains("?"))
            XCTAssertFalse(model.warnings.contains { $0.contains("model is not loaded") })
        } else {
            XCTAssertEqual(model.text, "?", "without weights the decoder falls back to ?")
            XCTAssertTrue(model.warnings.contains { $0.contains("model is not loaded") })
        }
        model.shutdown()
    }

    func testConnectsToTheRealBridgeWhenEnabled() async throws {
        guard ProcessInfo.processInfo.environment["INK2TEXT_INTEGRATION"] == "1" else {
            throw XCTSkip("Set INK2TEXT_INTEGRATION=1 to run the Python bridge test.")
        }
        let (defaults, suite) = isolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(
            EnginePreference.pythonBridge.rawValue,
            forKey: StudioModel.enginePreferenceDefaultsKey
        )

        let model = StudioModel(defaults: defaults)
        await model.connectIfNeeded()

        guard case let .ready(health) = model.connection else {
            return XCTFail("expected a ready connection, got \(model.connection)")
        }
        XCTAssertEqual(health.status, "ok")
        XCTAssertEqual(model.activeBackend, .pythonBridge)
        XCTAssertEqual(model.displayName, "Ink2Text - Beta 0.40")

        model.disconnect()
        XCTAssertEqual(model.connection, .offline)
    }
}
