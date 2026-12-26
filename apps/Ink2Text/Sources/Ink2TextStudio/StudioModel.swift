import Foundation
import Ink2TextCore
import Ink2TextNative
import Observation

/// Which recognition backend the Studio tries when connecting.
public enum EnginePreference: String, CaseIterable, Identifiable, Sendable, Equatable {
    case automatic
    case nativeCoreML = "native-coreml"
    case pythonBridge = "python-bridge"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .automatic: return "Automatic (Core ML preferred)"
        case .nativeCoreML: return "Native Core ML"
        case .pythonBridge: return "Python bridge"
        }
    }

    public var detail: String {
        switch self {
        case .automatic:
            return "Uses a discovered Core ML model (bundled or exported locally) when available, otherwise starts the local Python bridge."
        case .nativeCoreML:
            return "Runs recognition in Swift with the Core ML model and never starts Python."
        case .pythonBridge:
            return "Runs recognition through the local Python bridge process."
        }
    }
}

/// The backend that actually produced the current connection.
public enum ActiveEngineBackend: String, Equatable, Sendable {
    case nativeCoreML = "native-coreml"
    case pythonBridge = "python-bridge"

    public var title: String {
        switch self {
        case .nativeCoreML: return "Native Core ML"
        case .pythonBridge: return "Python bridge"
        }
    }
}

#if os(macOS)
/// Result of launching a bridge process or a test double.
struct BridgeLaunch: Sendable {
    var engine: any InkRecognitionEngine
    var stop: @Sendable () -> Void
}
#endif

/// App-facing state: the drawing, undo history, the bridge connection, and the
/// latest whole-canvas recognition.
///
/// The view layer only reads and calls into this model. Everything that talks
/// to Python lives behind `InkRecognitionEngine`, so a Core ML implementation
/// can replace the bridge without touching SwiftUI.
@MainActor
@Observable
public final class StudioModel {
    public enum Connection: Equatable {
        case offline
        case connecting
        case ready(BridgeHealth)
        case failed(String)

        public var isReady: Bool {
            if case .ready = self { return true }
            return false
        }

        public var summary: String {
            switch self {
            case .offline:
                return "Engine offline"
            case .connecting:
                return "Connecting…"
            case let .ready(health):
                return health.modelLoaded ? "Engine ready" : "Engine ready · no model"
            case .failed:
                return "Engine failed"
            }
        }
    }

    public enum Phase: Equatable {
        case idle
        case waiting
        case recognizing
    }

    public enum ModelStatus: String, Equatable, Sendable {
        case confident
        case unsure
        case blank

        public var label: String {
            switch self {
            case .confident: return "Confident"
            case .unsure: return "Unsure"
            case .blank: return "No signal"
            }
        }
    }

    public struct ModelView: Equatable, Sendable {
        public let character: InkCharacter
        public let status: ModelStatus
        /// Exact centred 64x64 white-on-black crop the native classifier
        /// scored for this character, when the cluster can be re-rendered.
        public let glyph: InkGlyph?
    }

    // MARK: Drawing

    public var brushWidth: Double = 6 {
        didSet {
            if brushWidth != oldValue { markDirty() }
        }
    }
    public private(set) var canvasWidth: Double = 2400
    public private(set) var canvasHeight: Double = 1600
    public private(set) var strokes: [InkStroke] = []
    public private(set) var documentID = UUID().uuidString

    /// Local file backing the current drawing, when it has been saved or
    /// opened. `nil` means the drawing is untitled.
    public private(set) var documentURL: URL?
    /// Whether drawing, text, or saved options changed since the last save.
    public private(set) var hasUnsavedChanges = false

    // MARK: Recognition

    public var options = InkRecognitionOptions.studio {
        didSet {
            if options != oldValue { markDirty() }
        }
    }
    public var debounce: Duration = .milliseconds(350)

    /// Debounce as whole milliseconds, for `Slider` and `Stepper` bindings.
    public var debounceMilliseconds: Int {
        get {
            let parts = debounce.components
            return Int(parts.seconds) * 1000
                + Int(parts.attoseconds / 1_000_000_000_000_000)
        }
        set {
            debounce = .milliseconds(max(0, newValue))
        }
    }
    public private(set) var recognition: InkRecognition?
    public private(set) var textOverride: String?
    /// Explicit user overrides keyed by character id, saved with drawings.
    public private(set) var manualLocks: [String: String] = [:]
    public private(set) var phase: Phase = .idle
    public private(set) var lastError: String?
    public var selectedCharacterID: String?

    // MARK: Connection

    public static let enginePreferenceDefaultsKey = "Ink2Text.enginePreference"

    public private(set) var enginePreference: EnginePreference = .automatic
    public private(set) var activeBackend: ActiveEngineBackend?
    public private(set) var coreMLModelURL: URL?
    /// Explains a backend fallback, such as a missing Core ML model.
    public private(set) var engineNotice: String?
    public private(set) var connection: Connection = .offline
    public private(set) var correctionSummary: CorrectionSummary?
    #if os(macOS)
    public private(set) var bridgeConfiguration: BridgeProcess.Configuration?
    private var stopBridge: (@Sendable () -> Void)?
    private let bridgeLauncher: @Sendable (BridgeProcess.Configuration) async throws -> BridgeLaunch
    #endif
    public private(set) var remoteDisplayName: String?
    private var engine: (any InkRecognitionEngine)?
    private let defaults: UserDefaults
    private let modelLookup: @Sendable ([String: String]) -> URL?
    private let nativeEngineFactory: @Sendable (URL) throws -> any InkRecognitionEngine
    private var connectionGeneration = 0
    private var isConnecting = false

    // MARK: History

    private var undoStack: [[InkStroke]] = []
    private var redoStack: [[InkStroke]] = []
    private var recognizerTask: Task<Void, Never>?
    private var recognitionGeneration = 0
    private var isRestoringDocument = false
    /// Manual locks already pushed into the connected engine for the current
    /// document; cleared on new/load/disconnect so saved locks are
    /// re-applied to a restored drawing or a reconnected engine.
    private var appliedManualLocks: [String: String] = [:]

    public convenience init(
        engine: (any InkRecognitionEngine)? = nil,
        defaults: UserDefaults = .standard
    ) {
        #if os(macOS)
        self.init(
            engine: engine,
            defaults: defaults,
            modelLookup: { InkCoreMLModelLocator.defaultModelURL(environment: $0) },
            nativeEngineFactory: { url in try InkNativeEngine(modelURL: url) },
            bridgeLauncher: { configuration in
                let process = BridgeProcess(configuration: configuration)
                let handshake = try await process.start()
                let client = try LoopbackBridgeClient(handshake: handshake)
                return BridgeLaunch(engine: client, stop: { process.stop() })
            }
        )
        #else
        self.init(
            engine: engine,
            defaults: defaults,
            modelLookup: { InkCoreMLModelLocator.defaultModelURL(environment: $0) },
            nativeEngineFactory: { url in try InkNativeEngine(modelURL: url) }
        )
        #endif
    }

    #if os(macOS)
    init(
        engine: (any InkRecognitionEngine)? = nil,
        defaults: UserDefaults = .standard,
        modelLookup: @escaping @Sendable ([String: String]) -> URL?,
        nativeEngineFactory: @escaping @Sendable (URL) throws -> any InkRecognitionEngine,
        bridgeLauncher: @escaping @Sendable (BridgeProcess.Configuration) async throws -> BridgeLaunch
    ) {
        self.defaults = defaults
        self.enginePreference = EnginePreference(
            rawValue: defaults.string(forKey: Self.enginePreferenceDefaultsKey) ?? ""
        ) ?? .automatic
        self.modelLookup = modelLookup
        self.nativeEngineFactory = nativeEngineFactory
        self.bridgeLauncher = bridgeLauncher
        self.engine = engine
        if engine != nil {
            connection = .ready(
                BridgeHealth(
                    status: "ok",
                    version: Ink2TextVersion.semantic,
                    protocolVersion: Ink2TextVersion.protocolVersion,
                    modelLoaded: true
                )
            )
        }
    }
    #else
    init(
        engine: (any InkRecognitionEngine)? = nil,
        defaults: UserDefaults = .standard,
        modelLookup: @escaping @Sendable ([String: String]) -> URL?,
        nativeEngineFactory: @escaping @Sendable (URL) throws -> any InkRecognitionEngine
    ) {
        self.defaults = defaults
        self.enginePreference = EnginePreference(
            rawValue: defaults.string(forKey: Self.enginePreferenceDefaultsKey) ?? ""
        ) ?? .automatic
        self.modelLookup = modelLookup
        self.nativeEngineFactory = nativeEngineFactory
        self.engine = engine
        if engine != nil {
            connection = .ready(
                BridgeHealth(
                    status: "ok",
                    version: Ink2TextVersion.semantic,
                    protocolVersion: Ink2TextVersion.protocolVersion,
                    modelLoaded: true
                )
            )
        }
    }
    #endif

    // MARK: Derived state

    /// Text shown to the user: an explicit free-form edit wins over live
    /// recognition. Otherwise active manual locks are overlaid on the
    /// recognised text so in-place edits display immediately while the engine
    /// refreshes.
    public var text: String {
        if let textOverride { return textOverride }
        guard let recognition else { return "" }
        return CharacterTextEdit.applying(locks: manualLocks, to: recognition)
            ?? recognition.text
    }

    /// Whether a whole-document free-form edit is active.
    public var isTextEdited: Bool { textOverride != nil }

    /// File name without the extension, for save panels and menus.
    public var documentName: String {
        documentURL?.deletingPathExtension().lastPathComponent ?? "Untitled"
    }

    /// Window title with a lightweight unsaved marker.
    public var windowTitle: String {
        let name = documentURL?.lastPathComponent ?? "Untitled"
        return hasUnsavedChanges ? "\(name) — Edited" : name
    }

    /// Replace the displayed text with a local, free-form whole-document edit.
    public func setTextOverride(_ value: String) {
        textOverride = value
        markDirty(force: true)
    }

    /// Apply text typed into the live panel.
    ///
    /// In-place replacements of recognised non-space characters preserve the
    /// assembled spaces and line breaks, so those edits become explicit manual
    /// locks for the active engine (which also learns local correction
    /// prototypes). Insertions, deletions, line or space changes, non-ASCII
    /// input, disconnected engines, and edits made after a free-form override
    /// remain whole-document free-form edits through `textOverride`.
    public func editText(_ value: String) {
        guard value != text else { return }
        guard textOverride == nil,
              engine != nil,
              let recognition else {
            setTextOverride(value)
            return
        }
        switch CharacterTextEdit.outcome(
            from: text,
            to: value,
            recognition: recognition
        ) {
        case .unchanged:
            return
        case let .locks(changes):
            applyTextLocks(changes)
        case .freeForm:
            setTextOverride(value)
        }
    }

    private func applyTextLocks(_ changes: [String: String]) {
        var changed = false
        for (characterID, char) in changes where manualLocks[characterID] != char {
            manualLocks[characterID] = char
            changed = true
        }
        guard changed else { return }
        markDirty(force: true)
        scheduleRecognition(immediately: true)
    }

    /// Return to the live recognised text.
    public func restoreRecognisedText() {
        guard textOverride != nil else { return }
        textOverride = nil
        markDirty(force: true)
    }

    public var characters: [InkCharacter] { recognition?.characters ?? [] }

    public var lines: [InkLine] { recognition?.lines ?? [] }

    public var warnings: [String] {
        var values = recognition?.warnings ?? []
        if let lastError {
            values.append(lastError)
        }
        return values
    }

    public var selectedCharacter: InkCharacter? {
        guard let recognition else { return nil }
        if let selectedCharacterID, let match = recognition.character(withID: selectedCharacterID) {
            return match
        }
        return recognition.characters.last
    }

    public var modelView: ModelView? {
        guard let character = selectedCharacter else { return nil }
        return ModelView(
            character: character,
            status: status(for: character),
            glyph: modelGlyph(for: character.id)
        )
    }

    /// Re-render the selected cluster with the same segmenter options and
    /// renderer framing the active engine used, so the Model view shows the
    /// actual 64x64 input instead of a client-side bounding-box approximation.
    private func modelGlyph(for characterID: String) -> InkGlyph? {
        guard !strokes.isEmpty else { return nil }
        let document = makeDocument()
        let lines = InkSegmenter.segment(
            document,
            spaceRatio: options.spaceRatio
                ?? InkRecognitionOptions.defaultSpaceRatio,
            charGapRatio: options.charGapRatio
                ?? InkRecognitionOptions.defaultCharGapRatio,
            lineGapRatio: options.lineGapRatio
                ?? InkRecognitionOptions.defaultLineGapRatio
        )
        guard let cluster = lines
            .flatMap(\.characters)
            .first(where: { $0.id == characterID }) else {
            return nil
        }
        return InkGlyphRenderer.render(cluster)
    }

    public var canUndo: Bool { !undoStack.isEmpty }
    public var canRedo: Bool { !redoStack.isEmpty }
    public var isBusy: Bool { phase != .idle }
    public var canApplyOverrides: Bool { engine != nil }
    public var learnedCorrectionCount: Int { correctionSummary?.count ?? 0 }
    public var hasLearnedCorrections: Bool { learnedCorrectionCount > 0 }

    public var hasCustomSegmentation: Bool {
        options.spaceRatio != nil
            || options.charGapRatio != nil
            || options.lineGapRatio != nil
    }

    /// Remove all segmentation overrides so the bridge defaults apply again.
    public func resetSegmentationOptions() {
        options.spaceRatio = nil
        options.charGapRatio = nil
        options.lineGapRatio = nil
    }

    public var engineVersion: String? {
        if case let .ready(health) = connection { return health.version }
        return nil
    }

    public var displayName: String {
        remoteDisplayName ?? Ink2TextVersion.displayName
    }

    public func status(for character: InkCharacter) -> ModelStatus {
        guard !character.candidates.isEmpty else { return .blank }
        let threshold = options.lockThreshold ?? 0.95
        return character.confidence >= threshold ? .confident : .unsure
    }

    // MARK: Drawing edits

    public func addStroke(points: [InkPoint], width: Double? = nil) {
        guard !points.isEmpty else { return }
        addStroke(InkStroke(width: width ?? clampedBrushWidth, points: points))
    }

    public func addStroke(_ stroke: InkStroke) {
        guard !stroke.points.isEmpty else { return }
        undoStack.append(strokes)
        if undoStack.count > 60 { undoStack.removeFirst(undoStack.count - 60) }
        redoStack.removeAll()
        strokes.append(stroke)
        markDirty(force: true)
        scheduleRecognition()
    }

    public func undo() {
        guard let previous = undoStack.popLast() else { return }
        redoStack.append(strokes)
        strokes = previous
        markDirty(force: true)
        afterGeometryChange()
    }

    public func redo() {
        guard let next = redoStack.popLast() else { return }
        undoStack.append(strokes)
        strokes = next
        markDirty(force: true)
        afterGeometryChange()
    }

    public func clearCanvas() {
        guard !strokes.isEmpty else { return }
        undoStack.append(strokes)
        redoStack.removeAll()
        strokes = []
        recognition = nil
        textOverride = nil
        selectedCharacterID = nil
        cancelRecognition()
        phase = .idle
        markDirty(force: true)
    }

    public func clearText() {
        if textOverride != nil { markDirty(force: true) }
        recognition = nil
        textOverride = nil
        selectedCharacterID = nil
        cancelRecognition()
        phase = .idle
    }

    /// Start a fresh drawing. Changing the document id keeps higher-level
    /// character locks from leaking between canvases.
    public func newDocument() {
        cancelRecognition()
        strokes = []
        undoStack.removeAll()
        redoStack.removeAll()
        recognition = nil
        textOverride = nil
        manualLocks.removeAll()
        appliedManualLocks.removeAll()
        selectedCharacterID = nil
        lastError = nil
        phase = .idle
        documentID = UUID().uuidString
        canvasWidth = 2400
        canvasHeight = 1600
        documentURL = nil
        hasUnsavedChanges = false
    }

    /// Replace the current drawing with a validated local file.
    ///
    /// A fresh runtime document id is assigned so character locks from the
    /// previous canvas cannot leak into the opened drawing. The file URL is
    /// kept for subsequent saves and window titles.
    public func load(_ file: InkDocumentFile, from url: URL? = nil) throws {
        try file.validate()
        cancelRecognition()
        isRestoringDocument = true
        defer { isRestoringDocument = false }

        canvasWidth = file.document.width
        canvasHeight = file.document.height
        brushWidth = min(max(file.document.brushSize, 1), 40)
        options = file.options ?? .studio
        strokes = file.document.strokes
        textOverride = file.textOverride
        manualLocks = file.manualLocks ?? [:]
        appliedManualLocks.removeAll()
        documentID = UUID().uuidString
        documentURL = url
        hasUnsavedChanges = false
        undoStack.removeAll()
        redoStack.removeAll()
        recognition = nil
        selectedCharacterID = nil
        lastError = nil
        phase = .idle

        if !strokes.isEmpty {
            scheduleRecognition()
        }
    }

    /// Snapshot the current state for local saving.
    public func documentFile() -> InkDocumentFile {
        InkDocumentFile(
            document: makeDocument(),
            textOverride: textOverride,
            options: options,
            manualLocks: manualLocks.isEmpty ? nil : manualLocks
        )
    }

    /// Record a successful save and clear the unsaved marker.
    public func markSaved(to url: URL) {
        documentURL = url
        hasUnsavedChanges = false
    }

    public var clampedBrushWidth: Double {
        min(max(brushWidth, 1), 40)
    }

    public func makeDocument() -> InkCanvasDocument {
        InkCanvasDocument(
            documentID: documentID,
            width: canvasWidth,
            height: canvasHeight,
            brushSize: clampedBrushWidth,
            strokes: strokes
        )
    }

    private func markDirty(force: Bool = false) {
        guard !isRestoringDocument else { return }
        guard force || !strokes.isEmpty || textOverride != nil else { return }
        hasUnsavedChanges = true
    }

    private func afterGeometryChange() {
        if strokes.isEmpty {
            recognition = nil
            selectedCharacterID = nil
            cancelRecognition()
            phase = .idle
        } else {
            scheduleRecognition()
        }
    }

    // MARK: Recognition scheduling

    public func scheduleRecognition(immediately: Bool = false) {
        cancelRecognition()
        guard engine != nil, !strokes.isEmpty else { return }

        let document = makeDocument()
        let delay = debounce
        let generation = recognitionGeneration
        phase = .waiting

        recognizerTask = Task { @MainActor [weak self] in
            if !immediately {
                do {
                    try await Task.sleep(for: delay)
                } catch {
                    return
                }
            }
            guard !Task.isCancelled else { return }
            await self?.performRecognition(document, generation: generation)
        }
    }

    private func cancelRecognition() {
        recognitionGeneration &+= 1
        recognizerTask?.cancel()
        recognizerTask = nil
        phase = .idle
    }

    private func performRecognition(
        _ document: InkCanvasDocument,
        generation: Int
    ) async {
        guard let engine,
              document.documentID == documentID,
              generation == recognitionGeneration else { return }
        phase = .recognizing
        do {
            let appliedLocks = try await applyPendingManualLocks(
                to: engine,
                documentID: document.documentID,
                generation: generation
            )
            guard document.documentID == documentID,
                  generation == recognitionGeneration,
                  !Task.isCancelled else { return }
            if appliedLocks {
                Task { @MainActor [weak self] in
                    await self?.refreshCorrections()
                }
            }
            let result = try await engine.recognize(document, options: options)
            guard document.documentID == documentID,
                  generation == recognitionGeneration else { return }
            recognition = result
            lastError = nil
            phase = .idle
            if selectedCharacterID == nil
                || result.character(withID: selectedCharacterID ?? "") == nil {
                selectedCharacterID = result.characters.last?.id
            }
        } catch {
            guard document.documentID == documentID,
                  generation == recognitionGeneration else { return }
            phase = .idle
            lastError = error.localizedDescription
        }
    }

    /// Push saved manual locks into the connected engine before recognition.
    /// Re-running is safe: each map only tracks locks already sent for the
    /// current engine/document, and the engine treats duplicate locks as
    /// idempotent overrides.
    private func applyPendingManualLocks(
        to engine: any InkRecognitionEngine,
        documentID targetDocument: String,
        generation: Int
    ) async throws -> Bool {
        var applied = false
        let stale = appliedManualLocks
            .filter { manualLocks[$0.key] != $0.value }
            .sorted { $0.key < $1.key }
        for (characterID, _) in stale {
            guard documentID == targetDocument,
                  generation == recognitionGeneration,
                  !Task.isCancelled else { return applied }
            try await engine.unlockCharacter(
                documentID: targetDocument,
                characterID: characterID
            )
            guard documentID == targetDocument,
                  generation == recognitionGeneration,
                  !Task.isCancelled else { return applied }
            appliedManualLocks.removeValue(forKey: characterID)
            applied = true
        }

        let pending = manualLocks
            .filter { appliedManualLocks[$0.key] != $0.value }
            .sorted { $0.key < $1.key }
        for (characterID, char) in pending {
            guard documentID == targetDocument,
                  generation == recognitionGeneration,
                  !Task.isCancelled else { return applied }
            guard manualLocks[characterID] == char else { continue }
            try await engine.lockCharacter(
                documentID: targetDocument,
                characterID: characterID,
                char: char
            )
            guard documentID == targetDocument,
                  generation == recognitionGeneration,
                  !Task.isCancelled else { return applied }
            if manualLocks[characterID] == char {
                appliedManualLocks[characterID] = char
                applied = true
            }
        }
        return applied
    }

    public func selectCharacter(id: String?) {
        selectedCharacterID = id
    }

    /// Lock the selected character to one of the model's guesses on the
    /// Python side, then refresh recognition so the new text is shown.
    public func chooseAlternative(_ candidate: InkCandidate) async {
        await lockSelectedCharacter(candidate.char)
    }

    /// Lock the selected character to any printable non-space ASCII glyph,
    /// including one the model did not propose.
    public func chooseCharacter(_ raw: String) async {
        guard raw.count == 1, let scalar = raw.unicodeScalars.first,
              (0x21...0x7E).contains(scalar.value) else {
            lastError = "Enter one printable ASCII character (not a space)."
            return
        }
        await lockSelectedCharacter(raw)
    }

    private func lockSelectedCharacter(_ char: String) async {
        guard let engine, let character = selectedCharacter else { return }
        let targetDocument = documentID
        let generation = connectionGeneration
        do {
            try await engine.lockCharacter(
                documentID: targetDocument,
                characterID: character.id,
                char: char
            )
            guard documentID == targetDocument else { return }
            let sameConnection = generation == connectionGeneration
            if sameConnection {
                lastError = nil
                selectedCharacterID = character.id
                appliedManualLocks[character.id] = char
            }
            if manualLocks[character.id] != char {
                manualLocks[character.id] = char
                markDirty(force: true)
            }
            if sameConnection {
                await refreshCorrections()
                guard documentID == targetDocument,
                      generation == connectionGeneration else { return }
            }
            scheduleRecognition(immediately: true)
        } catch {
            guard documentID == targetDocument,
                  generation == connectionGeneration else { return }
            lastError = error.localizedDescription
        }
    }

    /// Drop a lock so the character is decoded and locked automatically again.
    public func releaseLock() async {
        guard let engine, let character = selectedCharacter else { return }
        let targetDocument = documentID
        let generation = connectionGeneration
        do {
            try await engine.unlockCharacter(
                documentID: targetDocument,
                characterID: character.id
            )
            guard documentID == targetDocument else { return }
            let sameConnection = generation == connectionGeneration
            if sameConnection {
                lastError = nil
                selectedCharacterID = character.id
                appliedManualLocks.removeValue(forKey: character.id)
            }
            if manualLocks.removeValue(forKey: character.id) != nil {
                markDirty(force: true)
            }
            if sameConnection {
                await refreshCorrections()
                guard documentID == targetDocument,
                      generation == connectionGeneration else { return }
            }
            scheduleRecognition(immediately: true)
        } catch {
            guard documentID == targetDocument,
                  generation == connectionGeneration else { return }
            lastError = error.localizedDescription
        }
    }

    /// Replace the local correction statistics with the engine's latest view.
    public func refreshCorrections() async {
        guard let engine else {
            correctionSummary = nil
            return
        }
        let generation = connectionGeneration
        do {
            let summary = try await engine.corrections()
            guard generation == connectionGeneration else { return }
            correctionSummary = summary
        } catch {
            // Statistics are diagnostic; a transient failure should not
            // interrupt recognition or erase the last known summary.
        }
    }

    /// Forget every correction prototype learned from manual overrides.
    public func clearLearnedCorrections() async {
        guard let engine else { return }
        let targetDocument = documentID
        let generation = connectionGeneration
        do {
            try await engine.clearCorrections()
            guard generation == connectionGeneration else { return }
            lastError = nil
            if documentID != targetDocument {
                await refreshCorrections()
                return
            }
            await refreshCorrections()
            guard documentID == targetDocument,
                  generation == connectionGeneration else { return }
            if !strokes.isEmpty {
                scheduleRecognition(immediately: true)
            }
        } catch {
            guard documentID == targetDocument,
                  generation == connectionGeneration else { return }
            lastError = error.localizedDescription
        }
    }

    // MARK: Connection lifecycle

    public func connectIfNeeded() async {
        guard engine == nil, !isConnecting else { return }
        let generation = beginConnection()
        connection = .connecting
        lastError = nil
        engineNotice = nil

        let environment = ProcessInfo.processInfo.environment
        let modelURL = modelLookup(environment)
        coreMLModelURL = modelURL

        switch enginePreference {
        case .nativeCoreML:
            guard let modelURL else {
                finishFailure(
                    "No Core ML model was found. Export one with `make export-coreml` or set INK2TEXT_COREML.",
                    generation: generation
                )
                return
            }
            do {
                try await activateNative(modelURL: modelURL, generation: generation)
            } catch {
                guard generation == connectionGeneration else { return }
                finishFailure(
                    "Could not start the native Core ML engine: \(error.localizedDescription)",
                    generation: generation
                )
            }
        case .pythonBridge:
            await connectDefaultBridge(generation: generation)
        case .automatic:
            if let modelURL {
                do {
                    try await activateNative(modelURL: modelURL, generation: generation)
                    return
                } catch {
                    guard generation == connectionGeneration else { return }
                    engineNotice = "Native Core ML failed: \(error.localizedDescription). Falling back to the Python bridge."
                }
            } else {
                engineNotice = "No Core ML model was found; using the Python bridge."
            }
            await connectDefaultBridge(generation: generation)
        }
    }

    #if os(macOS)
    public func connect(using configuration: BridgeProcess.Configuration) async {
        guard engine == nil, !isConnecting else { return }
        let generation = beginConnection()
        connection = .connecting
        lastError = nil
        engineNotice = nil
        do {
            try await activateBridge(using: configuration, generation: generation)
        } catch {
            guard generation == connectionGeneration else { return }
            finishFailure(error.localizedDescription, generation: generation)
        }
    }
    #endif

    public func reconnect() async {
        #if os(macOS)
        let configuration = bridgeConfiguration
        let preference = enginePreference
        disconnect()
        if preference == .pythonBridge, let configuration {
            await connect(using: configuration)
        } else {
            await connectIfNeeded()
        }
        #else
        disconnect()
        await connectIfNeeded()
        #endif
    }

    public func setEnginePreference(_ preference: EnginePreference) async {
        guard preference != enginePreference else { return }
        enginePreference = preference
        defaults.set(preference.rawValue, forKey: Self.enginePreferenceDefaultsKey)
        disconnect()
        await connectIfNeeded()
    }

    public func disconnect() {
        connectionGeneration &+= 1
        isConnecting = false
        cancelRecognition()
        #if os(macOS)
        stopBridge?()
        stopBridge = nil
        #endif
        engine = nil
        appliedManualLocks.removeAll()
        activeBackend = nil
        engineNotice = nil
        connection = .offline
        correctionSummary = nil
    }

    /// Called when the app terminates so no orphaned Python process remains.
    public func shutdown() {
        disconnect()
    }

    // MARK: Engine activation

    private func beginConnection() -> Int {
        connectionGeneration &+= 1
        isConnecting = true
        return connectionGeneration
    }

    private func finishFailure(_ message: String, generation: Int) {
        guard generation == connectionGeneration else { return }
        isConnecting = false
        connection = .failed(message)
    }

    private func activateNative(modelURL: URL, generation: Int) async throws {
        let factory = nativeEngineFactory
        let native = try await Task.detached(priority: .userInitiated) {
            try factory(modelURL)
        }.value
        guard generation == connectionGeneration else {
            throw CancellationError()
        }

        async let pendingHealth = native.health()
        async let pendingVersion = native.version()
        async let pendingSummary = native.corrections()
        let (health, info, summary) = try await (
            pendingHealth, pendingVersion, pendingSummary
        )
        guard generation == connectionGeneration else {
            throw CancellationError()
        }

        engine = native
        activeBackend = .nativeCoreML
        remoteDisplayName = info.display
        correctionSummary = summary
        connection = .ready(health)
        isConnecting = false
        if !strokes.isEmpty {
            scheduleRecognition(immediately: true)
        }
    }

    private func connectDefaultBridge(generation: Int) async {
        #if os(macOS)
        do {
            let configuration = try await Task.detached(priority: .userInitiated) {
                try BridgeLocator.defaultConfiguration()
            }.value
            guard generation == connectionGeneration else { return }
            try await activateBridge(using: configuration, generation: generation)
        } catch {
            guard generation == connectionGeneration else { return }
            finishFailure(error.localizedDescription, generation: generation)
        }
        #else
        finishFailure("The Python bridge is not available on this platform.", generation: generation)
        #endif
    }

    #if os(macOS)
    private func activateBridge(
        using configuration: BridgeProcess.Configuration,
        generation: Int
    ) async throws {
        bridgeConfiguration = configuration
        let launched = try await bridgeLauncher(configuration)
        let health: BridgeHealth
        let info: BridgeVersionInfo
        let summary: CorrectionSummary
        do {
            async let pendingHealth = launched.engine.health()
            async let pendingVersion = launched.engine.version()
            async let pendingSummary = launched.engine.corrections()
            (health, info, summary) = try await (
                pendingHealth, pendingVersion, pendingSummary
            )
        } catch {
            launched.stop()
            throw error
        }
        guard generation == connectionGeneration else {
            launched.stop()
            throw CancellationError()
        }

        stopBridge = launched.stop
        engine = launched.engine
        activeBackend = .pythonBridge
        remoteDisplayName = info.display
        correctionSummary = summary
        connection = .ready(health)
        isConnecting = false
        if !strokes.isEmpty {
            scheduleRecognition(immediately: true)
        }
    }
    #endif
}
