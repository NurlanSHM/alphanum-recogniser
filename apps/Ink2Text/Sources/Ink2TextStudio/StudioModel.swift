import Foundation
import Ink2TextCore
import Observation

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
    }

    // MARK: Drawing

    public var brushWidth: Double = 6
    public let canvasWidth: Double = 2400
    public let canvasHeight: Double = 1600
    public private(set) var strokes: [InkStroke] = []
    public private(set) var documentID = UUID().uuidString

    // MARK: Recognition

    public var options = InkRecognitionOptions.studio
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
    public private(set) var phase: Phase = .idle
    public private(set) var lastError: String?
    public var selectedCharacterID: String?

    // MARK: Connection

    public private(set) var connection: Connection = .offline
    public private(set) var correctionSummary: CorrectionSummary?
    #if os(macOS)
    public private(set) var bridgeConfiguration: BridgeProcess.Configuration?
    #endif
    public private(set) var remoteDisplayName: String?
    #if os(macOS)
    private var bridge: BridgeProcess?
    #endif
    private var engine: (any InkRecognitionEngine)?

    // MARK: History

    private var undoStack: [[InkStroke]] = []
    private var redoStack: [[InkStroke]] = []
    private var recognizerTask: Task<Void, Never>?
    private var recognitionGeneration = 0

    public init(engine: (any InkRecognitionEngine)? = nil) {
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

    // MARK: Derived state

    /// Text shown to the user: an explicit edit wins over live recognition.
    public var text: String { textOverride ?? recognition?.text ?? "" }

    public var isTextEdited: Bool { textOverride != nil }

    /// Replace the displayed text with a local, free-form correction.
    public func setTextOverride(_ value: String) {
        textOverride = value
    }

    /// Return to the live recognised text.
    public func restoreRecognisedText() {
        textOverride = nil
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
        return ModelView(character: character, status: status(for: character))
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
        scheduleRecognition()
    }

    public func undo() {
        guard let previous = undoStack.popLast() else { return }
        redoStack.append(strokes)
        strokes = previous
        afterGeometryChange()
    }

    public func redo() {
        guard let next = redoStack.popLast() else { return }
        undoStack.append(strokes)
        strokes = next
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
    }

    public func clearText() {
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
        selectedCharacterID = nil
        lastError = nil
        phase = .idle
        documentID = UUID().uuidString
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
        do {
            try await engine.lockCharacter(
                documentID: targetDocument,
                characterID: character.id,
                char: char
            )
            guard documentID == targetDocument else { return }
            lastError = nil
            selectedCharacterID = character.id
            await refreshCorrections()
            scheduleRecognition(immediately: true)
        } catch {
            guard documentID == targetDocument else { return }
            lastError = error.localizedDescription
        }
    }

    /// Drop a lock so the character is decoded and locked automatically again.
    public func releaseLock() async {
        guard let engine, let character = selectedCharacter else { return }
        let targetDocument = documentID
        do {
            try await engine.unlockCharacter(
                documentID: targetDocument,
                characterID: character.id
            )
            guard documentID == targetDocument else { return }
            lastError = nil
            selectedCharacterID = character.id
            await refreshCorrections()
            scheduleRecognition(immediately: true)
        } catch {
            guard documentID == targetDocument else { return }
            lastError = error.localizedDescription
        }
    }

    /// Replace the local correction statistics with the engine's latest view.
    public func refreshCorrections() async {
        guard let engine else {
            correctionSummary = nil
            return
        }
        do {
            correctionSummary = try await engine.corrections()
        } catch {
            // Statistics are diagnostic; a transient failure should not
            // interrupt recognition or erase the last known summary.
        }
    }

    /// Forget every correction prototype learned from manual overrides.
    public func clearLearnedCorrections() async {
        guard let engine else { return }
        let targetDocument = documentID
        do {
            try await engine.clearCorrections()
            guard documentID == targetDocument else {
                await refreshCorrections()
                return
            }
            lastError = nil
            await refreshCorrections()
            if !strokes.isEmpty {
                scheduleRecognition(immediately: true)
            }
        } catch {
            guard documentID == targetDocument else { return }
            lastError = error.localizedDescription
        }
    }

    // MARK: Connection lifecycle

    public func connectIfNeeded() async {
        guard engine == nil else { return }
        #if os(macOS)
        do {
            let configuration = try await Task.detached(priority: .userInitiated) {
                try BridgeLocator.defaultConfiguration()
            }.value
            await connect(using: configuration)
        } catch {
            connection = .failed(error.localizedDescription)
        }
        #else
        connection = .failed("No recognition engine is installed in this build.")
        #endif
    }

    #if os(macOS)
    public func connect(using configuration: BridgeProcess.Configuration) async {
        guard engine == nil else { return }
        bridgeConfiguration = configuration
        connection = .connecting
        lastError = nil

        let process = BridgeProcess(configuration: configuration)
        do {
            let handshake = try await process.start()
            let client = LoopbackBridgeClient(handshake: handshake)
            async let health = client.health()
            async let info = client.version()
            async let summary = client.corrections()
            let (loadedHealth, versionInfo, correctionSnapshot) = try await (
                health, info, summary
            )
            bridge = process
            engine = client
            remoteDisplayName = versionInfo.display
            correctionSummary = correctionSnapshot
            connection = .ready(loadedHealth)
            if !strokes.isEmpty { scheduleRecognition(immediately: true) }
        } catch {
            process.stop()
            connection = .failed(error.localizedDescription)
        }
    }

    public func reconnect() async {
        let configuration = bridgeConfiguration
        disconnect()
        if let configuration {
            await connect(using: configuration)
        } else {
            await connectIfNeeded()
        }
    }

    public func disconnect() {
        cancelRecognition()
        bridge?.stop()
        bridge = nil
        engine = nil
        connection = .offline
        correctionSummary = nil
    }
    #else
    public func reconnect() async {
        await connectIfNeeded()
    }

    public func disconnect() {
        cancelRecognition()
        engine = nil
        connection = .offline
        correctionSummary = nil
    }
    #endif

    /// Called when the app terminates so no orphaned Python process remains.
    public func shutdown() {
        disconnect()
    }
}
