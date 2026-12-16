import Foundation

#if os(macOS)

/// Locates a Python interpreter and the repository root so the app can launch
/// `python -m ink2text.bridge --serve` during development.
public enum BridgeLocator {
    /// Known interpreter locations, most specific first. `python.org` and
    /// Homebrew installs carry Pillow, which the bridge imports.
    public static let interpreterCandidates = [
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
        "/usr/bin/python3",
    ]

    public static func pythonExecutable(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL? {
        if let override = environment["INK2TEXT_PYTHON"], !override.isEmpty {
            let url = URL(fileURLWithPath: (override as NSString).expandingTildeInPath)
            if FileManager.default.isExecutableFile(atPath: url.path) {
                return url
            }
        }

        let available = interpreterCandidates
            .filter { FileManager.default.isExecutableFile(atPath: $0) }
            .map { URL(fileURLWithPath: $0) }
        // Prefer an interpreter that already has Pillow, which the bridge
        // imports at startup. Otherwise return the first one so the bridge
        // can report the missing dependency itself.
        return available.first(where: canImportPillow) ?? available.first
    }

    private static func canImportPillow(_ executable: URL) -> Bool {
        let process = Process()
        process.executableURL = executable
        process.arguments = ["-c", "import PIL"]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            return false
        }
        process.waitUntilExit()
        return process.terminationStatus == 0
    }

    /// Walk up from the working directory, the bundle, and `INK2TEXT_ROOT`
    /// until a directory containing `ink2text/version.py` is found.
    public static func projectRoot(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        additionalStarts: [URL] = []
    ) -> URL? {
        var starts: [URL] = []
        if let override = environment["INK2TEXT_ROOT"], !override.isEmpty {
            starts.append(URL(fileURLWithPath: (override as NSString).expandingTildeInPath))
        }
        starts.append(URL(fileURLWithPath: FileManager.default.currentDirectoryPath))
        starts.append(Bundle.main.bundleURL)
        starts.append(contentsOf: additionalStarts)

        let fileManager = FileManager.default
        for start in starts {
            var directory = start
            for _ in 0..<12 {
                let marker = directory.appendingPathComponent("ink2text/version.py")
                if fileManager.fileExists(atPath: marker.path) {
                    return directory
                }
                let parent = directory.deletingLastPathComponent()
                if parent.path == directory.path {
                    break
                }
                directory = parent
            }
        }
        return nil
    }

    /// The checkpoint the app hands to the bridge. `INK2TEXT_CHECKPOINT` wins
    /// when the file exists; otherwise `inknet_byclass.pth` beside the
    /// package is used if it has been trained.
    public static func checkpointURL(
        in root: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL? {
        let fileManager = FileManager.default
        if let override = environment["INK2TEXT_CHECKPOINT"], !override.isEmpty {
            let url = URL(fileURLWithPath: (override as NSString).expandingTildeInPath)
            if fileManager.fileExists(atPath: url.path) {
                return url
            }
        }
        let defaultURL = root.appendingPathComponent("inknet_byclass.pth")
        return fileManager.fileExists(atPath: defaultURL.path) ? defaultURL : nil
    }

    public static func defaultConfiguration(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> BridgeProcess.Configuration {
        guard let python = pythonExecutable(environment: environment) else {
            throw BridgeError.launch(
                "Python 3 was not found. Set INK2TEXT_PYTHON to an interpreter path."
            )
        }
        guard let root = projectRoot(environment: environment) else {
            throw BridgeError.launch(
                "The Ink2Text repository was not found. Set INK2TEXT_ROOT to the repository folder."
            )
        }
        return BridgeProcess.Configuration(
            pythonExecutable: python,
            workingDirectory: root,
            checkpoint: checkpointURL(in: root, environment: environment)
        )
    }
}

/// Supervises the Python bridge child process and reads its handshake.
public final class BridgeProcess: @unchecked Sendable {
    public struct Configuration: Sendable, Equatable {
        public var pythonExecutable: URL
        public var workingDirectory: URL
        public var checkpoint: URL?
        public var extraArguments: [String]
        public var environment: [String: String]

        public init(
            pythonExecutable: URL,
            workingDirectory: URL,
            checkpoint: URL? = nil,
            extraArguments: [String] = [],
            environment: [String: String] = [:]
        ) {
            self.pythonExecutable = pythonExecutable
            self.workingDirectory = workingDirectory
            self.checkpoint = checkpoint
            self.extraArguments = extraArguments
            self.environment = environment
        }

        public var arguments: [String] {
            var arguments = ["-u", "-m", "ink2text.bridge", "--serve", "--quiet"]
            if let checkpoint {
                arguments += ["--checkpoint", checkpoint.path]
            }
            arguments += extraArguments
            return arguments
        }

        var processEnvironment: [String: String] {
            var values = ProcessInfo.processInfo.environment
            values["PYTHONUNBUFFERED"] = "1"
            let existing = values["PYTHONPATH"].map { ":\($0)" } ?? ""
            values["PYTHONPATH"] = workingDirectory.path + existing
            for (key, value) in environment {
                values[key] = value
            }
            return values
        }
    }

    private let configuration: Configuration
    private let lock = NSLock()
    private let stdoutPipe = Pipe()
    private let stderrPipe = Pipe()

    private var process: Process?
    private var continuation: CheckedContinuation<BridgeHandshake, Error>?
    private var storedHandshake: BridgeHandshake?
    private var stdoutBuffer = Data()
    private var stderrTail = ""
    private var stderrBuffer = Data()

    public init(configuration: Configuration) {
        self.configuration = configuration
    }

    public var handshake: BridgeHandshake? {
        lock.lock()
        defer { lock.unlock() }
        return storedHandshake
    }

    /// Start the bridge and wait for the handshake line.
    public func start() async throws -> BridgeHandshake {
        if let state = startState() {
            switch state {
            case let .ready(handshake):
                return handshake
            case .alreadyStarting:
                throw BridgeError.launch("The engine is already starting.")
            }
        }

        return try await withCheckedThrowingContinuation { continuation in
            install(continuation)
            do {
                try launch()
            } catch {
                finish(.failure(error))
            }
        }
    }

    private enum StartState {
        case ready(BridgeHandshake)
        case alreadyStarting
    }

    private func startState() -> StartState? {
        lock.lock()
        defer { lock.unlock() }
        if let storedHandshake { return .ready(storedHandshake) }
        if continuation != nil { return .alreadyStarting }
        return nil
    }

    private func install(_ pending: CheckedContinuation<BridgeHandshake, Error>) {
        lock.lock()
        continuation = pending
        lock.unlock()
    }

    /// Stop the child process. Safe to call more than once.
    public func stop() {
        lock.lock()
        let running = process
        process = nil
        storedHandshake = nil
        lock.unlock()

        stdoutPipe.fileHandleForReading.readabilityHandler = nil
        stderrPipe.fileHandleForReading.readabilityHandler = nil
        running?.terminationHandler = nil
        guard let running, running.isRunning else { return }
        running.terminate()
        DispatchQueue.global().async {
            running.waitUntilExit()
        }
    }

    private func launch() throws {
        let process = Process()
        process.executableURL = configuration.pythonExecutable
        process.arguments = configuration.arguments
        process.currentDirectoryURL = configuration.workingDirectory
        process.environment = configuration.processEnvironment
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe
        process.standardInput = FileHandle.nullDevice

        process.terminationHandler = { [weak self] finished in
            self?.handleExit(status: finished.terminationStatus)
        }

        stdoutPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            self?.consumeStdout(data)
        }

        stderrPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            self?.consumeStderr(data)
        }

        do {
            try process.run()
        } catch {
            throw BridgeError.launch(error.localizedDescription)
        }

        lock.lock()
        self.process = process
        lock.unlock()
    }

    private func consumeStdout(_ data: Data) {
        lock.lock()
        stdoutBuffer.append(data)
        var handshake: BridgeHandshake?
        while let newline = stdoutBuffer.firstIndex(of: 0x0A) {
            let line = Data(stdoutBuffer[stdoutBuffer.startIndex..<newline])
            stdoutBuffer.removeSubrange(stdoutBuffer.startIndex...newline)
            guard !line.isEmpty else { continue }
            if handshake == nil,
               let decoded = try? JSONDecoder().decode(BridgeHandshake.self, from: line),
               !decoded.token.isEmpty {
                handshake = decoded
            }
        }
        lock.unlock()

        if let handshake {
            finish(.success(handshake))
        }
    }

    private func consumeStderr(_ data: Data) {
        lock.lock()
        stderrBuffer.append(data)
        if stderrBuffer.count > 8_000 {
            stderrBuffer.removeFirst(stderrBuffer.count - 8_000)
        }
        stderrTail = String(decoding: stderrBuffer, as: UTF8.self)
        lock.unlock()
    }

    private func handleExit(status: Int32) {
        lock.lock()
        let tail = stderrTail.trimmingCharacters(in: .whitespacesAndNewlines)
        let hadHandshake = storedHandshake != nil
        lock.unlock()
        guard !hadHandshake else { return }
        let detail = tail.isEmpty ? "Exit status \(status)." : tail
        finish(.failure(BridgeError.processExited(detail)))
    }

    private func finish(_ result: Result<BridgeHandshake, Error>) {
        lock.lock()
        let pending = continuation
        continuation = nil
        if case let .success(handshake) = result {
            storedHandshake = handshake
        }
        lock.unlock()
        pending?.resume(with: result)
    }
}

#endif
