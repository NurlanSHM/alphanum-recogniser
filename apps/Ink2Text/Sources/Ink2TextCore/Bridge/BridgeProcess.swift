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

    private var process: Process?
    private var continuation: CheckedContinuation<BridgeHandshake, Error>?
    private var storedHandshake: BridgeHandshake?
    private var stdoutPipe: Pipe?
    private var stderrPipe: Pipe?
    private var stdoutBuffer = Data()
    private var stderrTail = ""
    private var stderrBuffer = Data()
    /// Incremented on every start, stop, or child exit. Late callbacks from a
    /// previous process or a cancelled start carry an older generation and are
    /// ignored.
    private var lifecycleGeneration: UInt64 = 0

    public init(configuration: Configuration) {
        self.configuration = configuration
    }

    deinit {
        stop()
    }

    public var handshake: BridgeHandshake? {
        lock.lock()
        defer { lock.unlock() }
        return storedHandshake
    }

    /// Start the bridge and wait for the handshake line.
    public func start() async throws -> BridgeHandshake {
        try await withCheckedThrowingContinuation { pending in
            begin(pending)
        }
    }

    private func begin(_ pending: CheckedContinuation<BridgeHandshake, Error>) {
        lock.lock()
        if let storedHandshake {
            lock.unlock()
            pending.resume(returning: storedHandshake)
            return
        }
        if continuation != nil {
            lock.unlock()
            pending.resume(throwing: BridgeError.launch("The engine is already starting."))
            return
        }
        lifecycleGeneration &+= 1
        let generation = lifecycleGeneration
        continuation = pending
        stdoutBuffer.removeAll(keepingCapacity: true)
        stderrBuffer.removeAll(keepingCapacity: true)
        stderrTail = ""
        lock.unlock()

        do {
            try launch(generation: generation)
        } catch {
            finish(.failure(error), generation: generation)
        }
    }

    /// Stop the child process and fail any in-flight `start()`. Safe to call
    /// more than once and while a start is pending.
    public func stop() {
        lock.lock()
        lifecycleGeneration &+= 1
        let pending = continuation
        continuation = nil
        storedHandshake = nil
        let running = process
        process = nil
        let pipes = [stdoutPipe, stderrPipe].compactMap { $0 }
        stdoutPipe = nil
        stderrPipe = nil
        stdoutBuffer.removeAll(keepingCapacity: false)
        stderrBuffer.removeAll(keepingCapacity: false)
        stderrTail = ""
        lock.unlock()

        for pipe in pipes {
            pipe.fileHandleForReading.readabilityHandler = nil
        }
        running?.terminationHandler = nil
        if let running, running.isRunning {
            running.terminate()
            DispatchQueue.global().async {
                running.waitUntilExit()
            }
        }
        pending?.resume(throwing: BridgeError.processExited("The engine was stopped."))
    }

    private func launch(generation: UInt64) throws {
        let process = Process()
        process.executableURL = configuration.pythonExecutable
        process.arguments = configuration.arguments
        process.currentDirectoryURL = configuration.workingDirectory
        process.environment = configuration.processEnvironment
        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe
        process.standardInput = FileHandle.nullDevice

        process.terminationHandler = { [weak self] finished in
            self?.handleExit(finished, generation: generation)
        }

        stdoutPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            self?.consumeStdout(data, generation: generation)
        }

        stderrPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            self?.consumeStderr(data, generation: generation)
        }

        lock.lock()
        guard lifecycleGeneration == generation, continuation != nil else {
            lock.unlock()
            stdoutPipe.fileHandleForReading.readabilityHandler = nil
            stderrPipe.fileHandleForReading.readabilityHandler = nil
            throw BridgeError.processExited("The engine was stopped.")
        }
        self.process = process
        self.stdoutPipe = stdoutPipe
        self.stderrPipe = stderrPipe
        lock.unlock()

        do {
            try process.run()
        } catch {
            lock.lock()
            if self.process === process {
                self.process = nil
                self.stdoutPipe = nil
                self.stderrPipe = nil
            }
            lock.unlock()
            process.terminationHandler = nil
            stdoutPipe.fileHandleForReading.readabilityHandler = nil
            stderrPipe.fileHandleForReading.readabilityHandler = nil
            throw BridgeError.launch(error.localizedDescription)
        }

        // `stop()` can race with `run()` between the check above and launch.
        // If the start was cancelled, reap the just-launched child promptly.
        lock.lock()
        let isCurrent = lifecycleGeneration == generation && self.process === process
        if !isCurrent, self.process === process {
            self.process = nil
            self.stdoutPipe = nil
            self.stderrPipe = nil
        }
        lock.unlock()
        guard isCurrent else {
            process.terminationHandler = nil
            stdoutPipe.fileHandleForReading.readabilityHandler = nil
            stderrPipe.fileHandleForReading.readabilityHandler = nil
            if process.isRunning {
                process.terminate()
                DispatchQueue.global().async {
                    process.waitUntilExit()
                }
            }
            throw BridgeError.processExited("The engine was stopped.")
        }
    }

    private func consumeStdout(_ data: Data, generation: UInt64) {
        lock.lock()
        guard lifecycleGeneration == generation,
              storedHandshake == nil,
              continuation != nil else {
            lock.unlock()
            return
        }
        stdoutBuffer.append(data)
        var handshake: BridgeHandshake?
        while let newline = stdoutBuffer.firstIndex(of: 0x0A) {
            let line = Data(stdoutBuffer[stdoutBuffer.startIndex..<newline])
            stdoutBuffer.removeSubrange(stdoutBuffer.startIndex...newline)
            guard !line.isEmpty else { continue }
            if let decoded = try? JSONDecoder().decode(BridgeHandshake.self, from: line),
               !decoded.token.isEmpty {
                handshake = decoded
                break
            }
        }
        lock.unlock()

        if let handshake {
            finish(.success(handshake), generation: generation)
        }
    }

    private func consumeStderr(_ data: Data, generation: UInt64) {
        lock.lock()
        guard lifecycleGeneration == generation else {
            lock.unlock()
            return
        }
        stderrBuffer.append(data)
        if stderrBuffer.count > 8_000 {
            stderrBuffer.removeFirst(stderrBuffer.count - 8_000)
        }
        stderrTail = String(decoding: stderrBuffer, as: UTF8.self)
        lock.unlock()
    }

    private func handleExit(_ finished: Process, generation: UInt64) {
        lock.lock()
        guard lifecycleGeneration == generation else {
            lock.unlock()
            return
        }
        lifecycleGeneration &+= 1
        if process === finished {
            process = nil
            stdoutPipe = nil
            stderrPipe = nil
        }
        let hadHandshake = storedHandshake != nil
        storedHandshake = nil
        let pending = hadHandshake ? nil : continuation
        if !hadHandshake {
            continuation = nil
        }
        let tail = stderrTail.trimmingCharacters(in: .whitespacesAndNewlines)
        stdoutBuffer.removeAll(keepingCapacity: false)
        stderrBuffer.removeAll(keepingCapacity: false)
        stderrTail = ""
        lock.unlock()

        guard let pending else { return }
        let detail = tail.isEmpty ? "Exit status \(finished.terminationStatus)." : tail
        pending.resume(throwing: BridgeError.processExited(detail))
    }

    private func finish(_ result: Result<BridgeHandshake, Error>, generation: UInt64) {
        lock.lock()
        guard lifecycleGeneration == generation else {
            lock.unlock()
            return
        }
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
