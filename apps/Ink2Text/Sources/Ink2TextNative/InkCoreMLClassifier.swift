import CoreML
import Foundation
import Ink2TextCore

/// The fixed input/output contract of the exported InkNet Core ML model.
public enum InkCoreMLContract {
    public static let inputName = "image_0_1"
    public static let outputName = "probabilities"
    public static let inputSize = 64
    public static let classCount = 95
    public static let environmentVariable = "INK2TEXT_COREML"
}

/// Minimal classifier interface used by the native engine and its tests.
public protocol InkGlyphClassifier: Sendable {
    var available: Bool { get }
    /// Opt in to reusing predictions for unchanged 64x64 crops.
    var cachesPredictions: Bool { get }
    func predict(_ glyph: InkGlyph, topK: Int) throws -> [InkCandidate]
}

public extension InkGlyphClassifier {
    var cachesPredictions: Bool { false }
}

/// Thin synchronous wrapper around a compiled Core ML InkNet model.
///
/// The model takes a raw `[0, 1]` 1x1x64x64 grayscale crop named
/// `image_0_1` and returns 95 softmax probabilities named `probabilities`;
/// normalisation and softmax are inside the exported graph.
public final class InkCoreMLClassifier: InkGlyphClassifier, @unchecked Sendable {
    public let modelURL: URL
    private let model: MLModel

    public var available: Bool { true }
    public var cachesPredictions: Bool { true }

    public init(modelURL: URL, computeUnits: MLComputeUnits = .all) throws {
        let path = modelURL.standardizedFileURL
        guard FileManager.default.fileExists(atPath: path.path) else {
            throw InkNativeError("Core ML model was not found at \(path.path)")
        }

        let compiledURL: URL
        if path.pathExtension == "mlpackage" {
            do {
                compiledURL = try MLModel.compileModel(at: path)
            } catch {
                throw InkNativeError(
                    "could not compile Core ML model: \(error.localizedDescription)"
                )
            }
        } else {
            compiledURL = path
        }

        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        let loaded: MLModel
        do {
            loaded = try MLModel(contentsOf: compiledURL, configuration: configuration)
        } catch {
            throw InkNativeError(
                "could not load Core ML model: \(error.localizedDescription)"
            )
        }

        let description = loaded.modelDescription
        guard let inputDescription = description
            .inputDescriptionsByName[InkCoreMLContract.inputName] else {
            throw InkNativeError(
                "Core ML model does not expose input '\(InkCoreMLContract.inputName)'"
            )
        }
        guard inputDescription.type == .multiArray,
              let inputConstraint = inputDescription.multiArrayConstraint else {
            throw InkNativeError(
                "Core ML input '\(InkCoreMLContract.inputName)' must be a multi-array"
            )
        }
        let expectedInputShape = [
            1,
            1,
            InkCoreMLContract.inputSize,
            InkCoreMLContract.inputSize,
        ]
        guard inputConstraint.shape.map({ $0.intValue }) == expectedInputShape else {
            throw InkNativeError(
                "Core ML input '\(InkCoreMLContract.inputName)' must have shape [1, 1, 64, 64]"
            )
        }
        guard inputConstraint.dataType == .float32 else {
            throw InkNativeError(
                "Core ML input '\(InkCoreMLContract.inputName)' must be float32"
            )
        }

        guard let outputDescription = description
            .outputDescriptionsByName[InkCoreMLContract.outputName] else {
            throw InkNativeError(
                "Core ML model does not expose output '\(InkCoreMLContract.outputName)'"
            )
        }
        guard outputDescription.type == .multiArray,
              let outputConstraint = outputDescription.multiArrayConstraint else {
            throw InkNativeError(
                "Core ML output '\(InkCoreMLContract.outputName)' must be a multi-array"
            )
        }
        guard outputConstraint.shape.map({ $0.intValue })
            == [1, InkCoreMLContract.classCount] else {
            throw InkNativeError(
                "Core ML output '\(InkCoreMLContract.outputName)' must have shape [1, 95]"
            )
        }
        guard outputConstraint.dataType == .float32 else {
            throw InkNativeError(
                "Core ML output '\(InkCoreMLContract.outputName)' must be float32"
            )
        }

        self.modelURL = path
        self.model = loaded
    }

    public convenience init(
        contentsOf url: URL,
        computeUnits: MLComputeUnits = .all
    ) throws {
        try self.init(modelURL: url, computeUnits: computeUnits)
    }

    /// Score one 64x64 crop and return candidates sorted by probability.
    public func predict(
        _ glyph: InkGlyph,
        topK: Int = InkCoreMLContract.classCount
    ) throws -> [InkCandidate] {
        let input: MLMultiArray
        do {
            input = try MLMultiArray(
                shape: [
                    1,
                    1,
                    NSNumber(value: InkCoreMLContract.inputSize),
                    NSNumber(value: InkCoreMLContract.inputSize),
                ],
                dataType: .float32
            )
        } catch {
            throw InkNativeError(
                "could not allocate Core ML input: \(error.localizedDescription)"
            )
        }

        let pointer = input.dataPointer.bindMemory(
            to: Float.self,
            capacity: InkGlyph.pixelCount
        )
        for index in 0..<InkGlyph.pixelCount {
            pointer[index] = Float(glyph.pixels[index]) / 255.0
        }

        let provider: MLDictionaryFeatureProvider
        do {
            provider = try MLDictionaryFeatureProvider(
                dictionary: [
                    InkCoreMLContract.inputName: MLFeatureValue(multiArray: input)
                ]
            )
        } catch {
            throw InkNativeError(
                "could not build Core ML input: \(error.localizedDescription)"
            )
        }

        let output: MLFeatureProvider
        do {
            output = try model.prediction(from: provider)
        } catch {
            throw InkNativeError(
                "Core ML prediction failed: \(error.localizedDescription)"
            )
        }
        guard let array = output
            .featureValue(for: InkCoreMLContract.outputName)?
            .multiArrayValue else {
            throw InkNativeError(
                "Core ML model did not return '\(InkCoreMLContract.outputName)'"
            )
        }

        let probabilities = Self.values(from: array)
        guard probabilities.count == InkCoreMLContract.classCount else {
            throw InkNativeError(
                "Core ML model returned \(probabilities.count) classes, expected \(InkCoreMLContract.classCount)"
            )
        }

        let limit = max(1, min(topK, probabilities.count))
        let charset = InkASCII.printable
        let ranked = probabilities.enumerated().compactMap { index, probability
            -> (candidate: InkCandidate, index: Int)? in
            let char = charset[index]
            guard InkASCII.isPredictable(char) else { return nil }
            guard probability.isFinite, probability > 0 else { return nil }
            return (
                InkCandidate(
                    char: char,
                    confidence: min(1.0, Double(probability))
                ),
                index
            )
        }
        return ranked
            .sorted {
                if $0.candidate.confidence == $1.candidate.confidence {
                    return $0.index < $1.index
                }
                return $0.candidate.confidence > $1.candidate.confidence
            }
            .prefix(limit)
            .map(\.candidate)
    }

    private static func values(from array: MLMultiArray) -> [Float] {
        let count = array.count
        switch array.dataType {
        case .float32:
            let pointer = array.dataPointer.bindMemory(to: Float.self, capacity: count)
            return Array(UnsafeBufferPointer(start: pointer, count: count))
        case .double:
            let pointer = array.dataPointer.bindMemory(to: Double.self, capacity: count)
            return (0..<count).map { Float(pointer[$0]) }
        default:
            var result: [Float] = []
            result.reserveCapacity(count)
            for index in 0..<count {
                let key = [NSNumber(value: index)]
                result.append(array[key].floatValue)
            }
            return result
        }
    }
}

/// Locates an exported InkNet `.mlpackage` or compiled `.mlmodelc`.
public enum InkCoreMLModelLocator {
    public static let modelBaseNames = [
        "inknet_byclass",
        "InkNet",
        "Ink2TextInkNet",
    ]
    public static let modelExtensions = ["mlpackage", "mlmodelc"]

    /// Find a named InkNet model inside one directory.
    public static func modelURL(in directory: URL) -> URL? {
        let fileManager = FileManager.default
        for ext in modelExtensions {
            for name in modelBaseNames {
                let candidate = directory.appendingPathComponent("\(name).\(ext)")
                if fileManager.fileExists(atPath: candidate.path) {
                    return candidate
                }
            }
        }
        return nil
    }

    /// Resolve an explicit `INK2TEXT_COREML` path (model or directory).
    public static func modelURL(at override: String) -> URL? {
        let expanded = (override as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(
            atPath: url.path,
            isDirectory: &isDirectory
        ) else {
            return nil
        }
        if modelExtensions.contains(url.pathExtension) {
            return url
        }
        if isDirectory.boolValue {
            return modelURL(in: url)
        }
        return url
    }

    /// Search the explicit override, app bundles, and repository folders.
    ///
    /// `bundles` defaults to `Bundle.main` and the bundled resource module;
    /// tests can inject a temporary `.app` bundle to verify resource lookup.
    public static func defaultModelURL(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        additionalStarts: [URL] = [],
        bundles: [Bundle]? = nil
    ) -> URL? {
        if let override = environment[InkCoreMLContract.environmentVariable],
           !override.isEmpty,
           let url = modelURL(at: override) {
            return url
        }

        let searchBundles = bundles ?? [Bundle.main, Bundle.module]
        var seenBundles = Set<String>()
        for bundle in searchBundles {
            let key = bundle.bundleURL.path
            guard seenBundles.insert(key).inserted else { continue }
            if let url = modelURL(in: bundle.bundleURL) {
                return url
            }
            if let resourceURL = bundle.resourceURL,
               let url = modelURL(in: resourceURL) {
                return url
            }
            if let nested = bundle.resourceURL?
                .appendingPathComponent("Resources", isDirectory: true),
               let url = modelURL(in: nested) {
                return url
            }
        }

        var starts: [URL] = []
        if let root = environment["INK2TEXT_ROOT"], !root.isEmpty {
            starts.append(
                URL(fileURLWithPath: (root as NSString).expandingTildeInPath)
            )
        }
        starts.append(URL(fileURLWithPath: FileManager.default.currentDirectoryPath))
        starts.append(Bundle.main.bundleURL)
        starts.append(contentsOf: additionalStarts)

        for start in starts {
            var directory = start
            for _ in 0..<12 {
                if let url = modelURL(in: directory) {
                    return url
                }
                let parent = directory.deletingLastPathComponent()
                if parent.path == directory.path { break }
                directory = parent
            }
        }
        return nil
    }
}

/// Local data locations shared with the Python bridge (`ink2text/paths.py`).
public enum InkNativePaths {
    enum Platform {
        case macOS
        case windows
        case linux

        static var current: Platform {
            #if os(macOS)
            return .macOS
            #elseif os(Windows)
            return .windows
            #else
            return .linux
            #endif
        }
    }

    public static func appDataDirectory(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        appDataDirectory(
            platform: .current,
            environment: environment,
            homeDirectory: FileManager.default.homeDirectoryForCurrentUser
        )
    }

    static func appDataDirectory(
        platform: Platform,
        environment: [String: String],
        homeDirectory: URL
    ) -> URL {
        URL(
            fileURLWithPath: appDataPath(
                platform: platform,
                environment: environment,
                homeDirectory: homeDirectory
            ),
            isDirectory: true
        )
    }

    static func appDataPath(
        platform: Platform,
        environment: [String: String],
        homeDirectory: URL
    ) -> String {
        switch platform {
        case .macOS:
            return homeDirectory
                .appendingPathComponent("Library/Application Support/Ink2Text", isDirectory: true).path
        case .windows:
            if let base = absoluteEnvironmentPath(
                environment["APPDATA"],
                platform: platform
            ) {
                return appending("Ink2Text", to: base, platform: platform)
            }
            return homeDirectory
                .appendingPathComponent("AppData/Roaming/Ink2Text", isDirectory: true).path
        case .linux:
            if let base = absoluteEnvironmentPath(
                environment["XDG_DATA_HOME"],
                platform: platform
            ) {
                return appending("Ink2Text", to: base, platform: platform)
            }
            return homeDirectory
                .appendingPathComponent(".local/share/Ink2Text", isDirectory: true).path
        }
    }

    private static func appending(
        _ component: String,
        to path: String,
        platform: Platform
    ) -> String {
        let separator = platform == .windows ? "\\" : "/"
        if path.hasSuffix("\\") || path.hasSuffix("/") {
            return path + component
        }
        return path + separator + component
    }

    public static func defaultCorrectionsURL(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        appDataDirectory(environment: environment)
            .appendingPathComponent("corrections.json")
    }

    static func absoluteEnvironmentPath(
        _ raw: String?,
        platform: Platform
    ) -> String? {
        guard let raw, !raw.isEmpty else { return nil }
        switch platform {
        case .windows:
            return isAbsoluteWindowsPath(raw) ? raw : nil
        case .macOS, .linux:
            return raw.hasPrefix("/") ? raw : nil
        }
    }

    private static func isAbsoluteWindowsPath(_ path: String) -> Bool {
        let characters = Array(path)
        if characters.count >= 3 {
            let separator = characters[2]
            if characters[0].isLetter, characters[1] == ":",
                separator == "\\" || separator == "/"
            {
                return true
            }
        }
        if path.hasPrefix("\\\\") || path.hasPrefix("//") {
            let components = path.dropFirst(2).split { $0 == "\\" || $0 == "/" }
            return components.count >= 2
        }
        return false
    }
}
