import Foundation
import Ink2TextCore

/// One labelled whole-canvas fixture from a local evaluation JSONL file.
///
/// The fixture schema is owned by `ink2text/evaluation.py`; unknown metadata
/// fields such as `tags`, `source`, and `notes` are ignored here.
public struct InkEvaluationFixture: Codable, Equatable, Sendable {
    public var id: String?
    public var expected: String
    public var document: InkCanvasDocument
    public var tags: [String]?
    public var source: String?
    public var notes: String?

    public init(
        id: String? = nil,
        expected: String,
        document: InkCanvasDocument,
        tags: [String]? = nil,
        source: String? = nil,
        notes: String? = nil
    ) {
        self.id = id
        self.expected = expected
        self.document = document
        self.tags = tags
        self.source = source
        self.notes = notes
    }

    /// Validate the ground-truth text exactly as `ink2text.evaluation` does:
    /// printable ASCII (`0x20`-`0x7E`) plus `\n` line breaks.
    public static func validateExpected(_ value: String) throws {
        for (offset, scalar) in value.unicodeScalars.enumerated() {
            if scalar.value == 0x0A || (0x20...0x7E).contains(scalar.value) {
                continue
            }
            throw InkNativeError(
                "expected[\(offset)] is not printable ASCII or a newline"
            )
        }
    }

    /// Encode one UTF-8 JSON Lines fixture record, ending in `\n`.
    ///
    /// Unknown metadata fields are rejected by the Python harness, so only
    /// schema fields are emitted and optional nil fields stay omitted.
    public func encodedJSONLine() throws -> Data {
        try Self.validateExpected(expected)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        do {
            var data = try encoder.encode(self)
            data.append(0x0A)
            return data
        } catch {
            throw InkNativeError(
                "could not encode evaluation fixture: \(error.localizedDescription)"
            )
        }
    }
}

/// One native engine prediction written as a JSON line by the evaluator CLI.
public struct InkNativePrediction: Codable, Equatable, Sendable {
    public var id: String
    public var text: String
    public var warnings: [String]
    public var latencyMS: Double

    public init(
        id: String,
        text: String,
        warnings: [String] = [],
        latencyMS: Double = 0
    ) {
        self.id = id
        self.text = text
        self.warnings = warnings
        self.latencyMS = latencyMS
    }

    private enum CodingKeys: String, CodingKey {
        case id
        case text
        case warnings
        case latencyMS = "latency_ms"
    }
}

/// Headless native fixture evaluation shared by the CLI and Swift tests.
public enum InkNativeEvaluation {
    public static func decodeFixture(
        _ data: Data,
        recordIndex: Int
    ) throws -> (id: String, fixture: InkEvaluationFixture) {
        let fixture: InkEvaluationFixture
        do {
            fixture = try JSONDecoder().decode(InkEvaluationFixture.self, from: data)
        } catch {
            throw InkNativeError("invalid fixture JSON: \(error.localizedDescription)")
        }
        let id: String
        if let rawID = fixture.id {
            guard !rawID.isEmpty else {
                throw InkNativeError("fixture id must be non-empty")
            }
            id = rawID
        } else {
            id = String(format: "fixture-%04d", recordIndex + 1)
        }
        return (id, fixture)
    }

    /// Run every JSONL fixture through a fresh native engine and write JSONL.
    ///
    /// Each fixture is isolated with a fresh engine and its fixture id as the
    /// document id, matching the Python evaluator's no-lock/no-corrections
    /// setup. Returns the number of fixtures evaluated.
    public static func run(
        inputURL: URL,
        outputURL: URL,
        classifier: any InkGlyphClassifier,
        context: InkContextModel = .loadBundled(),
        options: InkRecognitionOptions = InkRecognitionOptions()
    ) async throws -> Int {
        let source: String
        do {
            source = try String(contentsOf: inputURL, encoding: .utf8)
        } catch {
            throw InkNativeError(
                "could not read fixtures at \(inputURL.path): \(error.localizedDescription)"
            )
        }

        var predictions: [InkNativePrediction] = []
        var seenIDs = Set<String>()
        var recordIndex = 0
        for rawLine in source.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            let (id, fixture) = try decodeFixture(
                Data(line.utf8),
                recordIndex: recordIndex
            )
            recordIndex += 1
            guard seenIDs.insert(id).inserted else {
                throw InkNativeError("duplicate fixture id: \(id)")
            }

            var document = fixture.document
            document.documentID = id
            do {
                try document.validate()
            } catch {
                throw InkNativeError("fixture \(id): \(error.localizedDescription)")
            }
            let engine = try InkNativeEngine(
                classifier: classifier,
                context: context,
                corrections: InkCorrectionMemory()
            )
            let result = try await engine.recognize(document, options: options)
            predictions.append(
                InkNativePrediction(
                    id: id,
                    text: result.text,
                    warnings: result.warnings,
                    latencyMS: result.latencyMS
                )
            )
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var lines: [String] = []
        for prediction in predictions {
            let data = try encoder.encode(prediction)
            guard let line = String(data: data, encoding: .utf8) else {
                throw InkNativeError("could not encode native prediction for \(prediction.id)")
            }
            lines.append(line)
        }
        let payload = lines.joined(separator: "\n") + (lines.isEmpty ? "" : "\n")
        do {
            let directory = outputURL.deletingLastPathComponent()
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true
            )
            try Data(payload.utf8).write(to: outputURL, options: .atomic)
        } catch {
            throw InkNativeError(
                "could not write native predictions: \(error.localizedDescription)"
            )
        }
        return predictions.count
    }
}
