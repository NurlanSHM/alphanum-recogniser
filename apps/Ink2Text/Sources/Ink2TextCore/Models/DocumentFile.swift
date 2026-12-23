import Foundation

/// A versioned local drawing file for the macOS app.
///
/// The file stores the same protocol-1 canvas document the bridge receives,
/// plus the user's free-form text edit and the recognition options that were
/// active when it was saved. It is deliberately separate from the wire
/// contract: future app-only metadata can be added without changing
/// recognition requests, and older files can be rejected with a clear error.
public struct InkDocumentFile: Codable, Equatable, Sendable {
    public static let formatIdentifier = "ink2text.document"
    public static let currentVersion = 1
    public static let fileExtension = "ink2text"

    /// Refuse absurdly large files before decoding them into memory. Normal
    /// drawings are far below this; the document limits cap strokes/points.
    public static let maxFileBytes = 64 * 1024 * 1024
    public static let maxTextLength = 200_000
    public static let maxManualLocks = 10_000

    /// Whether a URL names a local file with the `.ink2text` extension.
    public static func isDrawingFileURL(_ url: URL) -> Bool {
        url.isFileURL && url.pathExtension.lowercased() == fileExtension
    }

    public var format: String
    public var version: Int
    public var document: InkCanvasDocument
    /// Whole-document free-form local edit. `nil` means "show live recognition"
    /// with any saved manual locks. In-place character/range edits are stored
    /// in `manualLocks` instead of this field.
    public var textOverride: String?
    /// Options active when the drawing was saved, so reopening reproduces the
    /// same segmentation and decoding settings.
    public var options: InkRecognitionOptions?
    /// Explicit user character locks keyed by character id. In-place text
    /// edits and Model view choices are stored here. Automatic locks are not
    /// stored; they are re-learned from the restored drawing.
    public var manualLocks: [String: String]?

    public init(
        document: InkCanvasDocument,
        textOverride: String? = nil,
        options: InkRecognitionOptions? = nil,
        manualLocks: [String: String]? = nil
    ) {
        self.format = Self.formatIdentifier
        self.version = Self.currentVersion
        self.document = document
        self.textOverride = textOverride
        self.options = options
        self.manualLocks = manualLocks
    }

    private enum CodingKeys: String, CodingKey {
        case format
        case version
        case document
        case textOverride = "text_override"
        case options
        case manualLocks = "manual_locks"
    }

    public func validate() throws {
        guard format == Self.formatIdentifier else {
            throw InkDocumentFileError(
                "Unsupported drawing format: expected \(Self.formatIdentifier)."
            )
        }
        guard version == Self.currentVersion else {
            throw InkDocumentFileError(
                "Unsupported drawing version \(version); this app opens version \(Self.currentVersion)."
            )
        }
        try document.validate()
        try options?.validate()
        if let textOverride, textOverride.count > Self.maxTextLength {
            throw InkDocumentFileError(
                "The saved text is too long (limit \(Self.maxTextLength) characters)."
            )
        }
        if let manualLocks {
            guard manualLocks.count <= Self.maxManualLocks else {
                throw InkDocumentFileError(
                    "manual_locks has too many entries (limit \(Self.maxManualLocks))."
                )
            }
            for (characterID, char) in manualLocks {
                guard !characterID.isEmpty else {
                    throw InkDocumentFileError("manual_locks keys must not be empty.")
                }
                let scalars = char.unicodeScalars
                guard scalars.count == 1, let scalar = scalars.first,
                      (0x21...0x7E).contains(scalar.value) else {
                    throw InkDocumentFileError(
                        "manual_locks[\(characterID)] must be one printable, non-space ASCII character."
                    )
                }
            }
        }
    }

    public func encoded() throws -> Data {
        try validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(self)
    }

    public static func decode(_ data: Data) throws -> InkDocumentFile {
        guard data.count <= maxFileBytes else {
            throw InkDocumentFileError(
                "The drawing file is too large (limit \(maxFileBytes / (1024 * 1024)) MB)."
            )
        }
        let file: InkDocumentFile
        do {
            file = try JSONDecoder().decode(InkDocumentFile.self, from: data)
        } catch {
            throw InkDocumentFileError("Could not read the drawing file: \(error.localizedDescription)")
        }
        try file.validate()
        return file
    }

    public static func load(from url: URL) throws -> InkDocumentFile {
        let size: Int?
        do {
            size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize
        } catch {
            throw InkDocumentFileError(
                "Could not read \(url.lastPathComponent): \(error.localizedDescription)"
            )
        }
        if let size, size > maxFileBytes {
            throw InkDocumentFileError(
                "The drawing file is too large (limit \(maxFileBytes / (1024 * 1024)) MB)."
            )
        }

        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw InkDocumentFileError(
                "Could not read \(url.lastPathComponent): \(error.localizedDescription)"
            )
        }
        return try decode(data)
    }

    public func write(to url: URL) throws {
        let data = try encoded()
        do {
            try data.write(to: url, options: .atomic)
        } catch {
            throw InkDocumentFileError(
                "Could not save \(url.lastPathComponent): \(error.localizedDescription)"
            )
        }
    }
}

public struct InkDocumentFileError: Error, LocalizedError, Equatable, Sendable {
    public let message: String

    public init(_ message: String) {
        self.message = message
    }

    public var errorDescription: String? { message }
}
