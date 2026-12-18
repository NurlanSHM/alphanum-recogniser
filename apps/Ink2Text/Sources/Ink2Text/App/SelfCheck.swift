import Foundation
import Ink2TextCore
import Ink2TextNative

/// Headless verification used by `package-app.sh` and support diagnostics.
///
/// Exercises model discovery from the running app bundle, Core ML contract
/// validation and inference, bundled context words, and native engine setup.
enum Ink2TextSelfCheck {
    static func run() -> Never {
        do {
            guard let modelURL = InkCoreMLModelLocator.defaultModelURL() else {
                throw InkNativeError(
                    "no Core ML model found in the app bundle, INK2TEXT_COREML, or repository search paths"
                )
            }
            let context = InkContextModel.loadBundled()
            guard !context.words.isEmpty else {
                throw InkNativeError("bundled context word list is missing or empty")
            }
            let classifier = try InkCoreMLClassifier(modelURL: modelURL)
            let candidates = try classifier.predict(sampleGlyph(), topK: 3)
            guard let top = candidates.first else {
                throw InkNativeError("Core ML classifier returned no candidates")
            }
            _ = try InkNativeEngine(modelURL: modelURL, correctionsURL: nil)

            let lines = [
                "Ink2Text \(Ink2TextVersion.semantic) self-check",
                "engine: native-coreml",
                "model: \(modelURL.path)",
                "context words: \(context.words.count)",
                "top guess: '\(top.char)' (\(String(format: "%.3f", top.confidence)))",
                "status: ok",
            ]
            print(lines.joined(separator: "\n"))
            exit(EXIT_SUCCESS)
        } catch {
            let message = "Ink2Text self-check failed: \(error.localizedDescription)\n"
            FileHandle.standardError.write(Data(message.utf8))
            exit(EXIT_FAILURE)
        }
    }

    private static func sampleGlyph() -> InkGlyph {
        var pixels = [UInt8](repeating: 0, count: InkGlyph.pixelCount)
        for y in 12..<52 {
            for x in 30..<34 {
                pixels[y * InkGlyph.size + x] = 255
            }
        }
        return InkGlyph(pixels: pixels)
    }
}
