import Darwin
import Foundation
import Ink2TextCore
import Ink2TextNative

private struct Configuration {
    var modelPath: String
    var inputPath: String
    var outputPath: String
    var optionsJSON: String?

    static let usage = """
    Usage: ink2text-native-eval --model PATH --input FIXTURES.jsonl \\
        --output PREDICTIONS.jsonl [--options-json JSON]

    Runs the native Core ML engine against local JSONL handwriting fixtures.
    Fixtures and predictions stay on this machine.
    """

    init(arguments: [String]) throws {
        var modelPath: String?
        var inputPath: String?
        var outputPath: String?
        var optionsJSON: String?
        var index = 0
        while index < arguments.count {
            let argument = arguments[index]
            if argument == "-h" || argument == "--help" {
                print(Self.usage)
                exit(EXIT_SUCCESS)
            }
            guard index + 1 < arguments.count else {
                throw InkNativeError("missing value for \(argument)\n\(Self.usage)")
            }
            let value = arguments[index + 1]
            switch argument {
            case "--model":
                modelPath = value
            case "--input":
                inputPath = value
            case "--output":
                outputPath = value
            case "--options-json":
                optionsJSON = value
            default:
                throw InkNativeError("unknown option: \(argument)\n\(Self.usage)")
            }
            index += 2
        }
        guard let modelPath, let inputPath, let outputPath else {
            throw InkNativeError("--model, --input, and --output are required\n\(Self.usage)")
        }
        self.modelPath = modelPath
        self.inputPath = inputPath
        self.outputPath = outputPath
        self.optionsJSON = optionsJSON
    }
}

@main
struct Ink2TextNativeEval {
    static func main() async {
        do {
            let configuration = try Configuration(
                arguments: Array(CommandLine.arguments.dropFirst())
            )
            let modelURL = URL(fileURLWithPath: configuration.modelPath)
            let inputURL = URL(fileURLWithPath: configuration.inputPath)
            let outputURL = URL(fileURLWithPath: configuration.outputPath)
            let classifier = try InkCoreMLClassifier(modelURL: modelURL)
            let options: InkRecognitionOptions
            if let optionsJSON = configuration.optionsJSON {
                do {
                    options = try JSONDecoder().decode(
                        InkRecognitionOptions.self,
                        from: Data(optionsJSON.utf8)
                    )
                    try options.validate()
                } catch {
                    throw InkNativeError(
                        "invalid --options-json: \(error.localizedDescription)"
                    )
                }
            } else {
                options = InkRecognitionOptions()
            }
            let count = try await InkNativeEvaluation.run(
                inputURL: inputURL,
                outputURL: outputURL,
                classifier: classifier,
                context: InkContextModel.loadBundled(),
                options: options
            )
            FileHandle.standardError.write(
                Data("Evaluated \(count) fixture(s) -> \(outputURL.path)\n".utf8)
            )
            exit(EXIT_SUCCESS)
        } catch {
            let message = "ink2text-native-eval failed: \(error.localizedDescription)\n"
            FileHandle.standardError.write(Data(message.utf8))
            exit(EXIT_FAILURE)
        }
    }
}
