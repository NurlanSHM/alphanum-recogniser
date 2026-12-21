// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Ink2Text",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "Ink2TextCore", targets: ["Ink2TextCore"]),
        .library(name: "Ink2TextNative", targets: ["Ink2TextNative"]),
        .library(name: "Ink2TextStudio", targets: ["Ink2TextStudio"]),
        .executable(name: "Ink2Text", targets: ["Ink2Text"]),
        .executable(name: "ink2text-native-eval", targets: ["Ink2TextNativeEval"]),
    ],
    targets: [
        .target(name: "Ink2TextCore"),
        .target(
            name: "Ink2TextNative",
            dependencies: ["Ink2TextCore"],
            resources: [.copy("Resources/words.txt")]
        ),
        .target(name: "Ink2TextStudio", dependencies: ["Ink2TextCore", "Ink2TextNative"]),
        .executableTarget(
            name: "Ink2Text",
            dependencies: ["Ink2TextCore", "Ink2TextNative", "Ink2TextStudio"]
        ),
        .executableTarget(
            name: "Ink2TextNativeEval",
            dependencies: ["Ink2TextCore", "Ink2TextNative"]
        ),
        .testTarget(name: "Ink2TextCoreTests", dependencies: ["Ink2TextCore"]),
        .testTarget(
            name: "Ink2TextNativeTests",
            dependencies: ["Ink2TextCore", "Ink2TextNative"]
        ),
        .testTarget(
            name: "Ink2TextStudioTests",
            dependencies: ["Ink2TextCore", "Ink2TextStudio"]
        ),
        .testTarget(
            name: "Ink2TextAppTests",
            dependencies: ["Ink2Text", "Ink2TextCore", "Ink2TextStudio"]
        ),
    ],
    swiftLanguageModes: [.v5]
)
