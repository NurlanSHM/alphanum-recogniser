// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Ink2Text",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "Ink2TextCore", targets: ["Ink2TextCore"]),
        .library(name: "Ink2TextStudio", targets: ["Ink2TextStudio"]),
        .executable(name: "Ink2Text", targets: ["Ink2Text"]),
    ],
    targets: [
        .target(name: "Ink2TextCore"),
        .target(name: "Ink2TextStudio", dependencies: ["Ink2TextCore"]),
        .executableTarget(
            name: "Ink2Text",
            dependencies: ["Ink2TextCore", "Ink2TextStudio"]
        ),
        .testTarget(name: "Ink2TextCoreTests", dependencies: ["Ink2TextCore"]),
        .testTarget(
            name: "Ink2TextStudioTests",
            dependencies: ["Ink2TextCore", "Ink2TextStudio"]
        ),
    ],
    swiftLanguageModes: [.v5]
)
