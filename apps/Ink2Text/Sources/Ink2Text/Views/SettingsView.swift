import AppKit
import Ink2TextCore
import Ink2TextStudio
import SwiftUI

struct SettingsView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var studio = studio

        Form {
            Section("Engine") {
                Picker(
                    "Backend",
                    selection: Binding(
                        get: { studio.enginePreference },
                        set: { preference in
                            Task { await studio.setEnginePreference(preference) }
                        }
                    )
                ) {
                    ForEach(EnginePreference.allCases) { preference in
                        Text(preference.title).tag(preference)
                    }
                }
                Text(studio.enginePreference.detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)

                LabeledContent("Status") {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(statusColor)
                            .frame(width: 8, height: 8)
                            .accessibilityHidden(true)
                        Text(studio.connection.summary)
                    }
                }

                if let backend = studio.activeBackend {
                    LabeledContent("Active engine", value: backend.title)
                }

                if case let .ready(health) = studio.connection {
                    LabeledContent("Model", value: health.modelLoaded ? "Loaded" : "Not loaded")
                    LabeledContent("Protocol", value: "v\(health.protocolVersion)")
                }

                LabeledContent("Core ML model") {
                    if studio.activeBackend == .nativeCoreML {
                        Text("Loaded")
                    } else if studio.coreMLModelURL != nil {
                        Text("Found (not active)")
                    } else {
                        Text("Not found")
                    }
                }
                if let modelURL = studio.coreMLModelURL {
                    LabeledContent("Model path") {
                        Text(modelURL.path)
                            .font(.caption.monospaced())
                            .textSelection(.enabled)
                            .lineLimit(2)
                            .truncationMode(.middle)
                    }
                }
                if let notice = studio.engineNotice {
                    Text(notice)
                        .font(.caption)
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }

                if let configuration = studio.bridgeConfiguration {
                    LabeledContent("Python") {
                        Text(configuration.pythonExecutable.path)
                            .font(.caption.monospaced())
                            .textSelection(.enabled)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    LabeledContent("Repository") {
                        Text(configuration.workingDirectory.path)
                            .font(.caption.monospaced())
                            .textSelection(.enabled)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }

                HStack(spacing: 10) {
                    Button("Reconnect") {
                        Task { await studio.reconnect() }
                    }
                    Button("Disconnect") {
                        studio.disconnect()
                    }
                    .disabled(!studio.connection.isReady)
                    Spacer()
                    Button("Open Data Folder") {
                        openDataFolder()
                    }
                    .controlSize(.small)
                }

                if case let .failed(message) = studio.connection {
                    Text(message)
                        .font(.caption)
                        .foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            Section("Recognition") {
                LabeledContent("Debounce", value: "\(studio.debounceMilliseconds) ms")
                Slider(
                    value: Binding(
                        get: { Double(studio.debounceMilliseconds) },
                        set: { studio.debounceMilliseconds = Int($0) }
                    ),
                    in: 100...1500,
                    step: 50
                )
                .accessibilityLabel("Recognition debounce")
                .accessibilityValue("\(studio.debounceMilliseconds) milliseconds")

                Stepper(
                    "Candidates: \(studio.options.topK ?? 5)",
                    value: Binding(
                        get: { studio.options.topK ?? 5 },
                        set: { studio.options.topK = $0 }
                    ),
                    in: 1...10
                )

                Toggle(
                    "Use context disambiguation",
                    isOn: Binding(
                        get: { studio.options.context ?? true },
                        set: { studio.options.context = $0 }
                    )
                )

                Text("Option changes trigger a fresh recognition.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section("Corrections") {
                LabeledContent(
                    "Learned samples",
                    value: "\(studio.learnedCorrectionCount)"
                )
                if let summary = studio.correctionSummary, !summary.characters.isEmpty {
                    Text(correctionBreakdown(summary))
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Text("Manual overrides teach the recogniser on this Mac only. Features never leave the machine.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack {
                    Spacer()
                    Button("Clear Learned Corrections") {
                        Task { await studio.clearLearnedCorrections() }
                    }
                    .controlSize(.small)
                    .disabled(!studio.hasLearnedCorrections || !studio.canApplyOverrides)
                }
            }

            Section("Segmentation") {
                RatioControl(
                    title: "Space threshold",
                    value: Binding(
                        get: { studio.options.spaceRatio ?? InkRecognitionOptions.defaultSpaceRatio },
                        set: { studio.options.spaceRatio = $0 }
                    ),
                    range: 0.20...1.20,
                    defaultValue: InkRecognitionOptions.defaultSpaceRatio
                )
                RatioControl(
                    title: "Character gap",
                    value: Binding(
                        get: { studio.options.charGapRatio ?? InkRecognitionOptions.defaultCharGapRatio },
                        set: { studio.options.charGapRatio = $0 }
                    ),
                    range: 0.05...0.60,
                    defaultValue: InkRecognitionOptions.defaultCharGapRatio
                )
                RatioControl(
                    title: "Line gap",
                    value: Binding(
                        get: { studio.options.lineGapRatio ?? InkRecognitionOptions.defaultLineGapRatio },
                        set: { studio.options.lineGapRatio = $0 }
                    ),
                    range: 0.15...0.90,
                    defaultValue: InkRecognitionOptions.defaultLineGapRatio
                )

                HStack {
                    Text("Ratios are fractions of line height; lower values merge more.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Reset") {
                        studio.resetSegmentationOptions()
                    }
                    .controlSize(.small)
                    .disabled(!studio.hasCustomSegmentation)
                }
            }

            Section("Canvas") {
                LabeledContent("Brush", value: "\(Int(studio.clampedBrushWidth)) pt")
                Slider(value: $studio.brushWidth, in: 1...30)
                    .accessibilityLabel("Brush size")
                    .accessibilityValue("\(Int(studio.clampedBrushWidth)) points")
                Text("Scroll or option-drag to pan, pinch or mouse-wheel to zoom, double-click to fit the page.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section("About") {
                LabeledContent("Version", value: studio.displayName)
                Text("Ink2Text recognises handwriting on this Mac. Drawings, strokes, and text never leave the machine. No accounts, no telemetry.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if let version = studio.engineVersion {
                    LabeledContent("Engine", value: version)
                }
            }

            Section("Support") {
                if let url = SupportLink.configuredURL {
                    Button("Support Ink2Text") {
                        NSWorkspace.shared.open(url)
                    }
                } else {
                    Text("A support link has not been configured yet.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 500, height: 720)
        .onChange(of: studio.options) { _, _ in
            studio.scheduleRecognition()
        }
        .task {
            await studio.refreshCorrections()
        }
    }

    private func correctionBreakdown(_ summary: CorrectionSummary) -> String {
        summary.characters
            .prefix(12)
            .map { "'\($0.char)' ×\($0.count)" }
            .joined(separator: "  ")
    }

    private var statusColor: Color {
        switch studio.connection {
        case let .ready(health): return health.modelLoaded ? .green : .yellow
        case .connecting: return .orange
        case .failed: return .red
        case .offline: return .secondary
        }
    }

    private func openDataFolder() {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("Ink2Text", isDirectory: true)
        guard let base else { return }
        try? FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        NSWorkspace.shared.open(base)
    }
}

private struct RatioControl: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let defaultValue: Double

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                Spacer()
                Text(value, format: .number.precision(.fractionLength(2)))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(
                        abs(value - defaultValue) < 0.005 ? .secondary : .primary
                    )
            }
            Slider(value: $value, in: range, step: 0.05)
                .accessibilityLabel(title)
                .accessibilityValue(String(format: "%.2f", value))
        }
    }
}
