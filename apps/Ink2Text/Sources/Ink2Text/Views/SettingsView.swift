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
                LabeledContent("Status") {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(statusColor)
                            .frame(width: 8, height: 8)
                        Text(studio.connection.summary)
                    }
                }

                if case let .ready(health) = studio.connection {
                    LabeledContent("Model", value: health.modelLoaded ? "Loaded" : "Not loaded")
                    LabeledContent("Protocol", value: "v\(health.protocolVersion)")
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

                Text("Options apply to the next recognition.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section("Canvas") {
                LabeledContent("Brush", value: "\(Int(studio.clampedBrushWidth)) pt")
                Slider(value: $studio.brushWidth, in: 1...30)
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
        .frame(width: 500, height: 580)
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
