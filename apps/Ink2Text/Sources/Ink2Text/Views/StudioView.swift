import AppKit
import Ink2TextCore
import Ink2TextStudio
import SwiftUI
import UniformTypeIdentifiers

struct StudioView: View {
    @Environment(StudioModel.self) private var studio
    @Environment(RecentDrawingStore.self) private var recentDrawings
    @State private var isDropTargeted: Bool

    init(initialDropTargeted: Bool = false) {
        _isDropTargeted = State(initialValue: initialDropTargeted)
    }

    var body: some View {
        HSplitView {
            canvasColumn
                .frame(minWidth: 520, idealWidth: 780)
            InspectorPanel()
                .frame(minWidth: 320, idealWidth: 360, maxWidth: 460)
        }
        .background {
            WindowTitleUpdater(title: studio.windowTitle)
            WindowCloseGuardView {
                DocumentActions.confirmCloseWindow(studio, recent: recentDrawings)
            }
        }
        .overlay {
            if isDropTargeted {
                StudioDropOverlay()
            }
        }
        .toolbar { toolbarContent }
        .dropDestination(for: URL.self) { urls, _ in
            DocumentActions.openDropped(urls, in: studio, recent: recentDrawings)
        } isTargeted: { isDropTargeted = $0 }
    }

    private var canvasColumn: some View {
        ZStack(alignment: .top) {
            DrawingCanvas(
                strokes: studio.strokes,
                brushWidth: studio.clampedBrushWidth,
                canvasWidth: studio.canvasWidth,
                canvasHeight: studio.canvasHeight,
                onStroke: { stroke in studio.addStroke(stroke) }
            )

            if studio.strokes.isEmpty {
                ContentUnavailableView(
                    "Draw to begin",
                    systemImage: "pencil.and.scribble",
                    description: Text(
                        "Write on the canvas. Scroll or option-drag to pan, pinch or mouse-wheel to zoom, double-click to fit."
                    )
                )
                .allowsHitTesting(false)
            }

            if !studio.connection.isReady {
                ConnectionBanner()
                    .padding(.horizontal, 14)
                    .padding(.top, 14)
            }
        }
        .background(Color(nsColor: .textBackgroundColor))
    }

    @ToolbarContentBuilder
    private var toolbarContent: some ToolbarContent {
        ToolbarItemGroup(placement: .navigation) {
            Button {
                studio.undo()
            } label: {
                Image(systemName: "arrow.uturn.backward")
            }
            .disabled(!studio.canUndo)
            .help("Undo (⌘Z)")
            .accessibilityLabel("Undo")

            Button {
                studio.redo()
            } label: {
                Image(systemName: "arrow.uturn.forward")
            }
            .disabled(!studio.canRedo)
            .help("Redo (⇧⌘Z)")
            .accessibilityLabel("Redo")

            Button {
                studio.clearCanvas()
            } label: {
                Image(systemName: "trash")
            }
            .disabled(studio.strokes.isEmpty)
            .help("Clear canvas")
            .accessibilityLabel("Clear canvas")
        }

        ToolbarItem(placement: .principal) {
            BrushControl()
        }

        ToolbarItemGroup(placement: .primaryAction) {
            Button {
                studio.scheduleRecognition(immediately: true)
            } label: {
                Image(systemName: "arrow.triangle.2.circlepath")
            }
            .disabled(studio.strokes.isEmpty)
            .help("Recognise now (⌘R)")
            .accessibilityLabel("Recognise now")

            Button {
                copyText()
            } label: {
                Image(systemName: "doc.on.doc")
            }
            .disabled(studio.text.isEmpty)
            .help("Copy text")
            .accessibilityLabel("Copy text")

            Button {
                saveImage()
            } label: {
                Image(systemName: "square.and.arrow.down")
            }
            .disabled(studio.strokes.isEmpty)
            .help("Save canvas as PNG")
            .accessibilityLabel("Save canvas as PNG")
        }
    }

    private func copyText() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(studio.text, forType: .string)
    }

    private func saveImage() {
        guard let data = CanvasExporter.pngData(
            strokes: studio.strokes,
            canvasWidth: studio.canvasWidth,
            canvasHeight: studio.canvasHeight
        ) else {
            return
        }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "Ink2Text.png"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        try? data.write(to: url, options: .atomic)
    }
}

/// Visual hint shown while a local drawing URL is dragged over the window.
struct StudioDropOverlay: View {
    static let accessibilityLabel = "Drop a local Ink2Text drawing to open it"
    static let hint = "Drop .ink2text drawing to open"

    var body: some View {
        VStack(spacing: 10) {
            Image(systemName: "arrow.down.doc")
                .font(.system(size: 30, weight: .semibold))
            Text(Self.hint)
                .font(.headline)
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 18)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
        .overlay {
            RoundedRectangle(cornerRadius: 14)
                .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 2, dash: [6]))
        }
        .shadow(radius: 12, y: 4)
        .allowsHitTesting(false)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Self.accessibilityLabel)
    }
}

private struct BrushControl: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var studio = studio
        HStack(spacing: 8) {
            Image(systemName: "pencil.tip")
                .foregroundStyle(.secondary)
                .accessibilityHidden(true)
            Slider(value: $studio.brushWidth, in: 1...30)
                .frame(width: 132)
                .accessibilityLabel("Brush size")
                .accessibilityValue("\(Int(studio.clampedBrushWidth)) points")
            Text("\(Int(studio.clampedBrushWidth))")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(width: 20, alignment: .trailing)
                .accessibilityHidden(true)
        }
        .help("Brush size")
    }
}

private struct ConnectionBanner: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(studio.connection.summary)
                    .font(.callout.weight(.medium))
                if case let .failed(message) = studio.connection {
                    Text(message)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(3)
                }
            }
            Spacer(minLength: 8)
            Button("Reconnect") {
                Task { await studio.reconnect() }
            }
            .controlSize(.small)
        }
        .padding(12)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
        .overlay {
            RoundedRectangle(cornerRadius: 12)
                .strokeBorder(Color(nsColor: .separatorColor))
        }
    }
}

/// Keeps the containing window's title aligned with the current document
/// without touching unrelated windows such as Settings.
private struct WindowTitleUpdater: NSViewRepresentable {
    let title: String

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        DispatchQueue.main.async {
            view.window?.title = title
        }
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {
        DispatchQueue.main.async {
            if view.window?.title != title {
                view.window?.title = title
            }
        }
    }
}
