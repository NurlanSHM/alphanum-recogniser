import AppKit
import Combine
import Ink2TextStudio
import SwiftUI

@main
struct Ink2TextApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var studio = StudioModel()
    @State private var recentDrawings = RecentDrawingStore()

    init() {
        if CommandLine.arguments.contains("--self-check") {
            Ink2TextSelfCheck.run()
        }
    }

    var body: some Scene {
        WindowGroup("Ink2Text") {
            StudioView()
                .environment(studio)
                .environment(recentDrawings)
                .frame(minWidth: 980, minHeight: 640)
                .task {
                    appDelegate.studio = studio
                    appDelegate.recentDrawings = recentDrawings
                    if let url = appDelegate.takePendingOpenURL() {
                        DocumentActions.open(url, in: studio, recent: recentDrawings)
                    }
                    await studio.connectIfNeeded()
                }
                .onReceive(
                    NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)
                ) { _ in
                    studio.shutdown()
                }
        }
        .handlesExternalEvents(matching: [])
        .defaultSize(width: 1180, height: 760)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Drawing") {
                    DocumentActions.newDocument(studio, recent: recentDrawings)
                }
                .keyboardShortcut("n")
                Button("Open Drawing…") {
                    DocumentActions.open(studio, recent: recentDrawings)
                }
                .keyboardShortcut("o")
                Menu("Open Recent") {
                    if recentDrawings.urls.isEmpty {
                        Button("No Recent Drawings") {}
                            .disabled(true)
                    } else {
                        ForEach(recentDrawings.urls, id: \.path) { url in
                            Button(url.lastPathComponent) {
                                DocumentActions.open(url, in: studio, recent: recentDrawings)
                            }
                            .help(url.path)
                        }
                        Divider()
                        Button("Clear Menu") { recentDrawings.clear() }
                    }
                }
            }
            CommandGroup(replacing: .saveItem) {
                Button("Save Drawing") {
                    DocumentActions.save(studio, recent: recentDrawings)
                }
                .keyboardShortcut("s")
                Button("Save Drawing As…") {
                    DocumentActions.saveAs(studio, recent: recentDrawings)
                }
                .keyboardShortcut("s", modifiers: [.command, .shift])
                Button("Save a Copy…") {
                    DocumentActions.saveCopy(studio, recent: recentDrawings)
                }
                .keyboardShortcut("s", modifiers: [.command, .option, .shift])
                Button("Revert to Saved") {
                    DocumentActions.revertToSaved(studio, recent: recentDrawings)
                }
                .disabled(!DocumentActions.canRevertToSaved(studio))
                Divider()
                Button("Export Text…") {
                    DocumentActions.exportText(studio)
                }
                .disabled(!DocumentActions.canExportText(studio))
                Button("Export Evaluation Fixture…") {
                    DocumentActions.exportEvaluationFixture(studio)
                }
                Divider()
                Button("Close Window") { NSApp.keyWindow?.performClose(nil) }
                    .keyboardShortcut("w")
            }
            CommandGroup(replacing: .undoRedo) {
                Button("Undo") { studio.undo() }
                    .keyboardShortcut("z")
                    .disabled(!studio.canUndo)
                Button("Redo") { studio.redo() }
                    .keyboardShortcut("z", modifiers: [.command, .shift])
                    .disabled(!studio.canRedo)
            }
            CommandMenu("Recognition") {
                Button("Recognise Now") { studio.scheduleRecognition(immediately: true) }
                    .keyboardShortcut("r")
                Divider()
                Button("Clear Text") { studio.clearText() }
                    .disabled(studio.recognition == nil)
            }
        }

        Settings {
            SettingsView()
                .environment(studio)
        }
    }
}

/// Stops the Python bridge when the app quits, including on terminal signals.
/// Closing a window keeps the app alive, matching normal macOS behaviour.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    var studio: StudioModel?
    var recentDrawings: RecentDrawingStore?
    private var pendingOpenURL: URL?
    private var signalSources: [DispatchSourceSignal] = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        for number in [SIGTERM, SIGINT, SIGHUP] {
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
            source.setEventHandler { [weak self] in
                self?.studio?.shutdown()
                exit(0)
            }
            source.resume()
            signalSources.append(source)
        }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let studio else { return .terminateNow }
        let recent = recentDrawings ?? RecentDrawingStore()
        return DocumentActions.confirmDiscardChanges(studio, recent: recent)
            ? .terminateNow
            : .terminateCancel
    }

    /// Handle Finder double-click or `open -a` for a local `.ink2text` file.
    func application(_ application: NSApplication, open urls: [URL]) {
        guard let url = urls.first else { return }
        if let studio, let recentDrawings {
            DocumentActions.open(url, in: studio, recent: recentDrawings)
        } else if pendingOpenURL == nil {
            pendingOpenURL = url
        }
    }

    func takePendingOpenURL() -> URL? {
        defer { pendingOpenURL = nil }
        return pendingOpenURL
    }

    func applicationWillTerminate(_ notification: Notification) {
        studio?.shutdown()
    }
}
