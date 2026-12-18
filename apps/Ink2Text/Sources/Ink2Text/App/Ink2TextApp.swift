import AppKit
import Combine
import Ink2TextStudio
import SwiftUI

@main
struct Ink2TextApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var studio = StudioModel()

    init() {
        if CommandLine.arguments.contains("--self-check") {
            Ink2TextSelfCheck.run()
        }
    }

    var body: some Scene {
        WindowGroup("Ink2Text") {
            StudioView()
                .environment(studio)
                .frame(minWidth: 980, minHeight: 640)
                .task {
                    appDelegate.studio = studio
                    await studio.connectIfNeeded()
                }
                .onReceive(
                    NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)
                ) { _ in
                    studio.shutdown()
                }
        }
        .defaultSize(width: 1180, height: 760)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Drawing") { studio.newDocument() }
                    .keyboardShortcut("n")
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

    func applicationWillTerminate(_ notification: Notification) {
        studio?.shutdown()
    }
}
