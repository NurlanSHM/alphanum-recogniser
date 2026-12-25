import Darwin
import Foundation
import XCTest
@testable import Ink2TextCore

#if os(macOS)
@MainActor
final class BridgeProcessTests: XCTestCase {
    private func makeDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func makeScript(_ body: String, in directory: URL) throws -> URL {
        let url = directory.appendingPathComponent("fake-bridge")
        try Data(body.utf8).write(to: url)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755],
            ofItemAtPath: url.path
        )
        return url
    }

    private func configuration(for script: URL) -> BridgeProcess.Configuration {
        BridgeProcess.Configuration(
            pythonExecutable: script,
            workingDirectory: script.deletingLastPathComponent()
        )
    }

    private func shellQuote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    private func waitForPID(in file: URL, timeout: TimeInterval = 3) async -> pid_t? {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if let data = try? Data(contentsOf: file) {
                let text = String(decoding: data, as: UTF8.self)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if let pid = pid_t(text) {
                    return pid
                }
            }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return nil
    }

    private func waitUntil(
        timeout: TimeInterval = 3,
        condition: () -> Bool
    ) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return condition()
    }

    func testConcurrentStartLaunchesOnlyOneProcess() async throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let countFile = directory.appendingPathComponent("launches")
        let pidFile = directory.appendingPathComponent("bridge.pid")
        let signalFile = directory.appendingPathComponent("signal")

        let script = try makeScript(
            """
            #!/bin/sh
            echo launched >> \(shellQuote(countFile.path))
            echo $$ > \(shellQuote(pidFile.path))
            while [ ! -f \(shellQuote(signalFile.path)) ]; do
              sleep 0.02
            done
            printf '%s\\n' '{"host":"127.0.0.1","port":9,"token":"ready","version":"test"}'
            exec sleep 30
            """,
            in: directory
        )
        let process = BridgeProcess(configuration: configuration(for: script))
        defer { process.stop() }

        let firstStart = Task { try await process.start() }
        let pid = await waitForPID(in: pidFile)
        XCTAssertNotNil(pid)

        do {
            _ = try await process.start()
            XCTFail("a second concurrent start should fail")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("already starting"))
        }

        try Data().write(to: signalFile)
        let handshake = try await firstStart.value
        XCTAssertEqual(handshake.token, "ready")
        let launches = try String(contentsOf: countFile, encoding: .utf8)
            .split(whereSeparator: \.isNewline)
        XCTAssertEqual(launches.count, 1)
    }

    func testStopDuringStartResumesPendingStartAndAllowsRestart() async throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let counter = directory.appendingPathComponent("started")
        let firstPIDFile = directory.appendingPathComponent("first.pid")
        let secondPIDFile = directory.appendingPathComponent("second.pid")

        let script = try makeScript(
            """
            #!/bin/sh
            if [ ! -f \(shellQuote(counter.path)) ]; then
              touch \(shellQuote(counter.path))
              echo $$ > \(shellQuote(firstPIDFile.path))
              exec sleep 30
            fi
            echo $$ > \(shellQuote(secondPIDFile.path))
            printf '%s\\n' '{"host":"127.0.0.1","port":9,"token":"restarted","version":"test"}'
            exec sleep 30
            """,
            in: directory
        )
        let process = BridgeProcess(configuration: configuration(for: script))
        defer { process.stop() }

        let firstStart = Task { try await process.start() }
        let firstPID = await waitForPID(in: firstPIDFile)
        XCTAssertNotNil(firstPID)

        process.stop()

        do {
            _ = try await firstStart.value
            XCTFail("stopped start should fail")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("stopped"))
        }
        if let firstPID {
            let exited = await waitUntil { kill(firstPID, 0) != 0 }
            XCTAssertTrue(exited, "first bridge child should be reaped")
        }

        let handshake = try await process.start()
        XCTAssertEqual(handshake.token, "restarted")
        let secondPID = await waitForPID(in: secondPIDFile)
        XCTAssertNotNil(secondPID)
    }

    func testRestartDiscardsPartialStdoutFromPreviousRun() async throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let counter = directory.appendingPathComponent("started")

        let script = try makeScript(
            """
            #!/bin/sh
            if [ ! -f \(shellQuote(counter.path)) ]; then
              touch \(shellQuote(counter.path))
              printf '%s\\npartial' '{"host":"127.0.0.1","port":9,"token":"first","version":"test"}'
              exec sleep 30
            fi
            printf '%s\\n' '{"host":"127.0.0.1","port":9,"token":"second","version":"test"}'
            exec sleep 30
            """,
            in: directory
        )
        let process = BridgeProcess(configuration: configuration(for: script))
        defer { process.stop() }

        let first = try await process.start()
        XCTAssertEqual(first.token, "first")
        try await Task.sleep(for: .milliseconds(150))
        process.stop()

        let second = try await process.start()
        XCTAssertEqual(second.token, "second")
    }

    func testRestartAfterFailureDoesNotReusePreviousStderr() async throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let counter = directory.appendingPathComponent("started")

        let script = try makeScript(
            """
            #!/bin/sh
            if [ ! -f \(shellQuote(counter.path)) ]; then
              touch \(shellQuote(counter.path))
              echo 'first stderr failure' >&2
              sleep 0.1
              exit 7
            fi
            exit 8
            """,
            in: directory
        )
        let process = BridgeProcess(configuration: configuration(for: script))
        defer { process.stop() }

        do {
            _ = try await process.start()
            XCTFail("first run should fail")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("first stderr failure"))
        }

        do {
            _ = try await process.start()
            XCTFail("second run should fail")
        } catch {
            XCTAssertFalse(error.localizedDescription.contains("first stderr failure"))
            XCTAssertTrue(error.localizedDescription.contains("Exit status 8"))
        }
    }

    func testExitedProcessClearsCachedHandshakeAndRelaunches() async throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let counter = directory.appendingPathComponent("started")

        let script = try makeScript(
            """
            #!/bin/sh
            if [ ! -f \(shellQuote(counter.path)) ]; then
              touch \(shellQuote(counter.path))
              printf '%s\\n' '{"host":"127.0.0.1","port":9,"token":"first","version":"test"}'
              exit 0
            fi
            printf '%s\\n' '{"host":"127.0.0.1","port":9,"token":"second","version":"test"}'
            exec sleep 30
            """,
            in: directory
        )
        let process = BridgeProcess(configuration: configuration(for: script))
        defer { process.stop() }

        let first = try await process.start()
        XCTAssertEqual(first.token, "first")
        let cleared = await waitUntil { process.handshake == nil }
        XCTAssertTrue(cleared, "handshake should be cleared when the child exits")

        let second = try await process.start()
        XCTAssertEqual(second.token, "second")
    }

    func testDeinitStopsRunningChild() async throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let pidFile = directory.appendingPathComponent("bridge.pid")

        let script = try makeScript(
            """
            #!/bin/sh
            echo $$ > \(shellQuote(pidFile.path))
            printf '%s\\n' '{"host":"127.0.0.1","port":9,"token":"alive","version":"test"}'
            exec sleep 30
            """,
            in: directory
        )
        var process: BridgeProcess? = BridgeProcess(configuration: configuration(for: script))
        let handshake = try await process?.start()
        XCTAssertEqual(handshake?.token, "alive")
        let pid = await waitForPID(in: pidFile)
        XCTAssertNotNil(pid)

        weak var weakProcess = process
        process = nil
        XCTAssertNil(weakProcess, "BridgeProcess should deinitialize")

        let exited = await waitUntil { pid.map { kill($0, 0) != 0 } ?? true }
        if !exited, let pid {
            kill(pid, SIGKILL)
        }
        XCTAssertTrue(exited, "deinit should terminate the child process")
    }
}
#endif
