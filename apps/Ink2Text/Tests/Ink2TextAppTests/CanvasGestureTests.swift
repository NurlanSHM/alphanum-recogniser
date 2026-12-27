import AppKit
import Ink2TextCore
import XCTest
@testable import Ink2Text

@MainActor
final class CanvasGestureTests: XCTestCase {
    private func mouseEvent(
        _ type: NSEvent.EventType,
        at point: CGPoint,
        clickCount: Int
    ) -> NSEvent {
        NSEvent.mouseEvent(
            with: type,
            location: point,
            modifierFlags: [],
            timestamp: ProcessInfo.processInfo.systemUptime,
            windowNumber: 0,
            context: nil,
            eventNumber: 1,
            clickCount: clickCount,
            pressure: 1
        )!
    }

    private func runMainLoop(for interval: TimeInterval) {
        let done = expectation(description: "run loop")
        DispatchQueue.main.asyncAfter(deadline: .now() + interval) {
            done.fulfill()
        }
        wait(for: [done], timeout: interval + 1)
    }

    func testDoubleClickFitDoesNotAddSinglePointStroke() {
        let view = InkCanvasView(frame: NSRect(x: 0, y: 0, width: 400, height: 300))
        view.singleClickDelay = 0.02
        var finished: [InkStroke] = []
        view.onStrokeFinished = { finished.append($0) }
        let point = CGPoint(x: 40, y: 50)

        view.mouseDown(with: mouseEvent(.leftMouseDown, at: point, clickCount: 1))
        view.mouseUp(with: mouseEvent(.leftMouseUp, at: point, clickCount: 1))
        XCTAssertTrue(finished.isEmpty)

        view.mouseDown(with: mouseEvent(.leftMouseDown, at: point, clickCount: 2))
        view.mouseUp(with: mouseEvent(.leftMouseUp, at: point, clickCount: 2))
        runMainLoop(for: 0.08)

        XCTAssertTrue(finished.isEmpty)
        XCTAssertTrue(view.strokes.isEmpty)
    }

    func testSingleClickStillAddsOnePointStroke() {
        let view = InkCanvasView(frame: NSRect(x: 0, y: 0, width: 400, height: 300))
        view.singleClickDelay = 0.02
        var finished: [InkStroke] = []
        view.onStrokeFinished = { finished.append($0) }
        let point = CGPoint(x: 40, y: 50)

        view.mouseDown(with: mouseEvent(.leftMouseDown, at: point, clickCount: 1))
        view.mouseUp(with: mouseEvent(.leftMouseUp, at: point, clickCount: 1))
        XCTAssertTrue(finished.isEmpty)
        runMainLoop(for: 0.08)

        let expected = view.convert(point, from: nil)
        XCTAssertEqual(finished.count, 1)
        XCTAssertEqual(finished.first?.points.count, 1)
        XCTAssertEqual(finished.first?.points.first?.x ?? 0, Double(expected.x), accuracy: 0.001)
        XCTAssertEqual(finished.first?.points.first?.y ?? 0, Double(expected.y), accuracy: 0.001)
    }

    func testDragEmitsMultipointStrokeImmediately() {
        let view = InkCanvasView(frame: NSRect(x: 0, y: 0, width: 400, height: 300))
        var finished: [InkStroke] = []
        view.onStrokeFinished = { finished.append($0) }
        let start = CGPoint(x: 40, y: 50)
        let end = CGPoint(x: 80, y: 90)

        view.mouseDown(with: mouseEvent(.leftMouseDown, at: start, clickCount: 1))
        view.mouseDragged(with: mouseEvent(.leftMouseDragged, at: end, clickCount: 1))
        view.mouseUp(with: mouseEvent(.leftMouseUp, at: end, clickCount: 1))

        XCTAssertEqual(finished.count, 1)
        XCTAssertEqual(finished.first?.points.count, 2)
        XCTAssertEqual(finished.first?.points.last?.x ?? 0, Double(end.x), accuracy: 0.001)
    }
}
