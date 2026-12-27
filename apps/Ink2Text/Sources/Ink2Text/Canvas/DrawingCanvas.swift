import AppKit
import Ink2TextCore
import SwiftUI

/// Bridge between SwiftUI and the AppKit canvas that handles pan, zoom, and
/// pointer input with enough precision for handwriting.
struct DrawingCanvas: NSViewRepresentable {
    var strokes: [InkStroke]
    var brushWidth: Double
    var canvasWidth: Double
    var canvasHeight: Double
    var onStroke: (InkStroke) -> Void

    func makeNSView(context: Context) -> InkCanvasView {
        let view = InkCanvasView()
        view.canvasSize = CGSize(width: canvasWidth, height: canvasHeight)
        view.onStrokeFinished = onStroke
        return view
    }

    func updateNSView(_ view: InkCanvasView, context: Context) {
        let size = CGSize(width: canvasWidth, height: canvasHeight)
        if view.canvasSize != size {
            view.canvasSize = size
        }
        if view.strokes != strokes {
            view.strokes = strokes
        }
        if view.brushWidth != brushWidth {
            view.brushWidth = brushWidth
        }
        view.onStrokeFinished = onStroke
    }
}

final class InkCanvasView: NSView {
    var strokes: [InkStroke] = [] {
        didSet {
            if oldValue != strokes {
                needsDisplay = true
                updateAccessibilityValue()
            }
        }
    }
    var brushWidth: Double = 6 {
        didSet {
            if oldValue != brushWidth {
                needsDisplay = true
                updateAccessibilityValue()
            }
        }
    }
    var canvasSize = CGSize(width: 2400, height: 1600) {
        didSet { if !didFit { zoomToFit() } }
    }
    var onStrokeFinished: ((InkStroke) -> Void)?

    /// How long a one-point click waits for a possible double-click-to-fit.
    /// Tests shorten this to avoid sleeping for the system double-click delay.
    var singleClickDelay: TimeInterval = NSEvent.doubleClickInterval

    private var livePoints: [InkPoint] = []
    private var pendingSinglePointStroke: InkStroke?
    private var pendingSinglePointTimer: Timer?
    private var zoom: CGFloat = 1
    private var pan: CGPoint = .zero
    private var isDrawing = false
    private var isPanning = false
    private var spaceDown = false
    private var didFit = false

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        configureAccessibility()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        configureAccessibility()
    }

    private func configureAccessibility() {
        setAccessibilityElement(true)
        setAccessibilityRole(.group)
        setAccessibilityLabel("Handwriting canvas")
        updateAccessibilityValue()
    }

    private func updateAccessibilityValue() {
        let strokeCount = strokes.count
        let countText = strokeCount == 1 ? "1 stroke" : "\(strokeCount) strokes"
        setAccessibilityValue(strokeCount == 0 ? "Empty canvas" : countText)
        setAccessibilityHelp(
            "Draw with the pointer using a \(Int(brushWidth.rounded())) point brush. "
            + "Scroll or Option-drag to pan, pinch or Command-scroll to zoom, "
            + "double-click to fit the page."
        )
    }

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func viewWillMove(toWindow newWindow: NSWindow?) {
        NotificationCenter.default.removeObserver(self)
        super.viewWillMove(toWindow: newWindow)
        resetInteractionState()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        resetInteractionState()
        guard let window else { return }
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(windowDidResignKey(_:)),
            name: NSWindow.didResignKeyNotification,
            object: window
        )
        window.makeFirstResponder(self)
    }

    override func resignFirstResponder() -> Bool {
        resetInteractionState()
        return super.resignFirstResponder()
    }

    @objc private func windowDidResignKey(_ notification: Notification) {
        resetInteractionState()
    }

    private func resetInteractionState() {
        let hadLivePoints = !livePoints.isEmpty
        let hadCursorOverride = spaceDown || isPanning
        spaceDown = false
        isPanning = false
        isDrawing = false
        livePoints = []
        commitPendingSinglePointStroke()
        if hadCursorOverride {
            NSCursor.crosshair.set()
        }
        if hadLivePoints {
            needsDisplay = true
        }
    }

    private func scheduleSinglePointStroke(_ stroke: InkStroke) {
        pendingSinglePointTimer?.invalidate()
        pendingSinglePointStroke = stroke
        let timer = Timer(
            timeInterval: max(0, singleClickDelay),
            target: self,
            selector: #selector(pendingSinglePointTimerFired(_:)),
            userInfo: nil,
            repeats: false
        )
        RunLoop.main.add(timer, forMode: .common)
        pendingSinglePointTimer = timer
        needsDisplay = true
    }

    private func commitPendingSinglePointStroke() {
        pendingSinglePointTimer?.invalidate()
        pendingSinglePointTimer = nil
        guard let stroke = pendingSinglePointStroke else { return }
        pendingSinglePointStroke = nil
        needsDisplay = true
        onStrokeFinished?(stroke)
    }

    private func cancelPendingSinglePointStroke() {
        pendingSinglePointTimer?.invalidate()
        pendingSinglePointTimer = nil
        guard pendingSinglePointStroke != nil else { return }
        pendingSinglePointStroke = nil
        needsDisplay = true
    }

    @objc private func pendingSinglePointTimerFired(_ timer: Timer) {
        commitPendingSinglePointStroke()
    }

    override func layout() {
        super.layout()
        if !didFit, bounds.width > 10, bounds.height > 10 {
            zoomToFit()
        }
    }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        NSColor.textBackgroundColor.setFill()
        bounds.fill()

        drawDotGrid()
        for stroke in strokes {
            draw(stroke)
        }
        if let pendingSinglePointStroke {
            draw(pendingSinglePointStroke)
        }
        if !livePoints.isEmpty {
            draw(points: livePoints, width: brushWidth)
        }
    }

    private func drawDotGrid() {
        guard zoom > 0.3 else { return }
        let spacing = max(18, 48 * zoom)
        let dot: CGFloat = zoom > 1.5 ? 1.4 : 1.1
        var x = floor((-pan.x) / spacing) * spacing + pan.x
        while x < bounds.maxX {
            var y = floor((-pan.y) / spacing) * spacing + pan.y
            while y < bounds.maxY {
                NSColor.tertiaryLabelColor.withAlphaComponent(0.32).setFill()
                NSRect(x: x, y: y, width: dot, height: dot).fill()
                y += spacing
            }
            x += spacing
        }
    }

    private func draw(_ stroke: InkStroke) {
        draw(points: stroke.points, width: stroke.width)
    }

    private func draw(points: [InkPoint], width: Double) {
        guard let first = points.first else { return }
        let color = NSColor.labelColor
        color.setStroke()
        color.setFill()

        if points.count == 1 {
            let radius = max(0.75, CGFloat(width) * zoom / 2)
            let center = viewPoint(first)
            NSBezierPath(
                ovalIn: CGRect(
                    x: center.x - radius,
                    y: center.y - radius,
                    width: radius * 2,
                    height: radius * 2
                )
            ).fill()
            return
        }

        let path = NSBezierPath()
        path.lineCapStyle = .round
        path.lineJoinStyle = .round
        path.lineWidth = max(0.75, CGFloat(width) * zoom)
        path.move(to: viewPoint(first))
        for point in points.dropFirst() {
            path.line(to: viewPoint(point))
        }
        path.stroke()
    }

    // MARK: Input

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let location = convert(event.locationInWindow, from: nil)

        if spaceDown || event.modifierFlags.contains(.option) {
            commitPendingSinglePointStroke()
            beginPan()
            return
        }
        if event.clickCount >= 2 {
            // The first click's dot may still be waiting for double-click
            // confirmation; discard it instead of adding a stray stroke.
            cancelPendingSinglePointStroke()
            zoomToFit()
            return
        }
        commitPendingSinglePointStroke()
        isDrawing = true
        livePoints = [worldPoint(location)]
        needsDisplay = true
    }

    override func mouseDragged(with event: NSEvent) {
        let location = convert(event.locationInWindow, from: nil)
        if isPanning {
            panBy(delta: CGPoint(
                x: event.deltaX,
                y: event.deltaY
            ))
            return
        }
        guard isDrawing else { return }

        let point = worldPoint(location)
        if let last = livePoints.last {
            let dx = point.x - last.x
            let dy = point.y - last.y
            if dx * dx + dy * dy < 0.25 { return }
        }
        livePoints.append(point)
        needsDisplay = true
    }

    override func mouseUp(with event: NSEvent) {
        if isPanning {
            isPanning = false
            NSCursor.crosshair.set()
            return
        }
        guard isDrawing else { return }
        isDrawing = false
        defer {
            livePoints = []
            needsDisplay = true
        }
        guard !livePoints.isEmpty else { return }
        let stroke = InkStroke(width: max(1, min(brushWidth, 40)), points: livePoints)
        if livePoints.count == 1 {
            scheduleSinglePointStroke(stroke)
        } else {
            onStrokeFinished?(stroke)
        }
    }

    override func otherMouseDown(with event: NSEvent) {
        beginPan()
    }

    override func otherMouseDragged(with event: NSEvent) {
        guard isPanning else { return }
        panBy(delta: CGPoint(x: event.deltaX, y: event.deltaY))
    }

    override func otherMouseUp(with event: NSEvent) {
        isPanning = false
        NSCursor.crosshair.set()
    }

    override func scrollWheel(with event: NSEvent) {
        // Trackpad scrolling pans; a mouse wheel zooms, as there is no pinch
        // gesture. Command-scroll zooms on either device.
        if !event.hasPreciseScrollingDeltas || event.modifierFlags.contains(.command) {
            let anchor = convert(event.locationInWindow, from: nil)
            let target = min(max(zoom * (1 + event.scrollingDeltaY * 0.01), 0.2), 6)
            zoomAround(anchor: anchor, to: target)
            return
        }
        panBy(delta: CGPoint(x: event.scrollingDeltaX, y: event.scrollingDeltaY))
    }

    override func magnify(with event: NSEvent) {
        let anchor = convert(event.locationInWindow, from: nil)
        let target = min(max(zoom * (1 + event.magnification), 0.2), 6)
        zoomAround(anchor: anchor, to: target)
    }

    override func keyDown(with event: NSEvent) {
        if event.charactersIgnoringModifiers == " " {
            spaceDown = true
            NSCursor.openHand.set()
            return
        }
        super.keyDown(with: event)
    }

    override func keyUp(with event: NSEvent) {
        if event.charactersIgnoringModifiers == " " {
            spaceDown = false
            NSCursor.crosshair.set()
            return
        }
        super.keyUp(with: event)
    }

    override func resetCursorRects() {
        addCursorRect(bounds, cursor: .crosshair)
    }

    // MARK: Geometry

    private func viewPoint(_ point: InkPoint) -> CGPoint {
        CGPoint(
            x: pan.x + CGFloat(point.x) * zoom,
            y: pan.y + CGFloat(point.y) * zoom
        )
    }

    private func worldPoint(_ location: CGPoint) -> InkPoint {
        InkPoint(
            x: Double((location.x - pan.x) / zoom),
            y: Double((location.y - pan.y) / zoom)
        )
    }

    private func beginPan() {
        isPanning = true
        NSCursor.closedHand.set()
    }

    private func panBy(delta: CGPoint) {
        pan.x += delta.x
        pan.y += delta.y
        needsDisplay = true
    }

    private func zoomAround(anchor: CGPoint, to newZoom: CGFloat) {
        guard zoom > 0 else { return }
        let worldX = (anchor.x - pan.x) / zoom
        let worldY = (anchor.y - pan.y) / zoom
        zoom = newZoom
        pan = CGPoint(
            x: anchor.x - worldX * newZoom,
            y: anchor.y - worldY * newZoom
        )
        needsDisplay = true
    }

    func zoomToFit() {
        guard bounds.width > 10, bounds.height > 10 else { return }
        let margin: CGFloat = 48
        let scaleX = (bounds.width - margin * 2) / CGFloat(canvasSize.width)
        let scaleY = (bounds.height - margin * 2) / CGFloat(canvasSize.height)
        zoom = max(0.1, min(scaleX, scaleY))
        pan = CGPoint(
            x: (bounds.width - CGFloat(canvasSize.width) * zoom) / 2,
            y: (bounds.height - CGFloat(canvasSize.height) * zoom) / 2
        )
        didFit = true
        needsDisplay = true
    }
}
