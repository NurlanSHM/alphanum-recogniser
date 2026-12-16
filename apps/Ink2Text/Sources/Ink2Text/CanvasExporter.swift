import AppKit
import Ink2TextCore

/// Renders the canvas to PNG for the Save Image action.
enum CanvasExporter {
    static let maxPixels = 8192

    static func pngData(
        strokes: [InkStroke],
        canvasWidth: Double,
        canvasHeight: Double,
        scale: CGFloat = 1
    ) -> Data? {
        let pixelWidth = Int((canvasWidth * scale).rounded())
        let pixelHeight = Int((canvasHeight * scale).rounded())
        guard pixelWidth > 0, pixelHeight > 0,
              pixelWidth <= maxPixels, pixelHeight <= maxPixels,
              let representation = NSBitmapImageRep(
                  bitmapDataPlanes: nil,
                  pixelsWide: pixelWidth,
                  pixelsHigh: pixelHeight,
                  bitsPerSample: 8,
                  samplesPerPixel: 4,
                  hasAlpha: true,
                  isPlanar: false,
                  colorSpaceName: .deviceRGB,
                  bytesPerRow: 0,
                  bitsPerPixel: 0
              ),
              let context = NSGraphicsContext(bitmapImageRep: representation) else {
            return nil
        }

        representation.size = NSSize(width: canvasWidth, height: canvasHeight)

        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = context
        let cgContext = context.cgContext
        cgContext.setFillColor(NSColor.white.cgColor)
        cgContext.fill(CGRect(x: 0, y: 0, width: canvasWidth, height: canvasHeight))
        cgContext.translateBy(x: 0, y: canvasHeight)
        cgContext.scaleBy(x: scale, y: -scale)

        NSColor.black.setStroke()
        NSColor.black.setFill()
        for stroke in strokes {
            guard let first = stroke.points.first else { continue }
            if stroke.points.count == 1 {
                let radius = max(0.5, stroke.width / 2)
                NSBezierPath(
                    ovalIn: CGRect(
                        x: first.x - radius,
                        y: first.y - radius,
                        width: radius * 2,
                        height: radius * 2
                    )
                ).fill()
                continue
            }
            let path = NSBezierPath()
            path.lineCapStyle = .round
            path.lineJoinStyle = .round
            path.lineWidth = stroke.width
            path.move(to: CGPoint(x: first.x, y: first.y))
            for point in stroke.points.dropFirst() {
                path.line(to: CGPoint(x: point.x, y: point.y))
            }
            path.stroke()
        }

        NSGraphicsContext.restoreGraphicsState()
        return representation.representation(using: .png, properties: [:])
    }
}
