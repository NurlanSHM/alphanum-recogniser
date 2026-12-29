import CoreGraphics
import Foundation
import Ink2TextCore

/// A centred, white-on-black 64x64 glyph crop.
public struct InkGlyph: Equatable, Hashable, Sendable {
    public static let size = 64
    public static let pixelCount = size * size
    public static let featureGrid = 12
    public static let maxFeatureGrid = size

    public let pixels: [UInt8]

    public init(pixels: [UInt8]) {
        precondition(pixels.count == Self.pixelCount, "glyph must be 64x64")
        self.pixels = pixels
    }

    public func normalizedPixels() -> [Float] {
        pixels.map { Float($0) / 255.0 }
    }

    /// Downsample the crop to a compact unit-range feature vector.
    ///
    /// This matches the area-average ("box") resize used by the Python
    /// correction memory closely enough to share its JSON format.
    public func feature(grid: Int = featureGrid) -> [Double] {
        // A downsampled feature never needs more cells than source pixels;
        // reject oversized grids before allocating `grid * grid` values.
        guard grid > 0, grid <= Self.maxFeatureGrid else { return [] }
        var values = [Double](repeating: 0, count: grid * grid)
        let cell = Double(Self.size) / Double(grid)
        let sourceWidth = Self.size

        for row in 0..<grid {
            let y0 = Double(row) * cell
            let y1 = Double(row + 1) * cell
            let sourceYStart = max(0, Int(floor(y0)))
            let sourceYEnd = min(Self.size, Int(ceil(y1)))
            for column in 0..<grid {
                let x0 = Double(column) * cell
                let x1 = Double(column + 1) * cell
                let sourceXStart = max(0, Int(floor(x0)))
                let sourceXEnd = min(Self.size, Int(ceil(x1)))
                var weighted = 0.0
                var area = 0.0
                for y in sourceYStart..<sourceYEnd {
                    let overlapY = max(0.0, min(y1, Double(y + 1)) - max(y0, Double(y)))
                    if overlapY <= 0 { continue }
                    for x in sourceXStart..<sourceXEnd {
                        let overlapX = max(0.0, min(x1, Double(x + 1)) - max(x0, Double(x)))
                        if overlapX <= 0 { continue }
                        let weight = overlapX * overlapY
                        weighted += Double(pixels[y * sourceWidth + x]) * weight
                        area += weight
                    }
                }
                // Pillow's BOX resize emits an 8-bit L image before the Python
                // feature extractor divides by 255. Quantise the area average
                // the same way so both engines store identical prototypes.
                let average = area > 0 ? weighted / area : 0.0
                let byte = min(255, max(0, Int(average.rounded())))
                let value = Double(byte) / 255.0
                values[row * grid + column] = (value * 1_000_000).rounded() / 1_000_000
            }
        }
        return values
    }
}

/// Renders stroke clusters using the same framing as the Python renderer.
public enum InkGlyphRenderer {
    /// Mirrors Python's crop bounds so malformed geometry cannot trigger a
    /// huge intermediate allocation.
    public static let maxCropDimension = 4096
    public static let maxCropPixels = maxCropDimension * maxCropDimension

    /// Render a cluster into the fixed 64x64 `InkGlyph` input format.
    ///
    /// `InkGlyph` always stores a 64x64 buffer, so non-64 sizes, invalid
    /// padding, non-finite geometry, and oversized crops are rejected with a
    /// blank glyph instead of indexing past the buffer or allocating it.
    public static func render(
        _ cluster: InkCharCluster,
        size: Int = InkGlyph.size,
        padding: Int = 2
    ) -> InkGlyph {
        let blank = InkGlyph(
            pixels: [UInt8](repeating: 0, count: InkGlyph.pixelCount)
        )
        guard size == InkGlyph.size,
              padding >= 0,
              size > 2 * padding,
              isRenderable(cluster) else {
            return blank
        }

        let margin = max(
            2.0,
            cluster.strokes.map(\.width).max() ?? 1.0
        )
        let x0 = (cluster.bbox.minX - margin).rounded(.down)
        let y0 = (cluster.bbox.minY - margin).rounded(.down)
        let right = (cluster.bbox.maxX + margin).rounded(.up)
        let bottom = (cluster.bbox.maxY + margin).rounded(.up)
        guard isSafeCoordinate(x0),
              isSafeCoordinate(y0),
              isSafeCoordinate(right),
              isSafeCoordinate(bottom) else {
            return blank
        }
        let widthValue = right - x0
        let heightValue = bottom - y0
        guard widthValue.isFinite, heightValue.isFinite,
              widthValue >= 0, heightValue >= 0,
              widthValue <= Double(maxCropDimension),
              heightValue <= Double(maxCropDimension) else {
            return blank
        }
        let width = max(1, Int(widthValue))
        let height = max(1, Int(heightValue))
        guard width * height <= maxCropPixels else { return blank }

        var canvas = [UInt8](repeating: 0, count: width * height)
        canvas.withUnsafeMutableBytes { raw in
            guard let context = makeContext(
                data: raw.baseAddress,
                width: width,
                height: height
            ) else { return }
            context.setShouldAntialias(false)
            context.translateBy(x: 0, y: CGFloat(height))
            context.scaleBy(x: 1, y: -1)

            context.setFillColor(gray: 0, alpha: 1)
            context.fill(CGRect(x: 0, y: 0, width: width, height: height))
            context.setFillColor(gray: 1, alpha: 1)
            context.setStrokeColor(gray: 1, alpha: 1)

            for stroke in cluster.strokes {
                let points = stroke.points.map {
                    CGPoint(x: CGFloat($0.x - x0), y: CGFloat($0.y - y0))
                }
                guard let first = points.first else { continue }
                if points.count == 1 {
                    let radius = max(0.5, stroke.width / 2.0)
                    context.fillEllipse(
                        in: CGRect(
                            x: Double(first.x) - radius,
                            y: Double(first.y) - radius,
                            width: radius * 2,
                            height: radius * 2
                        )
                    )
                } else {
                    context.beginPath()
                    context.move(to: first)
                    for point in points.dropFirst() {
                        context.addLine(to: point)
                    }
                    let width = max(1, Self.pythonRounded(stroke.width))
                    context.setLineWidth(CGFloat(width))
                    context.setLineCap(.round)
                    context.setLineJoin(.round)
                    context.strokePath()
                }
            }
        }

        guard let content = contentBounds(canvas, width: width, height: height) else {
            return blank
        }

        let sourceImage = makeImage(canvas, width: width, height: height)
        let cropRect = CGRect(
            x: content.minX,
            y: content.minY,
            width: content.maxX - content.minX + 1,
            height: content.maxY - content.minY + 1
        )
        guard let cropped = sourceImage?.cropping(to: cropRect) else {
            return blank
        }

        let target = size - 2 * padding
        let scale = Double(target) / Double(max(cropped.width, cropped.height))
        let newWidth = max(1, Self.pythonRounded(Double(cropped.width) * scale))
        let newHeight = max(1, Self.pythonRounded(Double(cropped.height) * scale))
        var scaled = [UInt8](repeating: 0, count: newWidth * newHeight)
        scaled.withUnsafeMutableBytes { raw in
            guard let context = makeContext(
                data: raw.baseAddress,
                width: newWidth,
                height: newHeight
            ) else { return }
            context.interpolationQuality = .high
            context.draw(
                cropped,
                in: CGRect(x: 0, y: 0, width: newWidth, height: newHeight)
            )
        }

        let centre = massCentre(scaled, width: newWidth, height: newHeight)
        var offsetX = Self.pythonRounded(Double(size) / 2.0 - centre.x)
        var offsetY = Self.pythonRounded(Double(size) / 2.0 - centre.y)
        offsetX = max(0, min(size - newWidth, offsetX))
        offsetY = max(0, min(size - newHeight, offsetY))

        var result = [UInt8](repeating: 0, count: InkGlyph.pixelCount)
        for y in 0..<newHeight {
            let destinationStart = (offsetY + y) * size + offsetX
            let sourceStart = y * newWidth
            result.replaceSubrange(
                destinationStart..<(destinationStart + newWidth),
                with: scaled[sourceStart..<(sourceStart + newWidth)]
            )
        }
        return InkGlyph(pixels: result)
    }

    /// Python's `round()` uses half-to-even; Swift's default rounds half away
    /// from zero. Use this for scaled dimensions, crop offsets, and stroke
    /// widths so the native renderer stays aligned with Python at exact halves.
    static func pythonRounded(_ value: Double) -> Int {
        guard value.isFinite else { return 0 }
        let limit = 9_007_199_254_740_992.0
        if value >= limit { return Int(limit) }
        if value <= -limit { return -Int(limit) }
        let lower = Int(value.rounded(.down))
        let fraction = value - Double(lower)
        if fraction > 0.5 { return lower + 1 }
        if fraction < 0.5 { return lower }
        return lower.isMultiple(of: 2) ? lower : lower + 1
    }

    private static func isRenderable(_ cluster: InkCharCluster) -> Bool {
        let box = cluster.bbox
        guard box.x.isFinite, box.y.isFinite,
              box.width.isFinite, box.height.isFinite,
              box.width >= 0, box.height >= 0,
              cluster.strokes.count <= InkLimits.maxStrokes else {
            return false
        }
        var totalPoints = 0
        for stroke in cluster.strokes {
            guard stroke.width.isFinite,
                  stroke.width > 0,
                  stroke.width <= InkLimits.maxBrush,
                  stroke.points.count <= InkLimits.maxPointsPerStroke else {
                return false
            }
            totalPoints += stroke.points.count
            guard totalPoints <= InkLimits.maxTotalPoints else { return false }
            for point in stroke.points {
                guard isSafeCoordinate(point.x),
                      isSafeCoordinate(point.y),
                      point.t.map({ $0.isFinite }) ?? true else {
                    return false
                }
            }
        }
        return true
    }

    private static func isSafeCoordinate(_ value: Double) -> Bool {
        value.isFinite && abs(value) <= 9_007_199_254_740_992.0
    }

    private static func makeContext(
        data: UnsafeMutableRawPointer?,
        width: Int,
        height: Int
    ) -> CGContext? {
        CGContext(
            data: data,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        )
    }

    private static func makeImage(
        _ pixels: [UInt8],
        width: Int,
        height: Int
    ) -> CGImage? {
        let data = Data(pixels)
        guard let provider = CGDataProvider(data: data as CFData) else {
            return nil
        }
        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 8,
            bytesPerRow: width,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }

    private struct ContentBounds {
        var minX: Int
        var minY: Int
        var maxX: Int
        var maxY: Int
    }

    private static func contentBounds(
        _ pixels: [UInt8],
        width: Int,
        height: Int
    ) -> ContentBounds? {
        var minX = width
        var minY = height
        var maxX = -1
        var maxY = -1
        for y in 0..<height {
            for x in 0..<width {
                if pixels[y * width + x] == 0 { continue }
                minX = min(minX, x)
                minY = min(minY, y)
                maxX = max(maxX, x)
                maxY = max(maxY, y)
            }
        }
        guard maxX >= minX, maxY >= minY else { return nil }
        return ContentBounds(minX: minX, minY: minY, maxX: maxX, maxY: maxY)
    }

    private static func massCentre(
        _ pixels: [UInt8],
        width: Int,
        height: Int
    ) -> CGPoint {
        var total = 0.0
        var weightedX = 0.0
        var weightedY = 0.0
        for y in 0..<height {
            for x in 0..<width {
                let value = Double(pixels[y * width + x])
                if value == 0 { continue }
                total += value
                weightedX += Double(x) * value
                weightedY += Double(y) * value
            }
        }
        if total <= 0 {
            return CGPoint(x: Double(width) / 2.0, y: Double(height) / 2.0)
        }
        return CGPoint(x: weightedX / total, y: weightedY / total)
    }
}
