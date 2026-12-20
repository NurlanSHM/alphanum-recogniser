import CoreGraphics
import Foundation
import Ink2TextNative
import SwiftUI

/// Displays the exact centred 64x64 white-on-black model input rendered by
/// `InkGlyphRenderer`, rather than a client-side bounding-box approximation.
struct ModelGlyphView: View {
    let glyph: InkGlyph?
    let label: String

    var body: some View {
        ZStack {
            Color.black
            if let glyph, let image = Self.image(from: glyph) {
                Image(decorative: image, scale: 1, orientation: .up)
                    .resizable()
                    .interpolation(.high)
            } else {
                Image(systemName: "questionmark.square.dashed")
                    .font(.title3)
                    .foregroundStyle(.secondary)
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .accessibilityValue(glyph == nil ? "Unavailable" : "64 by 64 white glyph on black")
    }

    private static func image(from glyph: InkGlyph) -> CGImage? {
        let data = Data(glyph.pixels)
        guard let provider = CGDataProvider(data: data as CFData) else {
            return nil
        }
        return CGImage(
            width: InkGlyph.size,
            height: InkGlyph.size,
            bitsPerComponent: 8,
            bitsPerPixel: 8,
            bytesPerRow: InkGlyph.size,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )
    }
}
