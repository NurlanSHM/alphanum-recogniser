import Ink2TextCore
import SwiftUI

/// A client-side preview of the 64×64 crop the recogniser receives: white ink
/// on black, scaled to fit with padding.
struct CharacterCrop: View {
    let strokes: [InkStroke]
    let bbox: InkBBox

    private var relevantStrokes: [InkStroke] {
        let padding = max(1, strokes.map(\.width).max() ?? 1)
        let search = InkBBox(
            x: bbox.x - padding,
            y: bbox.y - padding,
            width: bbox.width + padding * 2,
            height: bbox.height + padding * 2
        )
        return strokes.filter { $0.bounds?.intersects(search) == true }
    }

    var body: some View {
        Canvas { context, size in
            let padding: CGFloat = 3
            let scale = min(
                (size.width - padding * 2) / CGFloat(max(bbox.width, 1)),
                (size.height - padding * 2) / CGFloat(max(bbox.height, 1))
            )
            let offsetX = padding
                + (size.width - padding * 2 - CGFloat(bbox.width) * scale) / 2
                - CGFloat(bbox.x) * scale
            let offsetY = padding
                + (size.height - padding * 2 - CGFloat(bbox.height) * scale) / 2
                - CGFloat(bbox.y) * scale

            for stroke in relevantStrokes {
                guard let first = stroke.points.first else { continue }
                func point(_ value: InkPoint) -> CGPoint {
                    CGPoint(
                        x: CGFloat(value.x) * scale + offsetX,
                        y: CGFloat(value.y) * scale + offsetY
                    )
                }

                if stroke.points.count == 1 {
                    let radius = max(1, CGFloat(stroke.width) * scale / 2)
                    let center = point(first)
                    context.fill(
                        Path(
                            ellipseIn: CGRect(
                                x: center.x - radius,
                                y: center.y - radius,
                                width: radius * 2,
                                height: radius * 2
                            )
                        ),
                        with: .color(.white)
                    )
                    continue
                }

                var path = Path()
                path.move(to: point(first))
                for value in stroke.points.dropFirst() {
                    path.addLine(to: point(value))
                }
                context.stroke(
                    path,
                    with: .color(.white),
                    style: StrokeStyle(
                        lineWidth: max(0.75, CGFloat(stroke.width) * scale),
                        lineCap: .round,
                        lineJoin: .round
                    )
                )
            }
        }
        .overlay(alignment: .bottomTrailing) {
            Text("64×64")
                .font(.system(size: 8, design: .monospaced))
                .foregroundStyle(.white.opacity(0.45))
                .padding(4)
                .accessibilityHidden(true)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("64 by 64 character crop preview")
    }
}
