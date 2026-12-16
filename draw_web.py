"""Legacy static network SVG generator.

The unified app can save the current (and interactive) diagram directly:

    CharNet Studio -> Live Network -> Save SVG

This script remains for generating a standalone 1200x800 diagram.
"""

import torch

from charnet_studio import APP_DIR, CHAR_CLASSES, MODEL_PATH, load_model


def main():
    model = load_model(torch.device("cpu"), MODEL_PATH)
    if model is None:
        raise SystemExit(
            f"Model not found: {MODEL_PATH}\nTrain one first: python charnet_studio.py --train"
        )
    state = model.state_dict()
    w1 = state["classifier.2.weight"]  # 128 x 1024
    w2 = state["classifier.5.weight"]  # 47 x 128

    idx0 = torch.linspace(0, w1.shape[1] - 1, 32).long()
    idx1 = torch.linspace(0, w1.shape[0] - 1, 24).long()
    idx2 = torch.arange(w2.shape[0])

    w1_sub = w1[idx1][:, idx0]
    w2_sub = w2[idx2][:, idx1]

    width, height = 1200, 800
    xs = (180, 600, 1020)
    layers = (len(idx0), len(idx1), len(idx2))

    def node_coords(layer_index, count):
        step = (height - 100) / max(count - 1, 1)
        return [(xs[layer_index], 50 + index * step) for index in range(count)]

    points = [
        node_coords(index, count)
        for index, count in enumerate(layers)
    ]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" style="background:#0f172a">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
    ]

    for title, subtitle, x in (
        ("CNN features", "32 of 1024", xs[0]),
        ("Hidden layer", "24 of 128", xs[1]),
        ("Outputs", "47 characters", xs[2]),
    ):
        svg.append(
            f'<text x="{x}" y="24" fill="#e2e8f0" font-family="Helvetica" '
            f'font-size="15" font-weight="bold" text-anchor="middle">{title}</text>'
        )
        svg.append(
            f'<text x="{x}" y="40" fill="#64748b" font-family="Helvetica" '
            f'font-size="11" text-anchor="middle">{subtitle}</text>'
        )

    def draw_edges(matrix, source_points, destination_points):
        maximum = matrix.abs().max().item()
        for destination, (x2, y2) in enumerate(destination_points):
            for source, (x1, y1) in enumerate(source_points):
                value = matrix[destination, source].item()
                strength = abs(value) / maximum
                if strength < 0.15:
                    continue
                color = "#38bdf8" if value > 0 else "#f87171"
                svg.append(
                    f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                    f'stroke="{color}" stroke-opacity="{strength * 0.7:.2f}" '
                    f'stroke-width="{strength * 2:.2f}"/>'
                )

    draw_edges(w1_sub, points[0], points[1])
    draw_edges(w2_sub, points[1], points[2])

    for layer_index, layer in enumerate(points):
        for index, (x, y) in enumerate(layer):
            svg.append(
                f'<circle cx="{x}" cy="{y}" r="5" fill="#f8fafc" '
                f'stroke="#334155" stroke-width="1.5"/>'
            )
            if layer_index == 2:
                character = CHAR_CLASSES[index]
                svg.append(
                    f'<text x="{x + 12}" y="{y + 4}" fill="#cbd5e1" '
                    f'font-family="Menlo, monospace" font-size="10" '
                    f'font-weight="bold">{character}</text>'
                )

    svg.append("</svg>")

    output = APP_DIR / "network_web.svg"
    output.write_text("\n".join(svg), encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
