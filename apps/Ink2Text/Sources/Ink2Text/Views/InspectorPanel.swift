import AppKit
import Ink2TextCore
import Ink2TextStudio
import SwiftUI

struct InspectorPanel: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    TextPanel()
                    CharacterStrip()
                    ModelCard()
                    if !studio.warnings.isEmpty {
                        WarningsCard(messages: studio.warnings)
                    }
                }
                .padding(16)
            }
            Divider()
            FooterBar()
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

private struct TextPanel: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Text")
                    .font(.headline)
                if studio.isTextEdited {
                    Label("Free-form edit", systemImage: "pencil")
                        .font(.caption2.weight(.medium))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.orange.opacity(0.16), in: Capsule())
                        .foregroundStyle(.orange)
                } else if !studio.manualLocks.isEmpty {
                    Label("Character locks", systemImage: "lock.fill")
                        .font(.caption2.weight(.medium))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.green.opacity(0.16), in: Capsule())
                        .foregroundStyle(.green)
                }
                Spacer()
                if !studio.text.isEmpty {
                    Text("\(studio.text.count) character\(studio.text.count == 1 ? "" : "s")")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }

            ZStack(alignment: .topLeading) {
                if studio.text.isEmpty {
                    Text("Nothing recognised yet. Type here to write or correct text.")
                        .font(.system(.body, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 13)
                        .padding(.vertical, 14)
                        .allowsHitTesting(false)
                }
                TextEditor(
                    text: Binding(
                        get: { studio.text },
                        set: { studio.editText($0) }
                    )
                )
                .font(.system(.body, design: .monospaced))
                .scrollContentBackground(.hidden)
                .padding(8)
                .accessibilityLabel("Recognised text")
            }
            .frame(minHeight: 112, maxHeight: 210)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
            .overlay {
                RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(Color(nsColor: .separatorColor))
            }

            HStack(spacing: 8) {
                if studio.isTextEdited {
                    Text("Free-form edit overrides live recognition until restored.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Restore") {
                        studio.restoreRecognisedText()
                    }
                    .controlSize(.small)
                    .help("Return to the live recognised text")
                } else if !studio.manualLocks.isEmpty {
                    Text("\(studio.manualLocks.count) character lock\(studio.manualLocks.count == 1 ? "" : "s") saved; in-place edits teach local corrections.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                } else {
                    Text("Edit characters in place to lock them; insert or delete for a free-form rewrite.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }
}

private struct CharacterStrip: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Characters")
                    .font(.headline)
                Spacer()
                if studio.recognition != nil {
                    Text("\(studio.characters.count)")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }

            if studio.characters.isEmpty {
                Text("Recognised characters appear here with their confidence.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 4) {
                        ForEach(Array(studio.lines.enumerated()), id: \.offset) { index, line in
                            ForEach(line.characters) { character in
                                CharacterChip(character: character)
                            }
                            if index < studio.lines.count - 1 {
                                Divider().frame(height: 22)
                            }
                        }
                    }
                    .padding(.vertical, 2)
                }
            }
        }
    }
}

private struct CharacterChip: View {
    @Environment(StudioModel.self) private var studio
    let character: InkCharacter

    private var isSelected: Bool {
        studio.selectedCharacter?.id == character.id
    }

    var body: some View {
        Button {
            studio.selectCharacter(id: character.id)
        } label: {
            Text(display)
                .font(.system(.body, design: .monospaced).weight(.medium))
                .frame(minWidth: 22, minHeight: 26)
                .padding(.horizontal, 4)
                .background(backgroundColor, in: RoundedRectangle(cornerRadius: 6))
                .overlay {
                    RoundedRectangle(cornerRadius: 6)
                        .strokeBorder(borderColor, lineWidth: isSelected ? 2 : 1)
                }
        }
        .buttonStyle(.plain)
        .help(helpText)
        .accessibilityLabel(accessibilityLabel)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    private var display: String {
        character.char == " " ? "␣" : character.char
    }

    private var spokenCharacter: String {
        character.char == " " ? "space" : "'\(character.char)'"
    }

    private var accessibilityLabel: String {
        var parts = [
            "Character \(spokenCharacter)",
            "\(Int((character.confidence * 100).rounded()))% confidence",
        ]
        if character.locked { parts.append("locked") }
        if character.stale { parts.append("model disagrees") }
        return parts.joined(separator: ", ")
    }

    private var backgroundColor: Color {
        if isSelected { return Color.accentColor.opacity(0.18) }
        if character.stale { return Color.orange.opacity(0.16) }
        return Color(nsColor: .controlBackgroundColor)
    }

    private var borderColor: Color {
        if isSelected { return .accentColor }
        if character.stale { return .orange }
        if character.locked { return .green.opacity(0.6) }
        return Color(nsColor: .separatorColor)
    }

    private var helpText: String {
        var parts = ["'\(display)'", "\(Int((character.confidence * 100).rounded()))% confidence"]
        if character.locked { parts.append("locked") }
        if character.stale { parts.append("model disagrees") }
        return parts.joined(separator: " · ")
    }
}

private struct ModelCard: View {
    @Environment(StudioModel.self) private var studio
    @State private var customCharacter = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Model view")
                    .font(.headline)
                Spacer()
                if let view = studio.modelView {
                    StatusBadge(status: view.status)
                }
            }

            if let view = studio.modelView {
                HStack(alignment: .top, spacing: 14) {
                    ModelGlyphView(
                        glyph: view.glyph,
                        label: "Exact 64 by 64 model input for '\(view.character.char)'"
                    )
                    .frame(width: 76, height: 76)
                    .overlay {
                        RoundedRectangle(cornerRadius: 8)
                            .strokeBorder(Color(nsColor: .separatorColor))
                    }

                    VStack(alignment: .leading, spacing: 7) {
                        ForEach(view.character.candidates) { candidate in
                            CandidateRow(
                                candidate: candidate,
                                isChosen: candidate.char == view.character.char,
                                isEnabled: studio.canApplyOverrides,
                                onChoose: {
                                    Task { await studio.chooseAlternative(candidate) }
                                }
                            )
                        }
                        if view.character.candidates.isEmpty {
                            Text("No candidates for this crop.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }

                HStack(spacing: 8) {
                    Text("Other")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    TextField("Char", text: $customCharacter)
                        .textFieldStyle(.roundedBorder)
                        .font(.body.monospaced())
                        .frame(width: 52)
                        .onSubmit { applyCustomCharacter() }
                        .accessibilityLabel("Custom character")
                    Button("Lock") {
                        applyCustomCharacter()
                    }
                    .controlSize(.small)
                    .disabled(!studio.canApplyOverrides || customCharacter.count != 1)
                    .help("Lock this character to any printable non-space ASCII glyph")
                    Spacer()
                }

                HStack(spacing: 8) {
                    if view.character.locked {
                        Button {
                            Task { await studio.releaseLock() }
                        } label: {
                            Label("Release lock", systemImage: "lock.open")
                        }
                        .controlSize(.small)
                        .disabled(!studio.canApplyOverrides)
                        .help("Return this character to automatic recognition")
                    } else if !view.character.candidates.isEmpty {
                        Text("Click a guess or enter a custom character to lock it.")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if !studio.canApplyOverrides {
                        Text("Engine offline")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }

                HStack(spacing: 10) {
                    Text(view.character.id)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                    if view.character.locked {
                        Label("Locked", systemImage: "lock.fill")
                            .font(.caption2)
                            .foregroundStyle(.green)
                    }
                    if view.character.stale {
                        Label("Stale", systemImage: "exclamationmark.triangle.fill")
                            .font(.caption2)
                            .foregroundStyle(.orange)
                    }
                }

                Text(
                    view.glyph == nil
                        ? "Exact 64×64 model input · unavailable for this selection"
                        : "Exact 64×64 model input · centred white glyph on black"
                )
                .font(.caption2)
                .foregroundStyle(.tertiary)
            } else {
                Text("Draw a character to inspect the 64×64 model input, candidates, and confidence.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(14)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
        .overlay {
            RoundedRectangle(cornerRadius: 12)
                .strokeBorder(Color(nsColor: .separatorColor))
        }
    }

    private func applyCustomCharacter() {
        let value = customCharacter
        Task {
            await studio.chooseCharacter(value)
            if studio.lastError == nil {
                customCharacter = ""
            }
        }
    }
}

private struct CandidateRow: View {
    let candidate: InkCandidate
    let isChosen: Bool
    let isEnabled: Bool
    let onChoose: () -> Void

    var body: some View {
        Button(action: onChoose) {
            HStack(spacing: 8) {
                Text(display)
                    .font(.system(.body, design: .monospaced).weight(.semibold))
                    .foregroundStyle(isChosen ? Color.accentColor : Color.primary)
                    .frame(width: 20, alignment: .leading)

                GeometryReader { proxy in
                    ZStack(alignment: .leading) {
                        Capsule()
                            .fill(Color(nsColor: .quaternaryLabelColor))
                        Capsule()
                            .fill(Color.accentColor)
                            .frame(width: max(2, proxy.size.width * candidate.confidence))
                    }
                }
                .frame(height: 6)

                Text(candidate.confidence, format: .percent.precision(.fractionLength(0)))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .frame(width: 38, alignment: .trailing)

                Image(systemName: "checkmark")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(Color.accentColor)
                    .opacity(isChosen ? 1 : 0)
                    .frame(width: 12)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!isEnabled)
        .opacity(isEnabled ? 1 : 0.75)
        .help(helpText)
        .accessibilityLabel(accessibilityText)
        .accessibilityAddTraits(isChosen ? .isSelected : [])
    }

    private var display: String {
        candidate.char == " " ? "␣" : candidate.char
    }

    private var percent: Int {
        Int((candidate.confidence * 100).rounded())
    }

    private var helpText: String {
        if !isEnabled {
            return "'\(display)' · \(percent)% confidence · connect the engine to lock it"
        }
        if isChosen {
            return "'\(display)' · \(percent)% confidence · lock this character as '\(display)'"
        }
        return "'\(display)' · \(percent)% confidence · choose and lock"
    }

    private var accessibilityText: String {
        if isChosen {
            return "Selected \(display), \(percent)% confidence; lock as \(display)"
        }
        return "Lock as \(display), \(percent)% confidence"
    }
}

private struct StatusBadge: View {
    let status: StudioModel.ModelStatus

    var body: some View {
        Text(status.label)
            .font(.caption2.weight(.medium))
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(color.opacity(0.18), in: Capsule())
            .foregroundStyle(color)
    }

    private var color: Color {
        switch status {
        case .confident: return .green
        case .unsure: return .orange
        case .blank: return .secondary
        }
    }
}

private struct WarningsCard: View {
    let messages: [String]

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("Notes", systemImage: "info.circle")
                .font(.subheadline.weight(.medium))
            ForEach(Array(messages.enumerated()), id: \.offset) { _, message in
                Text(message)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
    }
}

private struct FooterBar: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(statusColor)
                .frame(width: 7, height: 7)
                .accessibilityHidden(true)
            Text(studio.connection.summary)
                .font(.caption)
                .foregroundStyle(.secondary)

            Spacer()

            if studio.phase != .idle {
                ProgressView()
                    .controlSize(.small)
                    .scaleEffect(0.7)
                    .accessibilityHidden(true)
                Text(studio.phase == .waiting ? "Waiting" : "Reading")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else if let latency = studio.recognition?.latencyMS {
                Text(String(format: "%.1f ms", latency))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
    }

    private var statusColor: Color {
        switch studio.connection {
        case .ready(let health): return health.modelLoaded ? .green : .yellow
        case .connecting: return .orange
        case .failed: return .red
        case .offline: return .secondary
        }
    }
}
