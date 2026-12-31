import XCTest
import Ink2TextCore
@testable import Ink2TextStudio

final class CharacterTextEditTests: XCTestCase {
    private func recognition(
        text: String = "A B\nCD",
        lines: [[(String, String)]]? = nil
    ) -> InkRecognition {
        let box = InkBBox(x: 0, y: 0, width: 10, height: 10)
        let source = lines ?? [
            [("A", "c:1"), ("B", "c:2")],
            [("C", "c:3"), ("D", "c:4")],
        ]
        return InkRecognition(
            text: text,
            lines: source.map { line in
                InkLine(
                    bbox: box,
                    characters: line.map { char, id in
                        InkCharacter(char: char, id: id, bbox: box)
                    }
                )
            }
        )
    }

    func testSlotsMapRecognisedCharactersAcrossSpacesAndLines() {
        XCTAssertEqual(
            CharacterTextEdit.slots(for: recognition()),
            ["c:1", nil, "c:2", nil, "c:3", "c:4"]
        )
        XCTAssertEqual(
            CharacterTextEdit.slots(for: recognition(text: "", lines: [])),
            []
        )
    }

    func testSlotsRejectDuplicateIDsAndMisalignedText() {
        let duplicate = recognition(
            text: "A\nB",
            lines: [
                [("A", "c:1")],
                [("B", "c:1")],
            ]
        )
        XCTAssertNil(CharacterTextEdit.slots(for: duplicate))

        XCTAssertNil(CharacterTextEdit.slots(for: recognition(text: "A B\nC")))
        XCTAssertNil(
            CharacterTextEdit.slots(for: recognition(text: " A B\nCD"))
        )
        XCTAssertNil(
            CharacterTextEdit.slots(
                for: recognition(
                    text: "A B\nCD",
                    lines: [
                        [("X", "c:1"), ("B", "c:2")],
                        [("C", "c:3"), ("D", "c:4")],
                    ]
                )
            )
        )
    }

    func testOutcomeMapsInPlaceCharacterAndRangeEditsToLocks() {
        let current = recognition()
        XCTAssertEqual(
            CharacterTextEdit.outcome(
                from: "A B\nCD",
                to: "A B\nCD",
                recognition: current
            ),
            .unchanged
        )
        XCTAssertEqual(
            CharacterTextEdit.outcome(
                from: "A B\nCD",
                to: "4 B\nCD",
                recognition: current
            ),
            .locks(["c:1": "4"])
        )
        XCTAssertEqual(
            CharacterTextEdit.outcome(
                from: "A B\nCD",
                to: "X Y\nZW",
                recognition: current
            ),
            .locks(["c:1": "X", "c:2": "Y", "c:3": "Z", "c:4": "W"])
        )
    }

    func testOutcomeMapsPartialRangeEditsAndApplyingSkipsInvalidLocks() {
        let current = recognition()
        XCTAssertEqual(
            CharacterTextEdit.outcome(
                from: "A B\nCD",
                to: "A X\nC4",
                recognition: current
            ),
            .locks(["c:2": "X", "c:4": "4"])
        )
        XCTAssertEqual(
            CharacterTextEdit.outcome(
                from: "A B\nCD",
                to: "e\u{301} B\nCD",
                recognition: current
            ),
            .freeForm
        )
        XCTAssertEqual(
            CharacterTextEdit.applying(
                locks: ["c:1": "e\u{301}", "c:2": "Q", "c:3": " "],
                to: current
            ),
            "A Q\nCD"
        )
    }

    func testOutcomeFallsBackForStructuralOrUnsupportedEdits() {
        let current = recognition()
        let cases: [(String, String)] = [
            ("A B\nCD", "A B\nCD!"),
            ("A B\nCD", "A B\nC"),
            ("A B\nCD", "A_B\nCD"),
            ("A B\nCD", "A B CD"),
            ("A B\nCD", "é B\nCD"),
            ("A B\nCD", "A B\nC "),
            ("A B\nCD", "   \n  "),
        ]
        for (old, new) in cases {
            XCTAssertEqual(
                CharacterTextEdit.outcome(
                    from: old,
                    to: new,
                    recognition: current
                ),
                .freeForm,
                "expected free-form fallback for \(new.debugDescription)"
            )
        }

        XCTAssertEqual(
            CharacterTextEdit.outcome(
                from: "A",
                to: "B",
                recognition: nil
            ),
            .freeForm
        )
        XCTAssertEqual(
            CharacterTextEdit.outcome(
                from: "A B\nCD",
                to: "X B\nCD",
                recognition: recognition(text: "A B\nC")
            ),
            .freeForm
        )
    }

    func testApplyingLocksOverlaysCharactersAndPreservesStructure() {
        let current = recognition()
        XCTAssertEqual(
            CharacterTextEdit.applying(locks: [:], to: current),
            "A B\nCD"
        )
        XCTAssertEqual(
            CharacterTextEdit.applying(locks: ["c:2": "Q"], to: current),
            "A Q\nCD"
        )
        XCTAssertEqual(
            CharacterTextEdit.applying(
                locks: ["c:1": "X", "c:2": "Y", "c:3": "Z", "c:4": "W"],
                to: current
            ),
            "X Y\nZW"
        )
        XCTAssertEqual(
            CharacterTextEdit.applying(
                locks: ["missing": "X", "c:1": " ", "c:2": "AB"],
                to: current
            ),
            "A B\nCD"
        )
        XCTAssertNil(
            CharacterTextEdit.applying(
                locks: ["c:1": "X"],
                to: recognition(text: "A B\nC")
            )
        )
    }

    func testLockableCharactersArePrintableNonSpaceASCII() {
        for scalar in 0x21...0x7E {
            let char = Character(String(UnicodeScalar(scalar)!))
            XCTAssertTrue(CharacterTextEdit.isLockable(char))
        }
        for char in [Character(" "), Character("\n"), Character("\t"), Character("é")] {
            XCTAssertFalse(CharacterTextEdit.isLockable(char))
        }
    }
}
