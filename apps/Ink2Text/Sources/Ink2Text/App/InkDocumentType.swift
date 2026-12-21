import UniformTypeIdentifiers

extension UTType {
    /// Local Ink2Text drawing file. The packaged app exports
    /// `com.ink2text.document` in `Info.plist`; resolving by extension also
    /// keeps development builds (which lack that declaration) working.
    static var ink2TextDocument: UTType {
        UTType(filenameExtension: "ink2text")
            ?? UTType(exportedAs: "com.ink2text.document", conformingTo: .json)
    }

    /// Local JSON Lines file used by the offline evaluation harness.
    static var ink2TextEvaluationFixture: UTType {
        UTType(filenameExtension: "jsonl") ?? .json
    }
}
