import Foundation

/// The single JSON line the bridge prints on stdout when it starts.
public struct BridgeHandshake: Codable, Equatable, Sendable {
    public var host: String
    public var port: Int
    public var token: String
    public var tokenFile: String?
    public var version: String

    public init(host: String, port: Int, token: String, tokenFile: String? = nil, version: String) {
        self.host = host
        self.port = port
        self.token = token
        self.tokenFile = tokenFile
        self.version = version
    }

    /// Loopback base URL. IPv6 hosts are bracketed.
    ///
    /// Throws when the handshake does not describe a loopback endpoint so a
    /// malformed child response cannot crash or redirect requests off-device.
    public var baseURL: URL {
        get throws {
            guard Self.loopbackHosts.contains(host),
                  (1...65_535).contains(port) else {
                throw BridgeError.invalidResponse
            }
            let authority = host.contains(":") ? "[\(host)]" : host
            guard let url = URL(string: "http://\(authority):\(port)") else {
                throw BridgeError.invalidResponse
            }
            return url
        }
    }

    private static let loopbackHosts: Set<String> = ["127.0.0.1", "::1", "localhost"]

    private enum CodingKeys: String, CodingKey {
        case host
        case port
        case token
        case tokenFile = "token_file"
        case version
    }
}

public enum BridgeError: Error, LocalizedError, Equatable, Sendable {
    case notConnected
    case invalidResponse
    case httpStatus(Int, String)
    case decoding(String)
    case launch(String)
    case processExited(String)
    case documentInvalid(String)
    case transport(String)

    public var errorDescription: String? {
        switch self {
        case .notConnected:
            return "The local engine is not connected."
        case .invalidResponse:
            return "The local engine returned an unexpected response."
        case let .httpStatus(status, message):
            return message.isEmpty ? "The local engine returned HTTP \(status)." : message
        case let .decoding(detail):
            return "Could not read the engine response: \(detail)"
        case let .launch(detail):
            return "Could not start the local engine: \(detail)"
        case let .processExited(detail):
            return "The local engine stopped. \(detail)"
        case let .documentInvalid(detail):
            return "The drawing could not be sent: \(detail)"
        case let .transport(detail):
            return "Could not reach the local engine: \(detail)"
        }
    }
}

/// A recognition backend. The bridge client is the only implementation today;
/// a Core ML implementation for the iPad build will conform to the same
/// protocol without changing the UI.
public protocol InkRecognitionEngine: Sendable {
    func health() async throws -> BridgeHealth
    func version() async throws -> BridgeVersionInfo
    func recognize(
        _ document: InkCanvasDocument,
        options: InkRecognitionOptions
    ) async throws -> InkRecognition
    func lockCharacter(
        documentID: String,
        characterID: String,
        char: String
    ) async throws
    func unlockCharacter(documentID: String, characterID: String) async throws
    func corrections() async throws -> CorrectionSummary
    func clearCorrections() async throws
}

/// HTTP client for the loopback bridge.
public actor LoopbackBridgeClient: InkRecognitionEngine {
    private let baseURL: URL
    private let token: String
    private let session: URLSession

    public init(handshake: BridgeHandshake) throws {
        try self.init(baseURL: handshake.baseURL, token: handshake.token)
    }

    public init(baseURL: URL, token: String) {
        self.baseURL = baseURL
        self.token = token
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 30
        configuration.timeoutIntervalForResource = 60
        configuration.waitsForConnectivity = false
        configuration.httpShouldSetCookies = false
        configuration.urlCache = nil
        self.session = URLSession(configuration: configuration)
    }

    public func health() async throws -> BridgeHealth {
        try decode(BridgeHealth.self, from: await send(path: "/v1/health", method: "GET"))
    }

    public func version() async throws -> BridgeVersionInfo {
        try decode(BridgeVersionInfo.self, from: await send(path: "/v1/version", method: "GET"))
    }

    public func recognize(
        _ document: InkCanvasDocument,
        options: InkRecognitionOptions = .studio
    ) async throws -> InkRecognition {
        let body: Data
        do {
            body = try document.encodedJSON(options: options)
        } catch {
            throw BridgeError.documentInvalid(error.localizedDescription)
        }
        let data = try await send(path: "/v1/recognize", method: "POST", body: body)
        return try decode(InkRecognition.self, from: data)
    }

    public func lockCharacter(
        documentID: String,
        characterID: String,
        char: String
    ) async throws {
        let body = try JSONEncoder().encode(
            LockRequest(documentID: documentID, characterID: characterID, char: char)
        )
        _ = try await send(path: "/v1/lock", method: "POST", body: body)
    }

    public func unlockCharacter(documentID: String, characterID: String) async throws {
        let body = try JSONEncoder().encode(
            UnlockRequest(documentID: documentID, characterID: characterID)
        )
        _ = try await send(path: "/v1/unlock", method: "POST", body: body)
    }

    public func corrections() async throws -> CorrectionSummary {
        try decode(
            CorrectionSummary.self,
            from: await send(path: "/v1/corrections", method: "GET")
        )
    }

    public func clearCorrections() async throws {
        _ = try await send(path: "/v1/corrections", method: "DELETE")
    }

    private func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw BridgeError.decoding(String(describing: error))
        }
    }

    private func send(path: String, method: String, body: Data? = nil) async throws -> Data {
        guard let url = URL(string: path, relativeTo: baseURL) else {
            throw BridgeError.invalidResponse
        }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let body {
            request.httpBody = body
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }

        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch let error as URLError {
            throw BridgeError.transport(error.localizedDescription)
        }

        guard let http = response as? HTTPURLResponse else {
            throw BridgeError.invalidResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            throw BridgeError.httpStatus(http.statusCode, Self.serverMessage(from: data))
        }
        return data
    }

    private static func serverMessage(from data: Data) -> String {
        struct ErrorBody: Decodable {
            let error: String
        }
        return (try? JSONDecoder().decode(ErrorBody.self, from: data))?.error ?? ""
    }
}

private struct LockRequest: Encodable {
    let documentID: String
    let characterID: String
    let char: String

    private enum CodingKeys: String, CodingKey {
        case documentID = "document_id"
        case characterID = "character_id"
        case char
    }
}

private struct UnlockRequest: Encodable {
    let documentID: String
    let characterID: String

    private enum CodingKeys: String, CodingKey {
        case documentID = "document_id"
        case characterID = "character_id"
    }
}
