import Foundation
import Ink2TextCore

/// One character cluster and the geometry used to place it.
public struct InkCharCluster: Equatable, Sendable {
    public var id: String
    public var strokes: [InkStroke]
    public var bbox: InkBBox
    public var gapBefore: Double
    public var spaceBefore: Bool

    public init(
        id: String,
        strokes: [InkStroke],
        bbox: InkBBox,
        gapBefore: Double = 0,
        spaceBefore: Bool = false
    ) {
        self.id = id
        self.strokes = strokes
        self.bbox = bbox
        self.gapBefore = gapBefore
        self.spaceBefore = spaceBefore
    }
}

/// One line of character clusters.
public struct InkLineCluster: Equatable, Sendable {
    public var bbox: InkBBox
    public var characters: [InkCharCluster]

    public init(bbox: InkBBox, characters: [InkCharCluster] = []) {
        self.bbox = bbox
        self.characters = characters
    }
}

/// Swift port of `ink2text/recognition/segment.py`.
public enum InkSegmenter {
    public static let defaultSpaceRatio = 0.60
    public static let defaultCharGapRatio = 0.06
    public static let defaultLineGapRatio = 0.45

    private static let minJoinOverlapRatio = 0.25
    private static let maxLineSpanFactor = 1.6
    private static let tinyLowerMarkRatio = 0.40
    private static let quoteMarkMinStrokeRatio = 1.8
    private static let quoteMarkMaxStrokeRatio = 7.0
    private static let quoteMarkMinUprightRatio = 1.25
    static let quotePairMaxGapFactor = 3.0
    private static let quotePairHeightTolerance = 0.30
    private static let quotePairMinOverlap = 0.65

    static func escapeIdentifier(_ value: String) -> String {
        value
            .replacingOccurrences(of: "%", with: "%25")
            .replacingOccurrences(of: ":", with: "%3A")
            .replacingOccurrences(of: ",", with: "%2C")
    }

    static func clusterID(for strokes: [InkStroke]) -> String {
        let ordered = strokes.map(\.id).sorted {
            Array($0.utf8).lexicographicallyPrecedes(Array($1.utf8))
        }
        return "c:" + ordered.map(escapeIdentifier).joined(separator: ",")
    }

    /// Segment a document into lines and character clusters.
    ///
    /// Ratios must be finite and non-negative. Invalid ratios return no
    /// clusters, matching the non-throwing Swift API used by all call sites.
    public static func segment(
        _ document: InkCanvasDocument,
        spaceRatio: Double = defaultSpaceRatio,
        charGapRatio: Double = defaultCharGapRatio,
        lineGapRatio: Double = defaultLineGapRatio
    ) -> [InkLineCluster] {
        guard spaceRatio.isFinite, spaceRatio >= 0,
              charGapRatio.isFinite, charGapRatio >= 0,
              lineGapRatio.isFinite, lineGapRatio >= 0 else {
            return []
        }

        let strokes = document.strokes.filter { !$0.points.isEmpty }
        let boxes: [InkBBox] = strokes.compactMap(\.bounds)
        guard !boxes.isEmpty else { return [] }

        let heights = boxes.map(\.height).filter { $0 > 0 }
        let medianHeight = median(heights) ?? 1.0
        let maxHeight = heights.max() ?? 1.0
        let referenceHeight = max(medianHeight, 0.5 * maxHeight)
        let mergeGap = max(2.0, lineGapRatio * referenceHeight)

        let bands = lineBands(
            boxes,
            mergeGap: mergeGap,
            maxBandSpanFactor: maxLineSpanFactor
        )
        let assignments = assignToBands(boxes, bands: bands)

        var lines: [InkLineCluster] = []
        for bandIndex in bands.indices {
            let lineStrokes = zip(strokes, assignments)
                .filter { $0.1 == bandIndex }
                .map(\.0)
            guard !lineStrokes.isEmpty else { continue }

            let lineBoxes = lineStrokes.compactMap(\.bounds)
            guard !lineBoxes.isEmpty else { continue }
            let lineBox = union(lineBoxes)
            let lineHeight = max(lineBox.height, medianHeight, 1.0)
            let line = buildLine(
                lineStrokes,
                lineHeight: lineHeight,
                charGapRatio: charGapRatio,
                spaceRatio: spaceRatio
            )
            if !line.characters.isEmpty {
                lines.append(line)
            }
        }

        let linesWithOrder = lines.enumerated()
        lines = linesWithOrder.sorted { left, right in
            if left.element.bbox.minY != right.element.bbox.minY {
                return left.element.bbox.minY < right.element.bbox.minY
            }
            return left.offset < right.offset
        }.map(\.element)
        return lines
    }

    private struct Band {
        var top: Double
        var bottom: Double
        var tallest: Double
    }

    private static func lineBands(
        _ boxes: [InkBBox],
        mergeGap: Double,
        maxBandSpanFactor: Double
    ) -> [Band] {
        var bands: [Band] = []
        let ordered = boxes.enumerated().sorted { left, right in
            let first = left.element
            let second = right.element
            if first.minY != second.minY { return first.minY < second.minY }
            if first.maxY != second.maxY { return first.maxY < second.maxY }
            return left.offset < right.offset
        }.map(\.element)

        for box in ordered {
            if var last = bands.last {
                let candidateBottom = max(last.bottom, box.maxY)
                let tallest = max(last.tallest, box.height)
                let maxSpan = max(4.0, maxBandSpanFactor * tallest)
                let fits = candidateBottom - last.top <= maxSpan
                let overlaps = box.minY <= last.bottom
                let near = box.minY - last.bottom <= mergeGap
                if fits && (overlaps || near) {
                    last.bottom = candidateBottom
                    last.tallest = tallest
                    bands[bands.count - 1] = last
                    continue
                }
            }
            bands.append(Band(top: box.minY, bottom: box.maxY, tallest: box.height))
        }
        return bands
    }

    private static func assignToBands(_ boxes: [InkBBox], bands: [Band]) -> [Int] {
        boxes.map { box in
            var bestIndex = 0
            var bestOverlap = -Double.infinity
            for (index, band) in bands.enumerated() {
                let overlap = min(box.maxY, band.bottom) - max(box.minY, band.top)
                if overlap > bestOverlap {
                    bestOverlap = overlap
                    bestIndex = index
                }
            }
            return bestIndex
        }
    }

    private static func buildLine(
        _ strokes: [InkStroke],
        lineHeight: Double,
        charGapRatio: Double,
        spaceRatio: Double
    ) -> InkLineCluster {
        let boxes = strokes.compactMap(\.bounds)
        guard boxes.count == strokes.count, !boxes.isEmpty else {
            return InkLineCluster(bbox: .zero)
        }

        let characterGap = max(2.0, charGapRatio * lineHeight)
        let spaceGap = max(characterGap * 1.5, spaceRatio * lineHeight)

        var unionFind = UnionFind(count: strokes.count)
        for left in 0..<strokes.count {
            for right in (left + 1)..<strokes.count {
                if strokesJoin(
                    strokes[left],
                    strokes[right],
                    leftBox: boxes[left],
                    rightBox: boxes[right],
                    characterGap: characterGap
                ) {
                    unionFind.union(left, right)
                }
            }
        }

        joinQuotePairs(strokes, boxes: boxes, unionFind: &unionFind)

        var groups: [Int: [Int]] = [:]
        var groupOrder: [Int] = []
        for index in strokes.indices {
            let root = unionFind.find(index)
            if groups[root] == nil {
                groupOrder.append(root)
            }
            groups[root, default: []].append(index)
        }

        var clusters: [InkCharCluster] = []
        for root in groupOrder {
            guard let indices = groups[root] else { continue }
            let clusterStrokes = indices.map { strokes[$0] }
            let clusterBox = union(indices.map { boxes[$0] })
            let clusterID = Self.clusterID(for: clusterStrokes)
            clusters.append(
                InkCharCluster(
                    id: clusterID,
                    strokes: clusterStrokes,
                    bbox: clusterBox
                )
            )
        }

        let clusterIndices = Array(clusters.indices)
        clusters = clusterIndices.sorted { left, right in
            let first = clusters[left].bbox
            let second = clusters[right].bbox
            if first.minX != second.minX { return first.minX < second.minX }
            if first.minY != second.minY { return first.minY < second.minY }
            return left < right
        }.map { clusters[$0] }

        var previous: InkCharCluster?
        for index in clusters.indices {
            if let previous {
                let gap = max(0.0, clusters[index].bbox.minX - previous.bbox.maxX)
                clusters[index].gapBefore = gap
                clusters[index].spaceBefore = gap > spaceGap
            }
            previous = clusters[index]
        }

        return InkLineCluster(bbox: union(boxes), characters: clusters)
    }

    private static func strokesJoin(
        _ left: InkStroke,
        _ right: InkStroke,
        leftBox: InkBBox,
        rightBox: InkBBox,
        characterGap: Double
    ) -> Bool {
        let overlap = min(leftBox.maxX, rightBox.maxX) - max(leftBox.minX, rightBox.minX)
        if overlap > 0 {
            let narrower = min(leftBox.width, rightBox.width)
            if narrower <= 0 { return true }
            if overlap >= minJoinOverlapRatio * narrower { return true }
            return strokesTouch(left, right)
        }
        let gap = max(0.0, leftBox.horizontalGap(rightBox))
        guard gap <= characterGap else { return false }
        return !(
            tinyLowerMark(leftBox, other: rightBox)
            || tinyLowerMark(rightBox, other: leftBox)
        )
    }

    private static func tinyLowerMark(_ box: InkBBox, other: InkBBox) -> Bool {
        guard other.height > 0,
              box.height <= tinyLowerMarkRatio * other.height else {
            return false
        }
        if box.minY + box.maxY >= other.minY + other.maxY {
            return true
        }
        return min(box.maxY, other.maxY) > max(box.minY, other.minY)
    }

    static func quoteMarkBox(_ box: InkBBox, stroke: InkStroke) -> Bool {
        let strokeWidth = max(1.0, stroke.width)
        guard box.height >= quoteMarkMinStrokeRatio * strokeWidth,
              box.height <= quoteMarkMaxStrokeRatio * strokeWidth else {
            return false
        }
        return box.width <= 0
            || box.height >= quoteMarkMinUprightRatio * box.width
    }

    private static func joinQuotePairs(
        _ strokes: [InkStroke],
        boxes: [InkBBox],
        unionFind: inout UnionFind
    ) {
        guard strokes.count >= 2 else { return }
        var rootSizes: [Int: Int] = [:]
        for index in strokes.indices {
            let root = unionFind.find(index)
            rootSizes[root, default: 0] += 1
        }
        var candidates = strokes.indices.filter { index in
            rootSizes[unionFind.find(index)] == 1
                && quoteMarkBox(boxes[index], stroke: strokes[index])
        }
        guard candidates.count >= 2 else { return }
        candidates.sort { left, right in
            let first = boxes[left]
            let second = boxes[right]
            if first.minX != second.minX { return first.minX < second.minX }
            if first.minY != second.minY { return first.minY < second.minY }
            return left < right
        }
        let lineBox = union(boxes)
        var used = Set<Int>()
        for position in candidates.indices {
            let leftIndex = candidates[position]
            if used.contains(leftIndex) { continue }
            let leftBox = boxes[leftIndex]
            let leftStroke = strokes[leftIndex]
            for rightIndex in candidates[(position + 1)...] {
                if used.contains(rightIndex) { continue }
                let rightBox = boxes[rightIndex]
                let rightStroke = strokes[rightIndex]
                let gap = max(0.0, rightBox.minX - leftBox.maxX)
                let gapLimit = quotePairMaxGapFactor
                    * max(leftStroke.width, rightStroke.width)
                if gap > gapLimit { break }
                if quotePairCompatible(
                    leftBox,
                    rightBox,
                    lineBox: lineBox
                ) {
                    unionFind.union(leftIndex, rightIndex)
                    used.insert(leftIndex)
                    used.insert(rightIndex)
                    break
                }
            }
        }
    }

    static func quotePairCompatible(
        _ leftBox: InkBBox,
        _ rightBox: InkBBox,
        lineBox: InkBBox
    ) -> Bool {
        let leftHeight = max(0.0, leftBox.height)
        let rightHeight = max(0.0, rightBox.height)
        let shorter = min(leftHeight, rightHeight)
        let taller = max(leftHeight, rightHeight)
        guard shorter > 0,
              taller - shorter <= quotePairHeightTolerance * taller else {
            return false
        }
        let overlap = min(leftBox.maxY, rightBox.maxY)
            - max(leftBox.minY, rightBox.minY)
        guard overlap >= quotePairMinOverlap * shorter else { return false }
        let pairTop = min(leftBox.minY, rightBox.minY)
        let pairBottom = max(leftBox.maxY, rightBox.maxY)
        let pairCenter = (pairTop + pairBottom) / 2.0
        if lineBox.height > 1.8 * taller,
           pairCenter > lineBox.minY + 0.65 * lineBox.height {
            return false
        }
        return true
    }

    private static func strokesTouch(_ left: InkStroke, _ right: InkStroke) -> Bool {
        let contact = (max(left.width, 1.0) + max(right.width, 1.0)) / 2.0
        let limitSquared = contact * contact
        for leftSegment in segments(left) {
            for rightSegment in segments(right) {
                if segmentDistanceSquared(leftSegment, rightSegment) <= limitSquared {
                    return true
                }
            }
        }
        return false
    }

    private typealias Segment = (CGPoint, CGPoint)

    private static func segments(_ stroke: InkStroke) -> [Segment] {
        let points = stroke.points.map { CGPoint(x: $0.x, y: $0.y) }
        guard let first = points.first else { return [] }
        if points.count == 1 { return [(first, first)] }
        return zip(points, points.dropFirst()).map { ($0.0, $0.1) }
    }

    private static func segmentDistanceSquared(_ left: Segment, _ right: Segment) -> Double {
        let (a, b) = left
        let (c, d) = right
        if segmentsIntersect(a, b, c, d) { return 0 }
        return min(
            pointSegmentDistanceSquared(a, c, d),
            pointSegmentDistanceSquared(b, c, d),
            pointSegmentDistanceSquared(c, a, b),
            pointSegmentDistanceSquared(d, a, b)
        )
    }

    private static func pointSegmentDistanceSquared(
        _ point: CGPoint,
        _ start: CGPoint,
        _ end: CGPoint
    ) -> Double {
        let dx = Double(end.x - start.x)
        let dy = Double(end.y - start.y)
        let lengthSquared = dx * dx + dy * dy
        if lengthSquared <= 0 {
            let px = Double(point.x - start.x)
            let py = Double(point.y - start.y)
            return px * px + py * py
        }
        let px = Double(point.x - start.x)
        let py = Double(point.y - start.y)
        var t = (px * dx + py * dy) / lengthSquared
        t = max(0.0, min(1.0, t))
        let nearestX = Double(start.x) + t * dx
        let nearestY = Double(start.y) + t * dy
        let offsetX = Double(point.x) - nearestX
        let offsetY = Double(point.y) - nearestY
        return offsetX * offsetX + offsetY * offsetY
    }

    private static func segmentsIntersect(
        _ a: CGPoint,
        _ b: CGPoint,
        _ c: CGPoint,
        _ d: CGPoint
    ) -> Bool {
        func cross(_ origin: CGPoint, _ first: CGPoint, _ second: CGPoint) -> Double {
            Double(first.x - origin.x) * Double(second.y - origin.y)
                - Double(first.y - origin.y) * Double(second.x - origin.x)
        }

        func onSegment(_ start: CGPoint, _ end: CGPoint, _ point: CGPoint) -> Bool {
            min(start.x, end.x) <= point.x && point.x <= max(start.x, end.x)
                && min(start.y, end.y) <= point.y && point.y <= max(start.y, end.y)
        }

        let abC = cross(a, b, c)
        let abD = cross(a, b, d)
        let cdA = cross(c, d, a)
        let cdB = cross(c, d, b)
        if ((abC > 0) != (abD > 0)) && ((cdA > 0) != (cdB > 0)) {
            return true
        }
        if abs(abC) <= 1e-9 && onSegment(a, b, c) { return true }
        if abs(abD) <= 1e-9 && onSegment(a, b, d) { return true }
        if abs(cdA) <= 1e-9 && onSegment(c, d, a) { return true }
        return abs(cdB) <= 1e-9 && onSegment(c, d, b)
    }

    private static func median(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        if sorted.count.isMultiple(of: 2) {
            return (sorted[middle - 1] + sorted[middle]) / 2.0
        }
        return sorted[middle]
    }

    private static func union(_ boxes: [InkBBox]) -> InkBBox {
        guard var result = boxes.first else { return .zero }
        for box in boxes.dropFirst() {
            let minX = min(result.minX, box.minX)
            let minY = min(result.minY, box.minY)
            let maxX = max(result.maxX, box.maxX)
            let maxY = max(result.maxY, box.maxY)
            result = InkBBox(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
        }
        return result
    }
}

private extension InkBBox {
    static let zero = InkBBox(x: 0, y: 0, width: 0, height: 0)

    func horizontalGap(_ other: InkBBox) -> Double {
        max(minX, other.minX) - min(maxX, other.maxX)
    }
}

private struct UnionFind {
    private var parent: [Int]

    init(count: Int) {
        parent = Array(0..<count)
    }

    mutating func find(_ item: Int) -> Int {
        var root = item
        while parent[root] != root {
            root = parent[root]
        }
        var current = item
        while parent[current] != root {
            let next = parent[current]
            parent[current] = root
            current = next
        }
        return root
    }

    mutating func union(_ left: Int, _ right: Int) {
        let leftRoot = find(left)
        let rightRoot = find(right)
        if leftRoot != rightRoot {
            parent[rightRoot] = leftRoot
        }
    }
}
