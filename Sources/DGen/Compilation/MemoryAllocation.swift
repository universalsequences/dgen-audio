/// Memory layout remapping and cell allocations.
import Foundation

public struct CellAllocations {
  public let cellVectorWidths: [CellID: Int]
  public let cellMappings: [CellID: CellID]
  public let totalMemorySlots: Int
  /// Precomputed tensor data: (physicalOffset, values) pairs to inject before kernel run
  public var tensorInitData: [(Int, [Float])] = []

  public init(totalMemorySlots: Int, cellMappings: [CellID: CellID], cellVectorWidths: [CellID: Int]) {
    self.cellVectorWidths = cellVectorWidths
    self.cellMappings = cellMappings
    self.totalMemorySlots = totalMemorySlots
  }
}

/// Remap memory slots to avoid conflicts between scalar and vector operations
///
/// - Parameter voiceCellId:
///   Optional synthesized voice-index cell used by MC rendering. This cell may not appear in UOps,
///   so remapping must reserve/address it explicitly when present.
/// Returns the total number of memory slots needed after remapping
func remapVectorMemorySlots(
  _ uopBlocks: inout [BlockUOps], cellSizes: [CellID: Int], voiceCellId: CellID?,
  graph: Graph? = nil,
  enableBufferReuse: Bool = false
)
  -> CellAllocations
{
  // Collect all memory operations and their execution modes
  var memoryUsage: [CellID: Int] = [:]  // vectorWidth per cell
  var allCellIds: Set<CellID> = []
  var cellUsedInMultipleModes: Set<CellID> = []

  // Helper to register a cell's usage and detect multi-mode access
  func registerCell(_ cellId: CellID, vectorWidth: Int) {
    allCellIds.insert(cellId)

    if let existingWidth = memoryUsage[cellId] {
      if existingWidth != vectorWidth {
        // Cell used in multiple execution modes
        cellUsedInMultipleModes.insert(cellId)
        // Upgrade to SIMD if any block uses it as SIMD
        // (SIMD needs 4x space, scalar can still access first element)
        if vectorWidth > 1 || existingWidth > 1 {
          memoryUsage[cellId] = max(vectorWidth, existingWidth)
        }
      }
    } else {
      memoryUsage[cellId] = vectorWidth
    }
  }

  // First pass: identify which memory cells are used in which execution modes
  for block in uopBlocks {
    for uop in block.ops {
      if let cellId = uop.op.memoryCellId {
        let memoryWidth: Int
        if case .simdBroadcastLoad = uop.op {
          memoryWidth = 1
        } else {
          memoryWidth = block.vectorWidth
        }
        registerCell(cellId, vectorWidth: memoryWidth)
      }
      // A kernel call addresses its cells as plain scalar-layout arrays.
      for cellId in uop.op.kernelCallCellIds {
        registerCell(cellId, vectorWidth: 1)
      }
    }
  }

  if let voiceCellId = voiceCellId {
    registerCell(voiceCellId, vectorWidth: 4)
  }

  if let graph = graph {
    for cellId in graph.parameterCells {
      registerCell(cellId, vectorWidth: 1)
    }
  }

  // Collect cells with injectable initial data (e.g. twiddle factors).
  // These get placed at low physical offsets so their indices stay within
  // Float32 exact integer range when passed through initial_state buffers.
  var injectableCellIds: Set<CellID> = []
  if let graph = graph {
    for tensorId in graph.tensors.keys.sorted() {
      guard let tensor = graph.tensors[tensorId] else { continue }
      if tensor.data != nil {
        injectableCellIds.insert(tensor.cellId)
      }
    }
  }

  // Liveness analysis: compute first/last use of each cell across all blocks.
  // Cells with non-overlapping lifetimes can share the same physical memory.
  // Only performed when enableBufferReuse is true.
  struct LivenessInterval {
    let cellId: CellID
    let firstUse: Int
    let lastUse: Int
    let size: Int
    let vectorWidth: Int
    let canReceiveReuse: Bool  // false for memoryAccumulate cells (need zeroed memory)
  }

  var reuseEligible: Set<CellID> = []
  var intervals: [LivenessInterval] = []

  if enableBufferReuse {
    // Persistent cells: survive across frame iterations, must not be reused.
    // Includes load/store/delay1 cells (detected from UOps) AND cells explicitly
    // marked as persistent by graph construction (circular buffers, ring buffers).
    var persistentCells: Set<CellID> = graph?.persistentCells ?? []
    let parameterCells: Set<CellID> = graph?.parameterCells ?? []

    // Graph-level state cells. The UOp scan below only recognizes
    // load/store/delay1/noise as persistent, so stateful ops that lower through
    // the TENSOR path (`.phasor`/`.accum`/… with a tensorIndex emit plain
    // memoryRead/memoryWrite) looked like transient tensor traffic and could be
    // aliased onto a tensor temporary — their state was clobbered every block.
    // Asking the ops themselves keeps one authority for what counts as state.
    if let graph = graph {
      for nodeId in graph.nodes.keys.sorted() {
        guard let node = graph.nodes[nodeId] else { continue }
        persistentCells.formUnion(node.op.persistentStateCellIds)
      }
    }
    var accumulateCells: Set<CellID> = []  // memoryAccumulate — need zeroed memory
    var cellFirstUse: [CellID: Int] = [:]
    var cellLastUse: [CellID: Int] = [:]

    // Compute liveness at EXECUTION-GROUP granularity, not UOp granularity.
    // A cell used anywhere in a group is live for the entire group's execution,
    // since a kernel reads/writes all its cells concurrently within the loop.
    //
    // A "group" is the set of adjacent blocks the C renderer will merge into a
    // single frame loop (CRenderer.prepareSchedule merges consecutive blocks
    // with identical frameOrder/temporality/dispatchMode/vectorWidth, and hop
    // islands wrap several blocks in one shared loop). Blocks that share a
    // frame loop INTERLEAVE per frame, so plain block-index liveness is wrong
    // there: block A's read at frame f+1 executes after block B's write at
    // frame f, even though A precedes B in block order. Measured failure:
    // membrane-tabla's hoisted strike-mask morph was clobbered by a later
    // per-frame temp sharing its buffer inside the merged FDTD loop.
    var blockGroup = [Int](repeating: 0, count: uopBlocks.count)
    do {
      let regions = HopIslandPass.buildRegions(for: uopBlocks)
      var group = -1
      var prevKey: (FrameOrder, Temporality, DispatchMode, Int)? = nil
      for region in regions {
        switch region {
        case .block(let idx):
          let b = uopBlocks[idx]
          let key = (b.frameOrder, b.temporality, b.dispatchMode, b.vectorWidth)
          if prevKey == nil || prevKey! != key {
            group += 1
            prevKey = key
          }
          blockGroup[idx] = group
        case .hopIsland(let island):
          group += 1
          for idx in island.blockIndices {
            blockGroup[idx] = group
          }
          prevKey = nil  // the block after an island always opens a new loop
        case .sequentialFrameGroup(let indices):
          group += 1
          for idx in indices {
            blockGroup[idx] = group
          }
          prevKey = nil
        }
      }
    }

    for (blockIndex, block) in uopBlocks.enumerated() {
      for uop in block.ops {
        if let cellId = uop.op.memoryCellId {
          switch uop.op {
          case .load, .store, .delay1, .noise, .eventLatch:
            persistentCells.insert(cellId)
          case .memoryAccumulate:
            accumulateCells.insert(cellId)
          default:
            break
          }
          // Regions may move independent setup before a hop island, so source
          // block order need not be execution order.
          let group = blockGroup[blockIndex]
          cellFirstUse[cellId] = min(cellFirstUse[cellId] ?? group, group)
          cellLastUse[cellId] = max(cellLastUse[cellId] ?? group, group)
        }
        for cellId in uop.op.kernelCallCellIds {
          let group = blockGroup[blockIndex]
          cellFirstUse[cellId] = min(cellFirstUse[cellId] ?? group, group)
          cellLastUse[cellId] = max(cellLastUse[cellId] ?? group, group)
        }
      }
    }

    // Determine which cells are eligible for buffer reuse.
    // Excluded: injectable (precomputed data), persistent (scalar feedback),
    // voice cell, and dual-use cells.
    // Frame-aware cells ARE eligible — their frame-indexed addressing is an
    // internal layout detail; inter-block liveness is the same as any other cell.
    // Accumulate cells can DONATE memory but cannot RECEIVE reused memory
    // (memoryAccumulate does += which expects zero; stale data corrupts results).
    for cellId in memoryUsage.keys {
      if injectableCellIds.contains(cellId) { continue }
      if persistentCells.contains(cellId) { continue }
      if parameterCells.contains(cellId) { continue }
      if cellId == voiceCellId { continue }
      reuseEligible.insert(cellId)
    }

    // Build sorted liveness intervals for eligible cells
    for cellId in reuseEligible.sorted() {
      guard let first = cellFirstUse[cellId], let last = cellLastUse[cellId] else { continue }
      let size = cellSizes[cellId] ?? 1
      let vw = memoryUsage[cellId] ?? 1
      let canReceiveReuse = !accumulateCells.contains(cellId)
      intervals.append(LivenessInterval(
        cellId: cellId, firstUse: first, lastUse: last, size: size, vectorWidth: vw,
        canReceiveReuse: canReceiveReuse))
    }
    // Total order: ties on firstUse must not depend on sort stability, or the
    // same graph gets a different memory layout (and kernel source) per compile.
    intervals.sort { ($0.firstUse, $0.cellId) < ($1.firstUse, $1.cellId) }
  }

  // Second pass: create remapping.
  // Strategy: injectable cells → physical offset 0+,
  // eligible cells → greedy interval-based reuse,
  // remaining cells → packed sequentially.
  var cellRemapping: [CellID: CellID] = [:]
  // When buffer reuse is enabled, pack everything contiguously (no identity mapping)
  // to avoid huge gaps from high cell IDs. Without reuse, use identity mapping for
  // single-element scalars to minimize remapping overhead.
  var nextAvailableSlot = enableBufferReuse ? 0 : (allCellIds.max() ?? -1) + 1

  // Place injectable cells at low offsets starting from 0
  var nextInjectableSlot = 0
  var reservedRange = 0  // physical slots [0, reservedRange) are taken by injectables
  for cellId in injectableCellIds.sorted() {
    let allocSize = cellSizes[cellId] ?? 1
    cellRemapping[cellId] = nextInjectableSlot
    nextInjectableSlot += allocSize
  }
  reservedRange = nextInjectableSlot
  // Injectable tensor data occupies real memory even when reuse is disabled.
  // Advancing only in reuse mode under-allocated graphs whose tensor view reads
  // a small slice of a larger initialized tensor (for example chained shrink).
  nextAvailableSlot = max(nextAvailableSlot, reservedRange)

  // Greedy interval-based allocation for reuse-eligible cells.
  // freeRegions tracks allocated regions that may become available for reuse.
  var freeRegions: [(offset: Int, size: Int, availableAfter: Int)] = []
  var reusedCount = 0

  let reuseLimit = ProcessInfo.processInfo.environment["DGEN_REUSE_LIMIT"].flatMap { Int($0) }

  for interval in intervals {
    let needsAlignment = interval.vectorWidth > 1
    let allocSize = needsAlignment ? max(4, interval.size) : interval.size
    let reuseAllowed = reuseLimit.map { reusedCount < $0 } ?? true

    // Find best-fit free region: must be available and large enough, prefer least waste.
    // Accumulate cells (memoryAccumulate) skip reuse — they do += and need zeroed memory.
    // They still DONATE their region to later cells after their last use.
    var bestIdx: Int? = nil
    var bestWaste = Int.max
    var bestOffset = 0

    if interval.canReceiveReuse && reuseAllowed {
      for (idx, region) in freeRegions.enumerated() {
        guard region.availableAfter < interval.firstUse else { continue }
        let effectiveOffset = needsAlignment ? ((region.offset + 3) / 4) * 4 : region.offset
        let usableSize = region.size - (effectiveOffset - region.offset)
        guard usableSize >= interval.size else { continue }
        let waste = usableSize - interval.size
        if waste < bestWaste {
          bestWaste = waste
          bestIdx = idx
          bestOffset = effectiveOffset
        }
      }
    }

    if let idx = bestIdx {
      cellRemapping[interval.cellId] = bestOffset
      freeRegions[idx].availableAfter = interval.lastUse
      reusedCount += 1
      if ProcessInfo.processInfo.environment["DGEN_DUMP_REUSE"] != nil {
        FileHandle.standardError.write(
          "[reuse] cell \(interval.cellId) size \(interval.size) blocks [\(interval.firstUse),\(interval.lastUse)] -> phys \(bestOffset) (reused)\n"
            .data(using: .utf8)!)
      }
    } else {
      // No reusable region — allocate fresh
      let offset: Int
      if needsAlignment {
        offset = ((nextAvailableSlot + 3) / 4) * 4
        nextAvailableSlot = offset + allocSize
      } else {
        offset = nextAvailableSlot
        nextAvailableSlot += allocSize
      }
      cellRemapping[interval.cellId] = offset
      freeRegions.append((offset: offset, size: allocSize, availableAfter: interval.lastUse))
      if ProcessInfo.processInfo.environment["DGEN_DUMP_REUSE"] != nil {
        FileHandle.standardError.write(
          "[reuse] cell \(interval.cellId) size \(interval.size) blocks [\(interval.firstUse),\(interval.lastUse)] -> phys \(offset) (fresh)\n"
            .data(using: .utf8)!)
      }
    }
  }

  // Remap non-eligible, non-injectable cells with original logic
  for (cellId, vw) in memoryUsage.sorted(by: { $0.key < $1.key }) {
    if injectableCellIds.contains(cellId) || reuseEligible.contains(cellId) { continue }
    let allocSize = cellSizes[cellId] ?? 1

    if vw > 1 {
      let alignedSlot = ((nextAvailableSlot + 3) / 4) * 4
      cellRemapping[cellId] = alignedSlot
      nextAvailableSlot = alignedSlot + max(4, allocSize)
    } else if allocSize > 1 {
      cellRemapping[cellId] = nextAvailableSlot
      nextAvailableSlot += allocSize
    } else if enableBufferReuse || cellId < reservedRange {
      // Pack contiguously when buffer reuse is on (no identity mapping gaps)
      cellRemapping[cellId] = nextAvailableSlot
      nextAvailableSlot += 1
    } else {
      cellRemapping[cellId] = cellId
    }
  }

  if ProcessInfo.processInfo.environment["DGEN_DUMP_REUSE"] != nil {
    for (cell, phys) in cellRemapping.sorted(by: { $0.value < $1.value }) {
      let sz = cellSizes[cell] ?? 1
      FileHandle.standardError.write(
        "[map] cell \(cell) -> phys \(phys) size \(sz)\n".data(using: .utf8)!)
    }
  }

  // Third pass: apply the remapping to all UOps
  for blockIndex in 0..<uopBlocks.count {
    for uopIndex in 0..<uopBlocks[blockIndex].ops.count {
      let uop = uopBlocks[blockIndex].ops[uopIndex]
      if let remappedOp = uop.op.withRemappedCellId(cellRemapping) {
        uopBlocks[blockIndex].ops[uopIndex] = UOp(
          op: remappedOp,
          value: uop.value,
          vectorWidth: uop.vectorWidth,
          scalarType: uop.scalarType
        )
      }
    }
  }

  if ProcessInfo.processInfo.environment["DGEN_DUMP_REUSE"] != nil {
    let watch: Set<CellID> = [360, 396, 432]
    for (blockIndex, block) in uopBlocks.enumerated() {
      for uop in block.ops {
        if let c = uop.op.memoryCellId, watch.contains(c) {
          FileHandle.standardError.write(
            "[touch] block \(blockIndex) phys \(c) op \(uop.op)\n".data(using: .utf8)!)
        }
      }
    }
  }

  return CellAllocations(
    totalMemorySlots: nextAvailableSlot,
    cellMappings: cellRemapping,
    cellVectorWidths: memoryUsage
  )
}
