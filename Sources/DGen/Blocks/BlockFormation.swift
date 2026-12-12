/// Block partitioning, fusion, spectral isolation, tensor/reduce/memory splitting.
import Foundation

// Block partitioning that works with feedback group-aware sorted nodes
public func partitionIntoBlocks(
  sorted: [NodeID], scalar: Set<NodeID>, g: Graph,
  debug: Bool = false
) -> [Block] {
  var blocks: [Block] = []
  var currentBlock: Block? = nil

  for nodeId in sorted {
    let isScalar = scalar.contains(nodeId)
    let frameOrder: FrameOrder = isScalar ? .sequential : .parallel

    // `.circuitNewtonPort` is a projection of an extra output variable defined by
    // its parent `.circuitNewton` UOp. Co-locate it in the parent's block so
    // `wireCrossBlockGlobals` exports the extra output variable whenever a later
    // block reads it.
    if let node = g.nodes[nodeId], case .circuitNewtonPort = node.op,
      let newtonId = node.inputs.first
    {
      if let current = currentBlock, current.nodes.contains(newtonId) {
        currentBlock!.nodes.append(nodeId)
        continue
      }
      if let targetBlockIdx = blocks.firstIndex(where: { $0.nodes.contains(newtonId) }) {
        blocks[targetBlockIdx].nodes.append(nodeId)
        continue
      }
    }

    // Special handling for output nodes - they go in the same block as their dependencies.
    // Value inputs only: temporality analysis now runs before block formation, so
    // temporalDependencies (hop counters, position deps) are already populated here —
    // following them would drag the output into the counter's (much earlier) block,
    // ahead of its value producer.
    if let node = g.nodes[nodeId], case .output = node.op {
      // Find the block containing the first dependency
      var targetBlockIdx = -1
      for inputID in node.inputs {
        for (blockIdx, block) in blocks.enumerated() {
          if block.nodes.contains(inputID) {
            targetBlockIdx = blockIdx
            break
          }
        }
        if targetBlockIdx != -1 { break }
      }

      if targetBlockIdx != -1 && targetBlockIdx < blocks.count {
        blocks[targetBlockIdx].nodes.append(nodeId)
        if debug {
          print(
            "📍 Placed output node \(nodeId) in block \(targetBlockIdx) with its dependency"
          )
        }
      } else if currentBlock != nil {
        currentBlock!.nodes.append(nodeId)
        if debug {
          print("📍 Placed output node \(nodeId) in current block")
        }
      } else {
        currentBlock = Block(frameOrder: frameOrder)
        currentBlock!.nodes.append(nodeId)
      }
      continue
    }

    // Regular node handling - group consecutive nodes of same kind together
    if let current = currentBlock {
      if current.frameOrder == frameOrder {
        currentBlock!.nodes.append(nodeId)
      } else {
        blocks.append(current)
        currentBlock = Block(frameOrder: frameOrder)
        currentBlock!.nodes.append(nodeId)
      }
    } else {
      currentBlock = Block(frameOrder: frameOrder)
      currentBlock!.nodes.append(nodeId)
    }
  }

  // Don't forget the last block
  if let current = currentBlock {
    blocks.append(current)
  }

  // Remove empty blocks (can arise from special placement of outputs or limits)
  blocks.removeAll { $0.nodes.isEmpty }

  if debug {
    print("📦 Created \(blocks.count) blocks")
    for (i, block) in blocks.enumerated() {
      print("  Block \(i) (\(block.frameOrder)): \(block.nodes)")
    }
  }

  return blocks
}

/// Merge consecutive blocks of the same kind into a single block.
public func fuseBlocks(_ blocks: [Block]) -> [Block] {
  var fused: [Block] = []
  for b in blocks {
    if b.nodes.isEmpty { continue }
    if let lastIdx = fused.indices.last, fused[lastIdx].frameOrder == b.frameOrder {
      fused[lastIdx].nodes.append(contentsOf: b.nodes)
    } else {
      fused.append(b)
    }
  }
  return fused
}

/// Promote scalar tensor-reduction blocks that are independent across frames.
///
/// Backward broadcast gradients commonly lower to `sum(tensor) -> scalar math`.
/// A `seq` ordering edge can conservatively classify that whole block as
/// sequential even though each frame reads a disjoint frame-aware tensor slice.
/// On Metal, leaving such a block sequential makes one GPU thread perform every
/// tensor reduction for every frame.  Keep this intentionally narrow: the block
/// must start with `sum` and contain only pure scalar arithmetic. Feedback
/// membership does not disqualify it: blocks are kernel boundaries, so all of
/// the reduction's inputs have already been materialized before this kernel and
/// its only cross-frame writes are the compiler-managed output tape.
public func promoteFrameIndependentSumBlocks(_ blocks: inout [Block], graph: Graph) {
  func isPureScalarMath(_ op: LazyOp) -> Bool {
    switch op {
    case .sum,
      .constant,
      .add, .sub, .div, .mul, .neg, .detach,
      .abs, .sign, .sin, .cos, .tan, .atan, .tanh, .exp, .log, .log10, .sqrt,
      .atan2, .gt, .gte, .lte, .lt, .eq, .gswitch, .mix, .pow,
      .floor, .ceil, .round, .mod, .min, .max, .and, .or, .xor:
      return true
    default:
      return false
    }
  }

  for index in blocks.indices where blocks[index].frameOrder == .sequential {
    let nodeIds = blocks[index].nodes
    guard !nodeIds.isEmpty,
      nodeIds.allSatisfy({ id in graph.nodes[id].map { isPureScalarMath($0.op) } ?? false })
    else { continue }
    let hasSum = nodeIds.contains {
      if case .sum = graph.nodes[$0]?.op { return true }
      return false
    }
    let isPureGradientScalar =
      graph.lastForwardNodeId.map { lastFwd in nodeIds.allSatisfy { $0 > lastFwd } } ?? false
    guard hasSum || isPureGradientScalar else { continue }

    blocks[index].frameOrder = .parallel
  }
}

/// Promote the producer kernel for a circular `bufferView` to one thread per
/// frame. `bufferView` deliberately allocates `maxFrameCount + windowSize - 1`
/// slots, and its write position advances once per frame, so the writes within
/// one render call are disjoint even when the surrounding signal math was swept
/// into the sequential set by the position accumulator's ordering edge.
///
/// Infer the special write from the tensor's sliding-window transform instead
/// of accepting arbitrary memory writes: dynamic offsets in delay lines and
/// gradient stores can alias and must remain serial.
public func promoteParallelBufferViewWriteBlocks(_ blocks: inout [Block], graph: Graph) {
  func isPureScalarMath(_ op: LazyOp) -> Bool {
    switch op {
    case .constant,
      .add, .sub, .div, .mul, .neg, .detach,
      .abs, .sign, .sin, .cos, .tan, .atan, .tanh, .exp, .log, .log10, .sqrt,
      .atan2, .gt, .gte, .lte, .lt, .eq, .gswitch, .mix, .pow,
      .floor, .ceil, .round, .mod, .min, .max, .and, .or, .xor:
      return true
    default:
      return false
    }
  }

  func isBufferViewWrite(_ node: Node) -> Bool {
    guard case .memoryWrite(let cellId) = node.op,
      node.inputs.count == 2,
      let tensorId = graph.cellToTensor[cellId],
      let tensor = graph.tensors[tensorId]
    else { return false }

    let offsetNode = node.inputs[0]
    return tensor.transforms.contains { transform in
      if case .slidingWindow(_, _, let positionNode) = transform {
        return positionNode == offsetNode
      }
      return false
    }
  }

  for index in blocks.indices where blocks[index].frameOrder == .sequential {
    let nodes = blocks[index].nodes.compactMap { graph.nodes[$0] }
    let writes = nodes.filter(isBufferViewWrite)
    guard writes.count == 1,
      nodes.count == blocks[index].nodes.count,
      nodes.allSatisfy({ isPureScalarMath($0.op) || isBufferViewWrite($0) })
    else { continue }

    blocks[index].frameOrder = .parallel
  }
}

/// Isolate special passes into their own blocks to prevent unsafe fusion.
/// Includes:
/// - FFT-based spectral ops (shared scratch / race-avoidance)
/// - scalar side-effect grad-write ops that must not inherit tensor ThreadCountScale
/// Preserves ordering of other nodes.
public func isolateSpectralPasses(_ blocks: [Block], _ g: Graph) -> [Block] {
  var result: [Block] = []

  // Helper to create a new block with the same properties as the original
  func makeBlock(from original: Block, nodes: [NodeID]) -> Block {
    var newBlock = Block(frameOrder: original.frameOrder)
    newBlock.nodes = nodes
    newBlock.temporality = original.temporality
    newBlock.tensorIndex = original.tensorIndex
    newBlock.shape = original.shape
    return newBlock
  }

  for block in blocks {
    var currentNodes: [NodeID] = []

    for nodeId in block.nodes {
      let isIsolatedPass = { () -> Bool in
        guard let node = g.nodes[nodeId] else { return false }
        // FFT-based spectral loss ops need isolation because they use shared scratch
        // memory for FFT computation that can't be safely accessed by multiple SIMD threads
        if case .spectralLossFFT = node.op { return true }
        if case .spectralLossFFTGradInline = node.op { return true }
        if case .spectralLossFFTGradSpec = node.op { return true }
        if case .spectralLossFFTGradIFFT = node.op { return true }
        if case .spectralLossFFTGradRead = node.op { return true }
        if case .spectralLossFFTGradRead2 = node.op { return true }
        if case .spectralLossFFTBatched = node.op { return true }
        if case .spectralLossFFTBatchedReduce = node.op { return true }
        if case .spectralLossFFTBatchedGradSpec = node.op { return true }
        if case .spectralLossFFTBatchedGradIFFT = node.op { return true }
        if case .spectralLossFFTBatchedGradRead = node.op { return true }
        if case .spectralLossFFTBatchedGradRead2 = node.op { return true }
        // Scalar side-effect write passes must not inherit tensor ThreadCountScale.
        // If fused into a tensor-shaped region they can be massively over-dispatched.
        if case .sampleGradWrite = node.op { return true }
        if case .selectRowGradWrite = node.op { return true }
        if case .peekGradWrite = node.op { return true }
        if case .temporalGradStore = node.op { return true }
        return false
      }()

      if isIsolatedPass {
        // Flush any accumulated nodes before the spectral pass
        if !currentNodes.isEmpty {
          result.append(makeBlock(from: block, nodes: currentNodes))
          currentNodes = []
        }

        // Add isolated pass in its own SIMD block.
        // Clear shape/tensorIndex so it never inherits parent ThreadCountScale.
        var spectralBlock = makeBlock(from: block, nodes: [nodeId])
        spectralBlock.frameOrder = .parallel
        spectralBlock.shape = nil
        spectralBlock.tensorIndex = nil
        result.append(spectralBlock)
      } else {
        // Accumulate non-spectral nodes
        currentNodes.append(nodeId)
      }
    }

    // Flush any remaining nodes after the last spectral pass
    if !currentNodes.isEmpty {
      result.append(makeBlock(from: block, nodes: currentNodes))
    }
  }

  return result
}

public func isReductionOp(_ op: LazyOp) -> Bool {
  switch op {
  case .sum, .tensorAccumulate, .sampleGradReduce,
    .selectRowGradReduce, .peekGradReduce, .overlapAddGradGather, .bufferViewGradRead,
    .temporalGradScan,
    .sumMulAxis0, .gemmSmall, .chunkPartialsReduceToCell:
    return true
  default:
    return false
  }
}

public func isGlobalReductionOp(_ op: LazyOp) -> Bool {
  switch op {
  case .sampleGradReduce, .selectRowGradReduce, .peekGradReduce,
    .tensorAccumulate, .chunkPartialsReduceToCell, .temporalGradScan:
    return true
  default:
    return false
  }
}

/// Axis reduces (sumAxis, maxAxis, meanAxis) can be fused with their input
/// because each output element reduces over an independent slice — no cross-thread barrier needed.
public func isAxisReduceOp(_ op: LazyOp) -> Bool {
  switch op {
  case .sumAxis, .maxAxis, .meanAxis:
    return true
  default:
    return false
  }
}

/// Detect concat-by-padding joins represented as add trees over padded tensors:
/// `add(...add(pad(x0), pad(x1))..., pad(xN))`.
/// Keeping this shape transition inside the current block fuses butterfly math
/// with its pad+concat join into one kernel.
private func isConcatByPaddingFusionTransition(
  nodeId: NodeID,
  graph: Graph,
  currentShape: Shape
) -> Bool {
  guard let node = graph.nodes[nodeId] else { return false }
  guard case .add = node.op else { return false }
  guard case .tensor(let outputShape) = node.shape else { return false }
  guard outputShape.count == currentShape.count else { return false }

  func collectPadLeaves(_ currentNodeId: NodeID) -> [[(Int, Int)]]? {
    guard let currentNode = graph.nodes[currentNodeId] else { return nil }

    switch currentNode.op {
    case .add:
      guard currentNode.inputs.count == 2 else { return nil }
      guard let left = collectPadLeaves(currentNode.inputs[0]),
        let right = collectPadLeaves(currentNode.inputs[1])
      else { return nil }
      return left + right

    case .pad(let padding):
      guard currentNode.inputs.count == 1 else { return nil }
      guard padding.count == currentShape.count else { return nil }
      guard let padInputNode = graph.nodes[currentNode.inputs[0]],
        case .tensor(let padInputShape) = padInputNode.shape,
        padInputShape == currentShape
      else { return nil }
      guard case .tensor(let padOutputShape) = currentNode.shape,
        padOutputShape == outputShape
      else { return nil }
      return [padding]

    default:
      return nil
    }
  }

  guard let paddings = collectPadLeaves(nodeId), paddings.count >= 2 else { return false }

  var concatAxis: Int? = nil

  for axis in 0..<currentShape.count {
    let hasPaddingOnAxis = paddings.contains { padding in
      let p = padding[axis]
      return p != (0, 0)
    }
    if hasPaddingOnAxis {
      guard concatAxis == nil else { return false }
      concatAxis = axis
    }
  }

  guard let axis = concatAxis else { return false }

  for dim in 0..<outputShape.count where dim != axis {
    guard outputShape[dim] == currentShape[dim] else { return false }
  }

  let baseConcatDim = currentShape[axis]
  let outputConcatDim = outputShape[axis]
  guard outputConcatDim > baseConcatDim else { return false }

  struct Segment {
    let start: Int
    let end: Int
  }

  var segments: [Segment] = []
  segments.reserveCapacity(paddings.count)

  for padding in paddings {
    // Non-concat axes must be unchanged.
    for dim in 0..<padding.count where dim != axis {
      guard padding[dim] == (0, 0) else { return false }
    }

    let concatPadding = padding[axis]
    let start = concatPadding.0
    let end = start + baseConcatDim
    let expectedDim = start + baseConcatDim + concatPadding.1

    guard start >= 0, concatPadding.1 >= 0 else { return false }
    guard end <= outputConcatDim else { return false }
    guard expectedDim == outputConcatDim else { return false }

    segments.append(Segment(start: start, end: end))
  }

  // Require a full non-overlapping cover of the concat dimension.
  segments.sort { lhs, rhs in
    if lhs.start != rhs.start { return lhs.start < rhs.start }
    return lhs.end < rhs.end
  }

  var cursor = 0
  for segment in segments {
    guard segment.start == cursor else { return false }
    guard segment.end > segment.start else { return false }
    cursor = segment.end
  }

  return cursor == outputConcatDim
}

public func splitReduceBlocks(g: Graph, blocks: [Block]) -> [Block] {
  var splitBlocks: [Block] = []

  for block in blocks {
    let blockNodeSet: Set<NodeID>? =
      (block.frameOrder == .parallel && block.shape == nil && block.temporality == .frameBased)
      ? Set(block.nodes) : nil
    let reductionOpIndex = block.nodes.firstIndex { nodeId in
      guard let node = g.nodes[nodeId] else { return false }
      if block.frameOrder == .sequential {
        // Scalar frame-loop blocks must stay intact for feedback/stateful ops,
        // except global reductions which must run once outside the frame loop.
        return isGlobalReductionOp(node.op)
      }
      // In a scalar perFrame parallel block (1 thread per frame, no thread scaling),
      // a tensor->scalar `.sum` whose input tensor was already materialized in an
      // earlier block loops strictly within thread `id` and needs no kernel split.
      if let blockNodeSet, case .sum = node.op, g.nodeHopRate[nodeId] == nil,
         let inId = node.inputs.first, !blockNodeSet.contains(inId) {
        return false
      }
      return isReductionOp(node.op)
    }

    guard let reductionOpIndex else {
      splitBlocks.append(block)
      continue
    }

    // Pre-reduction block
    if reductionOpIndex > 0 {
      var preReductionBlock = Block(frameOrder: block.frameOrder)
      preReductionBlock.nodes = Array(block.nodes[0..<reductionOpIndex])
      preReductionBlock.shape = block.shape
      preReductionBlock.temporality = block.temporality
      splitBlocks.append(preReductionBlock)
    }

    // Reduction block
    // Global reduces run once total, not per-frame:
    // - sampleGradReduce/selectRowGradReduce/peekGradReduce: reduction ops with internal frame loops
    // - tensorAccumulate: atomic gradient accumulation, loops over frames internally
    let reductionNode = g.nodes[block.nodes[reductionOpIndex]]
    let isGlobalReduce = reductionNode.map { isGlobalReductionOp($0.op) } ?? false

    // Global reduces need frameOrder=.sequential AND temporality=.static_ to run once total
    var reductionBlock = Block(frameOrder: isGlobalReduce ? .sequential : block.frameOrder)
    reductionBlock.nodes = [block.nodes[reductionOpIndex]]
    reductionBlock.temporality = isGlobalReduce ? .static_ : block.temporality

    // Set output shape for tensor reductions (enables thread scaling)
    // Skip for global reduces - they loop internally over all frames
    if let reductionNode, case .tensor(let outputShape) = reductionNode.shape, !isGlobalReduce {
      reductionBlock.shape = outputShape
    }

    splitBlocks.append(reductionBlock)

    // Post-reduction block - recursively split if it contains more reductions
    if reductionOpIndex < block.nodes.count - 1 {
      let postNodes = Array(block.nodes[reductionOpIndex + 1..<block.nodes.count])
      let canPromotePostToSIMD = block.frameOrder == .sequential && isGlobalReduce

      var postReductionBlock = Block(frameOrder: canPromotePostToSIMD ? .parallel : block.frameOrder)
      postReductionBlock.nodes = postNodes
      postReductionBlock.shape = block.shape
      postReductionBlock.temporality = block.temporality
      // Recursively split the post-reduction block in case it has more reductions
      let furtherSplit = splitReduceBlocks(g: g, blocks: [postReductionBlock])
      splitBlocks.append(contentsOf: furtherSplit)
    }
  }

  return splitBlocks
}

/// The set of backward-partition nodes that must execute inside the single
/// reverse frame loop of a vector-width BPTT (tensor-history) backward pass.
///
/// Includes:
/// - every memoryWrite of a tensor grad carry cell, and its backward ancestors
///   (the grad arithmetic feeding the temporal recurrence);
/// - every memoryRead of a tensor grad carry cell, and its backward
///   descendants (per-frame gradients that combine the carry with the
///   downstream grad — reading the single-slot carry ring outside the reverse
///   loop would see only the final frame's value);
/// - backward ancestors of all of the above, so the block is closed over its
///   inputs.
///
/// The walk stops at reductions to scalar and grad accumulates: those are not
/// part of the recurrence (they reach carry writes only via seq side-effect
/// ordering chains) and read their tensor inputs from frame-aware cells in
/// later blocks.
public func tensorBPTTRecurrenceClosure(g: Graph, lastForwardId: NodeID) -> Set<NodeID> {
  bpttRecurrenceClosure(g: g, lastForwardId: lastForwardId, carryCells: g.tensorGradCarryCells)
}

/// Generalized form of `tensorBPTTRecurrenceClosure` over an arbitrary set of
/// gradient carry cells. Scalar (`Signal.history()`) BPTT needs the same
/// closure: when the reverse-time arithmetic between a carry read and its carry
/// write is scattered across blocks, the recurrence is severed (the carry write
/// re-emitted at the reverse loop bottom cannot see a grad input produced in a
/// later block) and per-frame gradients computed outside the reverse loop read
/// only the last reverse iteration's value.
public func bpttRecurrenceClosure(
  g: Graph, lastForwardId: NodeID, carryCells: Set<CellID>
) -> Set<NodeID> {
  func isBoundary(_ id: NodeID) -> Bool {
    guard let node = g.nodes[id] else { return true }
    switch node.op {
    case .sum, .sumAxis, .memoryAccumulate, .tensorAccumulate:
      return true
    // The GEMM pass's replacement for a weight-gradient tensorAccumulate
    // (chunked partials over all frames, then a reduce) reads every frame's
    // value: it can only run after the reverse loop, like the accumulate.
    case .chunkPartialsReduceToCell, .gemmChunkPartials, .gemmStagedChunkPartials:
      return true
    // Isolated-pass ops (spectral loss forward/backward, grad tapes) run in
    // their own kernels with dedicated scratch and dispatch shapes. They
    // materialize the upstream per-frame gradient before the recurrence; the
    // consolidated reverse loop reads their outputs from frame-aware cells.
    case .spectralLossFFT, .spectralLossFFTGradSpec, .spectralLossFFTGradIFFT,
      .spectralLossFFTGradInline, .spectralLossFFTGradRead, .spectralLossFFTGradRead2,
      .spectralLossFFTBatched, .spectralLossFFTBatchedReduce,
      .spectralLossFFTBatchedGradSpec, .spectralLossFFTBatchedGradIFFT,
      .spectralLossFFTBatchedGradRead, .spectralLossFFTBatchedGradRead2,
      .sampleGradWrite, .selectRowGradWrite, .peekGradWrite,
      .bufferViewGradStore, .bufferViewGradRead,
      .temporalGradStore, .temporalGradRead:
      return true
    default:
      return false
    }
  }

  // seq nodes exist to ORDER gradient side effects; only their second input
  // is a value dependency. Walking the ordering edge would sweep unrelated
  // grad chains (whatever side effect happened to be chained first) into the
  // recurrence, nondeterministically per dictionary iteration order.
  func valueDeps(_ node: Node) -> [NodeID] {
    if case .seq = node.op, node.inputs.count == 2 {
      return [node.inputs[1]]
    }
    return node.allDependencies
  }

  var seeds: [NodeID] = []
  var carryReads: [NodeID] = []
  for (id, node) in g.nodes where id > lastForwardId {
    switch node.op {
    case .memoryWrite(let c) where carryCells.contains(c):
      seeds.append(id)
    case .memoryRead(let c) where carryCells.contains(c):
      seeds.append(id)
      carryReads.append(id)
    default:
      break
    }
  }
  guard !seeds.isEmpty else { return [] }

  // Consumer adjacency over the backward partition (value edges only).
  var consumers: [NodeID: [NodeID]] = [:]
  for (id, node) in g.nodes where id > lastForwardId {
    for dep in valueDeps(node) where dep > lastForwardId {
      consumers[dep, default: []].append(id)
    }
  }

  // Descendants of carry reads, stopping at (and excluding) boundary nodes.
  var descendantStack = carryReads
  var descendants = Set<NodeID>()
  while let id = descendantStack.popLast() {
    for consumer in consumers[id] ?? [] where !descendants.contains(consumer) {
      guard !isBoundary(consumer) else { continue }
      descendants.insert(consumer)
      descendantStack.append(consumer)
    }
  }

  // Ancestor closure over seeds + descendants, stopping at boundary nodes.
  //
  // A per-frame `sumAxis` is a boundary for the descendant walk (a param-grad
  // reduction hanging off the carry is not recurrence), but NOT for the
  // ancestor walk: anything a carry write depends on is recurrence by
  // definition. A matmul inside the recurrence (audio-rate RNN,
  // h[t] = f(h[t-1] @ W)) puts `sumAxis(grad_z * W)` between the carry read
  // and the carry write; cutting there scattered the reverse recurrence across
  // forward-ordered blocks and silently truncated BPTT.
  func isAncestorBoundary(_ id: NodeID) -> Bool {
    if case .sumAxis = g.nodes[id]?.op { return false }
    return isBoundary(id)
  }
  // Only nodes that read the carry ring directly must run inside the reverse
  // loop (outside it they would see just the final frame's carry). Other
  // descendants are taps that only feed boundaries (e.g. per-frame weight
  // gradients feeding a tensorAccumulate): they read the closure's per-frame
  // outputs from frame-aware cells in later blocks. Kept in the loop, a matmul
  // weight-gradient tap stored its [B, K, N] broadcast and product for every
  // frame (the broadcast is rematerialized for outside readers below).
  // `DGEN_BPTT_KEEP_TAPS=1` restores the old, wider closure.
  // A pure view of the carry is still the carry ring: its readers need the
  // loop too, so follow views when collecting direct readers.
  var directReaders: [NodeID] = []
  var readerStack = carryReads
  var seenReaders = Set<NodeID>()
  while let id = readerStack.popLast() {
    for consumer in consumers[id] ?? [] where !isBoundary(consumer) && seenReaders.insert(consumer).inserted {
      directReaders.append(consumer)
      if let op = g.nodes[consumer]?.op, op.isViewOnly || op.isMemorylessView { readerStack.append(consumer) }
    }
  }
  let roots = DGenBPTTConfig.keepTaps ? Array(descendants) : directReaders
  var stack = seeds + roots
  var closure = Set<NodeID>()
  while let id = stack.popLast() {
    guard closure.insert(id).inserted else { continue }
    guard let node = g.nodes[id] else { continue }
    for dep in valueDeps(node) where dep > lastForwardId && !isAncestorBoundary(dep) {
      stack.append(dep)
    }
  }
  return closure
}

/// Consolidate the vector-width BPTT recurrence (tensor-history biquad
/// backward) into one sequential block.
///
/// The reverse-time recurrence — carry reads, the grad arithmetic between
/// them, and the carry writes — must execute inside a single reverse frame
/// loop (the detached-BPTT wrap in BlockEmission). Default block formation
/// fragments these tensor-shaped backward nodes across several blocks, which
/// both breaks the recurrence and leaves backward UOps referencing forward
/// loop-scope variables. This pass extracts the closure of backward-partition
/// ancestors of every tensor carry write into one new sequential block,
/// inserted where the first of those nodes originally lived.
///
/// Safe by construction: closure nodes never depend on non-closure backward
/// nodes (the closure is ancestor-closed within the backward partition), and
/// consumers of closure outputs have higher node IDs so they sit in blocks at
/// or after the insertion point.
public func consolidateTensorBPTTBackwardBlocks(g: Graph, blocks: [Block], ctx: IRContext) -> [Block] {
  consolidateIsolatedBPTTBackwardBlocks(
    g: g, blocks: blocks, ctx: ctx, carryCells: g.tensorGradCarryCells)
}

/// Core of `consolidateTensorBPTTBackwardBlocks`, generalized over the carry
/// cells of one recurrence family. Scalar (`Signal.history()`) BPTT reuses it
/// when its recurrence is fragmented by isolated-pass adjoints (see
/// `consolidateScalarBPTTBackwardBlocks`): the carry reads land in one block
/// and the carry writes in a block after a `temporalGradScan`, so neither
/// block qualifies for the detached reverse-loop wrap and the recurrence is
/// silently severed.
func consolidateIsolatedBPTTBackwardBlocks(
  g: Graph, blocks inputBlocks: [Block], ctx: IRContext, carryCells: Set<CellID>
) -> [Block] {
  var blocks = inputBlocks
  let debug = ProcessInfo.processInfo.environment["DGEN_DEBUG_BPTT_SPLIT"] != nil
  guard let lastForwardId = g.lastForwardNodeId, !carryCells.isEmpty else {
    return blocks
  }

  var closure = bpttRecurrenceClosure(
    g: g, lastForwardId: lastForwardId, carryCells: carryCells)
  guard !closure.isEmpty else { return blocks }

  // True value edges only. seq carries a value on its second input; carry
  // memoryReads produce their value from memory and list grad side-effect
  // writers purely for ordering; memoryWrite's value is its second input
  // (the first is the ordering seq). Treating ordering edges as value deps
  // here would make the recurrence look like it consumes its own consumers.
  func valueDeps(_ node: Node) -> [NodeID] {
    switch node.op {
    case .seq where node.inputs.count == 2:
      return [node.inputs[1]]
    case .memoryRead:
      return []
    case .memoryWrite where node.inputs.count == 2:
      return [node.inputs[1]]
    default:
      return node.allDependencies
    }
  }

  func transitiveClosureConsumers(_ closure: Set<NodeID>) -> Set<NodeID> {
    var consumerAdjacency: [NodeID: [NodeID]] = [:]
    for (id, node) in g.nodes where id > lastForwardId && !closure.contains(id) {
      for dep in valueDeps(node) where dep > lastForwardId {
        consumerAdjacency[dep, default: []].append(id)
      }
    }
    var consumers = Set<NodeID>()
    var stack = Array(closure)
    while let id = stack.popLast() {
      for consumer in consumerAdjacency[id] ?? [] where consumers.insert(consumer).inserted {
        stack.append(consumer)
      }
    }
    return consumers
  }

  // Fixed-point eviction: a closure node whose value dep is produced by a
  // chain that itself consumes closure output cannot run inside the
  // consolidated reverse loop. The canonical case is a trainable phasor
  // feeding the recurrence: the phasor's temporalGradStore input is the
  // per-frame grad computed inside the recurrence, so its temporalGradRead
  // is only available after the reverse loop completes — yet the read's
  // consumer (an add merging temporal and per-frame grad contributions) is a
  // carry-read descendant the closure walk sweeps in. Evict such nodes (and
  // their in-closure value descendants); they read the closure's per-frame
  // outputs from frame-aware cells in later blocks. If eviction would remove
  // a carry write the recurrence itself is entangled with the tape — bail to
  // the unconsolidated layout rather than emit a broken recurrence.
  while true {
    let consumers = transitiveClosureConsumers(closure)
    var evicted = Set<NodeID>()
    for id in closure {
      guard let node = g.nodes[id] else { continue }
      if valueDeps(node).contains(where: {
        $0 > lastForwardId && !closure.contains($0) && consumers.contains($0)
      }) {
        evicted.insert(id)
      }
    }
    if evicted.isEmpty { break }
    var inClosureConsumers: [NodeID: [NodeID]] = [:]
    for id in closure {
      guard let node = g.nodes[id] else { continue }
      for dep in valueDeps(node) where closure.contains(dep) {
        inClosureConsumers[dep, default: []].append(id)
      }
    }
    var evictStack = Array(evicted)
    while let id = evictStack.popLast() {
      for consumer in inClosureConsumers[id] ?? [] where evicted.insert(consumer).inserted {
        evictStack.append(consumer)
      }
    }
    for id in evicted {
      guard let node = g.nodes[id] else { continue }
      if case .memoryWrite(let c) = node.op, carryCells.contains(c) {
        if debug {
          print("BPTT-CONSOLIDATE bail: eviction would remove carry write \(id)")
        }
        return blocks
      }
    }
    if debug {
      print("BPTT-CONSOLIDATE evicting post-tape consumers: \(evicted.sorted())")
    }
    closure.subtract(evicted)
    guard !closure.isEmpty else { return blocks }
  }

  // Rematerialize broadcasts for taps. A broadcast (expandAxis/expand/expandView)
  // inside the recurrence that is ALSO read outside it would be stored for every
  // frame so the outside reader can see it. For an RNN this is the matmul
  // adjoint's expandAxis(dz) [B, K, N], shared by dh (recurrence) and the weight
  // gradient tap: ~K x more storage than dz itself. A broadcast is pure index
  // math, so outside readers get their own clone reading the (small, already
  // per-frame) source instead. DGEN_BPTT_NO_REMAT=1 disables this.
  var rematFirstUser: [NodeID: NodeID] = [:]
  if DGenBPTTConfig.rematerializeBroadcasts {
    // Readers of the carry ring (or a view of it) must stay in the loop, so a
    // broadcast over the carry itself is never cloned outside.
    func readsCarry(_ id: NodeID) -> Bool {
      var cur = id
      while let n = g.nodes[cur] {
        if case .memoryRead(let c) = n.op, carryCells.contains(c) { return true }
        guard n.op.isViewOnly || n.op.isMemorylessView, let next = n.inputs.first else { return false }
        cur = next
      }
      return false
    }
    var outsideUsers: [NodeID: [NodeID]] = [:]
    for id in g.nodes.keys.sorted() where id > lastForwardId && !closure.contains(id) {
      guard let node = g.nodes[id] else { continue }
      for input in node.inputs where closure.contains(input) {
        outsideUsers[input, default: []].append(id)
      }
    }
    var blockOf: [NodeID: Int] = [:]
    for (bi, block) in blocks.enumerated() { for id in block.nodes { blockOf[id] = bi } }
    for src in outsideUsers.keys.sorted() {
      guard let node = g.nodes[src] else { continue }
      switch node.op {
      case .expandAxis, .expand, .expandView: break
      default: continue
      }
      if node.inputs.contains(where: readsCarry) { continue }
      // One clone per block, inserted before the first of its users there.
      var usersByBlock: [Int: [NodeID]] = [:]
      for user in outsideUsers[src] ?? [] {
        if let bi = blockOf[user] { usersByBlock[bi, default: []].append(user) }
      }
      for bi in usersByBlock.keys.sorted() {
        let users = usersByBlock[bi]!
        guard let pos = users.compactMap({ blocks[bi].nodes.firstIndex(of: $0) }).min(),
          let firstUser = users.min()
        else { continue }
        let clone = g.n(node.op, node.inputs, shape: node.shape)
        TensorOutputBindingPass.bindTensorOutputsAndReserveLazyCells(graph: g, sortedNodes: [clone])
        g.bpttRematClones[clone] = src
        rematFirstUser[clone] = firstUser
        blocks[bi].nodes.insert(clone, at: pos)
        blockOf[clone] = bi
        for user in users {
          guard let old = g.nodes[user] else { continue }
          var rewired = Node(id: user, op: old.op, inputs: old.inputs.map { $0 == src ? clone : $0 })
          rewired.temporalDependencies = old.temporalDependencies.map { $0 == src ? clone : $0 }
          rewired.shape = old.shape
          g.nodes[user] = rewired
        }
      }
      if debug {
        print("BPTT-CONSOLIDATE rematerialized \(node.op) \(src) for \(usersByBlock.count) outside block(s)")
      }
    }
  }

  // Forward nodes whose values the closure consumes: the consolidated block
  // must be inserted after the last block that produces any of them (block
  // fusion can reorder blocks relative to node-ID order).
  var forwardDeps = Set<NodeID>()
  for id in closure {
    guard let node = g.nodes[id] else { continue }
    for dep in node.allDependencies where dep <= lastForwardId {
      forwardDeps.insert(dep)
    }
  }

  // Blocks whose forward half contains tensor-registered history ops: any
  // backward leftovers here would trigger the scalar wrapWithBPTTLoops path,
  // which cannot re-emit tensor UOps in its reverse loop. Their backward
  // nodes are deferred to after the consolidated block instead.
  func hasTensorHistory(_ block: Block) -> Bool {
    block.nodes.contains { nodeId in
      guard let node = g.nodes[nodeId] else { return false }
      switch node.op {
      case .historyRead(let c), .historyWrite(let c):
        return g.cellToTensor[c] != nil
      default:
        return false
      }
    }
  }

  // Backward deps of the closure that were cut out of it (boundary nodes) must
  // run before the consolidated block, alongside its forward deps. This must be
  // transitively closed over the backward partition: isolated-pass adjoints are
  // multi-phase chains (temporalGradStore → temporalGradScan → temporalGradRead,
  // spectralLossFFTBatchedGradSpec → GradIFFT → GradRead) and the closure only
  // consumes the final read. If the intermediate phases are left out of
  // beforeDeps, pass 1 defers them and the descendants walk then drags the read
  // itself after the consolidated block — a consumer scheduled before its
  // producer (insufficientInputs at emission).
  //
  // A chain ancestor that is itself (transitively) a consumer of a closure node
  // (e.g. a temporalGradStore whose input is the per-frame grad produced inside
  // the recurrence) cannot run before the consolidated block; hitting one while
  // expanding a boundary dep means that dep's whole chain must run after the
  // closure, so it must not be pulled into beforeDeps.
  let closureConsumers = transitiveClosureConsumers(closure)

  var beforeDeps = forwardDeps
  var boundaryStack: [NodeID] = []
  for id in closure {
    guard let node = g.nodes[id] else { continue }
    for dep in node.allDependencies
    where dep > lastForwardId && !closure.contains(dep) && !closureConsumers.contains(dep) {
      boundaryStack.append(dep)
    }
  }
  var visitedBoundary = Set<NodeID>()
  while let id = boundaryStack.popLast() {
    guard visitedBoundary.insert(id).inserted else { continue }
    beforeDeps.insert(id)
    guard let node = g.nodes[id] else { continue }
    for dep in node.allDependencies
    where dep > lastForwardId && !closure.contains(dep) && !closureConsumers.contains(dep) {
      boundaryStack.append(dep)
    }
  }

  // Pass 1: strip closure nodes; defer backward leftovers of tensor-history
  // blocks (they would otherwise trigger the scalar wrapWithBPTTLoops path).
  // Nodes the closure itself depends on are never deferred.
  var stripped: [Block] = []
  var deferredBackward: [Block] = []
  var deferredNodes = Set<NodeID>()
  var templateTemporality: Temporality? = nil
  var sawClosure = false
  for block in blocks {
    let hasClosure = block.nodes.contains { closure.contains($0) }
    if hasClosure {
      sawClosure = true
      if templateTemporality == nil, block.temporality == .frameBased {
        templateTemporality = block.temporality
      }
    }
    var rest = block.nodes.filter { !closure.contains($0) }
    if hasClosure || hasTensorHistory(block) {
      let deferred = rest.filter { $0 > lastForwardId && !beforeDeps.contains($0) }
      if !deferred.isEmpty {
        var deferredBlock = Block(frameOrder: block.frameOrder)
        deferredBlock.nodes = deferred
        deferredBlock.shape = block.shape
        deferredBlock.temporality = block.temporality
        deferredBlock.tensorIndex = block.tensorIndex
        deferredBackward.append(deferredBlock)
        deferredNodes.formUnion(deferred)
        rest = rest.filter { !deferredNodes.contains($0) }
      }
    }
    if !rest.isEmpty {
      var remainder = block
      remainder.nodes = rest
      stripped.append(remainder)
    }
  }
  guard sawClosure else { return blocks }

  // Transitive consumers of anything that now runs late (closure + deferred
  // leftovers) must also run after the consolidated block.
  var consumers: [NodeID: [NodeID]] = [:]
  for (id, node) in g.nodes where id > lastForwardId {
    for dep in node.allDependencies {
      consumers[dep, default: []].append(id)
    }
  }
  let lateSet = closure.union(deferredNodes)
  var descendants = Set<NodeID>()
  var descendantStack = Array(lateSet)
  while let id = descendantStack.popLast() {
    for consumer in consumers[id] ?? [] where !lateSet.contains(consumer) {
      if descendants.insert(consumer).inserted {
        descendantStack.append(consumer)
      }
    }
  }

  var bpttBlock = Block(frameOrder: .sequential)
  // Backward node IDs are created in dependency order, so ID order is a valid
  // topological order for the consolidated body.
  bpttBlock.nodes = closure.sorted()
  bpttBlock.temporality = templateTemporality ?? .frameBased
  assignTensorIndexFromFirstTensorNode(to: &bpttBlock, graph: g, ctx: ctx)

  // Pass 2: the consolidated block goes after every block containing one of
  // its dependencies; any earlier block holding closure descendants has those
  // nodes split out and moved after it.
  var insertAt = 0
  for (idx, block) in stripped.enumerated()
  where block.nodes.contains(where: { beforeDeps.contains($0) }) {
    insertAt = idx + 1
  }

  var before: [Block] = []
  var after: [Block] = []
  var movedConsumers: [Block] = []
  for (idx, block) in stripped.enumerated() {
    if idx >= insertAt {
      after.append(block)
      continue
    }
    let moved = block.nodes.filter { descendants.contains($0) }
    if moved.isEmpty {
      before.append(block)
      continue
    }
    let stay = block.nodes.filter { !descendants.contains($0) }
    if !stay.isEmpty {
      var stayBlock = block
      stayBlock.nodes = stay
      before.append(stayBlock)
    }
    var movedBlock = Block(frameOrder: block.frameOrder)
    movedBlock.nodes = moved
    movedBlock.shape = block.shape
    movedBlock.temporality = block.temporality
    movedBlock.tensorIndex = block.tensorIndex
    movedConsumers.append(movedBlock)
  }

  // Tail blocks (moved consumers + deferred leftovers) run immediately after
  // the consolidated block, ahead of `after`. Any backward producer of a tail
  // node still sitting in `after` (e.g. the temporalGradStore/Scan phases of a
  // deferred temporalGradRead) would then execute after its consumer. Hoist
  // those producers into the tail; node-ID sorting below restores dependency
  // order (backward IDs are created in dependency order).
  var tailFragments = movedConsumers + deferredBackward
  var afterBlocks = after
  let tailNodeSet = Set(tailFragments.flatMap { $0.nodes })
  let beforeNodeSet = Set(before.flatMap { $0.nodes })
  // Forward deps matter here too: an `after` block can mix forward loss
  // scalars with backward accumulates (fusion), and hoisting only the
  // backward producers would schedule a tail node before its forward dep.
  var neededByTail = Set<NodeID>()
  var neededStack = Array(tailNodeSet)
  while let id = neededStack.popLast() {
    guard let node = g.nodes[id] else { continue }
    for dep in node.allDependencies
    where !closure.contains(dep) && !tailNodeSet.contains(dep)
      && !beforeNodeSet.contains(dep)
    {
      if neededByTail.insert(dep).inserted { neededStack.append(dep) }
    }
  }
  if !neededByTail.isEmpty {
    var keptAfter: [Block] = []
    for block in afterBlocks {
      let hoisted = block.nodes.filter { neededByTail.contains($0) }
      if hoisted.isEmpty {
        keptAfter.append(block)
        continue
      }
      var hoistedBlock = Block(frameOrder: block.frameOrder)
      hoistedBlock.nodes = hoisted
      hoistedBlock.shape = block.shape
      hoistedBlock.temporality = block.temporality
      hoistedBlock.tensorIndex = block.tensorIndex
      tailFragments.append(hoistedBlock)
      let stay = block.nodes.filter { !neededByTail.contains($0) }
      if !stay.isEmpty {
        var stayBlock = block
        stayBlock.nodes = stay
        keptAfter.append(stayBlock)
      }
    }
    afterBlocks = keptAfter
  }

  // Order tail nodes by node ID (creation order is dependency order for
  // backward nodes). Sorting whole fragments by their min ID is not enough:
  // a fragment can mix low- and high-ID nodes (deferred leftovers of one
  // original block), interleaving with another fragment's ID range so a
  // consumer block sorts before its producer. Re-segment the global ID-sorted
  // tail at fragment changes; each segment keeps its source fragment's
  // metadata and the segments' disjoint ID intervals make min-ID order a
  // valid topological order.
  var tailFragmentOf: [NodeID: Int] = [:]
  for (i, fragment) in tailFragments.enumerated() {
    for nodeId in fragment.nodes { tailFragmentOf[nodeId] = i }
  }
  var tail: [Block] = []
  // A GEMM always gets a segment to itself, as initial block formation gave
  // it (self-dispatched variants own their grid; gemmSmall its element loop).
  func isGemm(_ id: NodeID) -> Bool {
    guard let op = g.nodes[id]?.op else { return false }
    if case .gemmSmall = op { return true }
    return op.isSelfDispatchedGemm
  }
  // Rematerialized broadcast clones carry fresh NodeIDs higher than their
  // users; sort them immediately ahead of their first user so tail ordering
  // never schedules a consumer before its clone.
  let sortedTailNodes = tailFragments.flatMap({ $0.nodes }).sorted { a, b in
    let ka = rematFirstUser[a].map { ($0, 0, a) } ?? (a, 1, a)
    let kb = rematFirstUser[b].map { ($0, 0, b) } ?? (b, 1, b)
    return ka < kb
  }
  for nodeId in sortedTailNodes {
    guard let fragmentIdx = tailFragmentOf[nodeId] else { continue }
    if var last = tail.last, tailFragmentOf[last.nodes.last ?? -1] == fragmentIdx,
      !isGemm(nodeId), !isGemm(last.nodes.last ?? -1)
    {
      last.nodes.append(nodeId)
      tail[tail.count - 1] = last
    } else {
      var segment = Block(frameOrder: tailFragments[fragmentIdx].frameOrder)
      segment.nodes = [nodeId]
      segment.shape = tailFragments[fragmentIdx].shape
      segment.temporality = tailFragments[fragmentIdx].temporality
      segment.tensorIndex = tailFragments[fragmentIdx].tensorIndex
      if let op = g.nodes[nodeId]?.op {
        if op.isSelfDispatchedGemm {
          segment.shape = nil
        } else if case .gemmSmall(let M, let N, _, _, _) = op {
          segment.shape = [M, N]
          segment.tensorIndex = ctx.useVariable(src: nil)
        } else if rematFirstUser[nodeId] != nil,
          case .tensor(let cloneShape)? = g.nodes[nodeId]?.shape,
          segment.shape != nil, segment.shape != cloneShape
        {
          segment.shape = cloneShape
          segment.tensorIndex = ctx.useVariable(src: nil)
        }
      }
      tail.append(segment)
    }
  }
  let result = before + [bpttBlock] + tail + afterBlocks
  if debug {
    print(
      "BPTT-CONSOLIDATE nodes=\(bpttBlock.nodes.count) at=\(before.count) "
        + "moved=\(movedConsumers.map { $0.nodes.count }) "
        + "deferred=\(deferredBackward.map { $0.nodes.count }) "
        + "shape=\(String(describing: bpttBlock.shape)) temporality=\(bpttBlock.temporality)")
  }
  return result
}

/// Consolidate the scalar (`Signal.history()`) BPTT recurrence into the block
/// that owns the corresponding forward history writes.
///
/// `wrapWithBPTTLoops` turns that block into a forward frame loop followed by a
/// single reverse frame loop; every per-frame adjoint of the history recurrence
/// must be emitted inside that reverse loop. Default block formation can strand
/// part of the recurrence in later blocks — an isolated-pass op such as
/// `temporalGradStore` (a trainable phasor's suffix-scan adjoint) forces a block
/// split in node-ID order, and the reverse topological walk can emit those tape
/// nodes before the history-gradient arithmetic finishes. Two failures follow:
///
/// 1. The carry-cell writes re-emitted at the reverse loop bottom cannot see a
///    grad input produced in a later block, so the write is silently dropped and
///    the recurrence never advances.
/// 2. Per-frame gradients computed in a later frame-parallel block read
///    loop-scope values that only hold the final reverse iteration's value,
///    inflating unrelated parameter gradients.
///
/// This pass hoists the whole recurrence closure (carry reads, carry writes and
/// the value-connected backward arithmetic between them — see
/// `bpttRecurrenceClosure`) into the host block, keeping isolated-pass tape ops
/// (`temporalGradStore` / `temporalGradScan` / `temporalGradRead`) and grad
/// accumulates outside it as closure boundaries.
///
/// Conservative by design: if any value dependency of the closure is produced in
/// a block after the host, the layout is left untouched.
public func consolidateScalarBPTTBackwardBlocks(g: Graph, blocks: [Block], ctx: IRContext) -> [Block]
{
  let debug = ProcessInfo.processInfo.environment["DGEN_DEBUG_BPTT_SPLIT"] != nil
  guard let lastForwardId = g.lastForwardNodeId else { return blocks }
  let scalarCarryCells = Set(g.gradCarryCells.values).subtracting(g.tensorGradCarryCells)
  guard !scalarCarryCells.isEmpty else { return blocks }

  let closure = bpttRecurrenceClosure(
    g: g, lastForwardId: lastForwardId, carryCells: scalarCarryCells)
  guard !closure.isEmpty else { return blocks }

  var nodeBlock: [NodeID: Int] = [:]
  for (i, block) in blocks.enumerated() {
    for nodeId in block.nodes { nodeBlock[nodeId] = i }
  }

  // A correct reverse loop needs every carry cell's backward read and write in
  // the same block (that block then takes the detached reverse-loop wrap, or
  // the inline host wrap below). Isolated-pass adjoints — a trainable phasor's
  // temporalGradStore/Scan/Read tape — force block splits mid-recurrence in
  // node-ID order, stranding the carry writes in a post-scan parallel block:
  // the read-only block runs as a plain forward loop (recurrence truncated to
  // garbage) and the write-only block races frame-parallel. Rebuild that
  // layout with the same consolidation the tensor recurrence uses (sandwich
  // eviction keeps post-tape consumers out of the reverse loop).
  var readBlocks: [CellID: Set<Int>] = [:]
  var writeBlocks: [CellID: Set<Int>] = [:]
  for (id, node) in g.nodes where id > lastForwardId {
    switch node.op {
    case .memoryRead(let c) where scalarCarryCells.contains(c):
      if let b = nodeBlock[id] { readBlocks[c, default: []].insert(b) }
    case .memoryWrite(let c) where scalarCarryCells.contains(c):
      if let b = nodeBlock[id] { writeBlocks[c, default: []].insert(b) }
    default:
      break
    }
  }
  let recurrenceFragmented = scalarCarryCells.contains { cell in
    let reads = readBlocks[cell] ?? []
    let writes = writeBlocks[cell] ?? []
    return !reads.isEmpty && !writes.isEmpty && reads != writes
  }
  if recurrenceFragmented {
    if debug {
      print("BPTT-SCALAR-CONSOLIDATE fragmented recurrence; using detached consolidation")
    }
    return consolidateIsolatedBPTTBackwardBlocks(
      g: g, blocks: blocks, ctx: ctx, carryCells: scalarCarryCells)
  }

  // Host block: the last block whose forward half writes a scalar history cell
  // whose gradient flows through one of these carry cells. That is the block
  // `blockHasPassThroughHistoryWriteWithCarry` selects for BPTT wrapping.
  let carriedHistoryCells = Set(
    g.gradCarryCells.filter { scalarCarryCells.contains($0.value) }.map { $0.key })
  var hostIdxOpt: Int? = nil
  for (idx, block) in blocks.enumerated() {
    let ownsHistory = block.nodes.contains { nodeId in
      guard nodeId <= lastForwardId, let node = g.nodes[nodeId] else { return false }
      guard case .historyWrite(let cell) = node.op else { return false }
      return carriedHistoryCells.contains(cell) && g.cellToTensor[cell] == nil
    }
    if ownsHistory { hostIdxOpt = idx }
  }
  guard let hostIdx = hostIdxOpt else { return blocks }
  // Only the scalar sequential BPTT layout is handled here; anything else keeps
  // its existing (tensor / detached) emission path.
  guard blocks[hostIdx].frameOrder == .sequential else { return blocks }

  let strayClosureNodes = closure.filter { nodeBlock[$0] != hostIdx }
  guard !strayClosureNodes.isEmpty else { return blocks }

  // Value dependencies of the closure must already be available at the host
  // block; otherwise hoisting would move a consumer before its producer.
  for nodeId in closure {
    guard let node = g.nodes[nodeId] else { continue }
    for dep in node.inputs where !closure.contains(dep) {
      if let depBlock = nodeBlock[dep], depBlock > hostIdx {
        if debug {
          print(
            "BPTT-SCALAR-CONSOLIDATE skipped: node \(nodeId) depends on \(dep) "
              + "in block \(depBlock) after host \(hostIdx)")
        }
        return blocks
      }
    }
  }

  // Backward consumers of closure values that currently live before the host
  // block have to move after it.
  var consumers: [NodeID: [NodeID]] = [:]
  for (id, node) in g.nodes where id > lastForwardId {
    for dep in node.inputs { consumers[dep, default: []].append(id) }
  }
  var descendants = Set<NodeID>()
  var stack = Array(closure)
  while let id = stack.popLast() {
    for consumer in consumers[id] ?? [] where !closure.contains(consumer) {
      if descendants.insert(consumer).inserted { stack.append(consumer) }
    }
  }

  var result: [Block] = []
  var movedFragments: [Block] = []
  for (idx, block) in blocks.enumerated() {
    if idx == hostIdx {
      var host = block
      let forwardPart = block.nodes.filter { $0 <= lastForwardId }
      let backwardPart = Set(block.nodes.filter { $0 > lastForwardId }).union(closure)
      // Backward node IDs are created in dependency order, so ID order is a
      // valid topological order for the reverse-loop body.
      host.nodes = forwardPart + backwardPart.sorted()
      result.append(host)
      result.append(contentsOf: movedFragments.sorted { ($0.nodes.min() ?? 0) < ($1.nodes.min() ?? 0) })
      movedFragments.removeAll()
      continue
    }
    var rest = block.nodes.filter { !closure.contains($0) }
    if idx < hostIdx {
      let moved = rest.filter { descendants.contains($0) }
      if !moved.isEmpty {
        rest = rest.filter { !descendants.contains($0) }
        var movedBlock = Block(frameOrder: block.frameOrder)
        movedBlock.nodes = moved
        movedBlock.shape = block.shape
        movedBlock.temporality = block.temporality
        movedBlock.tensorIndex = block.tensorIndex
        movedFragments.append(movedBlock)
      }
    }
    guard !rest.isEmpty else { continue }
    var remainder = block
    remainder.nodes = rest
    result.append(remainder)
  }

  if debug {
    print(
      "BPTT-SCALAR-CONSOLIDATE host=\(hostIdx) hoisted=\(strayClosureNodes.sorted()) "
        + "moved=\(descendants.sorted())")
  }
  return result
}

/// Split SIMD blocks where a memoryRead depends on a memoryWrite to the same
/// base cell. Without a kernel boundary, all frames execute simultaneously and
/// reads may see unwritten data. Follows the same pattern as splitReduceBlocks.
public func splitMemoryBlocks(g: Graph, blocks: [Block]) -> [Block] {
  var result: [Block] = []
  for block in blocks {
    if block.frameOrder == .sequential {
      result.append(block)
      continue
    }
    var writtenCells: Set<CellID> = []
    var splitIndex: Int? = nil
    for (i, nodeId) in block.nodes.enumerated() {
      guard let node = g.nodes[nodeId] else { continue }
      switch node.op {
      case .memoryWrite(let base): writtenCells.insert(base)
      case .memoryRead(let base):
        if writtenCells.contains(base) {
          splitIndex = i
          break
        }
      default: break
      }
      if splitIndex != nil { break }
    }
    guard let splitIndex else {
      result.append(block)
      continue
    }
    // Pre-read block (includes memoryWrite)
    if splitIndex > 0 {
      var pre = Block(frameOrder: .parallel)
      pre.nodes = Array(block.nodes[0..<splitIndex])
      pre.shape = block.shape
      pre.temporality = block.temporality
      result.append(pre)
    }
    // Post block (memoryRead onward) — recursively split if more conflicts
    var post = Block(frameOrder: .parallel)
    post.nodes = Array(block.nodes[splitIndex...])
    post.shape = block.shape
    post.temporality = block.temporality
    result.append(contentsOf: splitMemoryBlocks(g: g, blocks: [post]))
  }
  return result
}

/// Creates an empty derived block that preserves non-node metadata needed for grouping.
private func makeTensorGroupingBlock(from original: Block) -> Block {
  var newBlock = Block(frameOrder: original.frameOrder)
  newBlock.temporality = original.temporality
  return newBlock
}

/// Appends `currentBlock` to `grouped` when non-empty.
private func appendCurrentGroupingBlockIfNeeded(
  _ currentBlock: inout Block, grouped: inout [Block]
) {
  if !currentBlock.nodes.isEmpty {
    grouped.append(currentBlock)
  }
}

/// Assigns tensor loop metadata from the first per-element compute node in `block`.
private func assignTensorIndexFromFirstTensorNode(
  to block: inout Block, graph: Graph, ctx: IRContext
) {
  for nodeId in block.nodes {
    guard let node = graph.nodes[nodeId], case .tensor(let shape) = node.shape else { continue }
    // Self-iterating ops (delayLine, spectrumDelay, ...) emit their own lane
    // loops; a block whose only tensor work is self-iterating must not get a
    // block-level element loop wrapped around it.
    if node.op.isViewOnly || node.op.emitsInternalIteration { continue }
    guard block.tensorIndex == nil else { break }
    block.tensorIndex = ctx.useVariable(src: nil)
    block.shape = shape
    break
  }
}

/// Returns the first tensor-shaped, non-view node offset in a scalar block.
private func firstNonViewTensorOffset(in block: Block, graph: Graph) -> Int? {
  block.nodes.enumerated().first { (_, nodeId) in
    guard let node = graph.nodes[nodeId], case .tensor = node.shape else { return false }
    return !node.op.isViewOnly
  }?.offset
}

/// Returns the first scalar-shaped, non-view node offset after tensor work begins.
///
/// This detects a tensor-to-scalar suffix such as `... -> overlapAdd -> output`.
/// Keeping that suffix in the same sequential block would force the tensor region
/// to inherit frame-based temporality from the scalar consumer.
private func firstScalarSuffixOffset(
  in block: Block, graph: Graph, after tensorOffset: Int
) -> Int? {
  guard tensorOffset + 1 < block.nodes.count else { return nil }
  return block.nodes[(tensorOffset + 1)...].enumerated().first { (relativeOffset, nodeId) in
    _ = relativeOffset
    guard let node = graph.nodes[nodeId] else { return false }
    if node.op.isViewOnly { return false }
    if case .tensor = node.shape { return false }
    return true
  }.map { tensorOffset + 1 + $0.offset }
}

/// Returns the first hop-producing tensor node after non-hop tensor work has begun.
///
/// This isolates patterns like:
/// `frame-rate tensor state update -> latch(triggered at hop) -> hop-rate FFT/IFFT chain`
/// so the hop-producing suffix keeps hop-based scheduling.
private func firstHopTensorSuffixOffset(
  in block: Block, graph: Graph, after tensorOffset: Int
) -> Int? {
  guard tensorOffset + 1 < block.nodes.count else { return nil }

  var sawNonHopTensor = false
  for offset in tensorOffset..<block.nodes.count {
    let nodeId = block.nodes[offset]
    guard let node = graph.nodes[nodeId], !node.op.isViewOnly else { continue }
    guard case .tensor = node.shape else { continue }

    // History feedback (read/update/write-back) is scheduled as one sequential
    // cluster. It must NOT be split here: this boundary targets a hop FFT/spectral
    // chain that follows a frame-rate tensor update, not self-contained history
    // feedback. A hop-gated historyWrite would otherwise be sundered from its
    // read+update, putting read and write-back in separate Metal kernels and
    // breaking the cross-hop dependency (every hop would read stale state).
    switch node.op {
    case .historyRead, .historyWrite, .historyReadWrite:
      continue
    default:
      break
    }

    if graph.nodeHopRate[nodeId] != nil {
      if sawNonHopTensor { return offset }
    } else {
      sawNonHopTensor = true
    }
  }

  return nil
}

/// Returns true when a scalar block prefix contains inherently-scalar stateful ops.
///
/// When true, the scalar prefix must be split out so tensor loop wrapping does not run
/// these stateful ops once per tensor element.
private func scalarPrefixNeedsSplit(
  block: Block, firstTensorOffset: Int, graph: Graph
) -> Bool {
  guard firstTensorOffset > 0 else { return false }
  return block.nodes[0..<firstTensorOffset].contains { nodeId in
    guard let op = graph.nodes[nodeId]?.op else { return false }
    if op.isInherentlyScalar { return true }
    // Tensor->scalar reduces (sum, …) emit their own internal element loop.
    // Left in the prefix they'd be wrapped by the tensor body's parallelRange
    // and re-run once per element (O(n²) per frame).
    if isReductionOp(op) { return true }
    switch op {
    case .tensorRef, .seq:
      return false
    default:
      return op.emitsInternalIteration
    }
  }
}

/// Splits scalar blocks only when needed to keep inherently scalar state ops out of tensor loops.
private func splitScalarBlockForTensorGrouping(
  _ block: Block, graph: Graph, ctx: IRContext
) -> [Block] {
  // History reads and writes must share a frame loop. Tensor grouping may
  // introduce element regions inside that loop, but must not turn a recurrence
  // into separate full-block read and write passes.
  var stateCells = Set<CellID>()
  let hasSharedState = block.nodes.contains { nodeId in
    guard let node = graph.nodes[nodeId] else { return false }
    for cell in node.op.persistentStateCellIds {
      if !stateCells.insert(cell).inserted { return true }
    }
    return false
  }
  if hasSharedState {
    var preserved = block
    assignTensorIndexFromFirstTensorNode(to: &preserved, graph: graph, ctx: ctx)
    return [preserved]
  }
  guard let firstTensorOffset = firstNonViewTensorOffset(in: block, graph: graph) else {
    var modified = block
    assignTensorIndexFromFirstTensorNode(to: &modified, graph: graph, ctx: ctx)
    return [modified]
  }

  let needsPrefixSplit = scalarPrefixNeedsSplit(
    block: block, firstTensorOffset: firstTensorOffset, graph: graph)
  let scalarSuffixOffset = firstScalarSuffixOffset(
    in: block, graph: graph, after: firstTensorOffset)
  let hopTensorSuffixOffset = firstHopTensorSuffixOffset(
    in: block, graph: graph, after: firstTensorOffset)
  let splitOffset = [scalarSuffixOffset, hopTensorSuffixOffset].compactMap { $0 }.min()

  if !needsPrefixSplit && splitOffset == nil {
    var modified = block
    assignTensorIndexFromFirstTensorNode(to: &modified, graph: graph, ctx: ctx)
    return [modified]
  }

  var result: [Block] = []
  let tensorStart = needsPrefixSplit ? firstTensorOffset : 0
  let tensorEndExclusive = splitOffset ?? block.nodes.count

  if needsPrefixSplit {
    var scalarPrefix = makeTensorGroupingBlock(from: block)
    scalarPrefix.nodes = Array(block.nodes[0..<firstTensorOffset])
    result.append(scalarPrefix)
  }

  if tensorStart < tensorEndExclusive {
    var tensorBody = makeTensorGroupingBlock(from: block)
    tensorBody.frameOrder = needsPrefixSplit ? .parallel : block.frameOrder
    tensorBody.nodes = Array(block.nodes[tensorStart..<tensorEndExclusive])
    assignTensorIndexFromFirstTensorNode(to: &tensorBody, graph: graph, ctx: ctx)
    result.append(tensorBody)
  }

  if let splitOffset {
    var scalarSuffix = makeTensorGroupingBlock(from: block)
    scalarSuffix.nodes = Array(block.nodes[splitOffset...])
    result.append(contentsOf: splitScalarBlockForTensorGrouping(scalarSuffix, graph: graph, ctx: ctx))
  }

  return result
}

/// Derives the loop extent from compute nodes, never from metadata-only views.
/// A tensorRef can seed the source shape before a reshape/axis reduction changes
/// the iteration domain. Keeping that extent makes the reduction write beyond
/// its output allocation. Blocks with several compute shapes use region loops;
/// their first compute shape remains the block's representative shape.
private func normalizeTensorLoopMetadata(_ block: inout Block, graph: Graph) {
  for nodeId in block.nodes {
    guard let node = graph.nodes[nodeId],
      !node.op.isViewOnly, !node.op.emitsInternalIteration,
      case .tensor(let shape) = node.shape
    else { continue }
    block.shape = shape
    return
  }
  block.shape = nil
  block.tensorIndex = nil
}

/// Groups non-scalar blocks by tensor shape while preserving special-case execution constraints.
private func groupRegularTensorBlock(
  _ block: Block, graph: Graph, ctx: IRContext, splitAxisReduces: Bool
) -> [Block] {
  var grouped: [Block] = []
  var currentBlock = makeTensorGroupingBlock(from: block)
  var currentShape: Shape? = nil
  var currentHasNonHopTensor = false

  for nodeId in block.nodes {
    guard let node = graph.nodes[nodeId] else {
      currentBlock.nodes.append(nodeId)
      continue
    }

    // tensorRef only seeds tensor loop metadata; it should not force standalone compute blocks.
    if case .tensorRef = node.op {
      if case .tensor(let shape) = node.shape {
        let isHopTensorRef = graph.nodeHopRate[nodeId] != nil
        if currentShape != nil && isHopTensorRef && currentHasNonHopTensor {
          appendCurrentGroupingBlockIfNeeded(&currentBlock, grouped: &grouped)
          currentBlock = makeTensorGroupingBlock(from: block)
          currentHasNonHopTensor = false
        }
        if currentShape != nil && shape != currentShape {
          appendCurrentGroupingBlockIfNeeded(&currentBlock, grouped: &grouped)
          currentBlock = makeTensorGroupingBlock(from: block)
          currentHasNonHopTensor = false
        }
        currentBlock.shape = shape
        currentBlock.tensorIndex = ctx.useVariable(src: nil)
        currentShape = shape
        if !isHopTensorRef {
          currentHasNonHopTensor = true
        }
      }
      currentBlock.nodes.append(nodeId)
      continue
    }

    // View-only ops emit metadata markers and should not split tensor execution regions.
    if node.op.isViewOnly {
      currentBlock.nodes.append(nodeId)
      continue
    }

    if case .conv2d = node.op {
      if currentShape != nil {
        appendCurrentGroupingBlockIfNeeded(&currentBlock, grouped: &grouped)
        currentBlock = makeTensorGroupingBlock(from: block)
      }
      currentShape = nil
      currentHasNonHopTensor = false

    } else if node.op.isSelfDispatchedGemm {
      // GEMM variants manage their own dispatch — isolate into their own block.
      appendCurrentGroupingBlockIfNeeded(&currentBlock, grouped: &grouped)
      var gemmBlock = makeTensorGroupingBlock(from: block)
      gemmBlock.nodes.append(nodeId)
      gemmBlock.shape = nil
      grouped.append(gemmBlock)
      currentBlock = makeTensorGroupingBlock(from: block)
      currentShape = nil
      currentHasNonHopTensor = false
      continue

    } else if case .gemmSmall(let M, let N, _, _, _) = node.op {
      // gemmSmall uses perFrameScaled(M*N) dispatch — isolate into its own block
      appendCurrentGroupingBlockIfNeeded(&currentBlock, grouped: &grouped)
      var gemmSmallBlock = makeTensorGroupingBlock(from: block)
      gemmSmallBlock.nodes.append(nodeId)
      gemmSmallBlock.shape = [M, N]  // Shape drives tensorIndex assignment
      gemmSmallBlock.tensorIndex = ctx.useVariable(src: nil)
      grouped.append(gemmSmallBlock)
      currentBlock = makeTensorGroupingBlock(from: block)
      currentShape = nil
      currentHasNonHopTensor = false
      continue
    } else if case .constant = node.op {
      // Constants do not affect grouping state.
    } else if node.op.emitsInternalIteration {
      // Self-iterating ops like acceleratedFFT/IFFT, overlapAdd,
      // partitionedSpectralConvolve, tensorAccumulate, etc. emit their own
      // loops/vDSP calls and must not share a sibling tensor loop. Isolate the
      // op itself, then let any downstream tensorRef-backed consumers start a
      // fresh tensor region.
      appendCurrentGroupingBlockIfNeeded(&currentBlock, grouped: &grouped)

      var selfIteratingBlock = makeTensorGroupingBlock(from: block)
      selfIteratingBlock.frameOrder = .sequential
      selfIteratingBlock.nodes.append(nodeId)
      grouped.append(selfIteratingBlock)

      currentBlock = makeTensorGroupingBlock(from: block)
      currentShape = nil
      currentHasNonHopTensor = false
      continue
    } else if case .tensor(let shape) = node.shape {
      let isHopTensor = graph.nodeHopRate[nodeId] != nil
      if currentShape != nil && isHopTensor && currentHasNonHopTensor {
        appendCurrentGroupingBlockIfNeeded(&currentBlock, grouped: &grouped)
        currentBlock = makeTensorGroupingBlock(from: block)
        currentBlock.tensorIndex = ctx.useVariable(src: nil)
        currentBlock.shape = shape
        currentShape = shape
        currentHasNonHopTensor = false
      }
      if shape != currentShape {
        // Axis reduces and concat-by-padding transitions stay in-region even when shape changes,
        // unless `splitAxisReduces`: then a reduce starts its own block, so its producer runs
        // one thread per element instead of one thread per frame looping over every region's
        // elements (on Metal that loop is uncoalesced and ~10x slower; see
        // `determineTensorBlocks`).
        if let previousShape = currentShape,
          (isAxisReduceOp(node.op) && !splitAxisReduces)
            || isConcatByPaddingFusionTransition(
              nodeId: nodeId, graph: graph, currentShape: previousShape)
        {
          currentShape = shape
        } else {
          appendCurrentGroupingBlockIfNeeded(&currentBlock, grouped: &grouped)
          currentBlock = makeTensorGroupingBlock(from: block)
          currentBlock.tensorIndex = ctx.useVariable(src: nil)
          currentBlock.shape = shape
          currentShape = shape
          currentHasNonHopTensor = false
        }
      }
      if !isHopTensor {
        currentHasNonHopTensor = true
      }
    } else {
      if currentShape != nil {
        appendCurrentGroupingBlockIfNeeded(&currentBlock, grouped: &grouped)
        currentBlock = makeTensorGroupingBlock(from: block)
      }
      currentShape = nil
      currentHasNonHopTensor = false
    }

    currentBlock.nodes.append(nodeId)
  }

  appendCurrentGroupingBlockIfNeeded(&currentBlock, grouped: &grouped)

  // Post-pass: a `tensorRef` sets `block.shape` / `block.tensorIndex` up front
  // so axis-reduce and shape-transition grouping can track state. But if the
  // block ends up with NO node that genuinely emits per-element work driven by
  // the block tensorIndex (only tensorRefs, view-only ops, self-iterating ops
  // like FFT/overlapAdd/partitionedSpectralConvolve, and scalar-shape ops),
  // then `wrapBodyUOpsWithTensorLoopIfNeeded` would still wrap the body in a
  // `parallelRange(tensorRef.size)` — which turns a scalar per-frame input
  // read into `tensorRef.size` iterations of the same store. Strip the
  // metadata when it would only cause wasted iteration, and derive the extent
  // from the compute shape when views precede the first compute node.
  for i in grouped.indices {
    normalizeTensorLoopMetadata(&grouped[i], graph: graph)
  }

  return grouped
}

/// Annotates/splits blocks for tensor loop emission.
///
/// Scalar blocks are preserved unless a scalar prefix must be split out to protect stateful ops.
/// Non-scalar blocks are grouped by tensor shape with explicit handling for conv/overlap/view
/// semantics required by the emission backend.
private func isAcceleratedFFTOp(_ op: LazyOp) -> Bool {
  if case .acceleratedFFT = op { return true }
  if case .acceleratedIFFT = op { return true }
  return false
}

/// Returns true when a node fused into a sequential block should be isolated
/// into its own block so TemporalityPass can give it hop-rate scheduling:
/// accelerated FFT/IFFT, and hop-tagged self-iterating grad ops
/// (bufferViewGradStore, overlapAddGradGather, ...) whose per-window element
/// loops would otherwise run inside the frame loop on every frame — `hop`×
/// redundant work gated only by an in-loop select. Isolated, the block-level
/// hop guard skips the loop on non-hop frames entirely. These ops exchange
/// data through memory cells / per-frame globals, so a kernel boundary is
/// safe.
private func isIsolatableHopSerialOp(
  _ nodeId: NodeID, graph: Graph, hopBasedNodes: [NodeID: (Int, NodeID)]
) -> Bool {
  guard let node = graph.nodes[nodeId] else { return false }
  if isAcceleratedFFTOp(node.op) { return true }
  guard hopBasedNodes[nodeId] != nil else { return false }
  guard node.op.emitsInternalIteration else { return false }
  // Per-sample outputs must stay in the frame loop.
  if TemporalityPass.isIntrinsicallyFrameBased(node.op) { return false }
  return true
}

/// Splits a sequential block so each accelerated FFT/IFFT node (and each
/// hop-tagged self-iterating grad op, see `isIsolatableHopSerialOp`) sits
/// alone in its own block (shape/tensorIndex cleared — the op self-iterates).
/// Other runs keep the original block's properties and ordering.
private func splitOutAcceleratedFFTNodes(
  _ block: Block, graph: Graph, hopBasedNodes: [NodeID: (Int, NodeID)]
) -> [Block] {
  guard block.nodes.count > 1 else { return [block] }
  var result: [Block] = []
  var run: [NodeID] = []
  func flushRun() {
    guard !run.isEmpty else { return }
    var b = block
    b.nodes = run
    result.append(b)
    run = []
  }
  for nodeId in block.nodes {
    if isIsolatableHopSerialOp(nodeId, graph: graph, hopBasedNodes: hopBasedNodes) {
      flushRun()
      var fftBlock = block
      fftBlock.nodes = [nodeId]
      fftBlock.shape = nil
      fftBlock.tensorIndex = nil
      result.append(fftBlock)
    } else {
      run.append(nodeId)
    }
  }
  flushRun()
  return result
}

/// Returns true when a node is safe to peel out of a sequential block into a
/// hop-gated parallel block: hop-classified pure tensor math with no
/// frame-serial state.
///
/// Feedback-cluster / seq-scalar propagation can sweep hop-rate tensor chains
/// (e.g. the svf-freq mask backward) into sequential scalar blocks, where they
/// re-run identically on all `hop` frames of each span, serially, instead of
/// once per hop across parallel threads. Those chains read and write
/// hop-sliced frame-aware cells, so every frame of a span computes the same
/// values — peeling them into a hop-gated parallel block preserves semantics.
/// Stateful ops (history/accum/latch/noise), raw memory ops, reduces, and
/// self-iterating ops must keep their original schedule: genuine cross-frame
/// state can only flow through them, never through pure tensor math.
private func isPeelableHopTensorNode(
  _ nodeId: NodeID, graph: Graph, hopBasedNodes: [NodeID: (Int, NodeID)]
) -> Bool {
  guard hopBasedNodes[nodeId] != nil else { return false }
  guard let node = graph.nodes[nodeId] else { return false }
  guard case .tensor = node.shape else { return false }
  switch node.op {
  case .historyRead, .historyWrite, .historyReadWrite, .accum, .latch,
    .tensorNoise, .hopTensorNoise, .spectrumDelay, .spectrumDelayMod, .delayLine,
    .memoryRead, .memoryWrite, .memoryAccumulate, .tensorAccumulate,
    .tensorRef, .seq, .conv2d, .gemmSmall:
    return false
  default:
    break
  }
  if node.op.emitsInternalIteration { return false }
  if node.op.isSelfDispatchedGemm { return false }
  if isReductionOp(node.op) { return false }
  return true
}

/// Splits a sequential block into alternating runs: maximal contiguous runs of
/// peelable hop-tensor nodes become parallel blocks (so TemporalityPass gives
/// them hop-based scheduling and emission gives them per-frame threads with the
/// hop guard outside the element loops), everything else keeps the original
/// sequential order and frameOrder.
private func peelHopTensorRuns(
  _ block: Block, graph: Graph, hopBasedNodes: [NodeID: (Int, NodeID)]
) -> [(block: Block, peeled: Bool)] {
  guard !hopBasedNodes.isEmpty else { return [(block, false)] }
  // A sequential block is one kernel with its own `for frame` loop. Splitting it
  // turns a single interleaved frame loop into several full passes over all
  // frames, which destroys any recurrence A(f) -> B(f) -> A(f+1) carried by the
  // nodes left behind — even when the peeled node itself is pure tensor math.
  // Refuse to split any multi-node block that carries cross-frame state.
  if block.nodes.count > 1,
    block.nodes.contains(where: { !(graph.nodes[$0]?.op.persistentStateCellIds.isEmpty ?? true) })
  {
    return [(block, false)]
  }
  var result: [(block: Block, peeled: Bool)] = []
  var run: [NodeID] = []
  var runPeeled = false
  func flush() {
    guard !run.isEmpty else { return }
    var b = makeTensorGroupingBlock(from: block)
    b.frameOrder = runPeeled ? .parallel : block.frameOrder
    b.nodes = run
    result.append((b, runPeeled))
    run = []
  }
  for nodeId in block.nodes {
    let peelable = isPeelableHopTensorNode(nodeId, graph: graph, hopBasedNodes: hopBasedNodes)
    if peelable != runPeeled {
      flush()
      runPeeled = peelable
    }
    run.append(nodeId)
  }
  flush()
  return result
}

/// The pre-peel sequential-block handling: FFT isolation + scalar/tensor
/// grouping splits.
private func determineSequentialBlockParts(
  _ block: Block, graph: Graph, ctx: IRContext,
  hopBasedNodes: [NodeID: (Int, NodeID)]
) -> [Block] {
  var determined: [Block] = []
  // Accelerated FFT/IFFT nodes (and hop-tagged self-iterating grad ops)
  // fused into a scalar block alongside frame-rate neighbors (overlapAdd
  // output taps, waveshapers, ...) would inherit the block's frameBased
  // temporality and run the transform once per FRAME instead of once per
  // hop — catastrophically expensive. The parallel path already isolates
  // self-iterating ops (groupRegularTensorBlock); do the same minimal
  // isolation here so TemporalityPass can give the transform its own
  // hop-rate block.
  let parts = splitOutAcceleratedFFTNodes(block, graph: graph, hopBasedNodes: hopBasedNodes)
  if parts.count > 1 {
    for part in parts {
      if part.nodes.count == 1,
        isIsolatableHopSerialOp(part.nodes[0], graph: graph, hopBasedNodes: hopBasedNodes)
      {
        determined.append(part)
      } else {
        var split = splitScalarBlockForTensorGrouping(part, graph: graph, ctx: ctx)
        for i in split.indices {
          normalizeTensorLoopMetadata(&split[i], graph: graph)
        }
        determined.append(contentsOf: split)
      }
    }
    return determined
  }
  var split = splitScalarBlockForTensorGrouping(block, graph: graph, ctx: ctx)
  // Scalar blocks that happen to "own" a tensorRef (e.g. bufferView's write
  // block, [memoryWrite, tensorRef]) inherit the tensorRef's shape here.
  // Without this sweep, `wrapBodyUOpsWithTensorLoopIfNeeded` wraps the
  // scalar memoryWrite in `parallelRange(tensorSize)` — a dead inner loop
  // that executes the same per-frame write hundreds of times.
  //
  // Scalar prefixes always strip when they contain no per-element work.
  // The parallel tensor-suffix also strips when every node there is
  // self-iterating (hopTensorNoise / FFT-family / overlapAdd) — the
  // combined `determineVectorPlan` + `hasSIMDBlockers` check keeps
  // SIMD-4 promotion from firing on blocks with internal scalar loops.
  for i in split.indices {
    normalizeTensorLoopMetadata(&split[i], graph: graph)
  }
  determined.append(contentsOf: split)
  return determined
}

/// `splitAxisReduces`: give each axis reduce (sumAxis, …) its own block instead of fusing it
/// into its producer's. The fused form runs one thread per frame that loops over every region's
/// elements; split, each region runs one thread per (frame, element). Metal training renders of
/// a batched voice (per-mode sums over [rows, modes] every frame) run their backward ~1.7x
/// faster split, at the cost of materializing the pre-reduce tensor.
func determineTensorBlocks(
  _ blocks: [Block], _ graph: Graph, _ ctx: IRContext,
  hopBasedNodes: [NodeID: (Int, NodeID)] = [:], splitAxisReduces: Bool = false
) -> [Block] {
  var determined: [Block] = []

  for block in blocks {
    if block.frameOrder == .sequential {
      for (part, peeled) in peelHopTensorRuns(block, graph: graph, hopBasedNodes: hopBasedNodes) {
        if peeled {
          determined.append(contentsOf: groupRegularTensorBlock(
            part, graph: graph, ctx: ctx, splitAxisReduces: splitAxisReduces))
        } else {
          determined.append(
            contentsOf: determineSequentialBlockParts(
              part, graph: graph, ctx: ctx, hopBasedNodes: hopBasedNodes))
        }
      }
      continue
    }
    determined.append(contentsOf: groupRegularTensorBlock(
      block, graph: graph, ctx: ctx, splitAxisReduces: splitAxisReduces))
  }

  return determined
}
