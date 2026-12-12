/// Block emission: UOp generation, dependency analysis, shape transitions, BPTT.
import Foundation

// MARK: - SIMD Analysis

/// Check if any UOps contain patterns that prevent SIMD optimization:
/// - Inner loops (beginLoop, beginForLoop)
/// - Runtime control flow and mutation in the C backend
/// - View operations (reshape, transpose, shrink) that require complex index arithmetic (C only)
/// - Broadcast access (non-contiguous strides or shape mismatch) (C only)
///
/// - Parameters:
///   - uops: Candidate operations to inspect.
///   - backend: Active backend because SIMD blockers differ for C vs Metal.
/// - Returns: `true` when any operation pattern makes SIMD lowering unsafe.
private func containsSIMDBlockers(_ uops: [UOp], backend: Backend) -> Bool {
  for uop in uops {
    switch uop.op {
    case .beginLoop, .beginForLoop, .beginReverseLoop, .beginParallelRange:
      return true
    case .beginIf, .endIf, .mutate, .declareVar, .circuitNewton:
      if case .c = backend { return true }
    case .delay1:
      // The SIMD delay1 lowering (vextq_f32 + a 4-lane carry cell) is only
      // correct when EVERY process() call covers a multiple of 4 frames: the
      // carry cell stores the previous 4-lane group, so a partial group
      // (nframes % 4 != 0, or a maxFrames 1/2 build) writes garbage lanes
      // into the carry and the next call reads them back as x[n-1]/x[n-2].
      // nframes is a runtime host parameter, so this can never be proven
      // safe — force scalar per-frame emission (matches Metal, which already
      // schedules historyReadWrite scalar).
      if case .c = backend { return true }
    case .reshape, .transpose, .shrink, .pad:
      // Metal handles these fine with per-thread execution
      if case .c = backend { return true }
    case .broadcastAccess:
      // Metal handles broadcast access fine with per-thread execution
      if case .c = backend { return true }
    case .loadTape:
      // A tape offset may vary by lane. NEON has no gather load, so C must
      // render these blocks scalar unless a contiguous-lane proof is added.
      if case .c = backend { return true }
    default:
      break
    }
  }
  return false
}

/// Only independent scalar expressions can use the dense-clock frame SIMD path.
/// Tensor loops and state updates still require their original hop schedule.
private func supportsDenseHopSIMD(_ uops: [UOp]) -> Bool {
  uops.allSatisfy { uop in
    switch uop.op {
    case .add, .sub, .mul, .div, .abs, .sign, .sin, .cos, .tan, .atan,
      .tanh, .exp, .log, .log10, .sqrt, .pow, .atan2, .mod, .gt, .gte,
      .lte, .lt, .eq, .min, .max, .floor, .ceil, .round, .gswitch,
      .selector, .cast, .identity, .memoryRead, .defineGlobal,
      .defineConstant, .loadGlobal:
      return true
    default:
      return false
    }
  }
}

// MARK: - Thread Count Scale

/// Emits setup UOps for flat thread decomposition in tensor blocks when required.
///
/// This initializes frame and element index variables used by frame-aware reads and
/// bounds logic in threaded tensor execution.
///
/// - Parameters:
///   - ctx: Emission context receiving per-node tensor indices and frame-aware flags.
///   - block: Block currently being emitted.
///   - g: Graph used to detect frame-aware tensor outputs.
/// - Returns: Setup UOps required before node emission, or an empty list for non-tensor blocks.
public func emitThreadCountScaleOpIfNeeded(ctx: IRContext, block: Block, g: Graph) -> [UOp] {
  guard let shape = block.shape else { return [] }

  let tensorSize = shape.reduce(1, *)

  var uops: [UOp] = []
  let setup = IRBuilder(ctx: ctx, nodeId: block.nodes[block.nodes.count - 1])
  let (frameIdx, binIdx) = setup.setupFlatThreading(tensorSize: tensorSize)
  uops.append(contentsOf: setup.ops)

  for nodeId in block.nodes {
    ctx.tensorIndices[nodeId] = binIdx.lazy
  }

  // Always set the decomposed frame index so currentFrameIndex() returns
  // the correct value in ThreadCountScale blocks (needed by slidingWindow
  // bounds checks, frame-aware tensor reads, etc.)
  ctx.frameAwareTensorFrameIndex = frameIdx.lazy
  ctx.frameAwareTensorElementIndex = binIdx.lazy

  // If this is a frame-based or hop-based block with frame-aware tensor outputs,
  // also set the flag that controls frame-aware memory addressing
  if block.temporality != .static_ {
    let hasFrameAwareOutput = block.nodes.contains { nodeId in
      if let tensorId = g.nodeToTensor[nodeId],
        let tensor = g.tensors[tensorId]
      {
        return ctx.frameAwareTensorCells.contains(tensor.cellId)
      }
      return false
    }
    if hasFrameAwareOutput {
      ctx.isInFrameAwareTensorBlock = true
    }
  }

  return uops
}

// MARK: - Main Block Emission

/// Clears per-block frame-aware state so each block starts with a clean context.
///
/// - Parameter ctx: Emission context to reset.
private func resetFrameAwareBlockContext(_ ctx: IRContext) {
  // Reset frame-aware tensor block context for each new block.
  // These flags are set per-block in emitThreadCountScaleOpIfNeeded.
  ctx.isInFrameAwareTensorBlock = false
  ctx.frameAwareTensorFrameIndex = nil
  ctx.frameAwareTensorElementIndex = nil
}

/// Ensures convolution input tensors are treated as outbound memory values.
///
/// Conv ops read inputs directly from memory (`memoryRead`) rather than register-backed
/// tensor loads, so their inputs must be materialized.
///
/// - Parameters:
///   - outboundCells: Outbound tensor cell set to update in place.
///   - block: Block whose nodes are being inspected.
///   - g: Graph containing node and tensor metadata.
private func markConvInputsAsOutbound(_ outboundCells: inout Set<CellID>, block: Block, g: Graph) {
  // Mark conv2d/conv1d/cumsum/gather input tensors as outbound - they use memoryRead()
  // directly instead of tload(), so the input MUST be in memory not just registers.
  for nodeId in block.nodes {
    guard let node = g.nodes[nodeId] else { continue }
    switch node.op {
    case .conv2d, .conv1d, .cumsum, .gather:
      for inputId in node.inputs {
        if let tensorId = g.nodeToTensor[inputId],
          let tensor = g.tensors[tensorId]
        {
          outboundCells.insert(tensor.cellId)
        }
      }
    default:
      break
    }
  }
}

/// Computes and writes the outbound tensor-cell policy for the block.
///
/// This merges cross-block dependencies, cross-region dependencies for shape-aware emission,
/// and special convolution input requirements, then resets register tracking.
///
/// - Parameters:
///   - ctx: Emission context updated with outbound cells and cleared tensor registers.
///   - block: Block being emitted.
///   - blocks: Full block list used for dependency analysis.
///   - g: Graph containing node/tensor metadata.
///   - shapeTransitions: Shape-transition boundaries for this block.
///   - hasMultipleShapes: Whether the block emits through multiple shape regions.
///   - index: Prebuilt plan index shared by all blocks in this emission.
private func prepareOutboundTensorCells(
  ctx: IRContext, block: Block, blocks: [Block], g: Graph,
  shapeTransitions: [(nodeIndex: Int, shape: [Int])],
  hasMultipleShapes: Bool,
  index: BlockDependencyIndex?
) {
  // Tensor Register Optimization:
  // Compute which tensor cells need to be written to memory (used by later blocks)
  // and clear the register tracking for this new block.
  var outboundCells = findOutboundTensorCells(blocks, g, block: block, index: index)

  // For ALL backends: include cross-region outbound cells (tensor -> scalar reductions)
  // This ensures tensors are written to memory before scalar reductions read them.
  if hasMultipleShapes {
    let crossRegion = findCrossRegionOutboundCells(
      block: block, g: g, transitions: shapeTransitions)
    outboundCells.formUnion(crossRegion)
  }

  markConvInputsAsOutbound(&outboundCells, block: block, g: g)
  outboundCells.formUnion(findInBlockViewReadCells(block: block, g: g))
  outboundCells.formUnion(findInBlockMemoryReadCells(block: block, g: g))
  outboundCells.formUnion(ctx.fusedSumOperandCells)
  ctx.outboundTensorCells = outboundCells
  ctx.clearTensorRegisters()
}

/// Emits the standard (non shape-aware) body UOps for a block.
///
/// This path handles optional thread scaling, per-node emission, and Backpropagation Through
/// Time (BPTT) wrapping when the block contains a forward/backward split with carry-state
/// history writes.
///
/// - Parameters:
///   - ctx: Emission context used by node emitters.
///   - block: Block currently being emitted.
///   - g: Graph containing node definitions and forward/backward partition metadata.
///   - backend: Target backend to gate backend-specific setup (e.g., thread scaling).
///   - emittedNodes: Accumulator of node IDs successfully emitted.
/// - Returns: Ordered block body UOps plus whether this body already owns frame looping (BPTT).
private func emitStandardBlockBodyUOps(
  ctx: IRContext, block: Block, g: Graph, backend: Backend,
  emittedNodes: inout Set<NodeID>
) throws -> (uops: [UOp], hasOwnFrameLoop: Bool) {
  var bodyUops: [UOp] = []
  var hasOwnFrameLoop = false

  let statefulTensorDecision = StatefulTensorParallelPolicy.decide(
    block: block,
    graph: g,
    backend: backend
  )

  // Thread count scaling is a Metal-specific parallelization optimization.
  // C backend uses sequential loops, so this would break feedback loop data flow.
  let threadScaleUOps: [UOp]
  var emittedStatefulTensorThreadIndex = false
  if backend == .metal, statefulTensorDecision.enabled {
    // Specialized stateful-tensor scalar mode:
    // keep scalar frame loop, but use thread id as tensor index (id < tensorSize).
    let setup = IRBuilder(ctx: ctx, nodeId: block.nodes.last ?? -1)
    let tensorIdx = setup.threadIndex()
    threadScaleUOps = setup.ops
    for nodeId in block.nodes {
      ctx.tensorIndices[nodeId] = tensorIdx.lazy
    }
    emittedStatefulTensorThreadIndex = true
  } else {
    threadScaleUOps =
      (backend == .metal)
      ? emitThreadCountScaleOpIfNeeded(ctx: ctx, block: block, g: g)
      : []
  }
  bodyUops.append(contentsOf: threadScaleUOps)
  let emittedThreadScale = !threadScaleUOps.isEmpty

  // Track UOp boundary between forward and backward nodes for BPTT
  var backwardUOpsStartIndex: Int? = nil
  let lastForwardId = g.lastForwardNodeId

  for nodeId in block.nodes {
    if !emittedThreadScale, !emittedStatefulTensorThreadIndex, let tensorIndex = block.tensorIndex {
      // Most inherently scalar stateful ops must not receive a tensorIndex because they use
      // single-cell state. Tensor-shaped phasor/accum/latch are the exception: their emit path
      // handles indexed state explicitly and their cell allocation is expanded during tensor
      // output binding, so they must keep the tensorIndex to read tensor inputs correctly.
      let node = g.nodes[nodeId]
      let keepsTensorIndexForTensorStatefulOp: Bool
      if let node, case .tensor = node.shape {
        switch node.op {
        case .phasor, .accum, .latch:
          keepsTensorIndexForTensorStatefulOp = true
        default:
          keepsTensorIndexForTensorStatefulOp = false
        }
      } else {
        keepsTensorIndexForTensorStatefulOp = false
      }

      let isScalarOp = node?.op.isInherentlyScalar ?? false
      if !isScalarOp || keepsTensorIndexForTensorStatefulOp {
        ctx.tensorIndices[nodeId] = tensorIndex
      }
    }

    // Track where backward UOps start
    if let lastFwd = lastForwardId, nodeId > lastFwd, backwardUOpsStartIndex == nil {
      backwardUOpsStartIndex = bodyUops.count
    }

    // Producers whose every consumer is a fused sum (SumOfMulFusionPass) emit
    // nothing — the reduce reads their operands inline.
    if ctx.crossBlockSkippedTensorNodes.contains(nodeId) { continue }

    if let node = g.nodes[nodeId] {
      let nodeUOps = try node.op.emit(ctx: ctx, g: g, nodeId: nodeId)
      // Constant selectors and arithmetic identities can bind an existing
      // value without emitting a UOp. Their graph consumers still cross block
      // boundaries: include the alias in scratch-global liveness as well.
      emittedNodes.insert(nodeId)
      bodyUops.append(contentsOf: nodeUOps)
    }
  }

  // BPTT: If block has gradient carry cells and both forward+backward nodes,
  // split into forward loop (0->N-1) and reverse backward loop (N-1->0).
  if let backwardStart = backwardUOpsStartIndex,
    blockHasPassThroughHistoryWriteWithCarry(block: block, g: g)
  {
    bodyUops = try wrapWithBPTTLoops(
      bodyUops: bodyUops,
      backwardStartIndex: backwardStart,
      block: block,
      g: g,
      ctx: ctx
    )
    hasOwnFrameLoop = true
  } else if blockIsDetachedBPTTBackward(block: block, g: g) {
    // Spectral and other multi-kernel losses materialize the upstream gradient
    // before this backward-only block. The carry recurrence still has to run in
    // reverse time even though its forward history writes live in an earlier
    // kernel and cannot be wrapped together with this body.
    bodyUops = wrapDetachedBPTTBackwardLoop(bodyUops)
    hasOwnFrameLoop = true
  }

  return (uops: bodyUops, hasOwnFrameLoop: hasOwnFrameLoop)
}

/// Selects the body emission strategy for a block.
///
/// - Parameters:
///   - ctx: Emission context used by node emitters.
///   - block: Block currently being emitted.
///   - blocks: Full block list for shape-aware outbound analysis.
///   - g: Graph containing node metadata.
///   - backend: Target backend.
///   - useShapeAwareEmission: Whether to emit using per-region shape-aware loops.
///   - shapeTransitions: Shape-transition boundaries used by shape-aware emission.
///   - emittedNodes: Accumulator of emitted nodes for cross-block global wiring.
///   - index: Prebuilt plan index shared by all blocks in this emission.
/// - Returns: Emitted body UOps plus whether emission inserted an internal frame loop.
private func emitBlockBodyUOps(
  ctx: IRContext, block: Block, blocks: [Block], g: Graph, backend: Backend,
  useShapeAwareEmission: Bool,
  shapeTransitions: [(nodeIndex: Int, shape: [Int])],
  emittedNodes: inout Set<NodeID>,
  index: BlockDependencyIndex?
) throws -> (uops: [UOp], hasOwnFrameLoop: Bool) {
  if useShapeAwareEmission {
    // Lane-parallel detached BPTT backward: bind the region element index to
    // the thread id instead of emitting per-region element loops. Finalization
    // consults the same decision to dispatch `.selfManagedThreads(W)`.
    let bpttLane = StatefulTensorParallelPolicy.decideDetachedBPTTBackward(
      block: block, graph: g, backend: backend)
    // Use specialized emission with per-shape element loops.
    let coop = StatefulTensorParallelPolicy.decideCooperative(
      block: block, graph: g, backend: backend)
    let shapeAwareUOps = try emitScalarBlockWithShapeTransitions(
      ctx: ctx, block: block, blocks: blocks, g: g, transitions: shapeTransitions,
      backend: backend, laneParallel: bpttLane.enabled,
      cooperativeThreads: coop.enabled ? coop.tensorSize : nil,
      cooperativeGroups: coop.groups, index: index
    )
    for nodeId in block.nodes {
      emittedNodes.insert(nodeId)
    }
    // A detached BPTT backward block must run its frames in reverse order
    // regardless of which body-emission strategy produced the UOps.
    if blockIsDetachedBPTTBackward(block: block, g: g) {
      return (uops: wrapDetachedBPTTBackwardLoop(shapeAwareUOps), hasOwnFrameLoop: true)
    }
    return (uops: shapeAwareUOps, hasOwnFrameLoop: false)
  }
  return try emitStandardBlockBodyUOps(
    ctx: ctx, block: block, g: g, backend: backend, emittedNodes: &emittedNodes)
}

/// Computes final vector width and loop increment for the block body.
///
/// - Parameters:
///   - bodyUops: Emitted body operations used to detect SIMD blockers.
///   - block: Block metadata containing shape, temporality, and tensor-loop context.
///   - backend: Target backend controlling SIMD constraints.
/// - Returns: Tuple with frame order, vector width, and tensor-loop increment.
private func determineVectorPlan(
  bodyUops: [UOp], block: Block, graph: Graph, backend: Backend
) -> (frameOrder: FrameOrder, vectorWidth: Int, simdIncrement: Int) {
  if block.sequentialFrameGroup != nil {
    return (frameOrder: .sequential, vectorWidth: 1, simdIncrement: 1)
  }
  // View markers can be emitted as shape-transition setup rather than body UOps.
  // Check the graph nodes as well: C's four-wide load assumes contiguous lanes,
  // which is false for shrink/transpose/pad views even when the body only shows
  // the downstream elementwise operation.
  let hasCViewNode = backend == .c && block.nodes.contains { nodeId in
    guard let node = graph.nodes[nodeId] else { return false }
    switch node.op {
    case .reshape, .transpose, .shrink, .pad:
      return true
    default:
      // View-only nodes may be represented as shape-transition setup and omitted
      // from block.nodes. Inspect each compute node's tensor inputs as well.
      return node.inputs.contains { inputId in
        graph.nodeToTensor[inputId]
          .flatMap { graph.tensors[$0] }
          .map { !$0.transforms.isEmpty }
          ?? false
      }
    }
  }

  // Analyze emitted UOps to determine if SIMD is safe.
  // SIMD is safe if: tensor block + size divisible by 4 + no SIMD blockers + not frame-based.
  let hasSIMDBlockers = hasCViewNode || containsSIMDBlockers(bodyUops, backend: backend)

  let canUseSIMD: Bool
  if backend == .c, block.temporality == .static_ {
    // A static block runs once per process call with no frame loop; four-lane
    // math there is pure overhead and its outputs are read from lane zero.
    canUseSIMD = false
  } else if backend == .c, case .hopBased(_, let clock) = block.temporality {
    // CRenderer uses frame SIMD only when every lane is active and there is
    // no partial vector. Sparse clocks retain scalar hop checks;
    // in particular, no gather or arithmetic runs on inactive lanes.
    canUseSIMD = graph.eventClockNodes.contains(clock) && !graph.sparseEventClocks.contains(clock)
      && block.frameOrder == .parallel && block.shape == nil
      && block.tensorIndex == nil && !hasSIMDBlockers && supportsDenseHopSIMD(bodyUops)
  } else if let shape = block.shape, block.tensorIndex != nil {
    let size = shape.reduce(1, *)
    // Frame-based tensor blocks must run element-by-element per frame
    // because their values change every frame (e.g., downstream of phasor(tensor)).
    let isFrameBased = block.temporality == .frameBased
    canUseSIMD = !hasSIMDBlockers && !isFrameBased && (size % 4 == 0)
  } else {
    if backend == .c && block.frameOrder == .parallel {
      // Respect SIMD blockers in the shape-less parallel path too.
      // Blocks that contain their own `beginForLoop` (self-iterating ops
      // like hopTensorNoise / overlapAdd / FFT internals) can't be safely
      // SIMD-promoted — the inner scalar loop vars would get renamed to
      // `simdN` and break references inside the body. Without this check
      // the else branch silently set width=4 regardless of body content.
      canUseSIMD = !hasSIMDBlockers
    } else {
      canUseSIMD = false
    }
  }

  // vectorWidth and simdIncrement are always the same: 4 for SIMD, 1 otherwise
  let width = canUseSIMD ? 4 : 1
  return (frameOrder: block.frameOrder, vectorWidth: width, simdIncrement: width)
}

/// Applies a uniform vector width to every emitted body UOp.
///
/// - Parameters:
///   - vectorWidth: Vector width to apply (1 = scalar, 4 = SIMD).
///   - bodyUops: UOps updated in place.
private func applyVectorWidth(_ vectorWidth: Int, to bodyUops: inout [UOp]) {
  for i in 0..<bodyUops.count {
    bodyUops[i].vectorWidth = vectorWidth
  }
}

/// Wraps body UOps with a tensor loop when backend/strategy requires it.
///
/// Shape-aware emission already emits its own element loops and therefore never receives an
/// outer tensor loop wrapper from this helper.
///
/// - Parameters:
///   - ctx: Emission context used for loop-close bookkeeping values.
///   - bodyUops: Emitted block body operations.
///   - block: Block metadata containing tensor index and shape.
///   - backend: Target backend.
///   - useShapeAwareEmission: Whether body UOps already include element loops.
///   - simdIncrement: Loop increment for tensor iteration.
///   - effectiveKind: Final operation kind applied to the loop wrapper.
/// - Returns: Final UOps, including both loop begin/end when wrapping is required.
private func wrapBodyUOpsWithTensorLoopIfNeeded(
  ctx: IRContext, bodyUops: [UOp], block: Block, backend: Backend,
  useShapeAwareEmission: Bool, simdIncrement: Int, vectorWidth: Int
) -> [UOp] {
  // Build final UOps array with parallelRange wrapper if needed.
  // Note: frame-aware tensor blocks DON'T use parallelRange (no loop).
  var uops: [UOp] = []

  // C uses an explicit sequential tensor loop; Metal uses thread-grid iteration
  // Skip if using shape-aware emission (it has its own loops).
  let needsTensorLoop = (backend == .c) && !useShapeAwareEmission
  if needsTensorLoop, let tensorIndex = block.tensorIndex,
    let shape = block.shape
  {
    let count = shape.reduce(1, *)
    var loopUOp = UOp(op: .beginParallelRange(count, simdIncrement), value: tensorIndex)
    loopUOp.vectorWidth = vectorWidth
    uops.append(loopUOp)
  }

  uops.append(contentsOf: bodyUops)

  // Close the tensor loop wrapper for C backend non shape-aware emission.
  if needsTensorLoop, block.tensorIndex != nil {
    uops.append(UOp(op: .endParallelRange, value: ctx.useVariable(src: nil)))
  }

  return uops
}

/// Inserts cross-block global define/load operations for scalar dependencies.
///
/// Tensor-valued dependencies are handled through tensor memory cells and are intentionally
/// excluded from scratch-global wiring.
///
/// - Parameters:
///   - uops: Final block UOps mutated in place with prepended global operations.
///   - emittedNodes: Nodes emitted in this block.
///   - ctx: Emission context containing value and global-variable mappings.
///   - block: Block currently being emitted.
///   - blocks: Full block list for dependency queries.
///   - g: Graph containing node metadata.
///   - index: Prebuilt plan index shared by all blocks in this emission.
private func wireCrossBlockGlobals(
  uops: inout [UOp], emittedNodes: Set<NodeID>, ctx: IRContext, block: Block,
  blocks: [Block], g: Graph, index: BlockDependencyIndex?
) {
  // Handle cross-block dependencies using scratch buffers (for scalar values only).
  // Tensor-valued outputs/inputs do NOT use scratch buffers.
  let outbound = findNodesWithOutboundDependencies(blocks, g, block: block, index: index)
  for nodeId in outbound {
    if emittedNodes.contains(nodeId) {
      // Skip defineGlobal for tensor-valued outputs - they use memory cells, not scratch buffers
      if let node = g.nodes[nodeId], case .tensor = node.shape {
        continue
      }

      if let lz = ctx.values[nodeId] {
        switch lz {
        case .variable(let a, _):
          let defineGlobalUOp = UOp(op: .defineGlobal(a), value: .global(a))
          uops.insert(defineGlobalUOp, at: 0)
          // Only append if not already in globals to maintain stable ordering
          if !ctx.globals.contains(a) {
            ctx.globals.append(a)
          }
        default:
          break
        }
      }
    }
  }

  let inbound = findNodesAsInboundDependencies(blocks, g, block: block, index: index)
  for nodeId in inbound {
    if let lz = ctx.values[nodeId] {
      switch lz {
      case .variable(let a, _):
        // Skip variables without defineGlobal (tensor-valued nodes use memory cells instead)
        guard ctx.globals.contains(a) else { continue }

        let loadGlobalUOp = UOp(op: .loadGlobal(a), value: .variable(a, nil))
        uops.insert(loadGlobalUOp, at: 0)
      default:
        break
      }
    }
  }
}

/// Emits the full UOp sequence for a block, including analysis, body emission, and wrapping.
///
/// Pipeline steps:
/// 1. Reset frame-aware context.
/// 2. Detect shape transitions and choose emission strategy.
/// 3. Compute outbound tensor cells.
/// 4. Emit block body.
/// 5. Determine SIMD plan and apply final kind.
/// 6. Add tensor-loop wrapper if needed.
/// 7. Wire scalar cross-block globals.
///
/// - Parameters:
///   - ctx: Emission context shared across blocks.
///   - block: Block to emit.
///   - blocks: Full ordered block list for dependency analysis.
///   - g: Graph containing nodes, tensors, and metadata used by emitters.
///   - backend: Target backend (`.metal` by default).
///   - debug: Reserved debug toggle (currently ignored).
///   - index: Plan-wide dependency index; built on demand when `nil`. Callers that emit
///     every block of one plan should build it once and pass it to every call.
/// - Returns: Final UOps, frame order, vector width, and whether emission inserted its own frame loop.
public func emitBlockUOps(
  ctx: IRContext, block: Block, blocks: [Block], g: Graph, backend: Backend = .metal,
  debug: Bool = false, index: BlockDependencyIndex? = nil
) throws -> (uops: [UOp], frameOrder: FrameOrder, vectorWidth: Int, hasOwnFrameLoop: Bool) {
  _ = debug
  resetFrameAwareBlockContext(ctx)

  // Check for scalar blocks with shape transitions (e.g., conv2d in feedback loops).
  // These need nested element loops instead of flat threading.
  let shapeTransitions = detectShapeTransitions(block: block, g: g)
  let hasMultipleShapes = shapeTransitions.count > 1
  let useShapeAwareEmission = hasMultipleShapes

  prepareOutboundTensorCells(
    ctx: ctx, block: block, blocks: blocks, g: g,
    shapeTransitions: shapeTransitions, hasMultipleShapes: hasMultipleShapes, index: index)

  var emittedNodes: Set<NodeID> = []
  let bodyEmission = try emitBlockBodyUOps(
    ctx: ctx, block: block, blocks: blocks, g: g, backend: backend,
    useShapeAwareEmission: useShapeAwareEmission, shapeTransitions: shapeTransitions,
    emittedNodes: &emittedNodes, index: index)
  var bodyUops = bodyEmission.uops

  let vectorPlan = determineVectorPlan(
    bodyUops: bodyUops, block: block, graph: g, backend: backend)
  applyVectorWidth(vectorPlan.vectorWidth, to: &bodyUops)

  var uops = wrapBodyUOpsWithTensorLoopIfNeeded(
    ctx: ctx, bodyUops: bodyUops, block: block, backend: backend,
    useShapeAwareEmission: useShapeAwareEmission,
    simdIncrement: vectorPlan.simdIncrement, vectorWidth: vectorPlan.vectorWidth)

  wireCrossBlockGlobals(
    uops: &uops, emittedNodes: emittedNodes, ctx: ctx, block: block, blocks: blocks, g: g,
    index: index)

  return (
    uops: uops,
    frameOrder: vectorPlan.frameOrder,
    vectorWidth: vectorPlan.vectorWidth,
    hasOwnFrameLoop: bodyEmission.hasOwnFrameLoop
  )
}
