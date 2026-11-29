import Foundation
#if !canImport(Darwin)
// Linux Foundation does not re-export CFAbsoluteTime*/CoreFoundation.
import CoreFoundation
#endif

/// Result of the compilation pipeline containing all intermediate steps
public struct CompilationResult {
  /// Original graph
  public let graph: Graph

  /// Topologically sorted node IDs
  public let sortedNodes: [NodeID]

  /// Set of nodes that must execute sequentially (not SIMD-parallelizable)
  public let sequentialNodes: Set<NodeID>

  /// Blocks before sorting by dependencies
  public let blocks: [Block]

  /// Block indices sorted by execution order
  public let sortedBlockIndices: [Int]

  /// Blocks sorted by execution order
  public let sortedBlocks: [Block]

  /// IR context with values and constants
  public let context: IRContext

  /// UOp blocks generated from the sorted blocks
  public let uopBlocks: [BlockUOps]

  /// Final compiled kernels
  public let kernels: [CompiledKernel]

  /// Backend used for compilation
  public let backend: Backend

  /// Total memory slots needed after vector remapping
  public let totalMemorySlots: Int

  public let cellAllocations: CellAllocations
  /// Logical cell ID containing runtime voice index for MC execution.
  ///
  /// This is the graph-level ID. The physical slot used by generated code is derived through
  /// `cellAllocations.cellMappings` during compilation.
  public let voiceCellId: Int?
}

/// Backend type for compilation
public enum Backend {
  case c
  case metal
}

/// GEMM codegen strategy for Metal matmul kernels.
///
/// - none: Skip GEMMPass entirely. Naive scalar matmul.
/// - registerTiled: One SIMD group per 8×8 output tile. Register-level reuse only.
/// - threadgroupStaged: One threadgroup owns a block of output tiles, cooperatively
///   stages A/B strips into threadgroup memory, barriers, computes. Falls back to
///   registerTiled for shapes that don't meet the staged eligibility (M/N % 16, K % 8).
public enum GEMMStrategy: Equatable, Sendable {
  case none
  case registerTiled
  case threadgroupStaged
}

/// Main compilation pipeline that converts a Graph into compiled kernels
public struct CompilationPipeline {

  /// Options for the compilation pipeline
  public struct Options {
    public let frameCount: Int
    public let debug: Bool
    public let printBlockStructure: Bool
    public let forceScalar: Bool
    /// Number of MC voices that will run the same compiled kernel.
    public let voiceCount: Int
    /// Optional logical graph cell that stores runtime voice index.
    ///
    /// If omitted while `voiceCount > 1`, compilation allocates a dedicated cell.
    public let voiceCellId: Int?
    public let enableBufferReuse: Bool
    public let gemmStrategy: GEMMStrategy
    /// Drop pure scalar nodes that no output or side effect can reach.
    /// `DGEN_NO_DCE=1` disables it for A/B measurement.
    public let eliminateDeadCode: Bool
    /// Give axis reduces their own blocks (`determineTensorBlocks`); applied on Metal only, where
    /// it was measured. DGEN_NO_SPLIT_AXIS_REDUCE=1 restores the fused form.
    public let splitAxisReduces: Bool

    public init(
      frameCount: Int = 128,
      debug: Bool = false,
      printBlockStructure: Bool = false,
      forceScalar: Bool = false,
      voiceCount: Int = 1,
      voiceCellId: Int? = nil,
      enableBufferReuse: Bool = false,
      gemmStrategy: GEMMStrategy = .registerTiled,
      eliminateDeadCode: Bool = ProcessInfo.processInfo.environment["DGEN_NO_DCE"] != "1",
      splitAxisReduces: Bool = ProcessInfo.processInfo.environment["DGEN_NO_SPLIT_AXIS_REDUCE"] != "1"
    ) {
      self.frameCount = frameCount
      self.debug = debug
      self.printBlockStructure = printBlockStructure
      self.forceScalar = forceScalar
      self.voiceCount = voiceCount
      self.voiceCellId = voiceCellId
      self.enableBufferReuse = enableBufferReuse
      self.gemmStrategy = gemmStrategy
      self.eliminateDeadCode = eliminateDeadCode
      self.splitAxisReduces = splitAxisReduces
    }
  }

  /// Aggregates per-pass timing so compile flow can stay linear and readable.
  private struct PipelineTimings {
    let startedAt: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()
    var entries: [(label: String, elapsedMs: Double)] = []

    /// Runs a pass, records elapsed milliseconds, and returns the pass result.
    mutating func measure<T>(_ label: String, _ pass: () throws -> T) rethrows -> T {
      let passStart = CFAbsoluteTimeGetCurrent()
      let result = try pass()
      let elapsedMs = (CFAbsoluteTimeGetCurrent() - passStart) * 1000
      entries.append((label: label, elapsedMs: elapsedMs))
      return result
    }

    /// Prints the heaviest pass timings when debug mode is enabled.
    func printSummaryIfNeeded(enabled: Bool, nodeCount: Int) {
      guard enabled else { return }
      let totalMs = (CFAbsoluteTimeGetCurrent() - startedAt) * 1000
      print(
        "⏱️ [DGen Pipeline] Total: \(String(format: "%.1f", totalMs))ms | nodes: \(nodeCount)"
      )
      let sorted = entries.sorted { $0.elapsedMs > $1.elapsedMs }
      for (label, ms) in sorted.prefix(10) {
        let pct = totalMs > 0 ? (ms / totalMs) * 100 : 0
        print(
          "   \(String(format: "%6.1f", ms))ms (\(String(format: "%4.1f", pct))%) - \(label)")
      }
    }
  }

  /// Output of graph analysis passes that feed block partitioning.
  private struct GraphPreparationResult {
    let feedbackClusters: [[NodeID]]
    let scalarNodeSet: Set<NodeID>
    let sortedNodes: [NodeID]
  }

  /// Temporality analysis artifacts used by later block/layout passes.
  private struct BlockTemporalityResult {
    let frameBasedNodes: Set<NodeID>
    let hopBasedNodes: [NodeID: (Int, NodeID)]
  }

  /// Compile a graph with the specified backend and options
  public static func compile(
    graph: Graph,
    backend: Backend,
    options: Options = Options(),
    name: String = "kernel"
  ) throws -> CompilationResult {
    validateFrameCount(options, graph: graph)
    try GraphPrepPasses.validateMutableTensorUses(graph: graph)
    try rejectUnsupportedBackendOps(graph: graph, backend: backend)
    let modulationChanges = backend == .c ? ModulationGateLoweringPass.run(graph: graph) : .init()
    defer { modulationChanges.restore(graph: graph) }
    var timings = PipelineTimings()
    // Before DCE and feedback analysis: folding removes false feedback edges
    // (e.g. `x * 0` from literal-algorithm selectors) and DCE drops what dies.
    let algebraicChanges =
      backend == .c && GraphPrepPasses.algebraicFoldingEnabled
      ? timings.measure("foldAlgebraicIdentities") {
        GraphPrepPasses.foldAlgebraicIdentities(graph)
      } : .init()
    defer { algebraicChanges.restore(graph: graph) }
    var prunedNodes: [NodeID: Node] = [:]
    if options.eliminateDeadCode {
      prunedNodes = timings.measure("deadCodeElimination") {
        DeadCodeEliminationPass.run(
          graph: graph, removeTableReads: backend == .c && GraphPrepPasses.algebraicFoldingEnabled)
      }
      if options.debug, !prunedNodes.isEmpty {
        print("[dce] pruned \(prunedNodes.count) unreachable nodes for this compile")
      }
    }
    // The graph is shared with the lazy front end and may be compiled again
    // after more nodes are added, so pruning is scoped to this compile.
    defer {
      for (id, node) in prunedNodes where graph.nodes[id] == nil {
        graph.nodes[id] = node
      }
    }

    // After DCE so dead latches do not open regions; before feedback and
    // sequential analysis, which must see the event clocks it adds.
    let eventPromotion =
      backend == .c && EventRatePromotionPass.isEnabled
      ? timings.measure("eventRatePromotion") {
        EventRatePromotionPass.run(graph: graph, debug: options.debug)
      } : .init()
    defer { eventPromotion.restore(graph: graph) }

    var gatePlan = ExecutionGatePass.Plan()
    defer { gatePlan.restoreDependencies(graph: graph) }

    let prep = try runGraphPreparationPasses(
      graph: graph, backend: backend, options: options, timings: &timings, gatePlan: &gatePlan)
    let finalScalarSet = timings.measure("seqScalarPropagate") {
      GraphPrepPasses.propagateSeqScalarInputs(
        graph: graph, initialScalarSet: prep.scalarNodeSet)
    }

    let context = IRContext(g: graph)
    // Node-level temporality only depends on the graph, so it is computed
    // before block formation: hop classification lets block formation peel
    // hop-rate tensor math out of sequential scalar blocks (see
    // peelHopTensorRuns) instead of discovering the classification only
    // after blocks are frozen.
    var nodeTemporality = try timings.measure("inferTemporality") {
      try TemporalityPass.inferTemporality(graph: graph, sortedNodes: prep.sortedNodes)
    }
    let sortedNodes: [NodeID]
    if backend == .c {
      sortedNodes = EventRatePromotionPass.clusterEventNodes(
        sorted: prep.sortedNodes, graph: graph, hopBasedNodes: nodeTemporality.hopBasedNodes,
        feedbackClusters: prep.feedbackClusters)
    } else if backend == .metal, graph.lastForwardNodeId != nil {
      sortedNodes = timings.measure("clusterMetalGrad") {
        clusterMetalGradientNodes(
          sorted: prep.sortedNodes,
          graph: graph,
          scalarNodeSet: finalScalarSet,
          frameBasedNodes: nodeTemporality.frameBasedNodes,
          hopBasedNodes: nodeTemporality.hopBasedNodes)
      }
    } else {
      sortedNodes = prep.sortedNodes
    }
    // The hop-tensor peel targets Metal's dispatch model (per-frame threads +
    // block-level hop guard). The C renderer's SIMD lowering cannot consume the
    // peeled parallel blocks (undeclared simd temps), so C keeps the pre-peel
    // layout.
    let peelHopNodes = backend == .metal ? nodeTemporality.hopBasedNodes : [:]
    // Frame-invariant math is emitted once per process call in leading static
    // blocks instead of being recomputed inside a frame loop.
    let hoisted: [NodeID] =
      (backend == .c && StaticHoistPass.isEnabled)
      ? timings.measure("staticHoist") {
        StaticHoistPass.hoistableNodes(
          graph: graph, sortedNodes: sortedNodes,
          frameBasedNodes: nodeTemporality.frameBasedNodes,
          hopBasedNodes: nodeTemporality.hopBasedNodes)
      } : []
    let hoistedSet = Set(hoisted)
    let loopNodes = hoistedSet.isEmpty
      ? sortedNodes : sortedNodes.filter { !hoistedSet.contains($0) }
    var finalBlocks = buildInitialBlocks(
      graph: graph, sortedNodes: loopNodes, scalarNodeSet: finalScalarSet, context: context,
      hopBasedNodes: peelHopNodes, splitAxisReduces: options.splitAxisReduces && backend == .metal,
      timings: &timings)
    // Broadcasts rematerialized outside a BPTT reverse loop (block formation)
    // are new nodes: give each its source's temporality, or tensor memory
    // planning would treat a per-frame clone as static (one shared cell).
    if !graph.bpttRematClones.isEmpty {
      var frame = nodeTemporality.frameBasedNodes
      var hop = nodeTemporality.hopBasedNodes
      for (clone, src) in graph.bpttRematClones {
        if frame.contains(src) { frame.insert(clone) }
        if let rate = hop[src] { hop[clone] = rate }
      }
      nodeTemporality = TemporalityResult(frameBasedNodes: frame, hopBasedNodes: hop)
    }
    finalBlocks = try gatePlan.split(blocks: finalBlocks, graph: graph)
    if backend == .c {
      finalBlocks = isolateDelayLines(finalBlocks, graph: graph)
    }
    if backend == .c && ScalarBlockCoalescingPass.isEnabled {
      let before = finalBlocks.count
      finalBlocks = timings.measure("coalesceScalarBlocks") {
        ScalarBlockCoalescingPass.run(
          blocks: finalBlocks, graph: graph, hopBasedNodes: nodeTemporality.hopBasedNodes)
      }
      if options.debug, finalBlocks.count != before {
        print("[coalesce] \(before) blocks -> \(finalBlocks.count)")
      }
    }
    if !hoisted.isEmpty {
      var staticBlock = Block(frameOrder: .parallel)
      staticBlock.nodes = hoisted
      // Hoisted tensors still need ordinary shape/reduction boundaries and
      // their own element iterators. Keep these blocks outside frame loops.
      let staticBlocks = determineTensorBlocks(
        [staticBlock], graph, context, splitAxisReduces: options.splitAxisReduces && backend == .metal)
      finalBlocks.insert(contentsOf: staticBlocks, at: 0)
      if options.debug {
        print("[static-hoist] hoisted \(hoisted.count) frame-invariant nodes")
      }
    }

    if backend == .metal {
      promoteFrameIndependentSumBlocks(&finalBlocks, graph: graph)
      promoteParallelBufferViewWriteBlocks(&finalBlocks, graph: graph)
    }

    var temporalityResult = assignTemporality(
      nodeTemporality,
      blocks: &finalBlocks,
      context: context,
      timings: &timings
    )
    // A block that mixes hop-rate and frame-rate nodes emits one hop guard over
    // both, freezing the frame-rate half between hops. Split before tensor
    // memory materialization so the boundary value gets its own storage.
    if TemporalityPass.splitMixedRateBlocks(
      blocks: &finalBlocks,
      context: context,
      frameBasedNodes: temporalityResult.frameBasedNodes,
      hopBasedNodes: temporalityResult.hopBasedNodes)
    {
      temporalityResult = assignTemporality(
        nodeTemporality,
        blocks: &finalBlocks,
        context: context,
        timings: &timings
      )
    }
    applyBackendBlockSafetySplitsIfNeeded(
      graph: graph,
      backend: backend,
      blocks: &finalBlocks
    )
    var localLatches = EventRatePromotionPass.Changes()
    defer { localLatches.restore(graph: graph) }
    if backend == .c {
      let copies = EventRatePromotionPass.localizeEventLatches(
        blocks: &finalBlocks, graph: graph, changes: &localLatches)
      if !copies.isEmpty {
        temporalityResult = BlockTemporalityResult(
          frameBasedNodes: temporalityResult.frameBasedNodes.union(copies),
          hopBasedNodes: temporalityResult.hopBasedNodes)
      }
    }
    materializeTensorMemory(
      graph: graph,
      blocks: finalBlocks,
      temporality: temporalityResult,
      feedbackClusters: prep.feedbackClusters,
      context: context,
      backend: backend,
      frameCount: options.frameCount,
      timings: &timings
    )

    let finalBlockIndices = Array(0..<finalBlocks.count)
    if options.printBlockStructure {
      printBlockStructure(blocks: finalBlocks, sortedIndices: finalBlockIndices)
    }

    var uopBlocks = try emitBlocksToUOpBlocks(
      graph: graph, blocks: finalBlocks, context: context, backend: backend, options: options,
      timings: &timings)
    uopBlocks.removeAll { $0.ops.isEmpty }

    if options.debug {
      printUOpBlocks(uopBlocks, blocks: finalBlocks)
    }

    let voiceState = VoiceStateCompilation.buildPlan(graph: graph, options: options)
    var cellAllocations = timings.measure("remapMemorySlots") {
      remapVectorMemorySlots(
        &uopBlocks,
        cellSizes: graph.cellAllocationSizes,
        voiceCellId: voiceState.voiceCellIdForMemoryRemap,
        graph: graph,
        enableBufferReuse: options.enableBufferReuse)
    }
    if ProcessInfo.processInfo.environment["DGEN_DEBUG_CELLS"] != nil {
      let top = graph.cellAllocationSizes.sorted { $0.value > $1.value }.prefix(12)
      print("[cells] total slots \(cellAllocations.totalMemorySlots), \(graph.cellAllocationSizes.count) cells, sum \(graph.cellAllocationSizes.values.reduce(0, +))")
      var owner: [CellID: String] = [:]
      for (nid, tid) in graph.nodeToTensor {
        if let t = graph.tensors[tid], let n = graph.nodes[nid] { owner[t.cellId] = "\(n.op)".prefix(40) + " \(t.shape)" }
      }
      for (c, sz) in top {
        let fa = graph.frameAwareCells[c].map { " frameAware(\($0.tensorSize)x\($0.frameCount))" } ?? ""
        print("[cells]   \(c): \(sz)\(fa) \(owner[c] ?? "?") phys->\(cellAllocations.cellMappings[c] ?? -1)")
      }
    }
    // Collect precomputed tensor data (e.g. FFT twiddle factors, Hann window) for injection
    cellAllocations.tensorInitData = collectTensorInitData(
      graph: graph, cellAllocations: cellAllocations)

    let renderer = createRenderer(for: backend)
    VoiceStateCompilation.configureRenderer(
      renderer, plan: voiceState, cellAllocations: cellAllocations)

    let kernels = try timings.measure("lowerUOpBlocks") {
      try lowerUOpBlocks(
        &uopBlocks,
        renderer: renderer,
        ctx: context,
        frameCount: options.frameCount,
        graph: graph,
        totalMemorySlots: cellAllocations.totalMemorySlots,
        name: name
      )
    }

    timings.printSummaryIfNeeded(enabled: options.debug, nodeCount: graph.nodes.count)

    return CompilationResult(
      graph: graph,
      sortedNodes: sortedNodes,
      sequentialNodes: finalScalarSet,
      blocks: finalBlocks,
      sortedBlockIndices: finalBlockIndices,
      sortedBlocks: finalBlocks,
      context: context,
      uopBlocks: uopBlocks,
      kernels: kernels,
      backend: backend,
      totalMemorySlots: cellAllocations.totalMemorySlots,
      cellAllocations: cellAllocations,
      voiceCellId: voiceState.logicalVoiceCellId,
    )
  }

  /// Enforces frame-count bounds before any mutating compile pass runs.
  private static func validateFrameCount(_ options: Options, graph: Graph) {
    precondition(
      options.frameCount <= graph.maxFrameCount,
      "frameCount (\(options.frameCount)) exceeds graph.maxFrameCount (\(graph.maxFrameCount)). "
        + "Set graph.maxFrameCount to at least \(options.frameCount) before compilation."
    )
  }

  /// Reject ops that require a specific backend. Currently: acceleratedFFT/IFFT
  /// lower to the host FFT callbacks in `DGenHostServicesV1` and are C-only —
  /// using them on Metal is a compile-time error directing the user to
  /// tensorFFT instead.
  private static func rejectUnsupportedBackendOps(graph: Graph, backend: Backend) throws {
    if !graph.eventClockNodes.isEmpty, graph.hasComputedGradients {
      throw DGenError.compilationFailed("event-hold does not yet support automatic differentiation")
    }
    guard backend == .metal else { return }
    if !graph.eventClockNodes.isEmpty {
      throw DGenError.compilationFailed("event-hold currently requires the C backend")
    }
    if !graph.executionGates.isEmpty {
      throw DGenError.compilationFailed("block-gate currently requires the C backend")
    }
    for nodeId in graph.nodes.keys.sorted() {
      guard let node = graph.nodes[nodeId] else { continue }
      switch node.op {
      case .acceleratedFFT, .acceleratedIFFT:
        throw DGenError.compilationFailed(
          "acceleratedFFT/acceleratedIFFT are dispatched through the host FFT "
            + "services (DGenHostServicesV1) and are only supported on the C "
            + "backend. Use tensorFFT/tensorIFFT for Metal.")
      case .partitionedSpectralConvolve:
        throw DGenError.compilationFailed(
          "partitionedSpectralConvolve depends on acceleratedFFT-style hop-rate "
            + "scheduling and is only supported on the C backend.")
      default:
        break
      }
    }
  }

  /// Runs graph-level analysis passes that prepare sorting and scalar execution decisions.
  private static func runGraphPreparationPasses(
    graph: Graph, backend: Backend, options: Options, timings: inout PipelineTimings,
    gatePlan: inout ExecutionGatePass.Plan
  ) throws -> GraphPreparationResult {
    var feedbackClusters = timings.measure("findFeedbackLoops") {
      findFeedbackLoops(graph)
    }

    timings.measure("combineHistoryOps") {
      GraphPrepPasses.combineHistoryOpsNotInFeedback(
        graph, feedbackClusters: feedbackClusters, options: options)
    }

    timings.measure("foldConstants") {
      GraphPrepPasses.foldConstants(graph, options: options)
    }

    gatePlan = try ExecutionGatePass.prepare(graph: graph, backend: backend)
    if !gatePlan.sampleConditions.isEmpty {
      // A sample-gate's condition now orders ahead of its body. When it reads
      // the body's state it closes a loop through that state, and has to run
      // in the same sample loop: find the clusters again with these edges.
      feedbackClusters = timings.measure("findFeedbackLoops (sample-gate)") { findFeedbackLoops(graph) }
    }

    var scalarNodeSet = timings.measure("findSequentialNodes") {
      options.forceScalar
        ? Set(graph.nodes.keys)
        : findSequentialNodes(graph, feedbackClusters: feedbackClusters, backend: backend)
    }

    if backend == .metal && options.gemmStrategy != .none {
      timings.measure("gemmPass") {
        GraphPrepPasses.gemmPass(
          graph: graph, strategy: options.gemmStrategy,
          excluding: Set(feedbackClusters.joined()))
      }
      // GEMM rewrites reuse node ids (a sumAxis becomes a gemm, a
      // tensorAccumulate becomes chunk partials). The sequential set was
      // computed before them; a GEMM left in it is fused into a scalar block
      // that cannot emit it.
      scalarNodeSet = scalarNodeSet.filter { id in
        guard let op = graph.nodes[id]?.op else { return false }
        if case .chunkPartialsReduceToCell = op { return false }
        return !op.isSelfDispatchedGemm
      }
    }

    let sortedNodes = timings.measure("topologicalSort") {
      topologicalSort(
        graph, feedbackClusters: feedbackClusters, scalarNodeSet: scalarNodeSet,
        debug: false)
    }

    try timings.measure("shapeInference") {
      try ShapeInferencePass.inferNodeShapes(graph: graph, sortedNodes: sortedNodes)
    }

    // Run after shape inference so conv2d's input tensors have known shapes.
    timings.measure("conv2dPass") {
      GraphPrepPasses.conv2dPass(graph: graph)
    }

    timings.measure("allocateTensorOutputs") {
      TensorOutputBindingPass.bindTensorOutputsAndReserveLazyCells(
        graph: graph, sortedNodes: sortedNodes)
    }

    return GraphPreparationResult(
      feedbackClusters: feedbackClusters,
      scalarNodeSet: scalarNodeSet,
      sortedNodes: sortedNodes)
  }

  /// Moves each scalar `historyReadWrite` (delay1) out of a parallel block.
  ///
  /// C renders delay1 frame-serially and never vectorizes a block holding one
  /// (see containsSIMDBlockers), so a single delay1 inside a large parallel
  /// block scalarizes all of it. Each run of them becomes its own sequential
  /// block, in place, so the surrounding math keeps its SIMD loop; coalescing
  /// then folds small pieces into neighbouring sequential runs. Runs after the
  /// execution-gate split: every piece keeps its block's demand.
  private static func isolateDelayLines(_ blocks: [Block], graph: Graph) -> [Block] {
    func isDelay(_ id: NodeID) -> Bool {
      guard let node = graph.nodes[id], case .historyReadWrite = node.op else { return false }
      if case .tensor = node.shape { return false }
      return true
    }
    var result: [Block] = []
    for block in blocks {
      guard block.frameOrder == .parallel, block.shape == nil, block.tensorIndex == nil,
        block.sequentialFrameGroup == nil, block.nodes.contains(where: isDelay),
        block.nodes.contains(where: { !isDelay($0) })
      else {
        result.append(block)
        continue
      }
      var part = block
      part.nodes = []
      for id in block.nodes {
        let order: FrameOrder = isDelay(id) ? .sequential : .parallel
        if !part.nodes.isEmpty, part.frameOrder != order {
          result.append(part)
          part.nodes = []
        }
        part.frameOrder = order
        part.nodes.append(id)
      }
      result.append(part)
    }
    return result
  }

  /// Builds executable blocks before temporality-aware rewrites.
  private static func clusterMetalGradientNodes(
    sorted: [NodeID],
    graph: Graph,
    scalarNodeSet: Set<NodeID>,
    frameBasedNodes: Set<NodeID>,
    hopBasedNodes: [NodeID: (Int, NodeID)]
  ) -> [NodeID] {
    guard let lastForwardId = graph.lastForwardNodeId else { return sorted }
    var splitIdx = sorted.count
    while splitIdx > 0 && sorted[splitIdx - 1] > lastForwardId {
      splitIdx -= 1
    }
    let suffixCount = sorted.count - splitIdx
    guard suffixCount > 1 else { return sorted }

    let prefix = Array(sorted[0..<splitIdx])
    let suffix = Array(sorted[splitIdx..<sorted.count])
    let suffixSet = Set(suffix)

    enum Bucket: Equatable {
      case staticScalar
      case frameScalar
      case frameTensor(Shape)
      case other
    }

    func isSideEffecting(_ id: NodeID) -> Bool {
      guard let node = graph.nodes[id] else { return false }
      switch node.op {
      case .historyRead, .historyWrite, .historyReadWrite,
        .memoryRead, .memoryWrite, .memoryAccumulate, .tensorAccumulate,
        .seq, .output:
        return true
      default:
        return false
      }
    }

    func isPureScalarMathOp(_ op: LazyOp) -> Bool {
      switch op {
      case .sum, .constant,
        .add, .sub, .div, .mul, .neg, .detach,
        .abs, .sign, .sin, .cos, .tan, .atan, .tanh, .exp, .log, .log10, .sqrt,
        .atan2, .gt, .gte, .lte, .lt, .eq, .gswitch, .mix, .pow,
        .floor, .ceil, .round, .mod, .min, .max, .and, .or, .xor:
        return true
      default:
        return false
      }
    }

    func classify(_ id: NodeID) -> Bucket {
      guard let node = graph.nodes[id] else { return .other }
      if hopBasedNodes[id] != nil { return .other }
      if isSideEffecting(id) { return .other }
      if node.op.isSelfDispatchedGemm || node.op.emitsInternalIteration { return .other }
      if case .conv2d = node.op { return .other }
      if case .gemmSmall = node.op { return .other }
      if isReductionOp(node.op) {
        if case .sum = node.op, frameBasedNodes.contains(id) {
          return .frameScalar
        }
        return .other
      }
      if !frameBasedNodes.contains(id) {
        if case .tensor = node.shape { return .other }
        return isPureScalarMathOp(node.op) ? .staticScalar : .other
      }
      if case .tensor(let shape) = node.shape {
        return .frameTensor(shape)
      }
      return isPureScalarMathOp(node.op) ? .frameScalar : .other
    }

    var buckets: [NodeID: Bucket] = [:]
    buckets.reserveCapacity(suffixCount)
    var posInSuffix: [NodeID: Int] = [:]
    posInSuffix.reserveCapacity(suffixCount)
    for (idx, id) in suffix.enumerated() {
      buckets[id] = classify(id)
      posInSuffix[id] = idx
    }

    var historyReads: [CellID: [NodeID]] = [:]
    for id in suffix {
      if case .historyRead(let cell)? = graph.nodes[id]?.op {
        historyReads[cell, default: []].append(id)
      }
    }
    var indegree: [NodeID: Int] = [:]
    var consumers: [NodeID: [NodeID]] = [:]
    indegree.reserveCapacity(suffixCount)
    consumers.reserveCapacity(suffixCount)

    var prevOther: NodeID? = nil
    for id in suffix {
      guard let node = graph.nodes[id] else {
        indegree[id] = 0
        continue
      }
      var deps = Set<NodeID>()
      for d in node.allDependencies where suffixSet.contains(d) && d != id {
        deps.insert(d)
      }
      if case .historyWrite(let cell) = node.op, let reads = historyReads[cell] {
        for r in reads where r != id { deps.insert(r) }
      }
      if isSideEffecting(id) {
        if let prev = prevOther { deps.insert(prev) }
        prevOther = id
      }
      indegree[id] = deps.count
      for d in deps {
        consumers[d, default: []].append(id)
      }
    }

    var readyStatic: [NodeID] = []
    var readyFrameScalar: [NodeID] = []
    var readyTensors: [Shape: [NodeID]] = [:]
    var readyTensorShapes: [Shape] = []
    var readyOther: [NodeID] = []

    func enqueue(_ id: NodeID) {
      let p = posInSuffix[id]!
      func insertSorted(_ arr: inout [NodeID]) {
        let idx = arr.firstIndex { posInSuffix[$0]! > p } ?? arr.count
        arr.insert(id, at: idx)
      }
      switch buckets[id]! {
      case .staticScalar: insertSorted(&readyStatic)
      case .frameScalar: insertSorted(&readyFrameScalar)
      case .frameTensor(let shape):
        if readyTensors[shape] == nil {
          readyTensors[shape] = []
          readyTensorShapes.append(shape)
        }
        insertSorted(&readyTensors[shape]!)
      case .other: insertSorted(&readyOther)
      }
    }

    for id in suffix where indegree[id] == 0 {
      enqueue(id)
    }

    var result: [NodeID] = []
    result.reserveCapacity(sorted.count)
    result.append(contentsOf: prefix)

    var currentTensorShape: Shape? = nil
    var tensorBurstCount = 0
    let maxTensorBurst = 32

    func popNext() -> NodeID? {
      if !readyStatic.isEmpty {
        currentTensorShape = nil
        tensorBurstCount = 0
        return readyStatic.removeFirst()
      }
      if let shape = currentTensorShape, tensorBurstCount < maxTensorBurst,
         var list = readyTensors[shape], !list.isEmpty {
        let id = list.removeFirst()
        readyTensors[shape] = list
        tensorBurstCount += 1
        return id
      }
      if !readyFrameScalar.isEmpty {
        currentTensorShape = nil
        tensorBurstCount = 0
        return readyFrameScalar.removeFirst()
      }
      if !readyOther.isEmpty {
        let otherPos = posInSuffix[readyOther[0]]!
        let minTensorPos = readyTensorShapes.compactMap {
          readyTensors[$0]?.first.map { posInSuffix[$0]! }
        }.min()
        if minTensorPos == nil || otherPos < minTensorPos! {
          currentTensorShape = nil
          tensorBurstCount = 0
          return readyOther.removeFirst()
        }
      }
      var bestShape: Shape? = nil
      var bestPos = Int.max
      for shape in readyTensorShapes {
        if let first = readyTensors[shape]?.first {
          let p = posInSuffix[first]!
          if p < bestPos {
            bestPos = p
            bestShape = shape
          }
        }
      }
      if let shape = bestShape {
        currentTensorShape = shape
        tensorBurstCount = 1
        return readyTensors[shape]!.removeFirst()
      }
      if !readyOther.isEmpty {
        currentTensorShape = nil
        tensorBurstCount = 0
        return readyOther.removeFirst()
      }
      return nil
    }

    while let id = popNext() {
      result.append(id)
      if let list = consumers[id] {
        for c in list {
          indegree[c]! -= 1
          if indegree[c] == 0 {
            enqueue(c)
          }
        }
      }
    }

    if result.count < sorted.count {
      let placed = Set(result)
      for id in suffix where !placed.contains(id) {
        result.append(id)
      }
    }
    return result
  }

  private static func buildInitialBlocks(
    graph: Graph, sortedNodes: [NodeID], scalarNodeSet: Set<NodeID>, context: IRContext,
    hopBasedNodes: [NodeID: (Int, NodeID)], splitAxisReduces: Bool,
    timings: inout PipelineTimings
  ) -> [Block] {
    let blocks = timings.measure("determineBlocks") {
      partitionIntoBlocks(
        sorted: sortedNodes,
        scalar: scalarNodeSet,
        g: graph,
        debug: false
      )
    }

    let fusedBlocks = timings.measure("fuseBlocks1") {
      fuseBlocks(blocks)
    }

    let separatedBlocks = timings.measure("tensorBlocks") {
      determineTensorBlocks(
        fusedBlocks, graph, context, hopBasedNodes: hopBasedNodes, splitAxisReduces: splitAxisReduces)
    }

    var finalBlocks = separatedBlocks.compactMap { $0 }
    if graphContainsIsolatedPasses(graph) {
      finalBlocks = isolateSpectralPasses(finalBlocks, graph)
    }
    forceSequentialHopHistoryBlocks(&finalBlocks, graph: graph)
    finalBlocks = consolidateTensorBPTTBackwardBlocks(g: graph, blocks: finalBlocks, ctx: context)
    finalBlocks = consolidateScalarBPTTBackwardBlocks(g: graph, blocks: finalBlocks, ctx: context)
    return finalBlocks
  }

  /// A hop-gated tensor history feedback (read → update → write-back) carries a
  /// cross-hop dependency: hop N reads the state hop N-1 wrote. Block fusion can
  /// merge the parallel hop buffer-window read into the same block, flipping the
  /// block's `frameOrder` to `.parallel`. On Metal that dispatches frameCount*scale
  /// threads, so every hop reads stale state and the feedback never accumulates.
  /// Force such blocks back to sequential — the `perFrameScaled` path then emits a
  /// single-threaded loop over (frame, element), matching the (correct) per-sample
  /// tensor-history kernel with an added hop gate.
  private static func forceSequentialHopHistoryBlocks(_ blocks: inout [Block], graph: Graph) {
    for i in blocks.indices where blocks[i].frameOrder == .parallel {
      let hasHopHistory = blocks[i].nodes.contains { nodeId in
        guard let node = graph.nodes[nodeId], graph.nodeHopRate[nodeId] != nil else { return false }
        switch node.op {
        case .historyRead(let c), .historyWrite(let c), .historyReadWrite(let c):
          return graph.cellToTensor[c] != nil
        default:
          return false
        }
      }
      if hasHopHistory {
        blocks[i].frameOrder = .sequential
      }
    }
  }

  /// Checks whether the graph needs isolated-pass handling.
  ///
  /// This includes:
  /// - FFT/spectral kernels that must not share scratch or dispatch shape
  /// - scalar grad-write passes that must not inherit tensor thread scaling
  private static func graphContainsIsolatedPasses(_ graph: Graph) -> Bool {
    graph.nodes.values.contains { node in
      switch node.op {
      case .spectralLossFFT, .spectralLossFFTGradInline, .spectralLossFFTGradSpec,
        .spectralLossFFTGradIFFT, .spectralLossFFTGradRead, .spectralLossFFTGradRead2,
        .spectralLossFFTBatched, .spectralLossFFTBatchedReduce,
        .spectralLossFFTBatchedGradSpec, .spectralLossFFTBatchedGradIFFT,
        .spectralLossFFTBatchedGradRead, .spectralLossFFTBatchedGradRead2,
        .sampleGradWrite, .selectRowGradWrite, .peekGradWrite,
        .temporalGradStore:
        return true
      default:
        return false
      }
    }
  }

  /// Assigns block temporality metadata from a precomputed node-temporality result.
  private static func assignTemporality(
    _ temporalityResult: TemporalityResult, blocks: inout [Block], context: IRContext,
    timings: inout PipelineTimings
  ) -> BlockTemporalityResult {
    timings.measure("assignTemporality") {
      TemporalityPass.assignBlockTemporality(
        blocks: &blocks,
        frameBasedNodes: temporalityResult.frameBasedNodes,
        hopBasedNodes: temporalityResult.hopBasedNodes
      )
      context.hopBasedNodes = temporalityResult.hopBasedNodes
    }
    if ProcessInfo.processInfo.environment["DGEN_DEBUG_TEMPORALITY"] != nil {
      for (bi, block) in blocks.enumerated() {
        let kinds = block.nodes.compactMap { nid in context.g.nodes[nid].map { n in "\(nid):\(n.op)" } }
        let frame = block.nodes.filter { temporalityResult.frameBasedNodes.contains($0) }
        FileHandle.standardError.write(
          "[temporality] block \(bi) \(block.temporality) frameNodes=\(frame) ops=\(kinds)\n"
            .data(using: .utf8)!)
      }
    }
    return BlockTemporalityResult(
      frameBasedNodes: temporalityResult.frameBasedNodes,
      hopBasedNodes: temporalityResult.hopBasedNodes
    )
  }

  /// Applies backend-specific block splits that require hard kernel boundaries.
  private static func applyBackendBlockSafetySplitsIfNeeded(
    graph: Graph, backend: Backend, blocks: inout [Block]
  ) {
    blocks = BackendBlockSafetySplitPass.applyIfNeeded(
      graph: graph, blocks: blocks, backend: backend)
  }

  /// Materializes lazy tensor cells after temporality and backend block layout are finalized.
  private static func materializeTensorMemory(
    graph: Graph,
    blocks: [Block],
    temporality: BlockTemporalityResult,
    feedbackClusters: [[NodeID]],
    context: IRContext,
    backend: Backend,
    frameCount: Int,
    timings: inout PipelineTimings
  ) {
    timings.measure("allocateTensorMemory") {
      let feedbackClusterNodes = Set(feedbackClusters.flatMap { $0 })
      TensorMemoryMaterializationPass.allocateTensorMemory(
        graph: graph,
        blocks: blocks,
        frameBasedNodes: temporality.frameBasedNodes,
        hopBasedNodes: temporality.hopBasedNodes,
        feedbackClusterNodes: feedbackClusterNodes,
        backend: backend,
        frameCount: frameCount
      )
      for cellId in graph.frameAwareCells.keys.sorted() {
        context.frameAwareTensorCells.insert(cellId)
      }
    }
    timings.measure("sumOfMulFusion") {
      SumOfMulFusionPass.run(graph: graph, ctx: context, backend: backend)
    }
  }

  /// Emits UOp blocks and applies backend-specific post-processing on emitted ops.
  private static func emitBlocksToUOpBlocks(
    graph: Graph, blocks: [Block], context: IRContext, backend: Backend, options: Options,
    timings: inout PipelineTimings
  ) throws -> [BlockUOps] {
    var uopBlocks = [BlockUOps]()

    if ProcessInfo.processInfo.environment["DGEN_DEBUG_BLOCKS"] != nil {
      for (i, block) in blocks.enumerated() {
        let showDeps = ProcessInfo.processInfo.environment["DGEN_DEBUG_BLOCK_DEPS"] != nil
        let ops = block.nodes.map { id -> String in
          let base = "\(id):\(graph.nodes[id].map { String(describing: $0.op) } ?? "?")"
          guard showDeps, let n = graph.nodes[id] else { return base }
          return base + "<-\(n.allDependencies)"
        }
        print(
          "[Blocks] #\(i) frameOrder=\(block.frameOrder) shape=\(block.shape.map(String.init(describing:)) ?? "nil") tensorIndex=\(block.tensorIndex != nil) temporality=\(block.temporality) nodes=\(ops)"
        )
      }
    }
    // One structural index for the whole plan: every block's dependency query
    // reads it instead of rescanning all blocks.
    let dependencyIndex = timings.measure("blockDependencyIndex") {
      BlockDependencyIndex(blocks: blocks, graph: graph)
    }
    try timings.measure("emitBlockUOps") {
      for block in blocks {
        let emission = try emitBlockUOps(
          ctx: context,
          block: block,
          blocks: blocks,
          g: graph,
          backend: backend,
          debug: options.debug,
          index: dependencyIndex
        )

        uopBlocks.append(
          UOpBlockFinalization.finalize(
            emittedOps: emission.uops,
            block: block,
            graph: graph,
            backend: backend,
            bodyFrameOrder: emission.frameOrder,
            bodyVectorWidth: emission.vectorWidth,
            hasOwnFrameLoop: emission.hasOwnFrameLoop,
            context: context
          )
        )
      }
    }

    return uopBlocks
  }

  /// Create a renderer for the specified backend
  private static func createRenderer(for backend: Backend) -> Renderer {
    switch backend {
    case .c:
      return CRenderer()
    case .metal:
      return MetalRenderer()
    }
  }

  /// Print the block structure in a human-readable format
  private static func printBlockStructure(blocks: [Block], sortedIndices: [Int]) {
    print("Block structure:")
    for (i, blockIdx) in sortedIndices.enumerated() {
      let block = blocks[blockIdx]
      print("  Block \(i) (orig \(blockIdx), \(block.frameOrder)): \(block.nodes)")
    }
  }
}

// MARK: - Convenience Extensions

extension CompilationResult {
  /// Get the generated source code for all kernels
  public var source: String {
    kernels.map { $0.source }.joined(separator: "\n\n")
  }
}

// MARK: - Debug Helpers

private func printUOpBlocks(_ uopBlocks: [BlockUOps], blocks: [Block]) {
  for (i, uopBlock) in uopBlocks.enumerated() {
    let block = i < blocks.count ? blocks[i] : nil
    let shape = String(describing: block?.shape)
    let tensorIndex = String(describing: block?.tensorIndex)
    let nodes = block?.nodes ?? []
    print(
      "block #\(i+1) frameOrder=\(uopBlock.frameOrder) vectorWidth=\(uopBlock.vectorWidth) dispatchMode=\(uopBlock.dispatchMode) shape=\(shape) tensorIndex=\(tensorIndex) nodes=\(nodes)"
    )
    var indentLevel = 0
    for uop in uopBlock.ops {
      switch uop.op {
      case .beginIf, .beginForLoop, .beginParallelRange, .beginLoop, .beginRange:
        print("\(String(repeating: "  ", count: indentLevel))\(uop.prettyDescription())")
        indentLevel += 1
      case .endIf, .endLoop, .endParallelRange, .endRange:
        indentLevel = max(0, indentLevel - 1)
        print("\(String(repeating: "  ", count: indentLevel))\(uop.prettyDescription())")
      default:
        print("\(String(repeating: "  ", count: indentLevel))\(uop.prettyDescription())")
      }
    }
  }
}
