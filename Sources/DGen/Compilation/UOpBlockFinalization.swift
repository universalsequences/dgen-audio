import Foundation

/// Namespace for post-emission block finalization steps.
enum UOpBlockFinalization {}

extension UOpBlockFinalization {
  /// Converts emitted raw ops + block metadata into a finalized `BlockUOps` record.
  ///
  /// Finalization is where pipeline-level policies are applied:
  /// - strip `setThreadCountScale` directives into `threadCountScale` metadata
  /// - enforce scalar vectorWidth when backend legality requires it
  /// - run C-backend SIMD loop upgrades
  /// - infer launch policy and kernel split hints
  static func finalize(
    emittedOps: [UOp],
    block: Block,
    graph: Graph,
    backend: Backend,
    bodyFrameOrder: FrameOrder,
    bodyVectorWidth: Int,
    hasOwnFrameLoop: Bool,
    context: IRContext? = nil
  ) -> BlockUOps {
    let statefulTensorDecision = StatefulTensorParallelPolicy.decide(
      block: block,
      graph: graph,
      backend: backend
    )
    let (rawThreadCountScale, strippedOps) = extractThreadCountScale(from: emittedOps)
    // Keep scaled dispatch only when the finalized block still references flat-thread primitives.
    // This avoids pathological over-dispatch when a stale setThreadCountScale survives after
    // fusion/simplification but no op uses thread-index decomposition anymore.
    let threadCountScale =
      requiresScaledDispatch(ops: strippedOps) ? rawThreadCountScale : nil
    var finalOps = strippedOps
    let (effectiveFrameOrder, effectiveVectorWidth) = resolveVectorWidth(
      backend: backend,
      blockFrameOrder: block.frameOrder,
      bodyFrameOrder: bodyFrameOrder,
      bodyVectorWidth: bodyVectorWidth,
      threadCountScale: threadCountScale,
      ops: &finalOps
    )

    if backend == .c {
      upgradeElementLoopsToSIMD(&finalOps)
      if let context {
        upgradeRegionElementLoopsToSIMD(
          &finalOps,
          globalVarIds: Set(context.globals),
          makeVar: { context.useVariable(src: nil, trackInValues: false) }
        )
      }
    }

    let dispatchMode = computeDispatchMode(
      block: block,
      graph: graph,
      backend: backend,
      threadCountScale: threadCountScale,
      statefulTensorDecision: statefulTensorDecision,
      hasOwnFrameLoop: hasOwnFrameLoop,
      frameOrder: effectiveFrameOrder,
      ops: finalOps
    )

    var result = BlockUOps(
      ops: finalOps,
      frameOrder: effectiveFrameOrder,
      vectorWidth: effectiveVectorWidth,
      temporality: block.temporality,
      dispatchMode: dispatchMode
    )
    result.executionDemand = block.executionDemand
    result.sequentialFrameGroup = block.sequentialFrameGroup
    return result
  }

  /// Removes thread-scale directives from op list while keeping the latest scale value.
  private static func extractThreadCountScale(from ops: [UOp]) -> (Int?, [UOp]) {
    var scale: Int? = nil
    var filtered: [UOp] = []
    filtered.reserveCapacity(ops.count)

    for op in ops {
      if case .setThreadCountScale(let s) = op.op {
        scale = s
        continue
      }
      filtered.append(op)
    }

    return (scale, filtered)
  }

  /// Returns true when ops require frameCount*scale dispatch semantics.
  /// We conservatively key off explicit flat-thread primitives:
  /// - threadIndex: reads the flat dispatched thread id.
  /// - setFrameIndex: remaps frame index from flat-thread decomposition.
  private static func requiresScaledDispatch(ops: [UOp]) -> Bool {
    for op in ops {
      switch op.op {
      case .threadIndex, .setFrameIndex:
        return true
      default:
        continue
      }
    }
    return false
  }

  /// Resolves final frame order and vector width after backend-specific scalar constraints.
  private static func resolveVectorWidth(
    backend: Backend,
    blockFrameOrder: FrameOrder,
    bodyFrameOrder: FrameOrder,
    bodyVectorWidth: Int,
    threadCountScale: Int?,
    ops: inout [UOp]
  ) -> (FrameOrder, Int) {
    let mustForceScalar =
      backend == .c && (threadCountScale != nil || bodyVectorWidth <= 1)
    guard !mustForceScalar else {
      for i in ops.indices {
        ops[i].vectorWidth = 1
      }
      return (blockFrameOrder, 1)
    }

    return (blockFrameOrder, bodyVectorWidth)
  }

  /// Computes the dispatch mode for a finalized block.
  private static func computeDispatchMode(
    block: Block,
    graph: Graph,
    backend: Backend,
    threadCountScale: Int?,
    statefulTensorDecision: StatefulTensorParallelPolicy.Decision,
    hasOwnFrameLoop: Bool,
    frameOrder: FrameOrder,
    ops: [UOp]
  ) -> DispatchMode {
    if hasOwnFrameLoop {
      // Lane-parallel detached BPTT backward: same decision block emission
      // used to bind the region element index to the thread id.
      let bpttLane = StatefulTensorParallelPolicy.decideDetachedBPTTBackward(
        block: block, graph: graph, backend: backend)
      if bpttLane.enabled { return .selfManagedThreads(bpttLane.tensorSize) }
      let coop = StatefulTensorParallelPolicy.decideCooperative(
        block: block, graph: graph, backend: backend)
      if coop.enabled { return .cooperative(threads: coop.tensorSize, groups: coop.groups, ownFrameLoop: true) }
      return .selfManaged
    }

    // GEMM ops override dispatch: gemm/gemmChunkPartials use 2D threadgroup grids,
    // gemmSmall uses per-frame element-parallel dispatch.
    for nodeId in block.nodes {
      guard let node = graph.nodes[nodeId] else { continue }
      switch node.op {
      case .gemm(let M, let N, _, _, _):
        return .gemm(tilesM: M / 8, tilesN: N / 8)
      case .gemmStaged(let M, let N, _, _, _, let blockM, let blockN, let blockK):
        return GraphPrepPasses.MetalGemmStaged.dispatchMode(
          M: M, N: N, blockM: blockM, blockN: blockN, blockK: blockK, depth: nil)
      case .gemmChunkPartials(let M, let N, _, _, _, _, let chunkCount):
        return .gemm(tilesM: M / 8, tilesN: N / 8, depth: chunkCount)
      case .gemmStagedChunkPartials(let M, let N, _, _, _, _, let chunkCount, let blockM, let blockN, let blockK):
        return GraphPrepPasses.MetalGemmStaged.dispatchMode(
          M: M, N: N, blockM: blockM, blockN: blockN, blockK: blockK, depth: chunkCount)
      case .gemmSmall(let M, let N, _, _, _):
        // A static matmul (e.g. a decoder that runs once per hit) needs M·N threads once,
        // not M·N per frame: frame scaling recomputed the same result frameCount times.
        return block.temporality == .static_ ? .staticThreads(M * N) : .perFrameScaled(M * N)
      default: continue
      }
    }

    if block.temporality == .static_ {
      if block.frameOrder.isParallel, let scale = threadCountScale {
        return .staticThreads(scale)
      }
      return .staticThreads(1)
    }

    if statefulTensorDecision.enabled {
      return .fixedWithFrameLoop(statefulTensorDecision.tensorSize)
    }

    if let scale = threadCountScale {
      return .perFrameScaled(scale)
    }

    if frameOrder.isSequential {
      let coop = StatefulTensorParallelPolicy.decideCooperative(
        block: block, graph: graph, backend: backend)
      if coop.enabled { return .cooperative(threads: coop.tensorSize, groups: coop.groups, ownFrameLoop: false) }
      return .singleThreaded
    }
    return .perFrame
  }
}
