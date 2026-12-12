import Foundation

/// Namespace for temporality-aware lazy tensor memory materialization.
enum TensorMemoryMaterializationPass {}

private struct TensorCellLivenessAnalysis {
  let cellToNode: [CellID: NodeID]
  let outboundCells: Set<CellID>
  let intraBlockFrameAwareCells: Set<CellID>
  let intraBlockMemoryReadCells: Set<CellID>
}

private struct TensorAllocationDecision {
  let shouldMaterialize: Bool
  let needsFrameAwareAlloc: Bool
}

extension TensorMemoryMaterializationPass {
  /// Materializes lazy tensor cells to real memory after temporality and block layout are finalized.
  ///
  /// Allocation policy:
  /// - outbound or materialized tensors are always allocated
  /// - frame/hop tensors that cross frame boundaries get `tensorSize * frameCount`
  /// - internal tensors that stay register-local keep lazy ids but still publish size metadata
  static func allocateTensorMemory(
    graph: Graph,
    blocks: [Block],
    frameBasedNodes: Set<NodeID>,
    hopBasedNodes: [NodeID: (Int, NodeID)] = [:],
    feedbackClusterNodes: Set<NodeID> = [],
    backend: Backend = .metal,
    frameCount: Int
  ) {
    let liveness = analyzeTensorCellLiveness(
      graph: graph,
      blocks: blocks,
      frameBasedNodes: frameBasedNodes,
      hopBasedNodes: hopBasedNodes
    )
    let frameLocalCells = backend == .c && graph.lastForwardNodeId == nil
      ? sequentialFrameLocalCells(graph: graph, blocks: blocks, hopBasedNodes: hopBasedNodes)
      : []

    var lazyToReal: [CellID: CellID] = [:]

    // Hop rate of the block a node is actually *scheduled* in. A node can be
    // tagged hop-based while landing in a frame-based block (block temporality
    // degrades to frame-based as soon as one member is frame-based), and then
    // it writes its cell on every frame. That is survivable for a forward
    // tensor, whose value is constant across the hop, but not for a gradient
    // cell that zero-fills between ticks (`frameAwareCellScatter`): the last
    // write in the hop would be the zeroed one. Gradient cells are therefore
    // hop-sliced only when their block really runs at hop rate.
    var scheduledBlockHop: [NodeID: Int] = [:]
    for block in blocks {
      guard case .hopBased(let hopSize, _) = block.temporality else { continue }
      for nodeId in block.nodes { scheduledBlockHop[nodeId] = hopSize }
    }

    for tensorId in graph.tensors.keys.sorted() {
      guard let tensor = graph.tensors[tensorId] else { continue }
      guard tensor.isLazy else { continue }

      let tensorSize = tensor.shape.reduce(1, *)
      let lazyCellId = tensor.cellId
      let nodeId = liveness.cellToNode[lazyCellId]

      // Latch output aliasing (C backend): a tensor latch already maintains a
      // persistent per-element state cell that holds exactly the value every
      // consumer wants — fresh on capture frames, held otherwise. When all
      // consumers live in the producing block (not outbound), point the output
      // tensor at the state cell instead of allocating a frame-major copy that
      // emission would rewrite every frame (4MB/block for a [2048] latch).
      // Cross-block consumers replay frames from their own loop and need the
      // per-frame copy, as do gradient tapes and hop-sliced (scatter) latches.
      if let nodeId,
        let node = graph.nodes[nodeId],
        case .latch(let stateCell) = node.op,
        backend == .c,
        graph.lastForwardNodeId == nil,
        tensor.transforms.isEmpty,
        !graph.materializeNodes.contains(nodeId),
        !liveness.outboundCells.contains(lazyCellId),
        hopBasedNodes[nodeId] == nil,
        node.inputs.count == 2,
        isScalarShaped(graph.nodes[node.inputs[1]]),
        (graph.cellAllocationSizes[stateCell] ?? 1) == tensorSize
      {
        graph.lazyCells.remove(lazyCellId)
        lazyToReal[lazyCellId] = stateCell
        graph.tensors[tensorId] = Tensor(
          id: tensor.id,
          shape: tensor.shape,
          cellId: stateCell,
          data: tensor.data,
          baseShape: tensor.baseShape,
          baseStrides: tensor.baseStrides,
          transforms: tensor.transforms,
          isLazy: false,
          materialize: tensor.materialize
        )
        graph.cellToTensor[stateCell] = tensorId
        continue
      }

      let decision = decideTensorAllocation(
        graph: graph,
        lazyCellId: lazyCellId,
        nodeId: nodeId,
        backend: backend,
        frameBasedNodes: frameBasedNodes,
        hopBasedNodes: hopBasedNodes,
        feedbackClusterNodes: feedbackClusterNodes,
        outboundCells: liveness.outboundCells,
        intraBlockFrameAwareCells: liveness.intraBlockFrameAwareCells,
        intraBlockMemoryReadCells: liveness.intraBlockMemoryReadCells,
        frameLocalCells: frameLocalCells
      )

      if !decision.shouldMaterialize {
        graph.cellAllocationSizes[lazyCellId] = tensorSize
        continue
      }

      // Hop-based tensors only produce a value on hop boundaries, so one
      // storage slot per hop suffices (addressing divides frameIdx by hop).
      // Without this, hop-rate FFT/spectral intermediates would each demand
      // tensorSize * frameCount floats and blow out GPU memory.
      var hop = nodeId.flatMap { hopBasedNodes[$0]?.0 } ?? 1
      let isGradientNode =
        nodeId.map { id in (graph.lastForwardNodeId.map { id > $0 }) ?? false } ?? false
      if hop > 1, isGradientNode, nodeId.flatMap({ scheduledBlockHop[$0] }) != hop {
        hop = 1
      }
      let frameSlots = hop > 1 ? (frameCount + hop - 1) / hop : frameCount
      let allocSize = decision.needsFrameAwareAlloc ? tensorSize * frameSlots : tensorSize
      let realCellId = graph.allocateLazyCell(lazyCellId, vectorWidth: allocSize)
      lazyToReal[lazyCellId] = realCellId

      if decision.needsFrameAwareAlloc {
        graph.frameAwareCells[realCellId] = (tensorSize: tensorSize, frameCount: frameSlots)
        graph.frameAwareCellHops[realCellId] = hop > 1 ? hop : nil
        // A hop-sliced value is live only on hop ticks; a frame-rate reader must
        // see zero in between rather than the held tick value. See
        // `Graph.frameAwareCellScatter` — this holds for forward tensors and
        // adjoints alike, and is what keeps the two mutually consistent.
        if hop > 1 || nodeId.flatMap({ hopBasedNodes[$0]?.1 }).map({ graph.eventClockNodes.contains($0) }) == true {
          graph.frameAwareCellScatter.insert(realCellId)
          if backend == .c, let nodeId, let clock = hopBasedNodes[nodeId]?.1 {
            graph.frameAwareCellClocks[realCellId] = clock
          }
        }
      }

      graph.tensors[tensorId] = Tensor(
        id: tensor.id,
        shape: tensor.shape,
        cellId: realCellId,
        data: tensor.data,
        baseShape: tensor.baseShape,
        baseStrides: tensor.baseStrides,
        transforms: tensor.transforms,
        isLazy: false,
        materialize: tensor.materialize
      )
      graph.cellToTensor[realCellId] = tensorId
    }

    patchViewCellIds(graph: graph, lazyToReal: lazyToReal)
  }

  /// True when a node exists and is scalar-shaped (missing shape counts as scalar).
  private static func isScalarShaped(_ node: Node?) -> Bool {
    guard let node else { return false }
    if case .tensor = node.shape ?? .scalar { return false }
    return true
  }

  /// A mandatory sequential frame group runs every fragment for frame i before
  /// advancing to i+1. A tensor confined to that group needs only one frame of
  /// scratch, even when it crosses fragment boundaries. Keep the outbound flag
  /// for materialization: fragments still exchange values through memory.
  ///
  /// Do not infer groups from adjacent blocks: final SIMD widths can split their
  /// loops. Hop/event values retain their frame tapes and zero-fill semantics;
  /// host materialization and views also retain the existing allocation policy.
  private static func sequentialFrameLocalCells(
    graph: Graph, blocks: [Block], hopBasedNodes: [NodeID: (Int, NodeID)]
  ) -> Set<CellID> {
    var owner: [CellID: Int] = [:]
    var excluded: Set<CellID> = []
    var hopCells: [CellID: NodeID] = [:]
    // Materialized views may be observed by the host without a scheduled reader.
    for (nodeId, tensorId) in graph.nodeToTensor {
      guard let tensor = graph.tensors[tensorId] else { continue }
      if tensor.materialize || !tensor.transforms.isEmpty
        || graph.materializeNodes.contains(nodeId) {
        excluded.insert(tensor.cellId)
      }
      // A hop/event-rate tensor reads as zero between its ticks (scatter), which
      // only per-frame storage can give a reader on another clock. It may be
      // frame local only when every reference sits in a block that runs on
      // the tensor's own clock (checked per reference below).
      // Only event clocks qualify: a fixed-hop chain keeps its hop-sliced
      // storage (its consumers include frame-rate latches and overlap-add
      // machinery that address the slots directly).
      if let (hop, clock) = hopBasedNodes[nodeId] {
        if hop == 1, graph.eventClockNodes.contains(clock) {
          hopCells[tensor.cellId] = clock
        } else {
          excluded.insert(tensor.cellId)
        }
      }
    }
    // A lone sequential frame-based (or event-clocked) block is one loop of its own: a
    // tensor that only its nodes touch is written and read within one frame,
    // exactly like a tensor private to a sequential frame group. Each such
    // block gets a private (negative) group id.
    let loneBlocks = ProcessInfo.processInfo.environment["DGEN_NO_FRAME_LOCAL_BLOCKS"] == nil
    let hopLocal = ProcessInfo.processInfo.environment["DGEN_NO_FRAME_LOCAL_HOP"] == nil
    for (blockIndex, block) in blocks.enumerated() {
      var blockClock: NodeID? = nil
      if case .hopBased(_, let clock) = block.temporality { blockClock = clock }
      let loneGroup: Int? =
        loneBlocks && block.frameOrder == .sequential
          && (block.temporality == .frameBased || (hopLocal && blockClock != nil))
        ? -(blockIndex + 1) : nil
      for nodeId in block.nodes {
        guard let node = graph.nodes[nodeId] else { continue }
        for reference in [nodeId] + node.inputs + node.temporalDependencies {
          guard let tensorId = graph.nodeToTensor[reference],
            let tensor = graph.tensors[tensorId]
          else { continue }
          let cell = tensor.cellId
          if let cellClock = hopCells[cell], !(loneBlocks && hopLocal && blockClock == cellClock) {
            excluded.insert(cell)
            continue
          }
          guard let group = block.sequentialFrameGroup ?? loneGroup else {
            excluded.insert(cell)
            continue
          }
          if let previous = owner[cell], previous != group { excluded.insert(cell) }
          owner[cell] = group
        }
      }
    }
    return Set(owner.keys).subtracting(excluded)
  }

  /// Computes liveness facts used by allocation decisioning.
  private static func analyzeTensorCellLiveness(
    graph: Graph,
    blocks: [Block],
    frameBasedNodes: Set<NodeID>,
    hopBasedNodes: [NodeID: (Int, NodeID)]
  ) -> TensorCellLivenessAnalysis {
    var cellToNode: [CellID: NodeID] = [:]
    // Skip nodes a pass removed (GEMM rewrites, orphan removal) whose
    // nodeToTensor entry lingers: a dead reshape sharing the cell would
    // otherwise stand in for the producer and carry its (absent) temporality.
    for (nodeId, tensorId) in graph.nodeToTensor.sorted(by: { $0.key < $1.key })
    where graph.nodes[nodeId] != nil {
      if let tensor = graph.tensors[tensorId] {
        cellToNode[tensor.cellId] = nodeId
      }
    }

    var outboundCells: Set<CellID> = []
    var intraBlockFrameAwareCells: Set<CellID> = []
    var intraBlockMemoryReadCells: Set<CellID> = []

    for (blockIdx, block) in blocks.enumerated() {
      let producedCells = producedTensorCells(in: block, graph: graph)
      if producedCells.isEmpty { continue }

      collectOutboundCells(
        into: &outboundCells,
        producedCells: producedCells,
        producerBlockIndex: blockIdx,
        blocks: blocks,
        graph: graph
      )
      intraBlockMemoryReadCells.formUnion(findInBlockMemoryReadCells(block: block, g: graph))

      let isHopBased: Bool
      if case .hopBased = block.temporality {
        isHopBased = true
      } else {
        isHopBased = false
      }
      let isFrameBasedTensorBlock = (block.temporality == .frameBased || isHopBased) && block.shape != nil

      if isFrameBasedTensorBlock {
        collectIntraBlockFrameAwareCells(
          into: &intraBlockFrameAwareCells,
          block: block,
          producedCells: producedCells,
          graph: graph,
          frameBasedNodes: frameBasedNodes,
          hopBasedNodes: hopBasedNodes
        )
      }
    }

    return TensorCellLivenessAnalysis(
      cellToNode: cellToNode,
      outboundCells: outboundCells,
      intraBlockFrameAwareCells: intraBlockFrameAwareCells,
      intraBlockMemoryReadCells: intraBlockMemoryReadCells
    )
  }

  /// Collects tensor cells produced by tensor-shaped nodes in one block.
  private static func producedTensorCells(in block: Block, graph: Graph) -> Set<CellID> {
    var produced: Set<CellID> = []
    for nodeId in block.nodes {
      guard let node = graph.nodes[nodeId], case .tensor = node.shape else { continue }
      if let tensorId = graph.nodeToTensor[nodeId], let tensor = graph.tensors[tensorId] {
        produced.insert(tensor.cellId)
      }
    }
    return produced
  }

  /// Marks produced cells that are consumed by nodes in later blocks.
  private static func collectOutboundCells(
    into outboundCells: inout Set<CellID>,
    producedCells: Set<CellID>,
    producerBlockIndex: Int,
    blocks: [Block],
    graph: Graph
  ) {
    guard producerBlockIndex + 1 < blocks.count else { return }

    for laterIdx in (producerBlockIndex + 1)..<blocks.count {
      for nodeId in blocks[laterIdx].nodes {
        guard let node = graph.nodes[nodeId] else { continue }

        markTensorInputDependenciesAsOutbound(
          nodeInputs: node.inputs,
          producedCells: producedCells,
          graph: graph,
          outboundCells: &outboundCells
        )

        if case .historyWrite = node.op {
          markTensorInputDependenciesAsOutbound(
            nodeInputs: node.inputs,
            producedCells: producedCells,
            graph: graph,
            outboundCells: &outboundCells
          )
        }
      }
    }
  }

  /// Marks produced tensor cells that are consumed by a set of input node IDs.
  private static func markTensorInputDependenciesAsOutbound(
    nodeInputs: [NodeID],
    producedCells: Set<CellID>,
    graph: Graph,
    outboundCells: inout Set<CellID>
  ) {
    for inputId in nodeInputs {
      guard let inputNode = graph.nodes[inputId], case .tensor = inputNode.shape else { continue }
      if let tensorId = graph.nodeToTensor[inputId], let tensor = graph.tensors[tensorId],
        producedCells.contains(tensor.cellId)
      {
        outboundCells.insert(tensor.cellId)
      }
    }
  }

  /// Marks cells produced+consumed inside one frame/hop tensor block.
  private static func collectIntraBlockFrameAwareCells(
    into intraBlockFrameAwareCells: inout Set<CellID>,
    block: Block,
    producedCells: Set<CellID>,
    graph: Graph,
    frameBasedNodes: Set<NodeID>,
    hopBasedNodes: [NodeID: (Int, NodeID)]
  ) {
    for nodeId in block.nodes {
      guard let node = graph.nodes[nodeId] else { continue }
      for inputId in node.inputs {
        guard let inputNode = graph.nodes[inputId], case .tensor = inputNode.shape else { continue }
        guard let tensorId = graph.nodeToTensor[inputId], let tensor = graph.tensors[tensorId] else {
          continue
        }

        let isFrameAwareTemporalInput = frameBasedNodes.contains(inputId) || hopBasedNodes[inputId] != nil
        if producedCells.contains(tensor.cellId) && isFrameAwareTemporalInput {
          intraBlockFrameAwareCells.insert(tensor.cellId)
        }
      }
    }
  }

  /// Decides if/when a lazy tensor cell should be materialized and frame-aware sized.
  private static func decideTensorAllocation(
    graph: Graph,
    lazyCellId: CellID,
    nodeId: NodeID?,
    backend: Backend,
    frameBasedNodes: Set<NodeID>,
    hopBasedNodes: [NodeID: (Int, NodeID)],
    feedbackClusterNodes: Set<NodeID>,
    outboundCells: Set<CellID>,
    intraBlockFrameAwareCells: Set<CellID>,
    intraBlockMemoryReadCells: Set<CellID>,
    frameLocalCells: Set<CellID>
  ) -> TensorAllocationDecision {
    let isOutbound = outboundCells.contains(lazyCellId)
    let isIntraBlockMemoryRead = intraBlockMemoryReadCells.contains(lazyCellId)
    let isFrameBasedByTemporality =
      nodeId.map { frameBasedNodes.contains($0) || hopBasedNodes[$0] != nil } ?? false
    let isChunkedGemmPartial = nodeId.flatMap { graph.nodes[$0] }.map {
      if case .gemmChunkPartials = $0.op { return true }
      if case .gemmStagedChunkPartials = $0.op { return true }
      return false
    } ?? false
    // Chunked GEMM partial outputs already encode chunk dimension in their tensor shape.
    // They are not per-frame tensors and must not be multiplied by frameCount again.
    let isFrameBased = isFrameBasedByTemporality && !isChunkedGemmPartial

    let isInFeedbackLoop = backend == .c && nodeId.map { feedbackClusterNodes.contains($0) } ?? false

    // Outbound tensors crossing block boundaries always need frame-aware storage,
    // even if produced in feedback loops — downstream blocks read per-frame.
    let needsFrameAwareForFlow = isFrameBased &&
      (isOutbound || (!isInFeedbackLoop && intraBlockFrameAwareCells.contains(lazyCellId)))

    let shouldMaterializeNode = nodeId.map { graph.materializeNodes.contains($0) } ?? false
    let shouldMaterialize = shouldMaterializeNode || isOutbound || isIntraBlockMemoryRead

    let needsFrameAwareForMaterialize = shouldMaterialize && isFrameBased &&
      (!isInFeedbackLoop || isOutbound)
    let needsFrameAwareAlloc = (needsFrameAwareForFlow || needsFrameAwareForMaterialize)
      && !frameLocalCells.contains(lazyCellId)

    let shouldAllocate = shouldMaterialize || needsFrameAwareAlloc
    if ProcessInfo.processInfo.environment["DGEN_DEBUG_TENSOR_ALLOC"] != nil {
      let op = nodeId.flatMap { graph.nodes[$0]?.op }.map { "\($0)" } ?? "?"
      let hop = nodeId.flatMap { hopBasedNodes[$0]?.0 } ?? 1
      print(
        "TENSOR-ALLOC cell=\(lazyCellId) node=\(nodeId.map(String.init) ?? "-") op=\(op) "
          + "outbound=\(isOutbound) frameBased=\(isFrameBased) feedback=\(isInFeedbackLoop) "
          + "intraBlockFA=\(intraBlockFrameAwareCells.contains(lazyCellId)) "
          + "materialize=\(shouldMaterialize) frameAware=\(needsFrameAwareAlloc) hop=\(hop)")
    }
    return TensorAllocationDecision(
      shouldMaterialize: shouldAllocate,
      needsFrameAwareAlloc: needsFrameAwareAlloc
    )
  }

  /// Updates view tensors that still reference lazy cell IDs after base-cell allocation.
  private static func patchViewCellIds(graph: Graph, lazyToReal: [CellID: CellID]) {
    for tensorId in graph.tensors.keys.sorted() {
      guard let tensor = graph.tensors[tensorId] else { continue }
      guard tensor.isView, let realCellId = lazyToReal[tensor.cellId] else { continue }

      graph.tensors[tensorId] = Tensor(
        id: tensor.id,
        shape: tensor.shape,
        cellId: realCellId,
        data: tensor.data,
        baseShape: tensor.baseShape,
        baseStrides: tensor.baseStrides,
        transforms: tensor.transforms,
        isLazy: false,
        materialize: tensor.materialize
      )
    }
  }
}
