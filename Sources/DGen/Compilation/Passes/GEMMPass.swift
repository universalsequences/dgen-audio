import Foundation

extension GraphPrepPasses {
  /// Walks backwards from a node through view-only ops to find the underlying
  /// compute/data node. Returns the source node ID, the IDs of intermediate view nodes,
  /// whether any transpose ops were encountered, and the nearest 2D shape found in the chain
  /// (used when the source itself is 1D, e.g., a tensorRef before reshape).
  private static func traceViewChain(
    from nodeId: NodeID, graph: Graph
  ) -> (source: NodeID, viewNodeIds: [NodeID], hasTranspose: Bool, nearest2DShape: [Int]?) {
    var viewNodeIds: [NodeID] = []
    var currentId = nodeId
    var hasTranspose = false
    var nearest2DShape: [Int]? = nil

    while let node = graph.nodes[currentId], node.op.isViewOnly {
      if case .tensor(let shape) = node.shape, shape.count == 2 {
        nearest2DShape = shape
      }
      if case .transpose = node.op {
        hasTranspose = !hasTranspose
      }
      viewNodeIds.append(currentId)
      guard let nextInput = node.inputs.first else { break }
      currentId = nextInput
    }

    if let sourceNode = graph.nodes[currentId],
      case .tensor(let shape) = sourceNode.shape, shape.count == 2
    {
      nearest2DShape = shape
    }

    return (currentId, viewNodeIds, hasTranspose, nearest2DShape)
  }

  /// True when a traced view chain (nodes listed consumer-first, as `traceViewChain` returns
  /// them) is physically the source itself or a 2-D transpose of it, so the GEMM may read the
  /// source's raw memory. Only reshapes and 2-D transposes qualify, and a reshape above a
  /// transpose may only add or drop size-1 dims. Any other view (shrink, pad, expand) reads
  /// elements the raw source does not lay out, so the matmul must stay on the generic path
  /// that reads through the views.
  ///
  /// `source` is the node the chain bottoms out at. `traceViewChain` only walks `isViewOnly`
  /// ops, so it can stop at an `asStrided` (e.g. an im2col window view) or `repeatView` node;
  /// those own no memory either (`isMemorylessView`), and a GEMM reading one would read its
  /// base tensor's raw memory, so they are rejected here. This is deliberately blanket: a
  /// non-overlapping offset-0 window over contiguous memory is layout-identical to a reshape
  /// and could take the GEMM, but no current caller needs that.
  private static func isPlainViewChain(
    _ viewIds: [NodeID], source: NodeID, graph: Graph
  ) -> Bool {
    guard let sourceOp = graph.nodes[source]?.op, !sourceOp.isMemorylessView else { return false }
    var transposed = false
    for id in viewIds.reversed() {
      guard let node = graph.nodes[id] else { return false }
      switch node.op {
      case .reshape:
        guard transposed else { continue }
        guard let inId = node.inputs.first, let inNode = graph.nodes[inId],
          case .tensor(let inShape) = inNode.shape, case .tensor(let outShape) = node.shape,
          inShape.filter({ $0 != 1 }) == outShape.filter({ $0 != 1 })
        else { return false }
      case .transpose(let perm):
        guard let inId = node.inputs.first, let inNode = graph.nodes[inId],
          case .tensor(let inShape) = inNode.shape
        else { return false }
        // A permutation of a tensor with at most two non-unit dims that swaps them
        let nonUnit = inShape.indices.filter { inShape[$0] != 1 }
        let permutedNonUnit = perm.filter { inShape[$0] != 1 }
        guard nonUnit.count <= 2 else { return false }
        if permutedNonUnit != nonUnit { transposed.toggle() }
      default:
        return false
      }
    }
    return true
  }

  /// Determine if a GEMM input needs a transposed load by comparing source shape
  /// against expected layout, using view chain transpose info to disambiguate square matrices.
  private static func needsTranspose(
    sourceShape: [Int], expected: [Int], viewChainHasTranspose: Bool
  ) -> Bool? {
    if sourceShape == expected {
      // Shapes match directly. For non-square matrices this means no transpose.
      // For square matrices (ambiguous), the view chain tells us if the physical
      // layout was transposed relative to what the 3D mul position implies.
      return viewChainHasTranspose
    }
    if sourceShape == [expected[1], expected[0]] {
      // Shapes are reversed: physical is [N,K] while GEMM expects [K,N].
      // GEMM reads directly from physical memory (bypassing the view chain), so it
      // always needs transposed access to get the right element ordering, regardless
      // of whether the view chain also had a transpose.
      // Square matrices never reach here (they match Case 1 above).
      return true
    }
    return nil
  }

  /// Choose between SIMD-group GEMM (8-aligned) and element-parallel fallback.
  private static func gemmOp(
    M: Int, N: Int, K: Int, transA: Bool, transB: Bool, strategy: GEMMStrategy
  ) -> LazyOp {
    let aligned8 = M % 8 == 0 && N % 8 == 0 && K % 8 == 0
    if !aligned8 {
      return .gemmSmall(M, N, K, transA, transB)
    }
    // Threadgroup-staged variant: requires 16-aligned M/N (16×16 output block)
    // and 8-aligned K. Falls back to register-tiled .gemm otherwise.
    if strategy == .threadgroupStaged
      && M % MetalGemmStaged.blockM == 0
      && N % MetalGemmStaged.blockN == 0
      && K % MetalGemmStaged.blockK == 0
    {
      return .gemmStaged(
        M, N, K, transA, transB,
        MetalGemmStaged.blockM, MetalGemmStaged.blockN, MetalGemmStaged.blockK)
    }
    return .gemm(M, N, K, transA, transB)
  }

  /// Block-dimension constants for the threadgroup-staged GEMM variant.
  /// Chosen to give 2×2 SIMD groups per threadgroup (128 threads), with each
  /// SIMD group owning one 8×8 output tile via simdgroup matrix intrinsics.
  enum MetalGemmStaged {
    static let blockM: Int = 16
    static let blockN: Int = 16
    static let blockK: Int = 8
    static let threadsPerSIMDGroup: Int = 32

    /// Build the staged `DispatchMode` from staged GEMM parameters.
    /// `depth == nil` for per-frame dispatch; non-nil for chunked-partials.
    static func dispatchMode(
      M: Int, N: Int, blockM: Int, blockN: Int, blockK: Int, depth: Int?
    ) -> DispatchMode {
      // One SIMD group per 8×8 output tile within the block.
      let simdGroupsPerTG = (blockM / 8) * (blockN / 8)
      return .gemmStaged(
        tilesM: M / blockM, tilesN: N / blockN,
        blockM: blockM, blockN: blockN, blockK: blockK,
        threadsPerGroup: simdGroupsPerTG * threadsPerSIMDGroup,
        depth: depth)
    }
  }

  /// Detects `sumAxis(mul(a, b))` patterns that represent matrix multiplication and
  /// rewrites them as `.gemm` nodes, removing orphaned intermediate nodes.
  /// Handles both forward patterns (broadcast size-1 dims) and backward patterns
  /// (expandAxis from sumAxis backward).
  /// `excluding`: nodes in feedback clusters (any state, not only history and
  /// BPTT carries); a GEMM there would need its own dispatch inside a
  /// frame-sequential loop.
  static func gemmPass(
    graph: Graph, strategy: GEMMStrategy = .registerTiled, excluding: Set<NodeID> = []
  ) {
    // GEMM kernels need their own parallel dispatch. A matmul fed by history
    // feedback (an audio-rate RNN: h[t] = f(h[t-1] @ W)) runs inside the
    // frame-sequential recurrence block, where no tensor loop index exists, so it
    // must stay on the generic sumAxis(mul) path that emits inline.
    // A matmul is INSIDE a recurrence when it sits on a path from recurrent
    // state (history read, BPTT carry read) to a recurrent write (history
    // write, carry write). Only those stay off GEMM: matmuls that merely tap
    // the recurrence (an output head, per-frame weight gradients feeding a
    // tensorAccumulate) keep GEMM, including the cross-frame accumulate-GEMM
    // fusion that avoids materializing per-frame gradient tensors.
    let carryCells = graph.tensorGradCarryCells.union(graph.gradCarryCells.values)
    func isStateRead(_ op: LazyOp) -> Bool {
      switch op {
      case .historyRead, .historyReadWrite: return true
      case .memoryRead(let c): return carryCells.contains(c)
      default: return false
      }
    }
    func isStateWrite(_ op: LazyOp) -> Bool {
      switch op {
      case .historyWrite, .historyReadWrite: return true
      case .memoryWrite(let c): return carryCells.contains(c)
      default: return false
      }
    }
    let order = graph.nodes.keys.sorted()
    var consumersOf: [NodeID: [NodeID]] = [:]
    for id in order { for input in graph.nodes[id]!.inputs { consumersOf[input, default: []].append(id) } }
    var downstream = Set<NodeID>()
    var frontier = order.filter { isStateRead(graph.nodes[$0]!.op) }
    while let id = frontier.popLast() {
      guard downstream.insert(id).inserted else { continue }
      frontier.append(contentsOf: consumersOf[id] ?? [])
    }
    var upstream = Set<NodeID>()
    var stack = order.filter { graph.nodes[$0].map { isStateWrite($0.op) } ?? false }
    while let id = stack.popLast() {
      guard upstream.insert(id).inserted, let n = graph.nodes[id] else { continue }
      stack.append(contentsOf: n.inputs)
    }
    func dependsOnHistory(_ id: NodeID) -> Bool { downstream.contains(id) && upstream.contains(id) }
    // Taps of a recurrence (frame-varying operands derived from recurrent
    // state) only take the aligned register-tiled/staged GEMM, which the
    // cross-frame accumulate fusion understands; gemmSmall with these
    // frame-aware operands produced wrong weight gradients.
    func tapNeedsGeneric(_ id: NodeID, _ M: Int, _ N: Int, _ K: Int) -> Bool {
      downstream.contains(id) && !(M % 8 == 0 && N % 8 == 0 && K % 8 == 0)
    }
    for nodeId in graph.nodes.keys.sorted() {
      guard let node = graph.nodes[nodeId] else { continue }
      if case .sumAxis = node.op, dependsOnHistory(nodeId) || excluding.contains(nodeId) { continue }
      guard node.inputs.count == 1,
        let mulNode = graph.nodes[node.inputs[0]]
      else { continue }

      guard case .sumAxis(let axis) = node.op,
        case .mul = mulNode.op,
        mulNode.inputs.count == 2
      else { continue }

      guard let input0Node = graph.nodes[mulNode.inputs[0]],
        let input1Node = graph.nodes[mulNode.inputs[1]],
        case .tensor(let input0Shape) = input0Node.shape,
        case .tensor(let input1Shape) = input1Node.shape
      else { continue }

      guard case .tensor(let mulShape) = mulNode.shape else { continue }

      // Fused reduction pattern: sumAxis0(mul(A, B)) where A and B are 2D tensors [M, N].
      // This emits a dedicated reduction op that maps naturally to perFrameScaled(N)
      // and avoids the generic axis-reduce shape-region fallback.
      if mulShape.count == 2 {
        guard axis == 0,
          mulShape == input0Shape,
          mulShape == input1Shape,
          mulShape.count == 2
        else { continue }

        // Strip an operand's view chain only when its source already is the [M, N]
        // tensor. Otherwise the chain reshapes or BROADCASTS (e.g. the expand that
        // sum()'s adjoint puts over the scalar seed) and the source has a different
        // shape: keep the mul's own [M, N] view operand, which the emitter reads
        // through its transforms. (Stripping it failed shape inference, and would
        // have read the wrong elements.)
        func operand(_ inputId: NodeID) -> (NodeID, [NodeID]) {
          let (source, viewIds, _, _) = traceViewChain(from: inputId, graph: graph)
          if let node = graph.nodes[source], case .tensor(let sourceShape) = node.shape,
            sourceShape == mulShape
          {
            return (source, viewIds)
          }
          return (inputId, [])
        }
        let (leftSource, leftViewIds) = operand(mulNode.inputs[0])
        let (rightSource, rightViewIds) = operand(mulNode.inputs[1])

        graph.nodes[nodeId] = Node(
          id: nodeId,
          op: .sumMulAxis0,
          inputs: [leftSource, rightSource]
        )
        graph.nodes[nodeId]?.shape = .tensor([mulShape[1]])

        let mulNodeId = node.inputs[0]
        let orphanCandidates = [mulNodeId] + leftViewIds + rightViewIds
        removeOrphans(orphanCandidates, excludingConsumer: nodeId, graph: graph)
        continue
      }

      guard mulShape.count == 3 else { continue }

      let K = mulShape[axis]
      let nonReduceAxes = (0..<3).filter { $0 != axis }
      let axisM = nonReduceAxes[0]
      let axisN = nonReduceAxes[1]
      let M = mulShape[axisM]
      let N = mulShape[axisN]

      // --- Forward pattern: identify left/right by broadcast size-1 dims ---
      //
      // Left (A) has size 1 along axisN, right (B) has size 1 along axisM.
      // If the roles are swapped, flip the input indices.
      // Both inputs must be 3D for this matmul pattern to apply — a 1D or 2D
      // input indicates plain broadcasting (e.g., [N] broadcast to [1,N,N]),
      // not a matmul expand pattern, so skip those.
      guard input0Shape.count == 3, input1Shape.count == 3 else { continue }
      let input0IsLeft = input0Shape[axisN] == 1 && input1Shape[axisM] == 1
      let input0IsRight = input0Shape[axisM] == 1 && input1Shape[axisN] == 1
      if input0IsLeft || input0IsRight {
        let leftInputIdx = input0IsLeft ? 0 : 1
        let rightInputIdx = 1 - leftInputIdx

        let (leftSource, leftViewIds, leftHasTranspose, _) = traceViewChain(
          from: mulNode.inputs[leftInputIdx], graph: graph)
        let (rightSource, rightViewIds, rightHasTranspose, _) = traceViewChain(
          from: mulNode.inputs[rightInputIdx], graph: graph)
        guard isPlainViewChain(leftViewIds, source: leftSource, graph: graph),
          isPlainViewChain(rightViewIds, source: rightSource, graph: graph)
        else { continue }

        // DGen's matmul always transposes B once before reshaping: bTransposed = transpose(b).
        // So if the view chain has an ODD number of transposes, B is physically [K,N] → transB=false.
        // If EVEN (e.g., Q@K^T where K.transpose() is transposed again), B is [N,K] → transB=true.
        // Similarly, transA = leftHasTranspose if A's view chain has a net transpose (A stored [K,M]).
        let transA = leftHasTranspose
        let transB = !rightHasTranspose
        if tapNeedsGeneric(nodeId, M, N, K) { continue }
        graph.nodes[nodeId] = Node(
          id: nodeId,
          op: gemmOp(M: M, N: N, K: K, transA: transA, transB: transB, strategy: strategy),
          inputs: [leftSource, rightSource])
        graph.nodes[nodeId]?.shape = .tensor([M, N])

        let mulNodeId = node.inputs[0]
        let orphanCandidates = [mulNodeId] + leftViewIds + rightViewIds
        removeOrphans(orphanCandidates, excludingConsumer: nodeId, graph: graph)
        continue
      }

      // --- Backward pattern: one input is expandAxis (from sumAxis backward) ---
      guard let match = matchBackwardGemm(
        mulNode: mulNode,
        input0Node: input0Node,
        input1Node: input1Node,
        axis: axis,
        axisM: axisM,
        axisN: axisN,
        M: M,
        N: N,
        K: K,
        graph: graph
      ) else { continue }
      if tapNeedsGeneric(nodeId, M, N, K) { continue }

      graph.nodes[nodeId] = Node(
        id: nodeId,
        op: gemmOp(M: M, N: N, K: K, transA: match.transA, transB: match.transB, strategy: strategy),
        inputs: [match.leftSource, match.rightSource])
      graph.nodes[nodeId]?.shape = .tensor([M, N])

      let mulNodeId = node.inputs[0]
      let orphanCandidates = [mulNodeId, match.expandNodeId] + match.viewIds
      removeOrphans(orphanCandidates, excludingConsumer: nodeId, graph: graph)
    }

    fuseCrossFrameTensorAccumulateGemm(graph: graph)
  }

  /// Attempts to match the backward matmul pattern where one mul input is an
  /// `expandAxis` node (from sumAxis backward) and the other is a broadcast
  /// view chain from the forward pass.
  private static func matchBackwardGemm(
    mulNode: Node,
    input0Node: Node,
    input1Node: Node,
    axis: Int,
    axisM: Int,
    axisN: Int,
    M: Int,
    N: Int,
    K: Int,
    graph: Graph
  ) -> (leftSource: NodeID, rightSource: NodeID, transA: Bool, transB: Bool,
    expandNodeId: NodeID, viewIds: [NodeID])?
  {
    let inputNodes = [input0Node, input1Node]
    guard let expandIdx = inputNodes.firstIndex(where: {
      if case .expandAxis = $0.op { return true }; return false
    }) else { return nil }

    guard let expandNode = graph.nodes[mulNode.inputs[expandIdx]],
      case .expandAxis(_, let expandAxisPos) = expandNode.op,
      expandNode.inputs.count == 1
    else { return nil }

    let expandSource = expandNode.inputs[0]
    guard let expandSourceNode = graph.nodes[expandSource],
      case .tensor(let expandSrcShape) = expandSourceNode.shape,
      expandSrcShape.count == 2
    else { return nil }
    // The GEMM reads its inputs' physical memory. A VIEW as the expand source (e.g. the
    // transpose(reshape(...)) adjoint of a matmul's right operand, flowing into the matmul
    // that produced that operand: x @ (n @ c)) is not laid out as its logical [r, c] shape,
    // and reading it raw gave wrong gradients. Leave such patterns to the generic path.
    if expandSourceNode.op.isMemorylessView { return nil }

    // The expand axis must not be the reduce axis (they'd cancel out)
    let remaining = [0, 1, 2].filter { $0 != expandAxisPos }
    guard remaining.contains(axis) else { return nil }

    // Trace the non-expandAxis input through view chain to its 2D source.
    // The source might be 1D (e.g., Tensor(data).reshape([K,N]) has a 1D tensorRef),
    // so we track the nearest 2D shape seen in the chain for shape comparison.
    let otherIdx = 1 - expandIdx
    let (otherSource, otherViewIds, otherHasTranspose, otherNearest2D) = traceViewChain(
      from: mulNode.inputs[otherIdx], graph: graph)
    guard isPlainViewChain(otherViewIds, source: otherSource, graph: graph) else { return nil }

    // Use the traced source's shape if 2D, otherwise fall back to the nearest 2D shape in the chain
    let otherSrcShape: [Int]
    if let node = graph.nodes[otherSource],
      case .tensor(let shape) = node.shape, shape.count == 2
    {
      otherSrcShape = shape
    } else if let nearest = otherNearest2D {
      otherSrcShape = nearest
    } else {
      return nil
    }

    // Determine if expandAxis source is LEFT (owns M_out) or RIGHT (owns N_out).
    // The expandAxis inserts a dim at expandAxisPos. The two remaining 3D positions
    // map to the 2D source's dims. We check which remaining position corresponds to
    // the GEMM's M axis to decide if the expand source is left or right.
    let expandOtherAxis = remaining.first { $0 != axis }!
    let expandIsLeft = (expandOtherAxis == axisM)

    // Determine transposes using axis mapping (works for all matrix sizes including square).
    //
    // The expandAxis source maps its 2D dims to 3D positions `remaining[0]` and `remaining[1]`.
    // GEMM left expects [M, K] -> dim0=axisM, dim1=axis.
    // GEMM right expects [K, N] -> dim0=axis, dim1=axisN.
    //
    // If the expand source is LEFT, check if remaining[0]==axisM (no transpose) or ==axis (transpose).
    // For the OTHER input, use shape comparison + view chain transpose info.
    let expandTranspose: Bool
    if expandIsLeft {
      expandTranspose = (remaining[0] != axisM)
    } else {
      expandTranspose = (remaining[0] != axis)
    }

    let transA: Bool
    let transB: Bool
    let leftSource: NodeID
    let rightSource: NodeID

    if expandIsLeft {
      leftSource = expandSource
      rightSource = otherSource
      transA = expandTranspose
      guard let tb = needsTranspose(
        sourceShape: otherSrcShape, expected: [K, N],
        viewChainHasTranspose: otherHasTranspose)
      else { return nil }
      transB = tb
    } else {
      leftSource = otherSource
      rightSource = expandSource
      transB = expandTranspose
      guard let ta = needsTranspose(
        sourceShape: otherSrcShape, expected: [M, K],
        viewChainHasTranspose: otherHasTranspose)
      else { return nil }
      transA = ta
    }

    return (leftSource, rightSource, transA, transB, mulNode.inputs[expandIdx], otherViewIds)
  }

  /// Remove orphaned nodes that have no consumers besides the excluded node.
  /// Candidates are removed to a fixed point: the source GEMM is consumed by
  /// its view chain, so it only becomes an orphan once the views are gone (a
  /// single source-first pass left a dead per-frame GEMM that was still
  /// emitted, writing into a reused cell).
  private static func removeOrphans(
    _ candidates: [NodeID], excludingConsumer: NodeID?, graph: Graph
  ) {
    let candidateSet = Set(candidates)
    var consumerCount: [NodeID: Int] = [:]
    for (id, node) in graph.nodes where id != excludingConsumer {
      for input in node.inputs where candidateSet.contains(input) {
        consumerCount[input, default: 0] += 1
      }
    }
    var ready = candidates.filter { (consumerCount[$0] ?? 0) == 0 }
    while let id = ready.popLast() {
      guard let node = graph.nodes.removeValue(forKey: id) else { continue }
      graph.nodeToTensor.removeValue(forKey: id)
      for input in node.inputs where candidateSet.contains(input) {
        consumerCount[input, default: 0] -= 1
        if consumerCount[input] == 0 { ready.append(input) }
      }
    }
  }

  /// Rewrites `tensorAccumulate(cell, gemm(...))` into a deterministic two-pass reduction.
  ///
  /// **Problem**: Backward parameter gradients for matmul sum per-frame GEMM results across
  /// all frames into a single gradient tensor. `tensorAccumulate` uses atomic adds, whose
  /// ordering varies between runs, producing non-deterministic floating-point results.
  ///
  /// **Solution**: Two-pass chunked reduction with fixed summation order:
  /// 1. `gemmChunkPartials` — groups frames into chunks of 64. Each chunk accumulates its
  ///    frames' GEMM tiles into one partial `[chunkCount, M, N]` tensor. Dispatched as
  ///    `tilesM × tilesN × chunkCount` threadgroups (one chunk per z-index).
  /// 2. `chunkPartialsReduceToCell` — one thread per output element sums partials across
  ///    chunks in fixed order `[0..chunkCount)`, then writes to the target cell. No atomics.
  ///
  /// Chunking (vs. a single kernel looping all frames) preserves GPU occupancy: multiple
  /// threadgroups work on different frame ranges in parallel.
  ///
  /// **Match conditions**:
  /// - node is `tensorAccumulate(targetCell)` with one input
  /// - that input traces through view-only ops to a `.gemm(...)` source
  /// - the traced gemm output has no other non-view consumers
  ///
  /// Typical trigger site is frame-based backward parameter gradients:
  /// per-frame gemm output reduced across frames into a single gradient tensor.
  private static func fuseCrossFrameTensorAccumulateGemm(graph: Graph) {
    struct Match {
      let nodeId: NodeID
      let targetCell: CellID
      let sourceNodeId: NodeID
      let viewNodeIds: [NodeID]
      let outputHasTranspose: Bool
      let gemmInputs: [NodeID]
      let M: Int
      let N: Int
      let K: Int
      let transA: Bool
      let transB: Bool
      /// When non-nil, the source GEMM was `.gemmStaged` with these block dims;
      /// rewrite to `.gemmStagedChunkPartials`. When nil, rewrite to `.gemmChunkPartials`.
      let stagedBlock: (blockM: Int, blockN: Int, blockK: Int)?
    }

    var matches: [Match] = []
    for nodeId in graph.nodes.keys.sorted() {
      guard let node = graph.nodes[nodeId] else { continue }
      guard case .tensorAccumulate(let targetCell) = node.op,
        node.inputs.count == 1
      else { continue }

      let (sourceNodeId, viewNodeIds, outputHasTranspose, _) = traceViewChain(
        from: node.inputs[0], graph: graph)
      guard let gemmNode = graph.nodes[sourceNodeId],
        gemmNode.inputs.count == 2
      else { continue }

      let M: Int, N: Int, K: Int, transA: Bool, transB: Bool
      let stagedBlock: (blockM: Int, blockN: Int, blockK: Int)?
      switch gemmNode.op {
      case .gemm(let m, let n, let k, let ta, let tb):
        M = m; N = n; K = k; transA = ta; transB = tb
        stagedBlock = nil
      case .gemmStaged(let m, let n, let k, let ta, let tb, let bM, let bN, let bK):
        M = m; N = n; K = k; transA = ta; transB = tb
        stagedBlock = (bM, bN, bK)
      default: continue
      }

      let hasOtherConsumer = graph.nodes.values.contains {
        $0.id != nodeId && !viewNodeIds.contains($0.id) && $0.inputs.contains(sourceNodeId)
      }
      // Keep semantics simple: only rewrite when this accumulate is the sole compute consumer.
      // If gemm has another real consumer, it must remain materialized as a normal tensor.
      guard !hasOtherConsumer else { continue }

      matches.append(
        Match(
          nodeId: nodeId,
          targetCell: targetCell,
          sourceNodeId: sourceNodeId,
          viewNodeIds: viewNodeIds,
          outputHasTranspose: outputHasTranspose,
          gemmInputs: gemmNode.inputs,
          M: M,
          N: N,
          K: K,
          transA: transA,
          transB: transB,
          stagedBlock: stagedBlock
        ))
    }

    // Fixed chunk size for now. We can tune or gate this later with a cost model.
    let chunkSize = 64
    let chunkCount = max(1, (graph.maxFrameCount + chunkSize - 1) / chunkSize)

    for match in matches {
      // Skip if rewritten by an earlier transform.
      guard let node = graph.nodes[match.nodeId],
        case .tensorAccumulate = node.op
      else { continue }

      let partialOp: LazyOp
      if let block = match.stagedBlock {
        partialOp = .gemmStagedChunkPartials(
          match.M, match.N, match.K, match.transA, match.transB, chunkSize, chunkCount,
          block.blockM, block.blockN, block.blockK)
      } else {
        partialOp = .gemmChunkPartials(
          match.M, match.N, match.K, match.transA, match.transB, chunkSize, chunkCount)
      }
      // Keep node ids in dependency order (block formation's BPTT tail
      // ordering relies on it): the partials take the accumulate's id, which
      // is above its GEMM inputs, and the reduce is a new node after them.
      // Rewriting the accumulate in place as the reduce left it BELOW its
      // own (new) input, and the reduce ran before the partials existed.
      let partialNodeId = match.nodeId
      let orderingDeps = node.temporalDependencies
      graph.nodes[partialNodeId] = Node(id: partialNodeId, op: partialOp, inputs: match.gemmInputs)
      graph.nodes[partialNodeId]?.shape = .tensor([chunkCount, match.M, match.N])
      let reduceNodeId = graph.n(
        .chunkPartialsReduceToCell(
          match.targetCell, match.M, match.N, chunkCount, match.outputHasTranspose),
        [partialNodeId], shape: .scalar)
      graph.nodes[reduceNodeId]?.temporalDependencies = orderingDeps
      // Whatever depended on the accumulate now depends on the reduce.
      graph.replaceUses([partialNodeId: reduceNodeId])
      graph.gradientSideEffects = graph.gradientSideEffects.map { $0 == partialNodeId ? reduceNodeId : $0 }
      if graph.materializeNodes.remove(partialNodeId) != nil { graph.materializeNodes.insert(reduceNodeId) }

      // The partials read the GEMM's inputs directly; the old source and its
      // view chain are now dead.
      removeOrphans(
        [match.sourceNodeId] + match.viewNodeIds, excludingConsumer: nil, graph: graph)
    }
  }
}
