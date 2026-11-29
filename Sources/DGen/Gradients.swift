import Foundation

// MARK: - Gradient Computation (tinygrad-style)
//
// Instead of emitting backward IR directly, we build new graph nodes.
// This means:
// - One emission path (forward handles everything)
// - Gradients are just more LazyOps in the graph
// - Block scheduling doesn't need to know about "forward" vs "backward"
// - Parallelization falls out naturally from tensor ops
//
// For temporal operations (historyRead/historyWrite), we use gradient carry cells
// to pass gradients backwards through time, similar to BPTT.

extension Graph {

  /// Get or create a gradient carry cell for a history cell
  public func getGradCarryCell(for historyCellId: CellID) -> CellID {
    if let existing = gradCarryCells[historyCellId] {
      return existing
    }
    // Tensor-registered history cells (e.g. batched biquad state) need a
    // width-W carry cell with its own tensor registration so carry
    // reads/writes address one slot per element.
    if let historyTensorId = cellToTensor[historyCellId],
      let historyTensor = tensors[historyTensorId]
    {
      let width = Swift.max(1, historyTensor.shape.reduce(1, *))
      let carryCell = alloc(vectorWidth: width)
      gradCarryCells[historyCellId] = carryCell
      persistentCells.insert(carryCell)
      let tensorId = nextTensorId
      nextTensorId += 1
      tensors[tensorId] = Tensor(id: tensorId, shape: historyTensor.shape, cellId: carryCell)
      cellToTensor[carryCell] = tensorId
      tensorGradCarryCells.insert(carryCell)
      return carryCell
    }
    let carryCell = alloc()
    gradCarryCells[historyCellId] = carryCell
    // Carry cells are read/written via memoryRead/memoryWrite across kernels,
    // which the buffer-reuse liveness analysis does not track. Without this,
    // remapVectorMemorySlots can alias a carry cell onto live gradient storage
    // (e.g. a param's grad-accumulation cell or spectral gradTime cells).
    persistentCells.insert(carryCell)
    return carryCell
  }

  /// Compute gradients by building new nodes in the graph.
  /// Returns a mapping from original forward nodes to their gradient nodes.
  ///
  /// - Parameters:
  ///   - loss: The loss node (root of backward pass)
  ///   - targets: Set of nodes we want gradients for (e.g., parameters)
  /// - Returns: Dictionary mapping forward NodeID -> gradient NodeID
  public func computeGradients(loss: NodeID, targets: Set<NodeID>) -> [NodeID: NodeID] {
    hasComputedGradients = true
    var grads: [NodeID: NodeID] = [:]
    gradientSideEffects = []

    // Detached-pitch policy: any node used as a phasor frequency input is a
    // gradient sink at EVERY use, not just at the phasor edge. The same
    // value node typically also feeds pitch-derived side computations
    // (e.g. the PolyBLEP transition width dt = freq/samplerate); training
    // on those residual gradients lets Adam's normalized steps walk tuning
    // params audibly off pitch with no corrective signal.
    var frequencySinks: Set<NodeID> = []
    if DGenGradientConfig.detachPhasorFrequency,
      ProcessInfo.processInfo.environment["DGEN_NO_FREQ_SINKS"] == nil
    {
      for (_, node) in nodes {
        switch node.op {
        case .phasor, .deterministicPhasor:
          frequencySinks.formUnion(node.inputs)
        default:
          break
        }
      }
    }

    // Record first backward node ID so unreachable pure backward nodes (e.g.
    // gradients created for constant or non-target inputs) can be pruned below.
    let firstBackwardNodeId = next

    // Seed: gradient of loss w.r.t. itself = 1.0
    grads[loss] = n(.constant(1.0), [])

    // History writes are temporal side effects: their stored value affects
    // the loss through FUTURE frames' historyRead even when the write
    // node's own output is unconsumed (the natural `(write-history ...)`
    // statement form). The reverse walk would prune such nodes, their
    // backward would never read the gradient carry cell, and the temporal
    // recursion would silently truncate — wrong-sign coefficient gradients
    // for any state filter not written in the pass-through-consuming idiom
    // (docs/BIQUAD_BPTT_GRADIENT_BUG.md, SVF lisp-macro reproducer).
    // Treat every pure historyWrite as an additional backward root with a
    // zero seed; consumed writes just add their downstream gradient on top.
    var historyWriteRoots: [NodeID] = []
    for (id, node) in nodes {
      if case .historyWrite = node.op { historyWriteRoots.append(id) }
    }
    historyWriteRoots.sort()
    for writeId in historyWriteRoots where grads[writeId] == nil {
      grads[writeId] = n(.constant(0.0), [])
    }

    // Walk in reverse topological order
    let (reverseOrder, relevantHistoryCells, cutTargets, onTargetPath) = reverseTopologicalOrder(
      from: [loss] + historyWriteRoots, targets: targets)
    for nodeId in reverseOrder {
      guard let upstreamGrad = grads[nodeId],
        let node = nodes[nodeId]
      else { continue }

      // For ops that store per-frame data in cells (like spectralLossFFT), the backward
      // pass needs to run AFTER the forward op. We sequence gradOutput with nodeId
      // to create this ordering dependency.
      let sequencedGrad: NodeID
      switch node.op {
      case .spectralLossFFT, .spectralLossFFTBatched:
        sequencedGrad = n(.seq, [nodeId, upstreamGrad])
      default:
        sequencedGrad = upstreamGrad
      }
      let inputGrads = node.op.backward(graph: self, node: node, gradOutput: sequencedGrad)

      // Accumulate gradients (as graph nodes, not values!) only for inputs that
      // can reach a target or relevant history cell.
      for (inputId, grad) in zip(node.inputs, inputGrads) {
        guard let grad = grad else { continue }
        if frequencySinks.contains(inputId) { continue }
        if onTargetPath[inputId] != true { continue }

        if let existing = grads[inputId] {
          grads[inputId] = n(.add, [existing, grad])
        } else {
          grads[inputId] = grad
        }
      }
    }

    // A target whose only routes to the loss run through zero-derivative inputs is cut from the
    // walk; its gradient is still defined (zero), so callers reading it see zeros, not nothing.
    for target in cutTargets.sorted() where grads[target] == nil {
      grads[target] = zeroGradient(self, matching: target)
    }

    // BPTT: Create carry cell writes for historyRead nodes.
    // historyRead has no graph inputs, so it's pruned from reverseTopologicalOrder
    // and its backward never runs. But the gradient w.r.t. historyRead's output
    // (accumulated in grads[]) is the temporal carry that should be written to the
    // carry cell for the previous frame to read. A history whose written value no target
    // reaches carries no gradient: its read may still pick up a gradient from an on-path
    // consumer, but no backward ever reads that carry, so it is skipped.
    // Sorted: this allocates carry cells and nodes, so dictionary order would
    // give the same graph different ids/kernels per build (cache misses).
    // Several reads of one cell (the same state used in separate expressions)
    // each hold part of the carry: their gradients are summed into one write,
    // since a write per read would keep only the last.
    var readGrads: [CellID: NodeID] = [:]
    for nodeId in nodes.keys.sorted() {
      guard let node = nodes[nodeId] else { continue }
      if case .historyRead(let cellId) = node.op, relevantHistoryCells.contains(cellId),
        let gradNodeId = grads[nodeId]
      {
        readGrads[cellId] = readGrads[cellId].map { n(.add, [$0, gradNodeId]) } ?? gradNodeId
      }
    }
    for (cellId, gradNodeId) in readGrads.sorted(by: { $0.key < $1.key }) {
      let carryCell = getGradCarryCell(for: cellId)
      let zero = n(.seq, [gradNodeId, n(.constant(0.0), [])])
      let writeNode = n(.memoryWrite(carryCell), [zero, gradNodeId])
      addGradientSideEffect(writeNode)
    }

    // Prune pure backward nodes that cannot reach any target gradient or side effect
    // (e.g., `mul`/`sum` gradients created by `op.backward` for constant inputs).
    // Without this, dead tensor-shaped backward nodes survive DCE and force forward
    // and BPTT kernels to materialize hundreds of unused frame-aware arrays to memory.
    pruneDeadBackwardNodes(since: firstBackwardNodeId, targets: targets, grads: grads)

    return grads
  }

  private static func isPureBackwardOp(_ op: LazyOp) -> Bool {
    if DeadCodeEliminationPass.isPure(op) { return true }
    switch op {
    case .sum, .sumAxis, .maxAxis, .meanAxis,
      .expand, .expandAxis, .expandView, .reshape, .transpose, .shrink, .pad,
      .repeatView, .asStrided, .seq:
      return true
    default:
      return false
    }
  }

  private func pruneDeadBackwardNodes(
    since firstBackwardNodeId: NodeID, targets: Set<NodeID>, grads: [NodeID: NodeID]
  ) {
    var roots: [NodeID] = []
    for target in targets {
      if let g = grads[target] { roots.append(g) }
    }
    roots.append(contentsOf: gradientSideEffects)
    for (id, node) in nodes where id >= firstBackwardNodeId {
      if nodeToTensor[id] != nil || !Self.isPureBackwardOp(node.op) {
        roots.append(id)
      }
    }
    var live = Set<NodeID>()
    var stack = roots
    while let id = stack.popLast() {
      guard id >= firstBackwardNodeId, live.insert(id).inserted, let node = nodes[id] else {
        continue
      }
      stack.append(contentsOf: node.allDependencies)
    }
    for id in Array(nodes.keys) where id >= firstBackwardNodeId && !live.contains(id) {
      nodes.removeValue(forKey: id)
    }
  }

  /// Add a side-effect node that should execute during gradient computation
  public func addGradientSideEffect(_ nodeId: NodeID) {
    gradientSideEffects.append(nodeId)
  }

  /// Compute reverse topological order from loss, only including nodes on paths to targets,
  /// the history cells whose state depends on a target, and the targets cut from the walk.
  ///
  /// A node is on a target path when a target reaches it through inputs with a nonzero
  /// derivative (`LazyOp.hasZeroDerivative`). A historyRead counts as a target when its cell is
  /// relevant: some write to the cell stores an on-path value. Its accumulated gradient is then
  /// the BPTT temporal carry, and writes whose input is a historyRead (biquad x/y state chaining)
  /// must stay in the walk or the recursion silently truncates (docs/BIQUAD_BPTT_GRADIENT_BUG.md).
  /// A history no target reaches (a filter over noise with fixed coefficients) holds a constant
  /// w.r.t. every target, so its reverse-time adjoint is skipped: it is exactly zero, and it is a
  /// frame-sequential backward block. Relevance can enter a recurrence through a read that sorts
  /// before its write, so it is iterated to a fixed point; it only grows, so at most one pass per
  /// history cell plus one.
  ///
  /// `cutTargets` are reached targets that no gradient can reach: every route from the roots
  /// crosses a zero-derivative input (e.g. a param read only through `floor` or a comparison).
  private func reverseTopologicalOrder(from roots: [NodeID], targets: Set<NodeID>)
    -> (order: [NodeID], relevantHistoryCells: Set<CellID>, cutTargets: Set<NodeID>,
        onTargetPath: [NodeID: Bool])
  {
    let topo = topologicalOrder(from: roots)
    var relevantCells = Set<CellID>()
    var onTargetPath: [NodeID: Bool] = [:]
    var changed = true
    while changed {
      changed = false
      for nodeId in topo {
        guard let node = nodes[nodeId], onTargetPath[nodeId] != true else { continue }
        var on = targets.contains(nodeId)
        if case .historyRead(let cell) = node.op, relevantCells.contains(cell) { on = true }
        if !on {
          on = node.inputs.indices.contains { i in
            !node.op.hasZeroDerivative(input: i) && onTargetPath[node.inputs[i]] == true
          }
        }
        onTargetPath[nodeId] = on
        guard on else { continue }
        switch node.op {
        case .historyWrite(let cell), .historyReadWrite(let cell):
          if relevantCells.insert(cell).inserted { changed = true }
        default:
          break
        }
      }
    }
    // Nodes a gradient can reach from the roots: down on-path nodes, over nonzero-derivative
    // edges. A reached target outside this set has an identically zero gradient.
    var live = Set<NodeID>()
    var stack = roots.filter { onTargetPath[$0] == true }
    while let nodeId = stack.popLast() {
      guard live.insert(nodeId).inserted, let node = nodes[nodeId] else { continue }
      for (i, input) in node.inputs.enumerated()
      where !node.op.hasZeroDerivative(input: i) && onTargetPath[input] == true {
        stack.append(input)
      }
    }
    let cutTargets = targets.filter { onTargetPath[$0] != nil && !live.contains($0) }
    var order = topo.filter { onTargetPath[$0] == true }
    order.reverse()
    return (order, relevantCells, cutTargets, onTargetPath)
  }

  /// Standard topological sort from one or more root nodes.
  private func topologicalOrder(from roots: [NodeID]) -> [NodeID] {
    var visited = Set<NodeID>()
    var order: [NodeID] = []

    func visit(_ nodeId: NodeID) {
      if visited.contains(nodeId) { return }
      visited.insert(nodeId)

      if let node = nodes[nodeId] {
        for input in node.inputs {
          visit(input)
        }
      }
      order.append(nodeId)
    }

    for root in roots {
      visit(root)
    }
    return order
  }
}

// MARK: - LazyOp Backward Rules

/// Builds the O(N) reverse scan used by stateful accumulator-style operators.
///
/// Both `phasor` and `accum` return the state *before* applying the current
/// frame's increment. Therefore the increment gradient is the exclusive suffix
/// sum of future output gradients. A reset at frame n discards increment n and
/// cuts all contributions from frames after n, while output n still contributes
/// to the state entering that frame.
private func temporalIncrementGradient(
  graph g: Graph,
  node: Node,
  gradOutput: NodeID,
  scaleBySampleRate: Bool
) -> NodeID {
  let shape: Shape
  switch node.shape ?? .scalar {
  case .scalar:
    shape = []
  case .tensor(let tensorShape):
    shape = tensorShape
  }
  let elementCount = max(1, shape.reduce(1, *))
  let gradCell = g.alloc(vectorWidth: g.maxFrameCount * elementCount)
  let resetCell = g.alloc(vectorWidth: g.maxFrameCount)
  let outputCell = g.alloc(vectorWidth: g.maxFrameCount * elementCount)
  // These tapes are read and written by separate kernels. Raw memory-cell
  // dependencies are intentionally outside ordinary tensor liveness analysis,
  // so keep buffer reuse from aliasing them onto other live gradient storage.
  g.persistentCells.formUnion([gradCell, resetCell, outputCell])

  let store = g.n(
    .temporalGradStore(
      gradCell: gradCell,
      resetCell: resetCell,
      elementCount: elementCount),
    [gradOutput, node.inputs[1]])
  g.addGradientSideEffect(store)

  let scan = g.n(
    .temporalGradScan(
      gradCell: gradCell,
      resetCell: resetCell,
      outputCell: outputCell,
      elementCount: elementCount),
    [store])

  return g.n(
    .temporalGradRead(
      outputCell: outputCell,
      shape: shape,
      scaleBySampleRate: scaleBySampleRate),
    [scan],
    shape: shape.isEmpty ? .scalar : .tensor(shape))
}

/// Build an exact zero gradient with the same value shape as `input`.
///
/// A scalar zero broadcasts correctly inside elementwise derivative expressions,
/// but it is not a valid final gradient for a tensor parameter: tensor gradient
/// accumulation requires an actual tensor node. Non-differentiable operations
/// therefore need shape-preserving zeros rather than bare scalar constants.
private func zeroGradient(_ g: Graph, matching input: NodeID) -> NodeID {
  let zero = g.n(.constant(0.0), [])
  guard let inputNode = g.nodes[input], case .tensor(let shape) = inputNode.shape else {
    return zero
  }
  return g.n(.expand(shape), [zero])
}

extension LazyOp {

  /// Returns gradient NodeIDs for each input (nil = no gradient / non-differentiable).
  /// This builds NEW nodes in the graph rather than emitting IR directly.
  /// Whether input `i`'s derivative is identically zero: `backward` below returns a zero for it
  /// (`zeroGradient` or a constant 0). The reverse walk uses this to prune; keep the two in step
  /// when a backward rule changes.
  func hasZeroDerivative(input i: Int) -> Bool {
    switch self {
    case .gt, .gte, .lt, .lte, .eq, .and, .or, .xor, .sign, .floor, .ceil, .round, .detach,
      .circuitNewton, .circuitNewtonPort:
      return true
    case .gswitch, .selector:
      return i == 0
    case .mod, .latch:
      return i == 1
    case .modulatedParam:
      return i > 0
    default:
      return false
    }
  }

  func backward(graph g: Graph, node: Node, gradOutput: NodeID) -> [NodeID?] {
    switch self {

    // MARK: Binary Arithmetic

    case .add:
      // d(x+y)/dx = 1, d(x+y)/dy = 1
      // When broadcasting, need to sum along broadcast dimensions
      let lhs = node.inputs[0]
      let rhs = node.inputs[1]
      var gradLhs = gradOutput
      var gradRhs = gradOutput

      if let lhsNode = g.nodes[lhs], let rhsNode = g.nodes[rhs] {
        gradLhs = reduceBroadcastGradient(g, grad: gradOutput, toShape: lhsNode.shape)
        gradRhs = reduceBroadcastGradient(g, grad: gradOutput, toShape: rhsNode.shape)
      }

      return [gradLhs, gradRhs]

    case .sub:
      // d(x-y)/dx = 1, d(x-y)/dy = -1
      // When broadcasting, need to sum along broadcast dimensions
      let lhs = node.inputs[0]
      let rhs = node.inputs[1]
      let negGrad = g.n(.neg, [gradOutput])
      var gradLhs = gradOutput
      var gradRhs = negGrad

      if let lhsNode = g.nodes[lhs], let rhsNode = g.nodes[rhs] {
        gradLhs = reduceBroadcastGradient(g, grad: gradOutput, toShape: lhsNode.shape)
        gradRhs = reduceBroadcastGradient(g, grad: negGrad, toShape: rhsNode.shape)
      }

      return [gradLhs, gradRhs]

    case .mul:
      // d(x*y)/dx = y * grad, d(x*y)/dy = x * grad
      // When broadcasting, need to sum along broadcast dimensions
      let lhs = node.inputs[0]
      let rhs = node.inputs[1]
      var gradLhs = g.n(.mul, [rhs, gradOutput])
      var gradRhs = g.n(.mul, [lhs, gradOutput])

      // Reduce gradients to match input shapes (handles broadcasting)
      if let lhsNode = g.nodes[lhs], let rhsNode = g.nodes[rhs] {
        gradLhs = reduceBroadcastGradient(g, grad: gradLhs, toShape: lhsNode.shape)
        gradRhs = reduceBroadcastGradient(g, grad: gradRhs, toShape: rhsNode.shape)
      }

      return [gradLhs, gradRhs]

    case .div:
      // d(x/y)/dx = grad / y
      // d(x/y)/dy = -grad * x / y^2 = -grad * (x/y) / y
      // When broadcasting, need to sum along broadcast dimensions
      let lhs = node.inputs[0]
      let rhs = node.inputs[1]
      var gradLhs = g.n(.div, [gradOutput, rhs])
      // For rhs: -grad * lhs / (rhs * rhs)
      let rhsSquared = g.n(.mul, [rhs, rhs])
      let lhsOverRhsSq = g.n(.div, [lhs, rhsSquared])
      let negGrad = g.n(.neg, [gradOutput])
      var gradRhs = g.n(.mul, [negGrad, lhsOverRhsSq])

      // Reduce gradients to match input shapes (handles broadcasting)
      if let lhsNode = g.nodes[lhs], let rhsNode = g.nodes[rhs] {
        gradLhs = reduceBroadcastGradient(g, grad: gradLhs, toShape: lhsNode.shape)
        gradRhs = reduceBroadcastGradient(g, grad: gradRhs, toShape: rhsNode.shape)
      }

      return [gradLhs, gradRhs]

    case .mod:
      // d(fmod(a,b))/da ~ 1, d/db ~ 0 (for DSP wrapping)
      return [gradOutput, zeroGradient(g, matching: node.inputs[1])]

    case .pow:
      // d(x^y)/dx = y * x^(y-1) * grad
      // d(x^y)/dy = x^y * ln(x) * grad
      let base = node.inputs[0]
      let exp = node.inputs[1]
      let one = g.n(.constant(1.0), [])
      let expMinusOne = g.n(.sub, [exp, one])
      let powExpM1 = g.n(.pow, [base, expMinusOne])
      let gradBase = g.n(.mul, [g.n(.mul, [exp, powExpM1]), gradOutput])

      let powXY = g.n(.pow, [base, exp])
      let lnBase = g.n(.log, [base])
      let gradExp = g.n(.mul, [g.n(.mul, [powXY, lnBase]), gradOutput])
      return [gradBase, gradExp]

    case .atan2:
      // d(atan2(y,x))/dy = x / (x^2 + y^2) * grad
      // d(atan2(y,x))/dx = -y / (x^2 + y^2) * grad
      let y = node.inputs[0]
      let x = node.inputs[1]
      let xSq = g.n(.mul, [x, x])
      let ySq = g.n(.mul, [y, y])
      let denom = g.n(.add, [xSq, ySq])
      let gradY = g.n(.mul, [g.n(.div, [x, denom]), gradOutput])
      let negY = g.n(.neg, [y])
      let gradX = g.n(.mul, [g.n(.div, [negY, denom]), gradOutput])
      return [gradY, gradX]

    case .min:
      // d(min(x,y))/dx = (x <= y) ? grad : 0
      // d(min(x,y))/dy = (y < x) ? grad : 0
      let x = node.inputs[0]
      let y = node.inputs[1]
      let zero = g.n(.constant(0.0), [])
      let xLeY = g.n(.lte, [x, y])
      let yLtX = g.n(.lt, [y, x])
      let gradX = g.n(.gswitch, [xLeY, gradOutput, zero])
      let gradY = g.n(.gswitch, [yLtX, gradOutput, zero])
      return [gradX, gradY]

    case .max:
      // d(max(x,y))/dx = (x >= y) ? grad : 0
      // d(max(x,y))/dy = (y > x) ? grad : 0
      let x = node.inputs[0]
      let y = node.inputs[1]
      let zero = g.n(.constant(0.0), [])
      let xGeY = g.n(.gte, [x, y])
      let yGtX = g.n(.gt, [y, x])
      let gradX = g.n(.gswitch, [xGeY, gradOutput, zero])
      let gradY = g.n(.gswitch, [yGtX, gradOutput, zero])
      return [gradX, gradY]

    case .mse:
      // loss = (a - b)^2
      // d/da = 2*(a-b) * grad
      // d/db = -2*(a-b) * grad
      let a = node.inputs[0]
      let b = node.inputs[1]
      let diff = g.n(.sub, [a, b])
      let two = g.n(.constant(2.0), [])
      let twoDiff = g.n(.mul, [two, diff])
      let gradA = g.n(.mul, [twoDiff, gradOutput])
      let gradB = g.n(.neg, [g.n(.mul, [twoDiff, gradOutput])])
      return [gradA, gradB]

    // MARK: Unary Math

    case .neg:
      // d(-x)/dx = -grad
      return [g.n(.neg, [gradOutput])]

    case .detach:
      // Stop-gradient (e.g. implicit-function-theorem tricks around a solve).
      return [nil]
    case .circuitNewton, .circuitNewtonPort:
      return Array(repeating: nil, count: node.inputs.count)

    case .abs:
      // d(|x|)/dx = sign(x) * grad
      let x = node.inputs[0]
      let signX = g.n(.sign, [x])
      return [g.n(.mul, [signX, gradOutput])]

    case .sign:
      // sign is not differentiable (zero gradient)
      return [zeroGradient(g, matching: node.inputs[0])]

    case .sin:
      // d(sin(x))/dx = cos(x) * grad
      let x = node.inputs[0]
      let cosX = g.n(.cos, [x])
      return [g.n(.mul, [cosX, gradOutput])]

    case .cos:
      // d(cos(x))/dx = -sin(x) * grad
      let x = node.inputs[0]
      let sinX = g.n(.sin, [x])
      let negSinX = g.n(.neg, [sinX])
      let grad = g.n(.mul, [negSinX, gradOutput])
      return [grad]

    case .tan:
      // d(tan(x))/dx = 1/cos^2(x) * grad = sec^2(x) * grad
      let x = node.inputs[0]
      let cosX = g.n(.cos, [x])
      let cosXSq = g.n(.mul, [cosX, cosX])
      let one = g.n(.constant(1.0), [])
      let secSq = g.n(.div, [one, cosXSq])
      return [g.n(.mul, [secSq, gradOutput])]

    case .atan:
      // d(atan(x))/dx = 1/(1+x^2) * grad
      let x = node.inputs[0]
      let one = g.n(.constant(1.0), [])
      let xSq = g.n(.mul, [x, x])
      let denom = g.n(.add, [one, xSq])
      return [g.n(.mul, [g.n(.div, [one, denom]), gradOutput])]

    case .tanh:
      // d(tanh(x))/dx = (1 - tanh^2(x)) * grad
      let x = node.inputs[0]
      let tanhX = g.n(.tanh, [x])
      let tanhSq = g.n(.mul, [tanhX, tanhX])
      let one = g.n(.constant(1.0), [])
      let oneMinusTanhSq = g.n(.sub, [one, tanhSq])
      return [g.n(.mul, [oneMinusTanhSq, gradOutput])]

    case .exp:
      // d(exp(x))/dx = exp(x) * grad
      let x = node.inputs[0]
      let expX = g.n(.exp, [x])
      return [g.n(.mul, [expX, gradOutput])]

    case .log:
      // d(ln(x))/dx = (1/x) * grad
      let x = node.inputs[0]
      return [g.n(.div, [gradOutput, x])]

    case .log10:
      // d(log10(x))/dx = 1/(x * ln(10)) * grad
      let x = node.inputs[0]
      let ln10 = g.n(.constant(2.302585092994046), [])
      let xTimesLn10 = g.n(.mul, [x, ln10])
      return [g.n(.div, [gradOutput, xTimesLn10])]

    case .sqrt:
      // d(sqrt(x))/dx = 1/(2*sqrt(x)) * grad
      let x = node.inputs[0]
      let sqrtX = g.n(.sqrt, [x])
      let two = g.n(.constant(2.0), [])
      let twoSqrtX = g.n(.mul, [two, sqrtX])
      return [g.n(.div, [gradOutput, twoSqrtX])]

    case .floor, .ceil, .round:
      // Not differentiable, gradient = 0
      return [zeroGradient(g, matching: node.inputs[0])]

    // MARK: Comparisons (non-differentiable)

    case .gt, .gte, .lt, .lte, .eq:
      return node.inputs.map { zeroGradient(g, matching: $0) }

    // MARK: Control Flow

    case .gswitch:
      // gswitch(cond, x, y) = cond ? x : y
      // d/dcond = 0 (non-differentiable)
      // d/dx = cond ? grad : 0
      // d/dy = cond ? 0 : grad
      let cond = node.inputs[0]
      let zero = g.n(.constant(0.0), [])
      let gradX = g.n(.gswitch, [cond, gradOutput, zero])
      let gradY = g.n(.gswitch, [cond, zero, gradOutput])
      return [zeroGradient(g, matching: cond), gradX, gradY]

    case .selector:
      // selector(mode, options...) -> gradient flows to selected option only.
      // Forward is 1-indexed (see IRBuilder+Math.selector and the renderers):
      // mode <= 0 yields 0, option k is selected when mode == k+1. So input i
      // (option i-1) is selected when mode == i.
      guard node.inputs.count >= 2 else { return [] }
      let mode = node.inputs[0]
      let zero = g.n(.constant(0.0), [])

      var grads: [NodeID?] = [zeroGradient(g, matching: mode)]  // mode has zero gradient
      for i in 1..<node.inputs.count {
        let selectorValue = g.n(.constant(Float(i)), [])
        let isSelected = g.n(.eq, [mode, selectorValue])
        let gradOption = g.n(.gswitch, [isSelected, gradOutput, zero])
        grads.append(gradOption)
      }
      return grads

    case .modulatedParam:
      // Host modulation routing is not part of the training surface.
      // Preserve gradient flow to the base parameter and treat active/depth lanes
      // as non-differentiable controls.
      return node.inputs.enumerated().map { index, input in
        index == 0 ? gradOutput : zeroGradient(g, matching: input)
      }

    case .mix:
      // mix(x, y, t) = x * (1-t) + y * t
      // d/dx = (1-t) * grad
      // d/dy = t * grad
      // d/dt = (y - x) * grad
      let x = node.inputs[0]
      let y = node.inputs[1]
      let t = node.inputs[2]
      let one = g.n(.constant(1.0), [])
      let oneMinusT = g.n(.sub, [one, t])
      let gradX = g.n(.mul, [oneMinusT, gradOutput])
      let gradY = g.n(.mul, [t, gradOutput])
      let yMinusX = g.n(.sub, [y, x])
      let gradT = g.n(.mul, [yMinusX, gradOutput])
      return [gradX, gradY, gradT]

    // MARK: Tensor Reductions

    case .sum:
      // d(sum(x))/dx[i] = grad for all i (broadcast)
      // Note: We return the scalar gradient directly instead of using expand.
      // Downstream ops (like peekRow) that need the gradient for tensor elements
      // can use this scalar directly since the gradient is uniform across all elements.
      // This avoids the tensor allocation timing issue where computeGradients runs
      // before allocateTensorOutputs.

      // TODO - the comment above seems sketchy, investigate if this is correct
      if let nodeInput = g.nodes[node.inputs[0]],
        case .tensor(let shape) = nodeInput.shape
      {
        let expand = g.n(.expand(shape), [gradOutput])
        return [expand]
      }
      return [gradOutput]
    case .sumAxis(let axis):
      // Gradient broadcasts back along the reduced axis
      guard let inputNode = g.nodes[node.inputs[0]],
        case .tensor(let inputShape) = inputNode.shape
      else {
        return [gradOutput]
      }
      // Expand gradient back to input shape along the reduced axis
      return [g.n(.expandAxis(inputShape, axis), [gradOutput])]

    case .maxAxis(let axis):
      // Gradient flows only to max element(s), split evenly on ties:
      // mask = (input == max_expanded), normMask = mask / sum(mask, axis), grad = normMask * grad_expanded
      guard let inputNode = g.nodes[node.inputs[0]],
        case .tensor(let inputShape) = inputNode.shape
      else {
        return [gradOutput]
      }
      let input = node.inputs[0]
      let maxExpanded = g.n(.expandAxis(inputShape, axis), [node.id])
      let mask = g.n(.eq, [input, maxExpanded])
      let tieCount = try! g.sum(mask, axis: axis)
      let tieExpanded = g.n(.expandAxis(inputShape, axis), [tieCount])
      let normMask = g.n(.div, [mask, tieExpanded])
      let gradExpanded = g.n(.expandAxis(inputShape, axis), [gradOutput])
      return [g.n(.mul, [normMask, gradExpanded])]

    case .meanAxis(let axis):
      // Gradient is uniformly distributed: grad_input = grad_output / axis_size, broadcast back
      guard let inputNode = g.nodes[node.inputs[0]],
        case .tensor(let inputShape) = inputNode.shape
      else {
        return [gradOutput]
      }
      let scale = g.n(.constant(1.0 / Float(inputShape[axis])))
      let scaled = g.n(.mul, [gradOutput, scale])
      return [g.n(.expandAxis(inputShape, axis), [scaled])]

    // MARK: Tensor Shape Operations

    case .reshape(_):
      // Gradient needs to be reshaped back to original shape
      guard let inputNode = g.nodes[node.inputs[0]],
        case .tensor(let origShape) = inputNode.shape
      else {
        return [gradOutput]
      }
      return [g.n(.reshape(origShape), [gradOutput])]

    case .asStrided(let outShape, let strides):
      // Scatter-add: every window element accumulates its grad into the input position it
      // read, overlaps summing. Built from views + adds for pool-shaped views (`pool`,
      // `windows`); any other strided view on a gradient path is a hard error.
      guard let inputNode = g.nodes[node.inputs[0]],
        case .tensor(let origShape) = inputNode.shape
      else {
        return [gradOutput]
      }
      if let tid = g.nodeToTensor[node.id], let t = g.tensors[tid],
        case .asStrided(_, _, let offset, _)? = t.transforms.last, offset != 0
      {
        fatalError("asStrided backward: offset \(offset) views are not differentiable")
      }
      guard
        let grad = g.poolViewGradient(
          gradOutput, inputShape: origShape, outShape: outShape, strides: strides)
      else {
        fatalError(
          "asStrided backward: only pool-shaped views ([...batch, o..., k...] over a row-major "
            + "input) are differentiable; got shape \(outShape) strides \(strides) over \(origShape)")
      }
      return [grad]

    case .transpose(let perm):
      // Inverse permutation for gradient
      let inversePerm = invertPermutation(perm)
      return [g.n(.transpose(inversePerm), [gradOutput])]

    case .shrink(let ranges):
      // Gradient needs to be padded back
      guard let inputNode = g.nodes[node.inputs[0]],
        case .tensor(let origShape) = inputNode.shape
      else {
        return [gradOutput]
      }
      // Convert shrink ranges to pad amounts
      let padAmounts = ranges.enumerated().map { (i, range) -> (Int, Int) in
        if let r = range {
          return (r.0, origShape[i] - r.1)
        } else {
          return (0, 0)
        }
      }
      return [g.n(.pad(padAmounts), [gradOutput])]

    case .pad(let amounts):
      // Gradient needs to be shrunk
      guard let inputNode = g.nodes[node.inputs[0]],
        case .tensor(let origShape) = inputNode.shape
      else {
        return [gradOutput]
      }
      // Convert pad amounts to shrink ranges
      let shrinkRanges: [(Int, Int)?] = amounts.enumerated().map { (i, amt) in
        return (amt.0, origShape[i] + amt.0)
      }
      return [g.n(.shrink(shrinkRanges), [gradOutput])]

    case .expand, .expandAxis:
      // expand backward is sum along expanded dimensions
      // For now, return the gradient (TODO: implement proper reduction)
      return [gradOutput]

    case .expandView(let targetShape):
      // expandView backward: sum along dimensions that were expanded (size-1 -> larger)
      // For each dim where input was 1 and output is > 1, we need to sum the gradients
      guard let inputNode = g.nodes[node.inputs[0]],
        case .tensor(let inputShape) = inputNode.shape
      else {
        return [gradOutput]
      }

      // Find which axes were expanded (input size 1 -> target size > 1)
      var result = gradOutput
      for (axis, (inSize, outSize)) in zip(inputShape, targetShape).enumerated().reversed() {
        if inSize == 1 && outSize > 1 {
          // This dimension was broadcast - need to sum gradients along it
          result = try! g.sum(result, axis: axis)
        }
      }
      // sumAxis removes dimensions, but we need to keep them as size-1.
      // Reducing every axis of a rank-1 broadcast ([1] -> [B]) yields a SCALAR
      // `.sum` node; reshape is a tensor view and silently mis-reads a scalar
      // (wrong gradients, sumAxis emission failures inside recurrences), so a
      // scalar is lifted with `.expand` (scalar -> tensor broadcast) instead.
      if case .tensor = g.nodes[result]?.shape {
        result = g.n(.reshape(inputShape), [result])
      } else {
        result = g.n(.expand(inputShape), [result])
      }
      return [result]

    case .repeatView(_):
      // repeatView backward: sum over the repeated tiles to get gradient for original
      // For now, return the gradient (TODO: implement proper reduction for repeated dims)
      return [gradOutput]

    // MARK: Stateful Operations

    case .phasor(_):
      if DGenGradientConfig.detachPhasorFrequency {
        // Stop-gradient policy (see DGenGradientConfig): identity forward,
        // no gradient through the frequency (or reset) input.
        return [nil, nil]
      }
      let gradFreq = temporalIncrementGradient(
        graph: g,
        node: node,
        gradOutput: gradOutput,
        scaleBySampleRate: true)
      let zero = g.n(.constant(0.0), [])
      return [gradFreq, zero]

    case .deterministicPhasor:
      if DGenGradientConfig.detachPhasorFrequency {
        return node.inputs.map { _ in nil }
      }
      // d(phase)/d(freq) = frameIndex / sampleRate
      // Similar to phasor but stateless
      let sampleRate = g.n(.hostSampleRate, [])
      return [g.n(.gradDeterministicPhasor, [gradOutput, sampleRate])]

    case .accum(_):
      if DGenGradientConfig.detachAccumInputs {
        return node.inputs.map { _ in nil }
      }
      let gradIncrement = temporalIncrementGradient(
        graph: g,
        node: node,
        gradOutput: gradOutput,
        scaleBySampleRate: false)
      let zero = g.n(.constant(0.0), [])
      // inputs: [increment, reset, min, max]
      return [gradIncrement, zero, zero, zero]

    case .eventLatch(_):
      // event-hold graphs reject automatic differentiation before this runs.
      let zero = g.n(.constant(0.0), [])
      return [zero, zero]

    case .latch(_):
      // Gradient flows through value when condition was true
      // inputs: [value, condition]
      let cond = node.inputs[1]
      let zero = g.n(.constant(0.0), [])
      let gradValue = g.n(.gswitch, [g.n(.gt, [cond, zero]), gradOutput, zero])
      return [gradValue, zero]

    case .historyRead:
      // historyRead has no graph inputs, so no gradients to return.
      // The carry cell write for BPTT is handled in computeGradients() after
      // the main loop, using the accumulated gradient from grads[historyRead].
      return []

    case .historyWrite(let cellId):
      // historyWrite is pass-through: it stores the input AND outputs it.
      // The gradient for the input is gradOutput (from downstream loss) PLUS
      // the temporal carry gradient (from future timestep's historyRead.backward).
      let carryCell = g.getGradCarryCell(for: cellId)
      // Use seq to order the carry read AFTER gradOutput, ensuring the memoryRead
      // node is a backward node (nodeId > lastForwardNodeId) and stays in the
      // BPTT block alongside other backward ops. It is also sequenced after the
      // write itself, so it varies per frame even when gradOutput does not (a
      // statement-form write's zero seed): a frame-invariant carry read would be
      // hoisted out of the reverse-time loop and read the carry only once.
      let anchored = g.n(.seq, [node.id, gradOutput])
      let zero = g.n(.seq, [anchored, g.n(.constant(0.0), [])])
      // Read gradient from carry cell (from future timestep)
      let carryGrad = g.n(.memoryRead(carryCell), [zero])
      // Pass through downstream gradient + temporal carry
      return [g.n(.add, [gradOutput, carryGrad])]

    case .historyReadWrite(let cellId):
      // Combined read/write - stores gradOutput to carry, reads carry as input gradient
      let carryCell = g.getGradCarryCell(for: cellId)
      let zero = g.n(.constant(0.0), [])
      // Read current carry (from future)
      let carryGrad = g.n(.memoryRead(carryCell), [zero])
      // Store gradOutput for previous timestep
      _ = g.n(.memoryWrite(carryCell), [zero, gradOutput])
      return [carryGrad]

    // MARK: I/O and Constants

    case .constant(_), .hostSampleRate, .blockStart, .changed:
      return []  // No inputs

    case .input(_):
      return []  // Leaf node

    case .output(_):
      return [gradOutput]  // Pass through

    case .param(_):
      return []  // Leaf node (but we want gradients FOR these)

    case .tensorRef(_):
      // TensorRef is a tensor parameter
      // Gradients for tensor parameters are handled via gradCarryCells
      // which are populated by ops like peekRow that read from this tensor
      return []  // Leaf node

    case .seq:
      // Detect bufferView pattern: seq(memoryWrite(cellId), ..., tensorRef(tensorId))
      // where tensor.cellId == memoryWrite's cellId
      if node.inputs.count >= 2,
        let firstNode = g.nodes[node.inputs[0]],
        let lastNode = g.nodes[node.inputs[node.inputs.count - 1]],
        case .memoryWrite(let cellId) = firstNode.op,
        case .tensorRef(let tensorId) = lastNode.op,
        let tensor = g.tensors[tensorId],
        tensor.cellId == cellId,
        case .tensor(let shape) = lastNode.shape
      {
        // bufferView backward: convert tensor gradient → scalar (lanes == 1) or [lanes] gradient
        let lanes = g.laneRingStride(firstNode) != nil ? shape[0] : 1
        let windowSize = lanes > 1 ? shape[1] : shape.reduce(1, *)
        let totalElems = lanes * windowSize

        // Hop-based buffers only produce a window per hop, so the gradient
        // tape needs one slot per hop, not per frame (see frameAwareCellHops).
        let hopRate = g.nodeHopRate[node.id]
        let hop = hopRate?.0 ?? 1
        let gradSlots = hop > 1 ? (g.maxFrameCount + hop - 1) / hop : g.maxFrameCount

        // Allocate frame-indexed gradient cell
        let gradCell = g.allocFrameAware(tensorSize: totalElems, frameCount: gradSlots)
        g.frameAwareCellHops[gradCell] = hop > 1 ? hop : nil

        // Phase 1: Store gradient tensor elements to frame-indexed cell
        let storeOp = g.n(
          .bufferViewGradStore(gradCell: gradCell, windowSize: totalElems),
          [gradOutput])
        g.addGradientSideEffect(storeOp)

        // Phase 2: Read per-frame gradient (cross-frame sum, per lane when lanes > 1)
        let readOp = g.n(
          .bufferViewGradRead(gradCell: gradCell, windowSize: windowSize, lanes: lanes),
          [storeOp],
          shape: lanes > 1 ? .tensor([lanes]) : .scalar)

        // Gradient goes to memoryWrite (input 0), zero for others
        let zero = g.n(.constant(0.0), [])
        return node.inputs.enumerated().map { (i, _) in
          i == 0 ? readOp : zero
        }
      }

      // Default: gradient flows only to the last input
      let zero = g.n(.constant(0.0), [])
      return node.inputs.enumerated().map { (i, _) in
        i == node.inputs.count - 1 ? gradOutput : zero
      }

    // MARK: Memory Operations

    case .memoryRead(_):
      // Gradient for offset is zero
      return [g.n(.constant(0.0), [])]

    case .memoryWrite(_):
      // inputs: [offset, value]
      let zero = g.n(.constant(0.0), [])
      return [zero, gradOutput]

    case .memoryAccumulate(_):
      // inputs: [offset, value] - same as memoryWrite
      let zero = g.n(.constant(0.0), [])
      return [zero, gradOutput]

    case .memoryCellSum(_, _):
      // memoryCellSum is a reduction op - no input nodes to propagate gradients to
      // The gradient flows to the memory cell contents which are handled separately
      return []

    case .tensorAccumulate(_):
      // tensorAccumulate is a side-effect op for gradient accumulation
      // No gradients to propagate through it
      return [nil]

    // MARK: Noise (non-differentiable)

    case .noise(_):
      return [g.n(.constant(0.0), [])]

    case .tensorNoise(_, _, _):
      // Tensor noise is non-differentiable, same as scalar noise.
      return []

    case .hopTensorNoise(_, _, _):
      return []

    case .delayLine(_, _, _, _, _):
      // Non-differentiable for now (same stance as spectrumDelay): the
      // forward ring indexing has no registered adjoint.
      return []

    case .spectrumDelay(_, _, _, _, _):
      return []

    case .spectrumDelayMod(_, _, _, _, _):
      return []

    case .click(_):
      return [g.n(.constant(0.0), [])]

    // MARK: Complex operations - need special handling

    case .conv1d(_), .conv2d(_):
      // Convolution gradients are complex - would need dedicated nodes
      // For now, return nil (not yet supported in graph form)
      return node.inputs.map { _ in nil }

    case .cumsum(_):
      // Inference-only for now (backward would be a reverse-cumsum scan).
      return node.inputs.map { _ in nil }

    case .gather:
      // Inference-only for now (backward would scatter-add into the source tensor;
      // indices are intentionally non-differentiable).
      return node.inputs.map { _ in nil }

    case .spectralLossFFT(
      let windowSize, let hop, _, let useLogMagnitude, let useSmoothLogMagnitude, let lossMode,
      let windowCell,
      let fft1Cell, let fft2Cell, let mag1Cell, let mag2Cell, _):
      // FFT-based spectral loss backward pass using O(N log N) IFFT
      // Reads the forward pass's per-frame FFT/magnitude cells directly,
      // avoiding the O(N²) DFT recomputation of GradInline.
      let sig1 = node.inputs[0]
      let sig2 = node.inputs[1]
      // inputs[2..5] are precomputed tensor refs: hann, twRe, twIm, bitRev
      let twReNode = node.inputs[3]
      let twImNode = node.inputs[4]
      let bitRevNode = node.inputs[5]
      let hopCounter = node.inputs.count > 6 ? node.inputs[6] : nil
      let fftSize = windowSize * 2
      let numHopWindows = hop > 1 ? (g.maxFrameCount + hop - 1) / hop : g.maxFrameCount

      // Allocate per-hop-window gradient spectrum cells (complex: real + imag)
      let gradSpec1Cell = g.alloc(vectorWidth: fftSize * numHopWindows)
      let gradSpec2Cell = g.alloc(vectorWidth: fftSize * numHopWindows)

      // Allocate per-hop-window time-domain gradient cells
      let gradTime1Cell = g.alloc(vectorWidth: numHopWindows * windowSize)
      let gradTime2Cell = g.alloc(vectorWidth: numHopWindows * windowSize)

      // Step 1: Compute gradient w.r.t. complex spectrum from forward's stored data
      // sig1/sig2 are ordering-only inputs — they ensure GradSpec runs after the
      // forward FFT (which also depends on sig1/sig2) in the topological sort
      var gradSpecInputs: [NodeID] = [gradOutput, sig1, sig2]
      if let hopCounter { gradSpecInputs.append(hopCounter) }
      let gradSpec = g.n(
        .spectralLossFFTGradSpec(
          windowSize: windowSize,
          hop: hop,
          useLogMagnitude: useLogMagnitude,
          useSmoothLogMagnitude: useSmoothLogMagnitude,
          lossMode: lossMode,
          fft1Cell: fft1Cell,
          fft2Cell: fft2Cell,
          mag1Cell: mag1Cell,
          mag2Cell: mag2Cell,
          gradSpec1Cell: gradSpec1Cell,
          gradSpec2Cell: gradSpec2Cell
        ), gradSpecInputs)

      g.addGradientSideEffect(gradSpec)

      // Step 2: IFFT gradient spectrum → time-domain gradients
      // Pass precomputed twiddle/bitrev tensors for table-lookup IFFT
      var gradIFFTInputs: [NodeID] = [gradSpec, twReNode, twImNode, bitRevNode]
      if let hopCounter { gradIFFTInputs.append(hopCounter) }
      let gradIFFT = g.n(
        .spectralLossFFTGradIFFT(
          windowSize: windowSize,
          hop: hop,
          gradSpec1Cell: gradSpec1Cell,
          gradSpec2Cell: gradSpec2Cell,
          gradTime1Cell: gradTime1Cell,
          gradTime2Cell: gradTime2Cell,
          windowCell: windowCell
        ), gradIFFTInputs)

      g.addGradientSideEffect(gradIFFT)

      // Step 3: Read the gradient for the current frame's sample
      var gradReadInputs: [NodeID] = [gradIFFT]
      if let hopCounter { gradReadInputs.append(hopCounter) }
      let gradPassResult = g.n(
        .spectralLossFFTGradRead(
          windowSize: windowSize,
          hop: hop,
          gradTime1Cell: gradTime1Cell,
          gradTime2Cell: gradTime2Cell
        ), gradReadInputs)

      let grad2Node = g.n(
        .spectralLossFFTGradRead2(
          windowSize: windowSize,
          hop: hop,
          gradTime2Cell: gradTime2Cell
        ), gradReadInputs)

      // Gradients: sig1, sig2 get time-domain gradients; tensor refs (hann, twRe, twIm, bitRev) and
      // hop counter are non-differentiable
      var result: [NodeID?] = [gradPassResult, grad2Node]
      for _ in 2..<node.inputs.count { result.append(nil) }
      return result

    case .spectralLossFFTGradSpec(_, _, _, _, _, _, _, _, _, _, _):
      // Gradient ops don't need their own gradients
      return node.inputs.map { _ in nil }

    case .spectralLossFFTGradIFFT(_, _, _, _, _, _, _):
      // Gradient ops don't need their own gradients
      return node.inputs.map { _ in nil }

    case .spectralLossFFTGradInline(_, _, _, _, _, _):
      // Gradient ops don't need their own gradients
      return node.inputs.map { _ in nil }

    case .spectralLossFFTGradRead(_, _, _, _):
      // Gradient read ops don't need their own gradients
      return node.inputs.map { _ in nil }

    case .spectralLossFFTGradRead2(_, _, _):
      // Gradient read ops don't need their own gradients
      return node.inputs.map { _ in nil }

    case .spectralLossFFTBatchedReduce:
      // Forward reduce is an identity link for gradients: d(meanReduce)/d(writePass) = 1.
      return [gradOutput]

    case .spectralLossFFTBatched(
      let windowSize, let batchSize, let hop, _, let useLogMagnitude, let lossMode, let windowCell,
      let fft1Cell, let fft2Cell, let mag1Cell, let mag2Cell, _):
      // Batched FFT spectral loss backward - same 3-step chain as scalar version
      let sig1 = node.inputs[0]
      let sig2 = node.inputs[1]
      let twReNode = node.inputs[3]
      let twImNode = node.inputs[4]
      let bitRevNode = node.inputs[5]
      let hopCounter = node.inputs.count > 6 ? node.inputs[6] : nil
      let fftSize = windowSize * 2
      let numHopWindows = hop > 1 ? (g.maxFrameCount + hop - 1) / hop : g.maxFrameCount

      // Allocate per-hop-window gradient spectrum cells scaled by B
      let gradSpec1Cell = g.alloc(vectorWidth: fftSize * batchSize * numHopWindows)
      let gradSpec2Cell = g.alloc(vectorWidth: fftSize * batchSize * numHopWindows)

      // Allocate per-hop-window time-domain gradient cells scaled by B
      let gradTime1Cell = g.alloc(vectorWidth: windowSize * batchSize * numHopWindows)
      let gradTime2Cell = g.alloc(vectorWidth: windowSize * batchSize * numHopWindows)

      // Allocate output cells for [B] gradient tensors (per-frame, NOT hop-compressed)
      let gradOutput1Cell = g.alloc(vectorWidth: batchSize * g.maxFrameCount)
      let gradOutput2Cell = g.alloc(vectorWidth: batchSize * g.maxFrameCount)

      // Step 1: Compute gradient w.r.t. complex spectrum
      var gradSpecInputs: [NodeID] = [gradOutput, sig1, sig2]
      if let hopCounter { gradSpecInputs.append(hopCounter) }
      let gradSpec = g.n(
        .spectralLossFFTBatchedGradSpec(
          windowSize: windowSize,
          batchSize: batchSize,
          hop: hop,
          useLogMagnitude: useLogMagnitude,
          lossMode: lossMode,
          fft1Cell: fft1Cell,
          fft2Cell: fft2Cell,
          mag1Cell: mag1Cell,
          mag2Cell: mag2Cell,
          gradSpec1Cell: gradSpec1Cell,
          gradSpec2Cell: gradSpec2Cell
        ), gradSpecInputs)

      g.addGradientSideEffect(gradSpec)

      // Step 2: IFFT gradient spectrum → time-domain gradients
      var gradIFFTInputs: [NodeID] = [gradSpec, twReNode, twImNode, bitRevNode]
      if let hopCounter { gradIFFTInputs.append(hopCounter) }
      let gradIFFT = g.n(
        .spectralLossFFTBatchedGradIFFT(
          windowSize: windowSize,
          batchSize: batchSize,
          hop: hop,
          gradSpec1Cell: gradSpec1Cell,
          gradSpec2Cell: gradSpec2Cell,
          gradTime1Cell: gradTime1Cell,
          gradTime2Cell: gradTime2Cell,
          windowCell: windowCell
        ), gradIFFTInputs)

      g.addGradientSideEffect(gradIFFT)

      // Step 3: Read [B] gradients for each signal
      var gradReadInputs: [NodeID] = [gradIFFT]
      if let hopCounter { gradReadInputs.append(hopCounter) }
      let gradPassResult = g.n(
        .spectralLossFFTBatchedGradRead(
          windowSize: windowSize,
          batchSize: batchSize,
          hop: hop,
          gradTime1Cell: gradTime1Cell,
          gradTime2Cell: gradTime2Cell,
          outputCell: gradOutput1Cell
        ), gradReadInputs, shape: .tensor([batchSize]))

      // Register outputCell as this node's tensor so downstream readInput finds it
      do {
        let tid = g.nextTensorId
        g.nextTensorId += 1
        g.tensors[tid] = Tensor(id: tid, shape: [batchSize], cellId: gradOutput1Cell)
        g.nodeToTensor[gradPassResult] = tid
        g.frameAwareCells[gradOutput1Cell] = (tensorSize: batchSize, frameCount: g.maxFrameCount)
      }

      let grad2Node = g.n(
        .spectralLossFFTBatchedGradRead2(
          windowSize: windowSize,
          batchSize: batchSize,
          hop: hop,
          gradTime2Cell: gradTime2Cell,
          outputCell: gradOutput2Cell
        ), gradReadInputs, shape: .tensor([batchSize]))

      // Register outputCell as this node's tensor so downstream readInput finds it
      do {
        let tid = g.nextTensorId
        g.nextTensorId += 1
        g.tensors[tid] = Tensor(id: tid, shape: [batchSize], cellId: gradOutput2Cell)
        g.nodeToTensor[grad2Node] = tid
        g.frameAwareCells[gradOutput2Cell] = (tensorSize: batchSize, frameCount: g.maxFrameCount)
      }

      var result: [NodeID?] = [gradPassResult, grad2Node]
      for _ in 2..<node.inputs.count { result.append(nil) }
      return result

    case .spectralLossFFTBatchedGradSpec(_, _, _, _, _, _, _, _, _, _, _):
      return node.inputs.map { _ in nil }

    case .spectralLossFFTBatchedGradIFFT(_, _, _, _, _, _, _, _):
      return node.inputs.map { _ in nil }

    case .spectralLossFFTBatchedGradRead(_, _, _, _, _, _):
      return node.inputs.map { _ in nil }

    case .spectralLossFFTBatchedGradRead2(_, _, _, _, _):
      return node.inputs.map { _ in nil }

    case .acceleratedFFT, .acceleratedIFFT, .phaseVocoderPitchShift:
      // Accelerate-based FFT/IFFT are not differentiable (no backward rule).
      // Use tensorFFT/tensorIFFT for trainable pipelines.
      return node.inputs.map { _ in nil }

    case .partitionedSpectralConvolve:
      // Convolution reverb is not a trainable op — ring buffer state spans hops
      // and complicates BPTT. Return no-gradient for all inputs.
      return node.inputs.map { _ in nil }

    case .selectRow:
      // selectRow(tensor2D, rowIndex) -> 1D tensor [numCols]
      // Gradient uses frame-indexed storage for determinism (no atomics in write phase)
      guard node.inputs.count == 2 else {
        return [nil, nil]
      }

      let tensorInput = node.inputs[0]
      guard let inputNode = g.nodes[tensorInput],
        case .tensor(let shape) = inputNode.shape,
        shape.count == 2
      else {
        let zero = g.n(.constant(0.0), [])
        return [nil, zero]
      }

      let numRows = shape[0]
      let numCols = shape[1]
      let totalSize = numRows * numCols

      let gradCell = getOrCreateGradCell(g, tensorInput: tensorInput, totalSize: totalSize)

      // Allocate frame-indexed storage for deterministic gradient accumulation
      let gradWriteCell = g.alloc(vectorWidth: g.maxFrameCount * numCols)
      let rowIdxCell = g.alloc(vectorWidth: g.maxFrameCount)

      // Phase 1: Write gradients to frame-indexed storage (no atomics)
      let rowIndex = node.inputs[1]
      let writeOp = g.n(
        .selectRowGradWrite(
          gradWriteCell: gradWriteCell,
          rowIdxCell: rowIdxCell,
          numRows: numRows,
          numCols: numCols
        ), [gradOutput, rowIndex])
      g.addGradientSideEffect(writeOp)

      // Phase 2: Reduce across frames (sums to gradCell)
      let reduceOp = g.n(
        .selectRowGradReduce(
          gradWriteCell: gradWriteCell,
          rowIdxCell: rowIdxCell,
          gradCell: gradCell,
          numRows: numRows,
          numCols: numCols,
          maxFrameCount: g.maxFrameCount
        ), [writeOp])
      g.addGradientSideEffect(reduceOp)

      let sequencedGrad = createSequencedGradTensor(
        g, gradCell: gradCell, shape: shape, afterOp: reduceOp)
      let zero = g.n(.constant(0.0), [])
      return [sequencedGrad, zero]

    case .selectRowGradWrite(_, _, _, _), .selectRowGradReduce(_, _, _, _, _, _):
      // Gradient ops don't need their own gradients
      return node.inputs.map { _ in nil }

    case .sampleInline(_, let numRows, let remainingShape):
      // sampleInline(tensorND, index) -> tensor with remainingShape
      // Gradient scatters to both floor and ceil rows with interpolation weights
      guard node.inputs.count == 2 else {
        return [nil, nil]
      }

      let tensorInput = node.inputs[0]
      guard let inputNode = g.nodes[tensorInput],
        case .tensor(let shape) = inputNode.shape,
        shape.count >= 2
      else {
        let zero = g.n(.constant(0.0), [])
        return [nil, zero]
      }

      let remainingSize = remainingShape.reduce(1, *)
      let totalSize = numRows * remainingSize

      let gradCell = getOrCreateGradCell(g, tensorInput: tensorInput, totalSize: totalSize)

      // Allocate frame-indexed storage
      let floorGradCell = g.alloc(vectorWidth: g.maxFrameCount * remainingSize)
      let ceilGradCell = g.alloc(vectorWidth: g.maxFrameCount * remainingSize)
      let rowIdxCell = g.alloc(vectorWidth: g.maxFrameCount * 2)
      let fracCell = g.alloc(vectorWidth: g.maxFrameCount)

      // Phase 1: Write weighted gradients to frame-indexed storage
      let rowIndex = node.inputs[1]
      let writeOp = g.n(
        .sampleGradWrite(
          floorGradCell: floorGradCell,
          ceilGradCell: ceilGradCell,
          rowIdxCell: rowIdxCell,
          fracCell: fracCell,
          numRows: numRows,
          remainingShape: remainingShape,
          maxFrameCount: g.maxFrameCount
        ), [gradOutput, rowIndex])
      g.addGradientSideEffect(writeOp)

      // Phase 2: Reduce across frames
      let reduceOp = g.n(
        .sampleGradReduce(
          floorGradCell: floorGradCell,
          ceilGradCell: ceilGradCell,
          rowIdxCell: rowIdxCell,
          fracCell: fracCell,
          gradCell: gradCell,
          numRows: numRows,
          remainingShape: remainingShape,
          maxFrameCount: g.maxFrameCount
        ), [writeOp])
      g.addGradientSideEffect(reduceOp)

      let sequencedGrad = createSequencedGradTensor(
        g, gradCell: gradCell, shape: shape, afterOp: reduceOp)
      let zero = g.n(.constant(0.0), [])
      return [sequencedGrad, zero]

    case .sampleGradWrite(_, _, _, _, _, _, _), .sampleGradReduce(_, _, _, _, _, _, _, _),
      .peekGradWrite(_, _, _, _, _, _, _), .peekGradReduce(_, _, _, _, _, _, _),
      .overlapAddGradStore(_), .overlapAddGradGather(_, _, _, _),
      .bufferViewGradStore(_, _), .bufferViewGradRead(_, _, _):
      // Gradient ops don't need their own gradients
      return node.inputs.map { _ in nil }

    case .overlapAdd(let windowSize, let hopSize, _, _, _):
      // overlapAdd backward: two-phase gradient (store per-frame grad, then gather)
      guard let tensorInput = node.inputs.first,
        let inputNode = g.nodes[tensorInput],
        case .tensor(let shape) = inputNode.shape
      else { return [nil] }

      let totalSize = shape.reduce(1, *)

      // Phase 1: Store output gradient per frame
      let gradStoreCell = g.alloc(vectorWidth: g.maxFrameCount)
      let storeOp = g.n(
        .overlapAddGradStore(gradStoreCell: gradStoreCell),
        [gradOutput])
      g.addGradientSideEffect(storeOp)

      // Phase 2: Gather into gradient tensor (frame-aware). The gathered
      // gradient only exists on hop boundaries, so store one slot per hop
      // and tag the gather (and the tensor read of its result) with the
      // forward chain's hop rate so the whole backward tensor chain is
      // scheduled hop-based instead of frame-based zero-padding.
      // The tape layout, the writer and the reader must all agree: only slice
      // per-hop when the upstream chain actually runs at this hop rate.
      let hopRate = findUpstreamHopRate(g, from: tensorInput)
      let hopGated = hopSize > 1 && hopRate?.0 == hopSize
      let gradSlots = hopGated ? (g.maxFrameCount + hopSize - 1) / hopSize : g.maxFrameCount
      let gradInputCell = g.allocFrameAware(tensorSize: totalSize, frameCount: gradSlots)
      g.frameAwareCellHops[gradInputCell] = hopGated ? hopSize : nil
      // This tape is the head of the backward chain and holds one adjoint per
      // hop tick. overlapAdd only consumed the tick frames, so the adjoint on
      // every other frame is zero — a frame-rate reader must not hold the
      // tick's value forward. See `Graph.frameAwareCellScatter`.
      if hopGated { g.frameAwareCellScatter.insert(gradInputCell) }

      let gatherOp = g.n(
        .overlapAddGradGather(
          windowSize: windowSize, hopSize: hopSize,
          gradStoreCell: gradStoreCell, gradInputCell: gradInputCell),
        [storeOp])
      g.addGradientSideEffect(gatherOp)

      // Return gradient tensor sequenced after gather
      let sequencedGrad = createSequencedGradTensor(
        g, gradCell: gradInputCell, shape: shape, afterOp: gatherOp)
      if hopGated, let hopRate {
        g.nodeHopRate[gatherOp] = hopRate
        g.nodeHopRate[sequencedGrad] = hopRate
      }
      return [sequencedGrad]

    case .peek:
      // peek(tensor, index, channel) -> interpolated scalar read
      guard node.inputs.count == 3 else {
        return [nil, nil, nil]
      }

      let tensorInput = node.inputs[0]
      guard let inputNode = g.nodes[tensorInput],
        case .tensor(let originalShape) = inputNode.shape
      else {
        let zero = g.n(.constant(0.0), [])
        return [nil, zero, zero]
      }
      let shape = originalShape.count == 1 ? [originalShape[0], 1] : originalShape

      let channelSize = shape[0]
      let numChannels = shape[1]
      let totalSize = channelSize * numChannels

      // Get or create gradient cell for this tensor
      let gradCell = getOrCreateGradCell(g, tensorInput: tensorInput, totalSize: totalSize)
      let zero = g.n(.constant(0.0), [])

      // Two-phase write+reduce:
      // 1) write per-frame grad + interpolation metadata
      // 2) reduce over frames to build tensor gradient
      let gradWriteCell = g.alloc(vectorWidth: g.maxFrameCount)
      let floorPosCell = g.alloc(vectorWidth: g.maxFrameCount)
      let nextPosCell = g.alloc(vectorWidth: g.maxFrameCount)
      let fracCell = g.alloc(vectorWidth: g.maxFrameCount)

      let writeOp = g.n(
        .peekGradWrite(
          gradWriteCell: gradWriteCell,
          floorPosCell: floorPosCell,
          nextPosCell: nextPosCell,
          fracCell: fracCell,
          channelSize: channelSize,
          numChannels: numChannels,
          maxFrameCount: g.maxFrameCount
        ),
        [gradOutput, node.inputs[1], node.inputs[2]]
      )
      g.addGradientSideEffect(writeOp)

      let reduceOp = g.n(
        .peekGradReduce(
          gradWriteCell: gradWriteCell,
          floorPosCell: floorPosCell,
          nextPosCell: nextPosCell,
          fracCell: fracCell,
          gradCell: gradCell,
          totalSize: totalSize,
          maxFrameCount: g.maxFrameCount
        ),
        [writeOp]
      )
      g.addGradientSideEffect(reduceOp)

      let sequencedGrad = createSequencedGradTensor(
        g,
        gradCell: gradCell,
        shape: originalShape,
        afterOp: reduceOp
      )
      return [sequencedGrad, zero, zero]

    // MARK: Logical ops (non-differentiable)

    case .and, .or, .xor:
      return node.inputs.map { zeroGradient(g, matching: $0) }

    // MARK: Non-differentiable compute ops

    case .gradDeterministicPhasor,
      .temporalGradStore, .temporalGradScan, .temporalGradRead,
      .gemm(_, _, _, _, _), .sumMulAxis0,
      .gemmStaged(_, _, _, _, _, _, _, _),
      .gemmSmall(_, _, _, _, _),
      .gemmChunkPartials(_, _, _, _, _, _, _),
      .gemmStagedChunkPartials(_, _, _, _, _, _, _, _, _, _),
      .chunkPartialsReduceToCell(_, _, _, _, _):
      return node.inputs.map { _ in nil }
    }
  }

  /// Helper to invert a permutation
  private func invertPermutation(_ perm: [Int]) -> [Int] {
    var inverse = Array(repeating: 0, count: perm.count)
    for (i, p) in perm.enumerated() {
      inverse[p] = i
    }
    return inverse
  }

  /// Get or create a gradient cell for a tensor input.
  /// For direct tensorRefs, uses gradCarryCells to share gradient storage.
  /// For intermediate results, allocates a fresh cell.
  private func getOrCreateGradCell(
    _ g: Graph,
    tensorInput: NodeID,
    totalSize: Int
  ) -> CellID {
    if let tensorId = g.nodeToTensor[tensorInput],
      let tensor = g.tensors[tensorId]
    {
      if let existing = g.gradCarryCells[tensor.cellId] {
        return existing
      }
      let gradCell = g.alloc(vectorWidth: totalSize)
      g.gradCarryCells[tensor.cellId] = gradCell
      return gradCell
    }
    return g.alloc(vectorWidth: totalSize)
  }

  /// Create a tensor backed by gradCell and return a tensorRef sequenced after the given op.
  /// This ensures the gradient is computed before reading.
  /// Walk up the graph from `start` looking for a node tagged with an explicit
  /// hop rate (e.g. a hop-based bufferView). Used by backward construction to
  /// inherit the forward chain's hop counter for hop-gated gradient scheduling.
  private func findUpstreamHopRate(_ g: Graph, from start: NodeID) -> (Int, NodeID)? {
    var visited: Set<NodeID> = []
    var queue: [NodeID] = [start]
    var steps = 0
    while let current = queue.popLast() {
      steps += 1
      if steps > 65536 {
        assertionFailure(
          "findUpstreamHopRate: search bail-out after \(steps) steps; hop scheduling lost")
        return nil
      }
      if !visited.insert(current).inserted { continue }
      if let rate = g.nodeHopRate[current] { return rate }
      if let node = g.nodes[current] {
        queue.append(contentsOf: node.inputs)
      }
    }
    return nil
  }

  private func createSequencedGradTensor(
    _ g: Graph,
    gradCell: CellID,
    shape: [Int],
    afterOp: NodeID
  ) -> NodeID {
    let gradTensorId = g.nextTensorId
    g.nextTensorId += 1
    g.tensors[gradTensorId] = Tensor(id: gradTensorId, shape: shape, cellId: gradCell)
    g.cellToTensor[gradCell] = gradTensorId
    let gradTensorRef = g.n(.tensorRef(gradTensorId), [], shape: .tensor(shape))
    g.nodeToTensor[gradTensorRef] = gradTensorId
    let sequencedGrad = g.n(.seq, afterOp, gradTensorRef)
    g.nodeToTensor[sequencedGrad] = gradTensorId
    return sequencedGrad
  }

  /// Reduce gradient along broadcast dimensions to match target shape.
  /// When A[M,1,K] * B[1,N,K] -> C[M,N,K], the gradient for A needs to be summed
  /// along axis 1 (where A had size 1 but C has size N).
  private func reduceBroadcastGradient(_ g: Graph, grad: NodeID, toShape targetShape: ValueShape?)
    -> NodeID
  {
    guard let gradNode = g.nodes[grad],
      case .tensor(let gradShape) = gradNode.shape
    else {
      // Scalar or unknown gradient - no reduction needed
      return grad
    }
    guard case .tensor(let targetShapeArray) = targetShape else {
      // Tensor gradient flowing into a scalar operand (e.g. a shared scalar
      // control broadcast across a [W]-lane tensor): sum over all lanes.
      // Passing the tensor through unreduced would silently accumulate only
      // an .empty placeholder into the scalar grad cell.
      if case .scalar = targetShape {
        return g.n(.sum, [grad])
      }
      // Unknown target shape - no reduction
      return grad
    }

    // If shapes already match, no reduction needed
    if gradShape == targetShapeArray {
      return grad
    }

    // Handle case where target has fewer dimensions (sum over leading dims)
    let gradRank = gradShape.count
    let targetRank = targetShapeArray.count

    var result = grad

    // If gradient has more dimensions, we need to sum over leading dimensions first
    if gradRank > targetRank {
      // Sum over the extra leading dimensions
      for _ in 0..<(gradRank - targetRank) {
        result = g.n(.sumAxis(0), [result])
      }
      // Update shape tracking for the result
      if let newNode = g.nodes[result], case .tensor(let newShape) = newNode.shape {
        // Now newShape should have same rank as targetShapeArray
        // Continue to check for broadcast dimensions
        return reduceSameSizeGradient(
          g, grad: result, gradShape: newShape, targetShape: targetShapeArray)
      }
    }

    return reduceSameSizeGradient(
      g, grad: result, gradShape: gradShape, targetShape: targetShapeArray)
  }

  /// Helper to reduce gradient when shapes have same rank but different sizes (broadcast case)
  private func reduceSameSizeGradient(
    _ g: Graph, grad: NodeID, gradShape: [Int], targetShape: [Int]
  ) -> NodeID {
    // Right-align shapes for comparison (NumPy-style broadcasting)
    let gradRank = gradShape.count
    let targetRank = targetShape.count

    if gradRank != targetRank {
      // Shapes should have same rank at this point
      return grad
    }

    var result = grad

    // A single-element target ([1], [1,1], ...) is a full reduction: sumAxis on
    // the last remaining axis would produce a rank-0 tensor the emitters
    // reject, so sum to a scalar and broadcast it back to the target shape.
    if targetShape.reduce(1, *) == 1 && gradShape.reduce(1, *) > 1 {
      return g.n(.expand(targetShape), [g.n(.sum, [grad])])
    }

    // Find axes where target has size 1 but grad has size > 1
    // We need to sum along these axes, going from highest to lowest
    // to preserve axis indices
    var axesToReduce: [Int] = []
    for i in 0..<gradRank {
      if targetShape[i] == 1 && gradShape[i] > 1 {
        axesToReduce.append(i)
      }
    }

    // Sum along axes in reverse order (highest first) to preserve indices
    for axis in axesToReduce.reversed() {
      result = g.n(.sumAxis(axis), [result])
    }

    // After summing, the reduced dimensions become size 1
    // We may need to reshape to ensure the shape matches exactly
    if !axesToReduce.isEmpty {
      // The result should now have shape matching targetShape
      // sumAxis removes the axis, so we might need to reshape
      // Actually, sumAxis removes the dimension, so we need to add it back with size 1
      // Let's reshape to target shape
      result = g.n(.reshape(targetShape), [result])
    }

    return result
  }
}

// MARK: - Strided-window (pool) backward

extension Graph {
  /// Input gradient of a "pool view": a strided view that reads overlapping (or tiled)
  /// windows of its input without copying it. Built only from shrink / pad / reshape / add,
  /// since the graph has no scatter op. Returns nil when the view is not pool-shaped.
  ///
  /// Worked example (1-D, the numbers used in the comments below):
  ///
  ///     x = [10 20 30 40 50 60 70]          n = 7 input positions
  ///     kernel k = 3, stride s = 2          → o = 3 windows
  ///
  ///     view W (shape [o, k] = [3, 3])      W[t][j] = x[s·t + j]
  ///       t=0: [10 20 30]                   t = which window
  ///       t=1: [30 40 50]                   j = position inside the window
  ///       t=2: [50 60 70]
  ///
  /// Every read of x[p] sends its gradient back to p, and reads of the same p add up:
  ///
  ///     G (incoming grad, [3, 3]) = [[1 2 3] [4 5 6] [7 8 9]]
  ///     grad_x = [1, 2, 3+4, 5, 6+7, 8, 9] = [1 2 7 5 13 8 9]
  ///
  /// Column j of G came from positions j, j+s, j+2s, …, so per column we "spread it out by
  /// the stride, then shift it right by j", and sum the columns:
  ///
  ///     j=0  [1 4 7] → [1 0 4 0 7] → [1 0 4 0 7 0 0]
  ///     j=1  [2 5 8] → [2 0 5 0 8] → [0 2 0 5 0 8 0]
  ///     j=2  [3 6 9] → [3 0 6 0 9] → [0 0 3 0 6 0 9]
  ///                                  ───────────────
  ///                            sum = [1 2 7 5 13 8 9]
  ///
  /// Shapes in general. The view has three groups of axes, in this order:
  ///   - batch axes: leading input axes the windows don't touch (e.g. channels), passed
  ///     through unchanged;
  ///   - S "which window" axes o₀, o₁, … (one per windowed input axis);
  ///   - S "inside the window" axes k₀, k₁, … (same count).
  /// 1-D audio [channels, n] → view [channels, o, k]. A 2-D image [H, W] with 2×2 windows
  /// → view [o₀, o₁, 2, 2]. The input's windowed axes have sizes n₀, n₁, ….
  func poolViewGradient(
    _ gradOutput: NodeID, inputShape: [Int], outShape: [Int], strides: [Int]
  ) -> NodeID? {
    // ── 1. Split the view's axes into batch / which-window / inside-window. ──
    let r = inputShape.count
    let S = outShape.count - r  // number of windowed axes: the view has S extra axes
    guard S >= 0, strides.count == outShape.count else { return nil }
    let batch = r - S  // leading axes that aren't windowed

    // `strides` are measured in the input's own row-major layout. inputStrides[d] is how far
    // one step along input axis d moves in that layout (example: [1] for a 1-D input).
    let inputStrides = Tensor.computeRowMajorStrides(inputShape)

    // Batch axes must be untouched: same size as the input, same stride.
    for d in 0..<batch
    where outShape[d] != inputShape[d] || (strides[d] != inputStrides[d] && outShape[d] > 1) {
      return nil
    }
    if S == 0 { return gradOutput }  // no windows at all: the view is the input itself

    // ── 2. Read (o, k, s, n) for each windowed axis, and check it really is windows. ──
    // Example: o = 3 windows, k = 3 per window, stride s = 2, n = 7 input positions.
    var steps: [(o: Int, k: Int, s: Int, n: Int)] = []
    for i in 0..<S {
      let n = inputShape[batch + i]
      let o = outShape[batch + i]  // which-window axis i
      let k = outShape[batch + S + i]  // inside-window axis i
      let unit = inputStrides[batch + i]  // one input step along this axis

      // Inside a window we must walk the input one step at a time (W[t][j] → W[t][j+1]
      // is x[p] → x[p+1]).
      guard strides[batch + S + i] == unit || k == 1 else { return nil }

      // Between windows we must jump a whole number of steps: that number is the stride s.
      // (Example: view strides [2, 1] → s = 2 / 1 = 2.)
      let s: Int
      if o == 1 {
        s = k  // a single window: its stride is irrelevant, treat it as non-overlapping
      } else {
        guard strides[batch + i] % unit == 0, strides[batch + i] / unit >= 1 else { return nil }
        s = strides[batch + i] / unit
      }
      // The last window must end inside the input: it starts at (o-1)·s and is k long.
      guard (o - 1) * s + k <= n else { return nil }
      steps.append((o, k, s, n))
    }

    // ── 3. Pair each axis's (which-window, inside-window) axes side by side. ──
    // [...batch, o₀, o₁, k₀, k₁] → [...batch, o₀, k₀, o₁, k₁], so step 4 can treat one
    // windowed axis at a time as an adjacent [o, k] pair. 1-D views are already [o, k].
    var grad = gradOutput
    var shape = outShape
    if S > 1 {
      let perm = Array(0..<batch) + (0..<S).flatMap { [batch + $0, batch + S + $0] }
      grad = try! transpose(grad, axes: perm)
      shape = perm.map { outShape[$0] }
    }

    // ── 4. For each windowed axis, turn its [o, k] pair back into the input length n. ──
    // After axis i is done, the pair at position `a` is replaced by a single axis of size n,
    // so the next pair sits at a + 1 and later axes don't move.
    for (i, st) in steps.enumerated() {
      let a = batch + i  // position of this axis's o; its k is at a + 1
      let before = Array(shape[..<a])  // axes left of the pair (batch + finished axes)
      let after = Array(shape[(a + 2)...])  // axes right of the pair (not yet processed)
      let rankAfter = shape.count - 1  // rank once [o, k] has merged into one axis

      // shrink / pad arguments that only touch one axis
      func onlyAxis(_ axis: Int, range: (Int, Int), rank: Int) -> [(Int, Int)?] {
        (0..<rank).map { $0 == axis ? range : nil }
      }
      func onlyAxis(_ axis: Int, pad: (Int, Int), rank: Int) -> [(Int, Int)] {
        (0..<rank).map { $0 == axis ? pad : (0, 0) }
      }

      var axisGrad: NodeID
      if st.s == st.k {
        // Non-overlapping windows (s == k): every input position is read at most once, so
        // the gradient is just G laid flat, plus zeros for any tail no window reached.
        //   e.g. n=7, k=s=3: [[1 2 3] [4 5 6]] → [1 2 3 4 5 6] → [1 2 3 4 5 6 0]
        axisGrad = try! reshape(grad, to: before + [st.o * st.k] + after)
        if st.o * st.k < st.n {
          axisGrad = try! pad(
            axisGrad, padding: onlyAxis(a, pad: (0, st.n - st.o * st.k), rank: rankAfter))
        }
      } else {
        // Overlapping (or gapped) windows: build one length-n row per column j and add.
        // `span` = how far column j reaches once spread out: from j to j + (o-1)·s.
        let span = (st.o - 1) * st.s + 1  // example: (3-1)·2 + 1 = 5
        var sum: NodeID? = nil
        for j in 0..<st.k {
          // (a) Take column j: every window's j-th element.       j=1: [2 5 8]
          var col = try! shrink(grad, ranges: onlyAxis(a + 1, range: (j, j + 1), rank: shape.count))

          // (b) Put s-1 zeros after each value, then flatten.      [2 0 5 0 8 0]
          //     [o, 1] → pad → [o, s] → reshape → [o·s]
          if st.s > 1 {
            col = try! pad(col, padding: onlyAxis(a + 1, pad: (0, st.s - 1), rank: shape.count))
          }
          col = try! reshape(col, to: before + [st.o * st.s] + after)

          // (c) Drop the zeros after the last value (keep `span`).   [2 0 5 0 8]
          if span < st.o * st.s {
            col = try! shrink(col, ranges: onlyAxis(a, range: (0, span), rank: rankAfter))
          }

          // (d) Shift right by j and fill out to length n.           [0 2 0 5 0 8 0]
          col = try! pad(col, padding: onlyAxis(a, pad: (j, st.n - j - span), rank: rankAfter))

          // (e) Add the columns together.     j=0 + j=1 + j=2 = [1 2 7 5 13 8 9]
          sum = sum.map { n(.add, [$0, col]) } ?? col
        }
        axisGrad = sum!
      }
      grad = axisGrad
      shape = before + [st.n] + after
    }
    return grad
  }
}

// MARK: - New LazyOps for Gradient Computation

// These need to be added to the LazyOp enum in Operators.swift:
//
// case neg                           // Unary negation: -x
// case expand(Shape)                 // Broadcast scalar to tensor shape
// case expandAxis(Shape, Int)        // Broadcast along a specific axis
// case gradDeterministicPhasor       // Special gradient for deterministic phasor
