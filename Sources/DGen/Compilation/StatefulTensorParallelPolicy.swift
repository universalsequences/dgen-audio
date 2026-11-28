import Foundation

/// Switches for cooperative-threadgroup recurrence emission. Defaults come from
/// the environment once (DGEN_NO_COOPERATIVE, DGEN_NO_LANE_GROUPS,
/// DGEN_NO_BARRIER_ELISION, DGEN_DEBUG_LANES, DGEN_DEBUG_BARRIERS); tests and
/// hosts may set them directly.
/// Switches for BPTT reverse-loop block formation (defaults from the
/// environment once: DGEN_BPTT_KEEP_TAPS, DGEN_BPTT_NO_REMAT).
public enum DGenBPTTConfig {
  private static let env = ProcessInfo.processInfo.environment
  /// Keep every descendant of a carry read inside the reverse loop.
  public static var keepTaps = env["DGEN_BPTT_KEEP_TAPS"] != nil
  /// Rematerialize broadcasts read outside the reverse loop instead of storing them per frame.
  public static var rematerializeBroadcasts = env["DGEN_BPTT_NO_REMAT"] == nil
}

public enum DGenCooperativeConfig {
  private static let env = ProcessInfo.processInfo.environment
  public static var enabled = env["DGEN_NO_COOPERATIVE"] == nil
  public static var laneGroups = env["DGEN_NO_LANE_GROUPS"] == nil
  public static var barrierElision = env["DGEN_NO_BARRIER_ELISION"] == nil
  public static var debugLanes = env["DGEN_DEBUG_LANES"] != nil
  public static var debugBarriers = env["DGEN_DEBUG_BARRIERS"] != nil
}

/// Shared eligibility checks for scalar frame-loop kernels that can safely parallelize
/// across tensor elements (`id < tensorSize`) while keeping a sequential frame loop.
enum StatefulTensorParallelPolicy {
  struct Decision {
    let enabled: Bool
    let tensorSize: Int
    /// Cooperative only: independent threadgroups (lane groups) per kernel.
    var groups: Int = 1
  }

  /// Strict predicate:
  /// - Metal backend only
  /// - scalar block with single known tensor shape
  /// - frameBased or hopBased temporality
  /// - contains stateful tensor-friendly ops (phasor/accum) or lane-safe tensor history
  ///
  /// Tensor-history blocks (the batched biquad recurrence) are eligible when the
  /// full `laneParallelizable` audit passes AND the block has a single shape
  /// region (multi-shape blocks are emitted with region element loops, which
  /// would double-iterate under `id < tensorSize` dispatch).
  static func decide(block: Block, graph: Graph, backend: Backend) -> Decision {
    guard backend == .metal else { return Decision(enabled: false, tensorSize: 0) }
    guard block.frameOrder == .sequential else { return Decision(enabled: false, tensorSize: 0) }
    guard let shape = block.shape else { return Decision(enabled: false, tensorSize: 0) }
    let tensorSize = shape.reduce(1, *)
    guard tensorSize > 1 else { return Decision(enabled: false, tensorSize: tensorSize) }

    switch block.temporality {
    case .frameBased, .hopBased:
      break
    case .static_:
      return Decision(enabled: false, tensorSize: tensorSize)
    }

    var hasCandidate = false
    var hasTensorHistory = false
    for nodeId in block.nodes {
      guard let node = graph.nodes[nodeId] else { continue }
      switch node.op {
      case .phasor(_), .accum(_):
        hasCandidate = true
      case .historyReadWrite(let cellId):
        // delay1-style read-modify-write cells stay on the strict path.
        if graph.cellToTensor[cellId] != nil {
          return Decision(enabled: false, tensorSize: tensorSize)
        }
      case .delayLine:
        // Emits its own lane loop and advances a shared write head; running
        // it once per lane thread would advance the head N times per frame.
        return Decision(enabled: false, tensorSize: tensorSize)
      case .historyRead(let cellId), .historyWrite(let cellId):
        if graph.cellToTensor[cellId] != nil {
          hasTensorHistory = true
        }
      default:
        break
      }
    }

    if hasTensorHistory {
      // Per-lane tensor history (batched biquad forward): safe only when every
      // stateful/write op in the block is element-indexed and the block emits
      // as one shape region (no per-region element loops).
      guard block.temporality == .frameBased,
        detectShapeTransitions(block: block, g: graph).count <= 1,
        laneParallelizable(block: block, graph: graph, tensorSize: tensorSize)
      else {
        return Decision(enabled: false, tensorSize: tensorSize)
      }
      return Decision(enabled: true, tensorSize: tensorSize)
    }

    return Decision(enabled: hasCandidate, tensorSize: tensorSize)
  }

  /// Lane-parallel decision for the detached BPTT backward block (the
  /// consolidated tensor-history reverse recurrence).
  ///
  /// When enabled, the block is emitted with the region element index bound to
  /// the thread id (no per-region element loops) and dispatched as
  /// `.selfManagedThreads(W)`: W threads, each running the reverse frame loop
  /// over its own lane's carry/history state.
  ///
  /// Consulted identically by block emission and dispatch-mode finalization —
  /// both must agree or the kernel would run each element loop once per thread
  /// (or leave lanes 1..W-1 uncomputed).
  static func decideDetachedBPTTBackward(block: Block, graph: Graph, backend: Backend) -> Decision {
    guard backend == .metal else { return Decision(enabled: false, tensorSize: 0) }
    guard block.frameOrder == .sequential else { return Decision(enabled: false, tensorSize: 0) }
    guard block.temporality == .frameBased else { return Decision(enabled: false, tensorSize: 0) }
    guard let shape = block.shape else { return Decision(enabled: false, tensorSize: 0) }
    let tensorSize = shape.reduce(1, *)
    guard tensorSize > 1 else { return Decision(enabled: false, tensorSize: tensorSize) }

    // Must be the detached backward recurrence AND take the shape-aware
    // emission path (transitions > 1), where the lane-parallel region binding
    // is implemented.
    guard blockIsDetachedBPTTBackward(block: block, g: graph),
      detectShapeTransitions(block: block, g: graph).count > 1,
      laneParallelizable(block: block, graph: graph, tensorSize: tensorSize)
    else {
      return Decision(enabled: false, tensorSize: tensorSize)
    }
    return Decision(enabled: true, tensorSize: tensorSize)
  }

  /// Cooperative-threadgroup decision for a sequential tensor recurrence that
  /// the per-lane audit rejects because regions couple elements (reductions,
  /// transposes, matmul-shaped views — e.g. an audio-rate RNN's h @ W).
  ///
  /// The block runs as ONE threadgroup of `tensorSize` threads (rounded to a
  /// SIMD multiple, capped at `cooperativeMaxThreads`) sharing the frame loop.
  /// Every shape region computes each of its output elements independently,
  /// so its element loop can be strided by the thread index; a threadgroup
  /// barrier with device-memory ordering after each region publishes its
  /// writes before the next region (or frame) reads them.
  ///
  /// Consulted identically by block emission (strided loops + barriers) and
  /// dispatch finalization (`.cooperative`) — they must agree.
  static let cooperativeMaxThreads = 256

  static func decideCooperative(block: Block, graph: Graph, backend: Backend) -> Decision {
    let off = Decision(enabled: false, tensorSize: 0)
    guard backend == .metal,
      block.frameOrder == .sequential,
      block.temporality == .frameBased,
      DGenCooperativeConfig.enabled
    else { return off }
    // Prefer the existing lane-parallel paths when they apply.
    if decide(block: block, graph: graph, backend: backend).enabled { return off }
    if decideDetachedBPTTBackward(block: block, graph: graph, backend: backend).enabled { return off }
    let transitions = detectShapeTransitions(block: block, g: graph)
    guard transitions.count > 1 else { return off }

    var hasRecurrence = false
    var widest = 1
    for nodeId in block.nodes {
      guard let node = graph.nodes[nodeId] else { continue }
      if graph.nodeHopRate[nodeId] != nil { return off }
      let isTensorShaped: Bool
      if case .tensor(let s) = node.shape {
        isTensorShaped = true
        widest = max(widest, s.reduce(1, *))
      } else {
        isTensorShaped = false
      }
      switch node.op {
      case .historyRead(let c), .historyWrite(let c):
        if graph.cellToTensor[c] == nil { return off }
        hasRecurrence = true
      case .historyReadWrite:
        return off
      case .accum, .phasor, .latch:
        if !isTensorShaped { return off }
      case .click, .noise, .memoryCellSum, .output:
        return off
      case .memoryWrite(let c), .memoryAccumulate(let c):
        // Scalar nodes run redundantly on every thread of every group, so a
        // scalar write (an accumulate especially) would repeat threads x groups
        // times. Only element-indexed (tensor-shaped) writes are allowed.
        if !isTensorShaped { return off }
        if graph.tensorGradCarryCells.contains(c) { hasRecurrence = true }
      case .peekGradWrite, .peekGradReduce, .sampleGradWrite, .sampleGradReduce,
        .selectRowGradWrite, .selectRowGradReduce,
        .bufferViewGradStore, .bufferViewGradRead,
        .temporalGradStore, .temporalGradScan, .temporalGradRead:
        return off
      default:
        switch node.op {
        case .tensorRef, .seq: break
        default: if node.op.emitsInternalIteration { return off }
        }
      }
    }
    guard hasRecurrence, widest > 1 else { return off }
    let groups = DGenCooperativeConfig.laneGroups
      ? independentLaneGroups(block: block, graph: graph, transitions: transitions) : 1
    let perGroup = (widest + groups - 1) / groups
    let threads = min(cooperativeMaxThreads, (perGroup + 31) / 32 * 32)
    return Decision(enabled: true, tensorSize: threads, groups: groups)
  }

  /// Leading-axis size L when the block's lanes provably never interact,
  /// else 1. Then threadgroup g can own elements [g*n/L, (g+1)*n/L) of every
  /// region (row-major, so each lane is a contiguous slice).
  ///
  /// Only data WRITTEN inside the block can race across threadgroups; reads
  /// of tensors produced before the kernel (weights, forward activations in a
  /// backward block, input tables) are safe from any thread. So the audit
  /// tracks "lane data" (tensor history/carry state and everything computed
  /// from it in this block) and requires every such node to keep axis 0 as
  /// the lane axis: leading dim L, and an op that maps output element
  /// (lane, ...) only to input elements of the same lane. In-block nodes that
  /// never touch lane data (e.g. a transposed weight view) are recomputed
  /// identically per group, which is benign.
  static func independentLaneGroups(
    block: Block, graph: Graph, transitions: [(nodeIndex: Int, shape: [Int])]
  ) -> Int {
    guard let L = transitions.first(where: { $0.shape.reduce(1, *) > 1 })?.shape.first, L > 1
    else { return 1 }
    // Every multi-element region must be lane-major with the same L.
    for t in transitions where t.shape.reduce(1, *) > 1 {
      guard t.shape.first == L else { return 1 }
    }
    var laneData = Set<NodeID>()
    var current: Node? = nil
    func reject(_ why: String) -> Int {
      if DGenCooperativeConfig.debugLanes, let n = current {
        let ins = n.inputs.map { "\($0):\(graph.nodes[$0].map { "\($0.op)" } ?? "?")@\(shapeOf($0) ?? [])" }
        print("[lanes] reject node \(n.id) \(n.op) shape \(shapeOf(n.id) ?? []): \(why) inputs \(ins)")
      }
      return 1
    }
    func shapeOf(_ id: NodeID) -> [Int]? {
      if case .tensor(let s)? = graph.nodes[id]?.shape { return s }
      return nil
    }
    func norm(_ axis: Int, _ rank: Int) -> Int { axis < 0 ? axis + rank : axis }
    for id in block.nodes {
      guard let node = graph.nodes[id] else { continue }
      current = node
      // Every computed tensor is split into per-group slices, so its element
      // count must divide evenly by L (a [1] region would get a zero slice and
      // never run).
      if let s = shapeOf(id), !node.op.isViewOnly, !node.op.isMemorylessView,
        s.reduce(1, *) % L != 0
      {
        if case .tensorRef = node.op {} else { return reject("element count not a multiple of lanes") }
      }
      let laneInputs = node.inputs.filter { laneData.contains($0) }
      var isRoot = false
      switch node.op {
      case .historyRead(let c), .historyWrite(let c):
        isRoot = graph.cellToTensor[c] != nil
      case .memoryRead(let c), .memoryWrite(let c), .memoryAccumulate(let c):
        isRoot = graph.tensorGradCarryCells.contains(c)
      default: break
      }
      // Lane-invariant nodes (outside data only, no lane axis) are recomputed
      // identically per group. Anything carrying the lane axis is audited: a
      // group only computes its own slice of it, so a later cross-lane read
      // would see other groups' unsynchronized slices.
      if laneInputs.isEmpty && !isRoot && shapeOf(id)?.first != L { continue }
      // seq only orders side effects; its value is inputs[1].
      if case .seq = node.op {
        if node.inputs.count == 2, laneData.contains(node.inputs[1]) {
          guard shapeOf(id)?.first == L else { return reject("seq of lane data, not lane-major") }
          laneData.insert(id)
        }
        continue
      }
      guard let s = shapeOf(id), s.first == L else { return reject("not lane-major") }  // scalar/odd shape reading lane data
      laneData.insert(id)
      switch node.op {
      case .reshape:
        for i in laneInputs where shapeOf(i)?.first != L { return reject("shape/axis") }
      case .transpose(let perm):
        if perm.first != 0 { return reject("shape/axis") }
      case .shrink(let ranges):
        if let r = ranges.first, let r { if r.0 != 0 || r.1 != L { return reject("shape/axis") } }
      case .pad(let p):
        if let first = p.first, first != (0, 0) { return reject("shape/axis") }
      case .expand:
        // `.expand` broadcasts element 0 of a tensor input to all output lanes.
        if !laneInputs.isEmpty { return reject("shape/axis") }
      case .expandView:
        for i in laneInputs {
          guard let iS = shapeOf(i), iS.count == s.count, iS.first == L
          else { return reject("shape/axis") }
        }
      case .expandAxis(_, let axis):
        if norm(axis, s.count) == 0 { return reject("shape/axis") }
      case .sumAxis(let a), .maxAxis(let a), .meanAxis(let a):
        guard let inS = laneInputs.first.flatMap(shapeOf) else { return reject("shape/axis") }
        if norm(a, inS.count) == 0 { return reject("shape/axis") }
      case .historyRead, .historyWrite, .memoryRead, .memoryWrite, .memoryAccumulate, .seq:
        break
      case .sum, .mse, .peek, .selectRow, .sampleInline, .gather, .asStrided, .repeatView,
        .cumsum, .conv1d, .conv2d, .sumMulAxis0:
        return reject("op")
      default:
        // Elementwise (with implicit broadcasting): a lane input must be
        // lane-major at the same rank; other axes may broadcast (size 1)
        // because that stays inside the lane.
        for i in laneInputs {
          guard let iS = shapeOf(i), iS.count == s.count, iS.first == L,
            zip(iS, s).allSatisfy({ $0 == $1 || $0 == 1 })
          else { return reject("elementwise lane input shape") }
        }
      }
    }
    return L
  }

  /// Conservative audit: may this sequential frame-loop block run with one
  /// thread per tensor lane?
  ///
  /// Requirements (any failure degrades to today's correct single-threaded
  /// emission, never to wrong answers):
  /// - every stateful cell touched is tensor-registered with element-indexed
  ///   access (tensor history cells, tensor grad-carry cells);
  /// - no scalar-cell stateful ops (scalar accum/phasor/latch, click, noise,
  ///   delay1) — a shared PRNG or single-cell state cannot be duplicated
  ///   per thread;
  /// - no hop-gated nodes (hop feedback keeps the strict sequential path);
  /// - every memory write is element-indexed (tensor-shaped write node or a
  ///   tensor grad-carry cell);
  /// - no cross-lane addressing: no gather/peek/selectRow-style dynamic
  ///   element indices, no element-axis-permuting views, no reductions, and
  ///   no self-iterating ops (FFT, conv, overlapAdd, ...);
  /// - every tensor-shaped node has exactly `tensorSize` elements.
  ///
  /// Scalar VALUE nodes (constants, pure math, memory/tape reads) are allowed:
  /// each thread computes them redundantly, which is safe because they are
  /// read-only.
  static func laneParallelizable(block: Block, graph: Graph, tensorSize: Int) -> Bool {
    for nodeId in block.nodes {
      guard let node = graph.nodes[nodeId] else { continue }

      // Hop-gated nodes keep the strict frame-by-frame path.
      if graph.nodeHopRate[nodeId] != nil { return false }

      let isTensorShaped: Bool
      let nodeElementCount: Int
      if case .tensor(let nodeShape) = node.shape {
        isTensorShaped = true
        nodeElementCount = nodeShape.reduce(1, *)
      } else {
        isTensorShaped = false
        nodeElementCount = 1
      }

      // A tensor node with a different element count than the block width
      // would be mis-indexed by the per-lane thread id.
      if isTensorShaped && nodeElementCount != tensorSize { return false }

      switch node.op {
      // Per-lane tensor state is the whole point; scalar history is a race.
      case .historyRead(let cellId), .historyWrite(let cellId):
        if graph.cellToTensor[cellId] == nil { return false }
      case .historyReadWrite:
        return false

      // Scalar single-cell stateful ops cannot be duplicated per thread.
      // Tensor-shaped phasor/accum/latch keep per-element state and are safe.
      case .accum, .phasor, .latch:
        if !isTensorShaped { return false }
      case .click, .noise:
        return false

      // Writes must be element-indexed: either the write node itself is
      // tensor-shaped (region emission indexes it by the lane id) or it
      // targets a per-lane grad-carry cell.
      case .memoryWrite(let cellId), .memoryAccumulate(let cellId):
        if !isTensorShaped && !graph.tensorGradCarryCells.contains(cellId) { return false }
      case .memoryCellSum:
        return false

      // Reductions must live outside the recurrence block (they are closure
      // boundaries already — assert, don't assume).
      case .sum, .sumAxis, .sumMulAxis0, .maxAxis, .meanAxis, .mse:
        return false

      // Cross-lane / dynamic element addressing. (`.selector` is NOT listed:
      // it is a pure elementwise value select used for biquad mode switching.)
      case .peek, .selectRow, .sampleInline,
        .peekGradWrite, .peekGradReduce,
        .sampleGradWrite, .sampleGradReduce,
        .selectRowGradWrite, .selectRowGradReduce:
        return false

      // Element-axis-permuting or offset views break lane == element identity.
      case .transpose, .shrink, .pad, .asStrided, .repeatView:
        return false

      // Per-frame scalar output writes.
      case .output:
        return false

      case .bufferViewGradStore, .bufferViewGradRead,
        .temporalGradStore, .temporalGradScan, .temporalGradRead:
        return false

      default:
        // Self-iterating ops (FFT, conv, gemm, overlapAdd, tensorAccumulate,
        // spectral loss kernels, ...) own their dispatch/iteration and must
        // not run once per lane thread. tensorRef emits no code and seq just
        // forwards a value — both safe.
        switch node.op {
        case .tensorRef, .seq:
          break
        default:
          if node.op.emitsInternalIteration { return false }
        }
      }
    }
    return true
  }
}
