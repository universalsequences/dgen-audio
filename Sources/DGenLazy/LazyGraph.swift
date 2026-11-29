import Foundation
// LazyGraph - Implicit graph management for lazy execution
//
// This is the internal graph that accumulates operations. Users don't interact
// with it directly; it's managed implicitly by Tensor/Signal operations.

import DGen

/// Timing for the most recent lazy compilation/execution. This is intentionally
/// lightweight so CLI clients can report profiling without enabling verbose DGen debug output.
public struct LazyExecutionTiming {
  public internal(set) var compilationMS: Double = 0
  public internal(set) var runtimeCreationMS: Double = 0
  public internal(set) var executionMS: Double = 0
  public internal(set) var fullCompilationCacheHit = false
  public internal(set) var runtimeCacheHit = false
  public internal(set) var kernelSourceHashes: [UInt64] = []

  public init() {}
}

/// Weak reference wrapper for tracking tensors/signals without preventing deallocation
internal class WeakRef<T: AnyObject> {
  weak var value: T?
  init(_ value: T) { self.value = value }
}

// MARK: - LazyGraph

/// Internal graph that accumulates lazy operations
/// Users don't create this directly; it's managed implicitly
public class LazyGraph {
  private static var _nextId: Int = 1
  public var id: Int

  /// The underlying DGen graph
  internal let graph: Graph

  /// Compile the whole graph as one sample-by-sample loop (see Graph.singleSampleLoop).
  public var singleSampleLoop: Bool {
    get { graph.singleSampleLoop }
    set { graph.singleSampleLoop = newValue }
  }

  /// Node ids handed out so far; every later node gets a larger id.
  public var nodeWatermark: NodeID { graph.next }

  /// State cells of nodes created at or after `watermark`: histories and
  /// delay lines written there, and self-contained stateful ops (phasor,
  /// latch, noise, ...). Minus those a sample-gate created since then already
  /// owns (a nested gate's state is held by the nested gate alone).
  public func stateCellsWritten(since watermark: NodeID) -> Set<CellID> {
    var cells = Set<CellID>()
    for id in watermark..<graph.next {
      if let node = graph.nodes[id] { cells.formUnion(graph.stateAccess(node).writes) }
    }
    for (gate, owned) in graph.sampleGates where gate >= watermark { cells.subtract(owned) }
    return cells
  }

  /// Parameters registered for gradient computation
  internal var parameters: [any LazyValue] = []

  /// Cached compilation result (invalidated when graph changes)
  internal var compilationCache: CompilationResult?

  /// Cached runtime (invalidated when graph changes)
  internal var runtimeCache: LazyRuntime?

  /// Whether the graph has been modified since last compilation
  internal var isDirty: Bool = true

  /// Initial values for stateful cells (e.g., click cells start at 1.0)
  internal var cellInitialValues: [CellID: Float] = [:]

  /// Metal runtime (MTLLibrary + pipeline states) cached by kernel source hash.
  /// Persists across graph clears since identical topology produces identical kernels.
  /// Bounded: each entry holds compiled pipeline states, and the AGX driver has a
  /// per-process compiled-variants footprint limit, so unbounded growth (e.g. a
  /// baked constant changing every step) eventually aborts the process.
  internal var runtimeCacheByKernelHash: [UInt64: LazyRuntime] = [:]
  internal var runtimeCacheInsertionOrder: [UInt64] = []
  /// Cached runtimes per graph (LRU by insertion). Each holds its Metal buffers, which can be
  /// gigabytes for a long training render: a trainer whose kernel hash changes every step should
  /// keep this small.
  public static var runtimeCacheLimit = 8

  internal func cacheRuntime(_ runtime: LazyRuntime, forKernelHash hash: UInt64) {
    if runtimeCacheByKernelHash[hash] == nil {
      runtimeCacheInsertionOrder.append(hash)
      while runtimeCacheInsertionOrder.count > Self.runtimeCacheLimit {
        let evicted = runtimeCacheInsertionOrder.removeFirst()
        runtimeCacheByKernelHash.removeValue(forKey: evicted)
      }
    }
    runtimeCacheByKernelHash[hash] = runtime
  }

  /// Profiling data for the last execution.
  public internal(set) var lastExecutionTiming = LazyExecutionTiming()
  internal var timingEnabled = false

  /// Streaming (truncated-BPTT) execution: when true, forward recurrent state
  /// (every history cell: RNN hidden/cell state, filter memory) survives from
  /// one run to the next, so consecutive chunks of a stream continue where the
  /// last left off. Everything else is still reset per run: gradient carries
  /// (gradients truncate at the chunk boundary), stateful clocks such as
  /// phasors, and data/param buffers, which are re-injected as usual.
  public var carryRecurrentState = false
  internal var pendingRecurrentStateReset = false
  /// History-cell (offset, size) layout of the runtime last snapshotted.
  internal var recurrentStateLayout: (runtime: ObjectIdentifier, cells: [(offset: Int, size: Int)])?

  /// Start the carried streams from zero state on the next run.
  public func resetRecurrentState() { pendingRecurrentStateReset = true }

  /// Full compilation cache keyed by graph fingerprint (node count, tensor count, frame count).
  /// Skips both DGen compilation and runtime creation when topology is unchanged across epochs.
  internal var fullCompilationCache: (fingerprint: String, result: CompilationResult, runtime: LazyRuntime)?

  /// Every recent full compilation by fingerprint (at most `runtimeCacheLimit`), each with a
  /// structural hash of the graph it was compiled from. A trainer alternates several graphs per
  /// step (static capture, voice backward, static backward): with only the one entry above,
  /// each pass evicted the previous and every pass recompiled.
  internal var fullCompilationCaches: [String: (structure: UInt64, result: CompilationResult, runtime: LazyRuntime,
                                                readback: Readback?)] = [:]
  /// What a realize() reads back through after compiling (compile fills these in): restored on a
  /// cache hit so a cached realize reads the same tensors a fresh compile would.
  internal struct Readback {
    let nodeToTensor: [NodeID: TensorID]
    let tensors: [TensorID: DGen.Tensor]
    let frameAwareCells: [CellID: (tensorSize: Int, frameCount: Int)]
  }
  internal var fullCompilationCacheOrder: [String] = []

  internal func cacheFullCompilation(_ fingerprint: String, structure: UInt64, result: CompilationResult,
                                     runtime: LazyRuntime, readback: Readback?) {
    if fullCompilationCaches[fingerprint] == nil {
      fullCompilationCacheOrder.append(fingerprint)
      while fullCompilationCacheOrder.count > Self.runtimeCacheLimit {
        fullCompilationCaches.removeValue(forKey: fullCompilationCacheOrder.removeFirst())
      }
    }
    fullCompilationCaches[fingerprint] = (structure, result, runtime, readback)
  }

  /// FNV-1a over every node's id, op and inputs, in id order: two graphs with the same counts
  /// and constants (the fingerprint) but different wiring get different hashes.
  internal func structuralHash() -> UInt64 {
    var h: UInt64 = 14695981039346656037
    @inline(__always) func mix(_ x: UInt64) { h ^= x; h &*= 1099511628211 }
    @inline(__always) func mixInt(_ x: Int) { mix(UInt64(bitPattern: Int64(x))) }
    for id in graph.nodes.keys.sorted() {
      let node = graph.nodes[id]!
      mixInt(id)
      if let tag = Self.shareableTag(node.op) {
        mix(1)
        mix(tag)
      } else {
        switch node.op {
        case .seq:
          mix(2); mix(1)
        case .historyRead(let cell):
          mix(2); mix(2); mixInt(cell)
        case .historyWrite(let cell):
          mix(2); mix(3); mixInt(cell)
        case .memoryRead(let cell):
          mix(2); mix(4); mixInt(cell)
        case .memoryWrite(let cell):
          mix(2); mix(5); mixInt(cell)
        case .memoryAccumulate(let cell):
          mix(2); mix(6); mixInt(cell)
        case .tensorAccumulate(let cell):
          mix(2); mix(7); mixInt(cell)
        case .tensorRef(let tid):
          mix(2); mix(8); mixInt(tid)
        case .param(let cell):
          mix(2); mix(9); mixInt(cell)
        case .input(let ch):
          mix(2); mix(10); mixInt(ch)
        case .output(let ch):
          mix(2); mix(11); mixInt(ch)
        case .sum:
          mix(2); mix(12)
        case .sumAxis(let axis):
          mix(2); mix(13); mixInt(axis)
        case .reshape(let shape):
          mix(2); mix(14); for s in shape { mixInt(s) }; mix(0xFD)
        case .expandView(let shape):
          mix(2); mix(15); for s in shape { mixInt(s) }; mix(0xFD)
        case .circuitNewtonPort(let p):
          mix(2); mix(16); mixInt(p)
        case .historyReadWrite(let cell):
          mix(2); mix(17); mixInt(cell)
        case .selectRow:
          mix(2); mix(18)
        case .phasor(let cell):
          mix(2); mix(19); mixInt(cell)
        default:
          mix(3)
          for b in String(describing: node.op).utf8 { mix(UInt64(b)) }
        }
      }
      for i in node.inputs { mixInt(i) }
      mix(0xFF)
      for i in node.temporalDependencies { mixInt(i) }
      mix(0xFE)
    }
    // the nodes a realize() reads back (their tensors are materialized)
    for id in graph.materializeNodes.sorted() { mixInt(id) }
    return h
  }

  internal var tensors: [WeakRef<Tensor>] = []
  internal var signals: [WeakRef<Signal>] = []

  /// Debug: tracked signals still alive.
  public var liveSignalCount: Int { signals.filter { $0.value != nil }.count }

  /// Debug: (shape, has data) of every tracked tensor that is still alive.
  public var liveTensorSummary: [(shape: Shape, data: Bool)] {
    tensors.compactMap { $0.value.map { ($0.shape, $0.getData() != nil) } }
  }

  /// Forward nodes whose gradients are intentionally unsupported. `runBackward`
  /// checks whether any marked node is an ancestor of the requested loss.
  internal var unsupportedGradientNodes: [NodeID: String] = [:]

  public init(sampleRate: Float = DGenConfig.sampleRate,
              maxFrameCount: Int = DGenConfig.maxFrameCount) {
    self.id = LazyGraph._nextId
    LazyGraph._nextId += 1
    self.graph = Graph(sampleRate: sampleRate, maxFrameCount: maxFrameCount)
  }

  /// Mark the graph as modified (invalidates caches)
  internal func markDirty() {
    isDirty = true
    compilationCache = nil
    runtimeCache = nil
  }

  /// Pure nodes created so far, by op and inputs (hash-consing).
  private var pureNodes: [PureNodeKey: NodeID] = [:]
  private struct PureNodeKey: Hashable {
    let tag: UInt64
    let inputs: [NodeID]
  }

  /// Fast integer tag for shareable pure ops: no side effects, no state cell,
  /// value fixed by op and inputs. Avoids `String(describing:)` reflection.
  private static func shareableTag(_ op: LazyOp) -> UInt64? {
    switch op {
    case .add: return 1
    case .sub: return 2
    case .div: return 3
    case .mul: return 4
    case .abs: return 5
    case .sign: return 6
    case .sin: return 7
    case .cos: return 8
    case .tan: return 9
    case .atan: return 10
    case .tanh: return 11
    case .exp: return 12
    case .log: return 13
    case .log10: return 14
    case .sqrt: return 15
    case .atan2: return 16
    case .gt: return 17
    case .gte: return 18
    case .lte: return 19
    case .lt: return 20
    case .eq: return 21
    case .gswitch: return 22
    case .mix: return 23
    case .pow: return 24
    case .floor: return 25
    case .ceil: return 26
    case .round: return 27
    case .mod: return 28
    case .min: return 29
    case .max: return 30
    case .and: return 31
    case .or: return 32
    case .xor: return 33
    case .neg: return 34
    case .detach: return 35
    case .constant(let v): return (36 << 32) | UInt64(v.bitPattern)
    default: return nil
    }
  }

  /// Create a node in the underlying graph. A pure op with the same inputs as
  /// an existing node returns that node: front ends that substitute expressions
  /// (dgenlisp macros, unrolled Newton solves) otherwise duplicate whole
  /// subgraphs, and the backward pass and every kernel duplicate them again.
  internal func node(_ op: LazyOp, _ inputs: [NodeID] = []) -> NodeID {
    markDirty()
    guard let tag = Self.shareableTag(op) else { return graph.n(op, inputs) }
    let key = PureNodeKey(tag: tag, inputs: inputs)
    if let id = pureNodes[key], let existing = graph.nodes[id], existing.inputs == inputs,
      Self.shareableTag(existing.op) == tag
    {
      return id
    }
    let id = graph.n(op, inputs)
    pureNodes[key] = id
    return id
  }

  /// Allocate a memory cell
  internal func alloc(vectorWidth: Int = 1) -> CellID {
    return graph.alloc(vectorWidth: vectorWidth)
  }

  /// Create a tensor in the underlying graph
  /// Returns (nodeId, tensorId) - the node is the tensorRef, tensorId is for data access
  internal func createTensor(shape: Shape, data: [Float]?) -> (nodeId: NodeID, tensorId: TensorID?)
  {
    markDirty()
    let nodeId: NodeID
    if let data = data {
      nodeId = graph.tensor(shape: shape, data: data)
    } else {
      nodeId = graph.tensor(shape: shape)
    }
    // Look up the tensorId from the nodeId
    let tensorId = graph.nodeToTensor[nodeId]
    return (nodeId, tensorId)
  }

  internal func getTensor(nodeId: NodeID) -> DGen.Tensor? {
    guard let tensorId = graph.nodeToTensor[nodeId] else { return nil }
    return graph.tensors[tensorId]
  }

  public func registerTensor(_ tensor: Tensor) {
    tensors.append(WeakRef(tensor))
  }

  public func registerSignal(_ signal: Signal) {
    signals.append(WeakRef(signal))
  }

  // MARK: - Public API for DGenLisp

  /// Add an output signal to the graph for compilation
  public func addOutput(_ signal: Signal, channel: Int) {
    let _ = node(.output(channel), [signal.nodeId])
  }

  public var debugNodeCount: Int { graph.nodes.count }
  public var debugTensorCount: Int { graph.tensors.count }
  public var debugMemoryCellCount: Int { graph.totalMemoryCells }

  /// Compile the graph without creating a runtime (for dylib export)
  public func compileOnly(frameCount: Int, voiceCount: Int = 1) throws -> CompilationResult {
    return try CompilationPipeline.compile(
      graph: graph,
      backend: .c,
      options: .init(
        frameCount: frameCount,
        debug: DGenConfig.debug,
        forceScalar: graph.singleSampleLoop || ProcessInfo.processInfo.environment["DGEN_FORCE_SCALAR"] == "1",
        voiceCount: voiceCount,
        enableBufferReuse: DGenConfig.enableBufferReuse,
        gemmStrategy: DGenConfig.gemmStrategy)
    )
  }

  // MARK: - Graph Clearing

  /// Clear computation nodes while preserving parameter state and compilation cache
  /// Called after backward() to prevent node accumulation
  public func clearComputationGraph() {
    // 1. Clear all graph nodes and reset allocation counters
    // Safe because cellAllocationSizes/lazyCells/frameAwareCells are also cleared below,
    // so old cell IDs have no remaining references. Resetting prevents unbounded growth
    // of cell ID space across training epochs.
    graph.nodes.removeAll()
    graph.resetCounters()
    pureNodes.removeAll()

    // 2. Clear all tensors - refresh() will recreate them
    graph.tensors.removeAll()
    graph.nodeToTensor.removeAll()
    graph.cellToTensor.removeAll()
    // tensor IDs restart too: a stale entry would mark an unrelated tensor constant
    graph.constantTensors.removeAll()

    // 3. Clear lazy cell state (will be recreated for new tensors)
    graph.lazyCells.removeAll()
    graph.frameAwareCells.removeAll()
    // Keyed by cell IDs that resetCounters() recycles from 0, so stale hop tags
    // would silently re-address unrelated tensors on the next epoch.
    graph.frameAwareCellHops.removeAll()
    graph.frameAwareCellScatter.removeAll()
    graph.cellAllocationSizes.removeAll()

    // 4. Clear persistent cells and gradient side effects
    graph.persistentCells.removeAll()
    graph.parameterCells.removeAll()
    graph.gradientSideEffects.removeAll()
    graph.tensorGradCells.removeAll()
    graph.tensorGradCarryCells.removeAll()
    graph.gradCarryCells.removeAll()
    graph.lastForwardNodeId = nil
    graph.simdOptimizedConv2Ds.removeAll()
    // Node IDs restart from 0 after a clear, so stale realize() materialization
    // requests would pin (as DCE roots) and materialize unrelated nodes of the
    // next graph.
    graph.materializeNodes.removeAll()
    graph.conv2dMaskCells.removeAll()
    unsupportedGradientNodes.removeAll()

    // 5. Clear gradient cells from registry (they'll be recreated on next backward)
    parameterRegistry.tensorGradCells.removeAll()
    parameterRegistry.signalGradCells.removeAll()

    // 6. Clear stateful cell initial values (recreated on next build)
    cellInitialValues.removeAll()

    // 7. Invalidate instance caches
    compilationCache = nil
    runtimeCache = nil
    isDirty = true

    // 7. A fresh identifier signifies a new graph. Take it from the shared counter: `id += 1`
    // could collide with another LazyGraph's id and let its tensors skip refresh().
    id = LazyGraph._nextId
    LazyGraph._nextId += 1

    // 8. Prune dead refs and refresh surviving tensors/signals
    tensors = tensors.filter { $0.value != nil }
    for ref in tensors {
      ref.value?.refresh()
    }
    signals = signals.filter { $0.value != nil }
    for ref in signals {
      guard let signal = ref.value else { continue }
      // Re-entrant Lisp evaluation must recreate params at their original AST
      // position so node/cell ordering stays identical to a fresh evaluation.
      // evalParam refreshes these named survivors on demand.
      if !parameterRegistry.isNamed(signal) {
        signal.refresh()
      }
    }
  }
}

// MARK: - Default Graph

/// Thread-local default graph for implicit graph management
/// Each thread gets its own graph to avoid concurrency issues
public class LazyGraphContext {
  /// Opt-in cache carry-over for workloads which deliberately rebuild an identical
  /// topology in fresh graphs. Disabled by default so compile and test callers keep
  /// reset's historical isolation semantics.
  public static var preserveCompilationCaches = false

  /// Enables detailed timing/hash collection for the current graph. Hashing very
  /// large generated kernels is deliberately skipped unless this is enabled.
  public static var collectExecutionTiming = false {
    didSet { _current?.timingEnabled = collectExecutionTiming }
  }

  /// The current default graph (thread-local via static)
  /// Internal so DGenConfig.didSet can propagate changes
  internal static var _current: LazyGraph?

  /// Get or create the current default graph
  public static var current: LazyGraph {
    if _current == nil {
      _current = LazyGraph()
      _current?.timingEnabled = collectExecutionTiming
    }
    return _current!
  }

  /// Set a new default graph
  public static func setCurrent(_ graph: LazyGraph) {
    _current = graph
  }

  /// Reset to a fresh graph
  public static func reset() {
    // Clear the parameter registry when resetting graph. Only compiled artifacts,
    // never memory contents or parameter objects, may cross this boundary.
    let carriedRuntimeCache =
      preserveCompilationCaches ? (_current?.runtimeCacheByKernelHash ?? [:]) : [:]
    let carriedRuntimeCacheOrder =
      preserveCompilationCaches ? (_current?.runtimeCacheInsertionOrder ?? []) : []
    _current?.parameterRegistry.clear()
    let fresh = LazyGraph()
    fresh.runtimeCacheByKernelHash = carriedRuntimeCache
    fresh.runtimeCacheInsertionOrder = carriedRuntimeCacheOrder
    fresh.timingEnabled = collectExecutionTiming
    _current = fresh
  }
}
