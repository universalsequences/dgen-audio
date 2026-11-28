import Foundation

public struct Node {
    public let id: NodeID
    public var op: LazyOp
    public let inputs: [NodeID]
    public var temporalDependencies: [NodeID] = []
    public var shape: ValueShape? = nil

    /// Returns all dependencies (both regular inputs and temporal dependencies)
    public var allDependencies: [NodeID] {
        return inputs + temporalDependencies
    }
}

open class Graph {
    /// Explicit C block gates: mux node -> condition. Only the true input is gated.
    /// Shared dependencies keep executing when any ungated consumer needs them.
    public var executionGates: [NodeID: NodeID] = [:]
    /// Per-frame gates (sample-gate): mux -> the state cells its body owns.
    /// Owned state (histories and delay lines written inside the body) holds
    /// on frames where the condition is off. The condition is tested inside
    /// the sample loop, so it may read owned state. A subset of `executionGates`.
    public var sampleGates: [NodeID: Set<CellID>] = [:]

    /// Conditions of per-frame gates.
    public var sampleGateConditions: Set<NodeID> {
        Set(sampleGates.keys.compactMap { executionGates[$0] })
    }

    /// Cells owned by any per-frame gate.
    public var sampleGateCells: Set<CellID> {
        sampleGates.values.reduce(into: Set<CellID>()) { $0.formUnion($1) }
    }

    public var next = 0
    public var nodes: [NodeID: Node] = [:]
    private var nextCellId = 0
    private var nextLazyCellId = -1  // Lazy cell IDs use negative numbers to avoid collision
    public var lazyCells: Set<CellID> = []  // Track which cells are lazy (not yet allocated)
    public var nextTensorId = 0
    public var tensors: [TensorID: Tensor] = [:]
    public var nodeToTensor: [NodeID: TensorID] = [:]
    public var cellToTensor: [CellID: TensorID] = [:]  // Maps cell IDs to their associated tensor

    /// Stored tensors written by poke. Their accesses are per-frame state, not
    /// immutable table lookups or frame-parallel scratch-memory operations.
    public var mutableTensorCells: Set<CellID> = []
    /// Tensors whose data is a literal of the program (never updated): the only tensor inputs a
    /// run-invariant subgraph may read (`runInvariantAnalysis`).
    public var constantTensors: Set<TensorID> = []

    public func mutableTensorReadCell(_ node: Node) -> CellID? {
        guard case .peek = node.op, let source = node.inputs.first,
              let tensorId = nodeToTensor[source], let tensor = tensors[tensorId],
              mutableTensorCells.contains(tensor.cellId) else { return nil }
        return tensor.cellId
    }

    /// The state cells `node` reads and writes: histories, ring and tensor
    /// memory, and the cells of self-contained stateful ops (phasor, latch, ...).
    public func stateAccess(_ node: Node) -> (reads: [CellID], writes: [CellID]) {
        switch node.op {
        case .historyRead(let cell), .memoryRead(let cell): return ([cell], [])
        case .historyWrite(let cell), .historyReadWrite(let cell), .memoryWrite(let cell): return ([], [cell])
        default: return (mutableTensorReadCell(node).map { [$0] } ?? [], node.op.persistentStateCellIds)
        }
    }

    public func isMutableTensorAccess(_ node: Node) -> Bool {
        if case .memoryWrite(let cell) = node.op { return mutableTensorCells.contains(cell) }
        return mutableTensorReadCell(node) != nil
    }

    /// Track allocation sizes for memory cells (especially large buffers like spectral scratch)
    public var cellAllocationSizes: [CellID: Int] = [:]

    /// Tracks hop-based update rate for nodes (hopSize, counterNodeId)
    /// Used for FFT/IFFT nodes and operations that inherit hop-based temporality
    public var nodeHopRate: [NodeID: (Int, NodeID)] = [:]

    /// Aperiodic clocks have no minimum spacing beyond one sample. Their
    /// hop metadata uses a dense storage stride of one, while the clock still
    /// gates execution. Sharing a trigger shares the exact same clock domain.
    public var eventHoldClocks: [NodeID: NodeID] = [:]
    public var eventClockNodes: Set<NodeID> = []
    /// Tie-break order for nodes a compile pass inserts: schedule as if the
    /// node had this id. Without it a pass-created node (and everything that
    /// waits on it) sorts after every original node that happens to be ready.
    public var schedulingKeys: [NodeID: NodeID] = [:]
    /// Event clocks whose events are sparse (at most one per lane group in
    /// practice, e.g. note onsets). Their blocks skip the all-lanes-active SIMD
    /// copy, which would never run and doubles the generated code.
    public var sparseEventClocks: Set<NodeID> = []

    /// Tracks buffer position dependencies for slidingWindow circular buffer mode.
    /// Maps bufferView result nodes to their writePos accum nodes.
    /// Propagated via temporalDependencies so defineGlobal/loadGlobal wiring works.
    public var nodePositionDep: [NodeID: NodeID] = [:]

    /// Sample rate for audio processing (default 44100 Hz)
    public var sampleRate: Float = 44100.0

    /// Maximum frame count for scratch buffer allocations (default 4096)
    /// Set this to match your actual frame count to reduce memory usage and computation
    public var maxFrameCount: Int = 4096

    /// Mapping from history cell IDs to gradient carry cell IDs.
    /// Used for temporal gradient flow through historyRead/historyWrite.
    public var gradCarryCells: [CellID: CellID] = [:]
    /// Broadcast nodes cloned for readers outside a BPTT reverse loop
    /// (clone -> source); the clone inherits the source's temporality.
    public var bpttRematClones: [NodeID: NodeID] = [:]
    public var tensorGradCells: [NodeID: CellID] = [:]

    /// Gradient carry cells that mirror a tensor-registered history cell (width W).
    /// memoryRead/memoryWrite of these cells use per-element tensor addressing;
    /// all vector-width BPTT branches gate on this set so scalar graphs are untouched.
    public var tensorGradCarryCells: Set<CellID> = []

    /// Track frame-aware tensor allocations: cellId -> (tensorSize, frameCount)
    /// Used for tensors with outbound dependencies that need tensorSize * frameCount cells.
    public var frameAwareCells: [CellID: (tensorSize: Int, frameCount: Int)] = [:]

    /// Hop size for frame-aware cells produced by hop-based nodes. These cells
    /// are only written/read on hop boundaries, so their storage holds one slot
    /// per hop (frameAwareCells.frameCount is the slot count) and addressing
    /// divides the frame index by this hop. Cells absent here use hop = 1.
    public var frameAwareCellHops: [CellID: Int] = [:]

    /// Persistent producer clocks for C streaming hop slices. Local frame zero
    /// need not be a tick when a process call starts partway through a hop.
    /// Batch/GPU tensors without a streaming clock retain frame-index masks.
    public var frameAwareCellClocks: [CellID: NodeID] = [:]

    /// Hop-sliced cells whose frame-rate reads must **zero-fill** between hop
    /// ticks instead of holding the tick's value.
    ///
    /// A hop-sliced value is defined only on its hop tick. `frameAwareOffset`
    /// maps every frame in a hop onto the single stored slot, which would make a
    /// frame-rate reader see the tick's value *held* across the whole hop. That
    /// is wrong in both directions:
    ///
    /// - **Adjoint**: it carries `dLoss/dy(tick)`, and the frames between ticks
    ///   are exactly the ones whose value the forward discarded — their adjoint
    ///   is identically zero. Holding replays the tick's adjoint `hop` times, so
    ///   anything that integrates an adjoint over audio frames
    ///   (`sampleGradWrite`, `peekGradWrite`, `selectRowGradWrite`) sums `hop`
    ///   spurious copies, each weighted by the wrong control interpolation.
    /// - **Forward**: a hop-gated tensor (`TensorHistory(hop:)`,
    ///   `make-history @hop`) advances once per hop; a frame-rate consumer reads
    ///   0 between ticks. That is the contract pinned by
    ///   `TensorHistoryHopGatingTests` / `HistoryHopGatingTests`, and it is what
    ///   keeps forward and backward mutually consistent — the adjoint of a
    ///   zero-filled read is itself a zero-filled read, whereas differentiating
    ///   a hold would require summing frame adjoints over each hop group.
    ///
    /// Populated for every hop-sliced frame-aware cell. The mask costs nothing
    /// inside a hop-gated block, where `frame % hop == 0` always holds.
    public var frameAwareCellScatter: Set<CellID> = []

    /// Cells that persist data across frame iterations (circular buffers, ring buffers, etc.)
    /// These must not be shared with other cells during buffer reuse optimization.
    public var persistentCells: Set<CellID> = []

    /// Host-addressable parameter cells.
    /// These must keep unique physical slots even when their compile-time lifetimes do not overlap.
    public var parameterCells: Set<CellID> = []

    /// Nodes that should have their tensor results materialized in memory (for realize())
    public var materializeNodes: Set<NodeID> = []
    /// Index nodes known to be finite and within their buffer (e.g. a delay
    /// line's clamped read position): reads through them skip the NaN guard.
    public var boundedIndexNodes: Set<NodeID> = []
    /// Compile every node into one sample-by-sample loop (`(scalar-loop)`):
    /// for feedback-heavy patches whose values would otherwise cross many
    /// small frame loops through scratch buffers.
    public var singleSampleLoop = false

    /// Side-effect nodes created during backward pass (e.g., gradient carry writes)
    /// These need to be chained with gradient outputs to ensure they execute.
    public var gradientSideEffects: [NodeID] = []

    /// Last node ID before gradient nodes were added.
    /// Used to separate forward and gradient node ordering during compilation.
    public var lastForwardNodeId: NodeID?
    public internal(set) var hasComputedGradients = false

    /// Conv2d nodes the Conv2DPass has annotated for SIMD-unrolled emission.
    public var simdOptimizedConv2Ds: Set<NodeID> = []

    /// Mask tensor cell associated with each SIMD-optimized conv2d — 12 floats laid
    /// out as three contiguous 4-lane masks: left-edge, full, right-edge.
    public var conv2dMaskCells: [NodeID: CellID] = [:]

    public init() {}

    public init(sampleRate: Float) {
        self.sampleRate = sampleRate
    }

    public init(maxFrameCount: Int) {
        self.maxFrameCount = maxFrameCount
    }

    public init(sampleRate: Float, maxFrameCount: Int) {
        self.sampleRate = sampleRate
        self.maxFrameCount = maxFrameCount
    }

    /// Reset node and cell counters for graph reuse
    /// Call this when clearing the graph to start fresh with IDs
    public func resetCounters() {
        eventHoldClocks.removeAll()
        eventClockNodes.removeAll()
        hasComputedGradients = false
        next = 0
        nextCellId = 0
        nextLazyCellId = -1
        nextTensorId = 0
    }

    /// Returns the total number of allocated memory cells
    public var totalMemoryCells: Int { nextCellId }

    @discardableResult public func n(_ op: LazyOp, _ ins: NodeID...) -> NodeID {
        return n(op, ins)
    }

    @discardableResult public func n(_ op: LazyOp, _ ins: [NodeID], shape: ValueShape? = nil)
        -> NodeID
    {
        let id = next
        next += 1
        nodes[id] = Node(id: id, op: op, inputs: ins)

        if case .param(let cellId) = op {
            parameterCells.insert(cellId)
        }

        // If shape is explicitly provided, use it. Otherwise, infer from inputs.
        if let explicitShape = shape {
            nodes[id]?.shape = explicitShape
        } else {
            // Gather input shapes
            let inputShapes = ins.compactMap { nodes[$0]?.shape }
            // Try to infer shape - fall back to .scalar if inference fails
            let inferredShape =
                (try? inferShape(op: op, inputs: inputShapes, graph: self)) ?? .scalar
            nodes[id]?.shape = inferredShape
        }

        // Sequence graphs, not just their root values. Shared dependencies are
        // already evaluated by the earlier operand and must not acquire a back
        // edge (e.g. seq(read, poke(buffer, ..., read + 1))).
        if case .seq = op, ins.count >= 2 {
            var completed = Set<NodeID>()
            for i in 0..<(ins.count - 1) {
                let a = ins[i]
                var pending = [a]
                while let current = pending.popLast() {
                    guard completed.insert(current).inserted, let node = nodes[current] else { continue }
                    pending.append(contentsOf: node.allDependencies)
                }
                var visited = completed
                pending = [ins[i + 1]]
                while let current = pending.popLast() {
                    guard visited.insert(current).inserted, let node = nodes[current] else { continue }
                    // Value edges only: an ordering edge carries no value, so
                    // what it orders before `current` need not follow the
                    // prefix. Following one walks into unrelated state (e.g.
                    // another delay line's write) and orders reads after a
                    // write that depends on them.
                    pending.append(contentsOf: node.inputs)
                    let touchesMemory: Bool
                    switch node.op {
                    case .memoryRead, .memoryWrite, .memoryAccumulate, .memoryCellSum, .peek:
                        touchesMemory = true
                    default:
                        touchesMemory = !node.op.persistentStateCellIds.isEmpty
                    }
                    if touchesMemory {
                        // A pure middle operand does not itself carry the
                        // earlier effects, so wait for the entire prefix.
                        for prior in ins[0...i] where !node.temporalDependencies.contains(prior) {
                            nodes[current]?.temporalDependencies.append(prior)
                        }
                    }
                }
            }
        }

        return id
    }

    /// Allocate a new cell ID for memory-based operations like phasor, latch, etc.
    /// For vector operations, this will allocate consecutive slots
    public func alloc(vectorWidth: Int = 1) -> CellID {
        let cellId = nextCellId
        nextCellId += vectorWidth
        // Track allocation size for later memory layout calculations
        cellAllocationSizes[cellId] = vectorWidth
        return cellId
    }

    /// Allocate a single cell (backward compatibility)
    public func alloc() -> CellID {
        return alloc(vectorWidth: 1)
    }

    /// Reserve a lazy cell ID (placeholder, no memory allocated yet).
    /// Used for tensor outputs that will be allocated later once we know temporality.
    /// Lazy cell IDs use negative numbers to avoid collision with real allocations.
    public func reserveLazyCellId() -> CellID {
        let cellId = nextLazyCellId
        nextLazyCellId -= 1
        lazyCells.insert(cellId)
        return cellId
    }

    /// Allocate real memory for a lazy cell, returning the new real cell ID.
    /// The tensor should be updated to use the returned cell ID.
    public func allocateLazyCell(_ lazyCellId: CellID, vectorWidth: Int) -> CellID {
        lazyCells.remove(lazyCellId)
        return alloc(vectorWidth: vectorWidth)
    }

    /// Allocate frame-aware tensor storage: tensorSize * frameCount cells.
    /// Used for tensors with outbound dependencies in frame-based blocks.
    /// Memory layout: memory[cellId + frameIdx * tensorSize + elemIdx]
    public func allocFrameAware(tensorSize: Int, frameCount: Int) -> CellID {
        let totalSize = tensorSize * frameCount
        let cellId = alloc(vectorWidth: totalSize)
        frameAwareCells[cellId] = (tensorSize: tensorSize, frameCount: frameCount)
        return cellId
    }

    public func seq(a: NodeID, b: NodeID) -> NodeID {
        return n(.seq, a, b)
    }
}

extension Lazy {
    public var varId: VarID? {
        switch self {
        case .variable(let id, _):
            return id
        default:
            return nil
        }
    }
}

extension Op {
    /// Every `Lazy` among the op's associated values, in any case, including
    /// nested tuples and arrays. Reflective, so a new case never silently
    /// drops an operand (renderer dependency analysis relies on this to bind
    /// cross-kernel globals read only inside index math).
    public var operands: [Lazy] {
        var found: [Lazy] = []
        func walk(_ value: Any) {
            if let lazy = value as? Lazy {
                found.append(lazy)
                return
            }
            let mirror = Mirror(reflecting: value)
            switch mirror.displayStyle {
            case .tuple?, .collection?, .enum?, .optional?:
                for child in mirror.children { walk(child.value) }
            default:
                return
            }
        }
        for child in Mirror(reflecting: self).children { walk(child.value) }
        return found
    }

}
