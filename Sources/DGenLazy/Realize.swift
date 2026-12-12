// Realize - Compilation and execution of lazy graphs
//
// Implements realize() which compiles the lazy graph and runs it on Metal/CPU,
// returning the computed values.

import Foundation
#if !canImport(Darwin)
// Linux Foundation does not re-export CFAbsoluteTime*/CoreFoundation.
import CoreFoundation
#endif
import DGen

// MARK: - LazyRuntime Protocol

/// Abstraction over Metal and C runtimes for realize() execution
public protocol LazyRuntime: AnyObject {
    var cellAllocations: CellAllocations { get }
    func zeroAllBuffers()
    func runNoCopy(frameCount: Int)
    func memoryPointer() -> UnsafeMutablePointer<Float>?
    func outputsPointer() -> UnsafeMutablePointer<Float>?
    func profileKernels(frameCount: Int) -> [(index: Int, name: String, dispatchInfo: String, gpuMs: Double)]
    /// Why the last runNoCopy did not complete, or nil.
    var lastRunError: String? { get }
}

extension CLazyRuntime {
    public var lastRunError: String? { nil }
    public func profileKernels(frameCount: Int) -> [(index: Int, name: String, dispatchInfo: String, gpuMs: Double)] { [] }
}

#if canImport(Metal)
extension MetalCompiledKernel: LazyRuntime {
    public func memoryPointer() -> UnsafeMutablePointer<Float>? {
        getBuffer(name: "memory")?.contents().assumingMemoryBound(to: Float.self)
    }

    public func outputsPointer() -> UnsafeMutablePointer<Float>? {
        getBuffer(name: "outputs")?.contents().assumingMemoryBound(to: Float.self)
    }
}
#endif

/// C backend runtime wrapper for lazy execution
public class CLazyRuntime: LazyRuntime {
    public let cellAllocations: CellAllocations
    private let kernel: CCompiledKernel
    private let memory: UnsafeMutablePointer<Float>
    private let outputs: UnsafeMutablePointer<Float>
    private let memorySize: Int
    private let outputsSize: Int

    public init(
        kernels: [CompiledKernel],
        cellAllocations: CellAllocations,
        memorySize: Int,
        frameCount: Int,
        defaultHostSampleRate: Float
    ) throws {
        self.cellAllocations = cellAllocations
        self.memorySize = max(memorySize, 1024)
        // The C backend emits frame loops that step 4 frames at a time and store
        // whole `vst1q_f32` vectors, so a call with `frameCount % 4 != 0` writes
        // up to 3 float lanes past frame `frameCount - 1`. Round the buffer up to
        // the SIMD group so that tail is inside the allocation. (Real OOB on every
        // platform; macOS's size-class allocator merely absorbed it silently.)
        self.outputsSize = (frameCount + 3) & ~3

        // Concatenate all kernel sources into a single C file
        let combinedSource = kernels.map { $0.source }.joined(separator: "\n\n")
        self.kernel = CCompiledKernel(
            source: combinedSource,
            cellAllocations: cellAllocations,
            memorySize: self.memorySize,
            defaultHostSampleRate: defaultHostSampleRate
        )

        self.memory = .allocate(capacity: self.memorySize)
        self.memory.initialize(repeating: 0, count: self.memorySize)
        self.outputs = .allocate(capacity: self.outputsSize)
        self.outputs.initialize(repeating: 0, count: self.outputsSize)

        try kernel.compileAndLoad()
    }

    public func zeroAllBuffers() {
        memory.initialize(repeating: 0, count: memorySize)
        outputs.initialize(repeating: 0, count: outputsSize)
    }

    public func runNoCopy(frameCount: Int) {
        let inputs = [Float](repeating: 0, count: frameCount)
        inputs.withUnsafeBufferPointer { inBuf in
            kernel.runWithMemory(
                outputs: outputs,
                inputs: inBuf.baseAddress!,
                memory: UnsafeMutableRawPointer(memory),
                frameCount: frameCount
            )
        }
    }

    public func memoryPointer() -> UnsafeMutablePointer<Float>? { memory }
    public func outputsPointer() -> UnsafeMutablePointer<Float>? { outputs }

    deinit {
        memory.deallocate()
        outputs.deallocate()
        kernel.cleanup()
    }
}

// MARK: - Execution Context

/// Stores compilation and runtime state for a realized graph
public class ExecutionContext {
    let compilationResult: CompilationResult
    let runtime: LazyRuntime
    let frameCount: Int

    init(compilationResult: CompilationResult, runtime: LazyRuntime, frameCount: Int) {
        self.compilationResult = compilationResult
        self.runtime = runtime
        self.frameCount = frameCount
    }
}

// MARK: - LazyGraph Compilation

extension LazyGraph {
    /// Compile and run the graph, returning the execution context
    func compile(frameCount: Int) throws -> ExecutionContext {
        lastExecutionTiming = LazyExecutionTiming()

        // Use cached compilation if available and not dirty.
        // Constant node values are baked into kernel source as literals, so the
        // fingerprint must include them — node/tensor counts alone would reuse
        // stale kernels when a rebuilt graph changes only a constant (e.g. a
        // scheduled loss weight ramping across steps).
        var constantsHash: UInt64 = 0
        for (id, node) in graph.nodes {
            if case let .constant(value) = node.op {
                var h: UInt64 = 14695981039346656037
                h ^= UInt64(bitPattern: Int64(id))
                h &*= 1099511628211
                h ^= UInt64(value.bitPattern)
                h &*= 1099511628211
                constantsHash &+= h  // commutative combine: no key sort needed
            }
        }
        let compileFingerprint =
            "\(graph.nodes.count)|\(graph.tensors.count)|\(constantsHash)|\(frameCount)|backend:\(DGenConfig.backend)|gemm:\(DGenConfig.gemmStrategy)|reuse:\(DGenConfig.enableBufferReuse)"

        if !isDirty, let cached = compilationCache, let runtime = runtimeCache,
           let fullCached = fullCompilationCache, fullCached.fingerprint == compileFingerprint {
            lastExecutionTiming.fullCompilationCacheHit = true
            lastExecutionTiming.runtimeCacheHit = true
            if timingEnabled {
                lastExecutionTiming.kernelSourceHashes = [kernelSourceHash(cached.kernels)]
            }
            return ExecutionContext(compilationResult: cached, runtime: runtime, frameCount: frameCount)
        }

        // Fast path: reuse full compilation cache when graph topology is unchanged.
        // CompilationResult.graph is a reference type, so cached results see current tensor data.
        // A SignalTensor/Tensor realize() resolves its readback through graph.nodeToTensor /
        // frameAwareCells / tensors, which clearComputationGraph() wipes and only a real
        // compile repopulates: its cache entry keeps them (Readback) and a hit restores them.
        // The graph's structure before compiling (compile may annotate it): the key a later
        // rebuild of the same graph is looked up by.
        let structure: UInt64? = structuralHash()
        if let h = structure, let cached = fullCompilationCaches[compileFingerprint] {
            if cached.structure == h, graph.materializeNodes.isEmpty || cached.readback != nil {
                if let rb = cached.readback {
                    // what compile added or allocated; this step's tensor data stays
                    for (k, v) in rb.nodeToTensor { graph.nodeToTensor[k] = v }
                    for (k, v) in rb.frameAwareCells { graph.frameAwareCells[k] = v }
                    for (k, v) in rb.tensors {
                        if var cur = graph.tensors[k] {
                            cur.cellId = v.cellId
                            cur.isLazy = v.isLazy
                            graph.tensors[k] = cur
                        } else {
                            graph.tensors[k] = v
                        }
                    }
                }
                fullCompilationCache = (fingerprint: compileFingerprint, result: cached.result, runtime: cached.runtime)
                compilationCache = cached.result
                runtimeCache = cached.runtime
                isDirty = false
                lastExecutionTiming.fullCompilationCacheHit = true
                lastExecutionTiming.runtimeCacheHit = true
                if timingEnabled {
                    lastExecutionTiming.kernelSourceHashes = [kernelSourceHash(cached.result.kernels)]
                }
                return ExecutionContext(compilationResult: cached.result, runtime: cached.runtime, frameCount: frameCount)
            }
        }

        // Compile the graph
        let compilationStart = CFAbsoluteTimeGetCurrent()
        let result = try CompilationPipeline.compile(
            graph: graph,
            backend: DGenConfig.backend,
            options: .init(
                frameCount: frameCount,
                debug: DGenConfig.debug,
                enableBufferReuse: DGenConfig.enableBufferReuse,
                gemmStrategy: DGenConfig.gemmStrategy)
        )
        lastExecutionTiming.compilationMS =
            (CFAbsoluteTimeGetCurrent() - compilationStart) * 1000

        if DGenConfig.debug {
            let kernelCount = result.kernels.count
            let totalSourceChars = result.kernels.reduce(0) { $0 + $1.source.count }
            print("DGenLazy.compile: kernels=\(kernelCount) totalSourceChars=\(totalSourceChars) frameCount=\(frameCount)")
        }

        if let outputPath = DGenConfig.kernelOutputPath {
            print("DGenLazy.compile: kernelOutputPath=\(outputPath)")
            writeKernelsToDisk(result, outputPath)
        }

        // Reuse cached runtime if kernel sources are identical, otherwise create a new one.
        // Identical topology produces identical MSL each epoch, so we skip MTLLibrary compilation.
        let shouldHash = timingEnabled || !runtimeCacheByKernelHash.isEmpty
        let kernelHash = shouldHash ? kernelSourceHash(result.kernels) : nil
        if timingEnabled, let kernelHash {
            lastExecutionTiming.kernelSourceHashes = [kernelHash]
        }
        let runtime: LazyRuntime
        if let kernelHash, let cached = runtimeCacheByKernelHash[kernelHash] {
            runtime = cached
            lastExecutionTiming.runtimeCacheHit = true
        } else {
            let runtimeStart = CFAbsoluteTimeGetCurrent()
            runtime = try createRuntime(from: result, frameCount: frameCount)
            lastExecutionTiming.runtimeCreationMS =
                (CFAbsoluteTimeGetCurrent() - runtimeStart) * 1000
            // Seed the cache after the first compile without paying for hashing
            // in ordinary single-shot execution.
            let cacheKey = kernelHash ?? kernelSourceHash(result.kernels)
            cacheRuntime(runtime, forKernelHash: cacheKey)
        }

        fullCompilationCache = (fingerprint: compileFingerprint, result: result, runtime: runtime)
        if let structure {
            let readback = graph.materializeNodes.isEmpty ? nil
                : Readback(nodeToTensor: graph.nodeToTensor, tensors: graph.tensors, frameAwareCells: graph.frameAwareCells)
            cacheFullCompilation(compileFingerprint, structure: structure, result: result, runtime: runtime, readback: readback)
        }
        compilationCache = result
        runtimeCache = runtime
        isDirty = false

        return ExecutionContext(compilationResult: result, runtime: runtime, frameCount: frameCount)
    }

    /// Hash all kernel sources to produce a cache key for runtime reuse
    private func kernelSourceHash(_ kernels: [CompiledKernel]) -> UInt64 {
        // Include source boundaries so ["ab", "c"] cannot alias ["a", "bc"].
        var hash: UInt64 = 14695981039346656037
        for kernel in kernels {
            hash ^= UInt64(kernel.source.utf8.count)
            hash &*= 1099511628211
            for byte in kernel.source.utf8 {
                hash ^= UInt64(byte)
                hash &*= 1099511628211
            }
        }
        return hash
    }


    /// Create a backend-appropriate runtime from compilation output
    private func createRuntime(from result: CompilationResult, frameCount: Int) throws -> LazyRuntime {
        switch DGenConfig.backend {
        case .metal:
            #if canImport(Metal)
                return try MetalCompiledKernel(
                    kernels: result.kernels,
                    cellAllocations: result.cellAllocations,
                    context: result.context,
                    frameCount: frameCount
                )
            #else
                throw DGenLazyError.runtimeError(
                    "Metal backend is unavailable on this platform; use the C backend (DGenConfig.backend = .c)")
            #endif
        case .c:
            return try CLazyRuntime(
                kernels: result.kernels,
                cellAllocations: result.cellAllocations,
                memorySize: result.totalMemorySlots,
                frameCount: frameCount,
                defaultHostSampleRate: result.graph.sampleRate
            )
        }
    }

    /// Physical (offset, contents) of every forward recurrent-state cell, for
    /// `carryRecurrentState`: history cells, delay lines, and circular
    /// `bufferView` rings with their write cursors (so FIRs stream seamlessly).
    /// Gradient carry cells and stateful clocks (phasors) are never carried.
    func snapshotRecurrentState(context: ExecutionContext) -> [(Int, [Float])] {
        guard let mem = context.runtime.memoryPointer() else { return [] }
        let runtimeId = ObjectIdentifier(context.runtime)
        if recurrentStateLayout?.runtime != runtimeId {
            let g = context.compilationResult.graph
            let mappings = context.compilationResult.cellAllocations.cellMappings
            var cells = Set<CellID>()
            for node in g.nodes.values {
                switch node.op {
                case .historyRead(let c), .historyWrite(let c), .historyReadWrite(let c):
                    cells.insert(c)
                case .delayLine(let buf, let pos, let out, _, _):
                    cells.formUnion([buf, pos, out])
                default: break
                }
            }
            // Carry circular bufferView rings and their write-head accumulators.
            for tensor in g.tensors.values {
                for transform in tensor.transforms {
                    if case .slidingWindow(_, _, let posNode?) = transform {
                        cells.insert(tensor.cellId)
                        var stack = [posNode]
                        var visited = Set<NodeID>()
                        while let nid = stack.popLast() {
                            guard visited.insert(nid).inserted, let n = g.nodes[nid] else { continue }
                            if case .accum(let c) = n.op {
                                cells.insert(c)
                            } else {
                                stack.append(contentsOf: n.inputs)
                            }
                        }
                    }
                }
            }
            // Only cells with a known physical slot and size are carried.
            let layout = cells.sorted().compactMap { c -> (offset: Int, size: Int)? in
                guard let offset = mappings[c], let size = g.cellAllocationSizes[c] else { return nil }
                return (offset, size)
            }
            recurrentStateLayout = (runtimeId, layout)
        }
        return (recurrentStateLayout?.cells ?? []).map { cell in
            (cell.offset, Array(UnsafeBufferPointer(start: mem + cell.offset, count: cell.size)))
        }
    }

    /// Inject tensor data into memory buffer
    func injectTensorData(context: ExecutionContext) {
        if let memPtr = context.runtime.memoryPointer() {
            DGen.injectTensorData(result: context.compilationResult, memory: memPtr)
        }
    }

    /// Inject Signal param values into memory buffer
    func injectSignalParams(context: ExecutionContext) {
        guard let memPtr = context.runtime.memoryPointer() else { return }
        let cellMappings = context.compilationResult.cellAllocations.cellMappings

        for signal in parameterRegistry.signals {
            guard let cellId = signal.cellId,
                  let value = signal.data else { continue }

            // Map logical cell to physical cell
            let physicalCell = cellMappings[cellId] ?? cellId
            memPtr[physicalCell] = value
        }

        // Inject initial values for stateful cells (e.g., click cells)
        for (cellId, value) in cellInitialValues {
            let physicalCell = cellMappings[cellId] ?? cellId
            memPtr[physicalCell] = value
        }
    }

    /// Run the compiled graph
    func run(context: ExecutionContext, preserveState: Bool) throws {
        if !preserveState {
            let carried = carryRecurrentState && !pendingRecurrentStateReset
                ? snapshotRecurrentState(context: context) : []
            pendingRecurrentStateReset = false
            context.runtime.zeroAllBuffers()
            injectTensorData(context: context)
            injectSignalParams(context: context)
            if let mem = context.runtime.memoryPointer() {
                for (offset, values) in carried {
                    values.withUnsafeBufferPointer { (mem + offset).update(from: $0.baseAddress!, count: $0.count) }
                }
            }
        }
        let executionStart = CFAbsoluteTimeGetCurrent()
        context.runtime.runNoCopy(frameCount: context.frameCount)
        lastExecutionTiming.executionMS =
            (CFAbsoluteTimeGetCurrent() - executionStart) * 1000
        if let message = context.runtime.lastRunError {
            throw NSError(domain: "MetalError", code: 6, userInfo: [NSLocalizedDescriptionKey: message])
        }
    }

    /// Read output buffer
    func readOutputs(context: ExecutionContext) -> [Float] {
        var outputs = [Float](repeating: 0, count: context.frameCount)
        if let outPtr = context.runtime.outputsPointer() {
            for i in 0..<context.frameCount {
                outputs[i] = outPtr[i]
            }
        }
        return outputs
    }

    /// Read tensor data from memory buffer, walking the transform chain to map indices
    func readTensorData(context: ExecutionContext, tensorId: TensorID) -> [Float]? {
        guard let tensor = context.compilationResult.graph.tensors[tensorId] else { return nil }

        let physicalCellId = context.compilationResult.cellAllocations.cellMappings[tensor.cellId] ?? tensor.cellId

        guard let memPtr = context.runtime.memoryPointer() else { return nil }

        // Check if this is a frame-aware tensor (allocated as tensorSize * frameCount)
        // frameAwareCells uses the tensor's cellId (before physical remapping)
        let frameCount: Int
        if let frameAwareInfo = context.compilationResult.graph.frameAwareCells[tensor.cellId] {
            frameCount = frameAwareInfo.frameCount
        } else {
            frameCount = 1
        }

        let outputSize = tensor.size * frameCount
        var data = [Float](repeating: 0, count: outputSize)

        // Fast path: no transforms, contiguous base
        if tensor.transforms.isEmpty && tensor.baseStrides == DGen.Tensor.computeRowMajorStrides(tensor.baseShape) {
            for i in 0..<outputSize {
                data[i] = memPtr[physicalCellId + i]
            }
            return data
        }

        // Slow path: walk transform chain for each element
        let shape = tensor.shape
        let baseStrides = tensor.baseStrides
        let transforms = tensor.transforms

        for frame in 0..<frameCount {
            let frameOffset = frame * tensor.size
            let baseFrameOffset = frame * tensor.baseSize

            for flatIdx in 0..<tensor.size {
                // Convert flat index to multi-dimensional indices for output shape
                var indices = flatToMultiIndex(flatIdx, shape)
                var currentShape = shape
                var inBounds = true

                // Walk transforms BACKWARDS
                for transform in transforms.reversed() {
                    if !inBounds { break }

                    switch transform {
                    case .pad(let padding, let inputShape):
                        // Check bounds and adjust indices
                        for (i, pad) in padding.enumerated() {
                            let idx = indices[i]
                            let innerSize = currentShape[i] - pad.left - pad.right
                            if idx < pad.left || idx >= pad.left + innerSize {
                                inBounds = false
                                break
                            }
                            indices[i] = idx - pad.left
                        }
                        currentShape = inputShape

                    case .asStrided(_, let strides, let offset, let inputShape):
                        // Convert strided indices to flat offset, then to input indices
                        var flatOffset = offset
                        for (i, idx) in indices.enumerated() {
                            flatOffset += idx * strides[i]
                        }
                        indices = flatToMultiIndex(flatOffset, inputShape)
                        currentShape = inputShape

                    case .reshape(_, let inputShape):
                        // Linearize then un-linearize
                        let flat = multiIndexToFlat(indices, currentShape)
                        indices = flatToMultiIndex(flat, inputShape)
                        currentShape = inputShape

                    case .transpose(let axes, let inputShape):
                        // Inverse permutation
                        var inverse = [Int](repeating: 0, count: axes.count)
                        for (i, axis) in axes.enumerated() {
                            inverse[axis] = i
                        }
                        indices = inverse.map { indices[$0] }
                        currentShape = inputShape

                    case .shrink(let ranges, let inputShape):
                        // Add start offsets
                        for (i, range) in ranges.enumerated() {
                            if let r = range {
                                indices[i] += r.start
                            }
                        }
                        currentShape = inputShape

                    case .expand(_, let inputShape):
                        // Clamp broadcast dims to 0
                        for (i, dim) in inputShape.enumerated() {
                            if dim == 1 {
                                indices[i] = 0
                            }
                        }
                        currentShape = inputShape

                    case .repeatTile(let innerShape, _):
                        // Modular indexing
                        for (i, dim) in innerShape.enumerated() {
                            indices[i] = indices[i] % dim
                        }
                        currentShape = innerShape

                    case .slidingWindow(let windowSize, let inputShape, let positionNode):
                        let lastDim = indices.count - 1
                        if positionNode != nil {
                            // Circular buffer mode: reconstruct per-frame writePos from accum cell
                            // In single-shot DGenLazy execution, writePos == frame (accum starts at 0)
                            let bufSize = inputShape[lastDim]
                            let pos = frame  // In single-shot mode, position == frame index
                            let raw = pos - windowSize + 1 + indices[lastDim]
                            indices[lastDim] = ((raw % bufSize) + bufSize) % bufSize
                        } else {
                            // Original mode: index i at frame f → base[f - windowSize + 1 + i]
                            let baseIdx = frame - windowSize + 1 + indices[lastDim]
                            if baseIdx < 0 {
                                inBounds = false
                            } else {
                                indices[lastDim] = baseIdx
                            }
                        }
                        currentShape = inputShape
                    }
                }

                var value: Float = 0.0
                if inBounds {
                    // Compute base memory offset
                    var baseOffset = 0
                    for (i, idx) in indices.enumerated() {
                        baseOffset += idx * baseStrides[i]
                    }
                    value = memPtr[physicalCellId + baseFrameOffset + baseOffset]
                }

                data[frameOffset + flatIdx] = value
            }
        }

        return data
    }

    /// Convert flat index to multi-dimensional indices (row-major)
    private func flatToMultiIndex(_ flat: Int, _ shape: [Int]) -> [Int] {
        var indices = [Int](repeating: 0, count: shape.count)
        var remaining = flat
        for i in 0..<shape.count {
            let stride = shape[(i + 1)...].reduce(1, *)
            indices[i] = remaining / stride
            remaining = remaining % stride
        }
        return indices
    }

    /// Convert multi-dimensional indices to flat index (row-major)
    private func multiIndexToFlat(_ indices: [Int], _ shape: [Int]) -> Int {
        var flat = 0
        for i in 0..<shape.count {
            let stride = shape[(i + 1)...].reduce(1, *)
            flat += indices[i] * stride
        }
        return flat
    }
}

// MARK: - Tensor Realize

extension Tensor {
    /// Execute the computation graph and return the tensor data
    ///
    /// ```swift
    /// let t = Tensor([1, 2, 3]) * 2 + 1
    /// let values = try t.realize()  // [3, 5, 7]
    /// ```
    ///
    /// - Returns: Flat array of tensor values in row-major order
    public func realize() throws -> [Float] {
        // If we already have data (e.g., gradient tensors), return it directly
        if let data = getData() {
            return data
        }

        // For static tensors, we use frameCount=1
        let frameCount = 1

        // Add output to drive computation
        if isScalar {
            let _ = graph.node(.output(0), [nodeId])
        } else {
            // Sum to drive computation
            let sumNode = graph.node(.sum, [nodeId])
            let _ = graph.node(.output(0), [sumNode])
        }

        // Mark this node for materialization if it's a tensor
        // allocateTensorOutputs will create a tensor for this node during compilation
        // and materialize=true ensures allocateTensorMemory allocates memory for it
        if !isScalar {
            graph.graph.materializeNodes.insert(nodeId)
        }

        // Compile and run
        let context = try graph.compile(frameCount: frameCount)
        try graph.run(context: context, preserveState: false)

        // Read tensor data from memory
        // Look up tensorId from nodeToTensor (created during compilation by allocateTensorOutputs)
        if let tensorId = self.tensorId ?? graph.graph.nodeToTensor[nodeId] {
            if let data = graph.readTensorData(context: context, tensorId: tensorId) {
                return data
            }
        }

        // Fallback for scalar tensors - read from output
        if isScalar {
            return graph.readOutputs(context: context)
        }

        // Should not reach here after the changes above
        throw DGenLazyError.cannotRealizeDerivedTensor
    }
}

// MARK: - Signal Realize

extension Signal {
    /// Execute the computation graph and return the signal samples
    ///
    /// ```swift
    /// let osc = Signal.phasor(440)
    /// let wave = sin(osc * 2 * .pi)
    /// let samples = try wave.realize(frames: 1024)
    /// ```
    ///
    /// - Parameters:
    ///   - frames: Number of frames to compute (default: DGenConfig.defaultFrameCount)
    ///   - preserveState: If true, maintain state across realize() calls (for inference)
    /// - Returns: Array of samples, one per frame
    public func realize(frames: Int = DGenConfig.defaultFrameCount, preserveState: Bool = false) throws -> [Float] {
        // Add output node for this signal
        let _ = graph.node(.output(0), [nodeId])

        // Compile and run
        let context = try graph.compile(frameCount: frames)
        try graph.run(context: context, preserveState: preserveState)

        // Read outputs
        return graph.readOutputs(context: context)
    }
}

// MARK: - SignalTensor Realize

extension SignalTensor {
    /// Execute the computation graph and return the signal tensor data
    ///
    /// ```swift
    /// let freqs = Tensor([440, 880, 1320])
    /// let phases = Signal.phasor(freqs)
    /// let data = try phases.realize(frames: 64)  // [64 * 3] flattened
    /// ```
    ///
    /// - Parameters:
    ///   - frames: Number of frames to compute
    ///   - preserveState: If true, maintain state across realize() calls
    /// - Returns: Flat array of values: [frame0_elem0, frame0_elem1, ..., frame1_elem0, ...]
    public func realize(frames: Int = DGenConfig.defaultFrameCount, preserveState: Bool = false) throws -> [Float] {
        // Sum to scalar for output (drives computation)
        let sumNode = graph.node(.sum, [nodeId])
        let _ = graph.node(.output(0), [sumNode])

        // Mark this node for materialization so we can read the tensor values
        graph.graph.materializeNodes.insert(nodeId)

        // Compile and run
        let context = try graph.compile(frameCount: frames)
        try graph.run(context: context, preserveState: preserveState)

        // Read tensor data from memory
        // Look up tensorId from nodeToTensor (created during compilation)
        if let tensorId = self.tensorId ?? graph.graph.nodeToTensor[nodeId] {
            if let data = graph.readTensorData(context: context, tensorId: tensorId) {
                return data
            }
        }

        // Fallback - return the summed output
        return graph.readOutputs(context: context)
    }

    /// Compile this SignalTensor once into a reusable runner so subsequent
    /// forward batches only update input Tensor buffers and dispatch the
    /// compiled Metal/C kernels with zero graph rebuild or shader recompilation.
    public func compileRunner(frames: Int = DGenConfig.defaultFrameCount) throws -> CompiledSignalTensorRunner {
        let sumNode = graph.node(.sum, [nodeId])
        let _ = graph.node(.output(0), [sumNode])
        graph.graph.materializeNodes.insert(nodeId)

        let context = try graph.compile(frameCount: frames)
        guard let tensorId = self.tensorId ?? graph.graph.nodeToTensor[nodeId] else {
            throw DGenLazyError.cannotRealizeDerivedTensor
        }
        return CompiledSignalTensorRunner(
            graph: graph,
            context: context,
            outputTensorId: tensorId,
            frames: frames,
            shape: shape
        )
    }
}

/// Reusable compiled forward runner for a `SignalTensor` (e.g. `[B]`-lane GPU
/// synth evaluation). Calling `run(updates:)` writes new tensor values into the
/// existing `Graph` and dispatches the compiled Metal/C kernels directly.
public final class CompiledSignalTensorRunner {
    private let graph: LazyGraph
    private let context: ExecutionContext
    private let outputTensorId: TensorID
    public let frames: Int
    public let shape: Shape

    init(
        graph: LazyGraph,
        context: ExecutionContext,
        outputTensorId: TensorID,
        frames: Int,
        shape: Shape
    ) {
        self.graph = graph
        self.context = context
        self.outputTensorId = outputTensorId
        self.frames = frames
        self.shape = shape
    }

    public func run(updates: [(Tensor, [Float])]) throws -> [Float] {
        for (tensor, values) in updates {
            tensor.updateDataLazily(values)
        }
        try graph.run(context: context, preserveState: false)
        guard let data = graph.readTensorData(context: context, tensorId: outputTensorId) else {
            throw DGenLazyError.cannotRealizeDerivedTensor
        }
        return data
    }
}

extension LazyGraph {
    /// Write each compiled kernel's source to `<dir>/kernel_<idx>.txt` for
    /// offline inspection (profiling companion; Metal or C).
    public func dumpKernelSources(to dir: String) {
        guard let cached = fullCompilationCache else {
            print("[dump] No compiled runtime — run backward() first")
            return
        }
        try? FileManager.default.createDirectory(
            atPath: dir, withIntermediateDirectories: true)
        for (i, kernel) in cached.result.kernels.enumerated() {
            let path = "\(dir)/kernel_\(i).txt"
            try? kernel.source.write(toFile: path, atomically: true, encoding: .utf8)
        }
        print("[dump] Wrote \(cached.result.kernels.count) kernel sources to \(dir)")
    }
}

// MARK: - GPU Kernel Profiling

extension LazyGraph {
    /// Profile individual GPU kernel execution times.
    /// Must be called after at least one backward pass so the full compilation cache is warm.
    /// Prints a ranked table of kernels by GPU time to stdout.
    public func profileGPU(frames: Int) {
        guard let cached = fullCompilationCache else {
            print("[profile] No compiled runtime — run backward() first")
            return
        }

        print("[profile] Profiling \(cached.result.kernels.count) kernels (frameCount=\(frames))...")
        let timings = cached.runtime.profileKernels(frameCount: frames)
        guard !timings.isEmpty else {
            print("[profile] No timings returned (C backend?)")
            return
        }

        let total = timings.reduce(0.0) { $0 + $1.gpuMs }
        let sorted = timings.sorted { $0.gpuMs > $1.gpuMs }

        print(String(format: "[profile] Total GPU time: %.2fms across %d kernels", total, timings.count))
        print("[profile] Top kernels by GPU time:")
        print("  idx  name                                        dispatch                ms        %")
        for r in sorted {
            let pct = total > 0 ? r.gpuMs / total * 100 : 0
            let name = r.name.padding(toLength: 42, withPad: " ", startingAt: 0)
            let disp = r.dispatchInfo.padding(toLength: 22, withPad: " ", startingAt: 0)
            print(String(format: "  %3d  \(name)  \(disp)  %7.3f  %5.1f%%", r.index, r.gpuMs, pct))
        }
    }
}

// MARK: - Errors

public enum DGenLazyError: Error, LocalizedError {
    case cannotRealizeDerivedTensor
    case compilationFailed(String)
    case runtimeError(String)

    public var errorDescription: String? {
        switch self {
        case .cannotRealizeDerivedTensor:
            return "Cannot realize derived tensor without tensorId. Store intermediate results in a tensor first."
        case .compilationFailed(let message):
            return "Compilation failed: \(message)"
        case .runtimeError(let message):
            return "Runtime error: \(message)"
        }
    }
}
