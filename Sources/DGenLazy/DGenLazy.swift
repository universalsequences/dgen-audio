// DGenLazy - Tinygrad-inspired lazy execution frontend for DGen
//
// Provides an ergonomic API for tensor operations, audio signal processing,
// and differentiable DSP with lazy evaluation.

import DGen

// MARK: - Global Configuration

/// Global configuration for DGenLazy
public enum DGenConfig {
    /// Execution backend (.metal or .cpu)
    public static var backend: Backend = .metal

    /// Audio sample rate in Hz
    public static var sampleRate: Float = 44100.0 {
        didSet { LazyGraphContext._current?.graph.sampleRate = sampleRate }
    }

    /// Default frame count for realize() calls
    public static var defaultFrameCount: Int = 1024

    /// Maximum frame count for GPU buffer allocations (default 4096)
    /// Set this before creating graphs if you need more than 4096 frames per realize() call
    public static var maxFrameCount: Int = 4096 {
        didSet { LazyGraphContext._current?.graph.maxFrameCount = maxFrameCount }
    }

    /// Kernels per Metal command buffer within one run (0: a single buffer). Splitting keeps
    /// long training steps under the macOS GPU watchdog on a display-driving GPU; results
    /// are unchanged. See MetalCompiledKernel.kernelsPerCommandBuffer.
    #if canImport(Metal)
    public static var metalKernelsPerCommandBuffer: Int {
        get { MetalCompiledKernel.kernelsPerCommandBuffer }
        set { MetalCompiledKernel.kernelsPerCommandBuffer = newValue }
    }
    #else
    public static var metalKernelsPerCommandBuffer: Int = 0
    #endif

    /// Optional path to write generated Metal kernels for debugging
    /// When set, kernels will be written to this file after compilation
    public static var kernelOutputPath: String? = nil

    /// Enable debug output during compilation (prints block structure, etc.)
    public static var debug: Bool = false

    /// GEMM codegen strategy for Metal matmul kernels.
    /// - .none: skip GEMM rewrite, use naive matmul lowering
    /// - .registerTiled: SIMD matrix intrinsics with register-level reuse (default)
    /// - .threadgroupStaged: cooperative threadgroup-memory staging for cross-SIMD-group reuse
    public static var gemmStrategy: GEMMStrategy = .registerTiled

    /// Enable buffer liveness analysis and reuse to reduce memory allocations
    public static var enableBufferReuse: Bool = true

    /// Every setting above, captured so a caller (a test harness) can put
    /// them back after changing any of them.
    public struct Snapshot {
        let backend: Backend
        let sampleRate: Float
        let defaultFrameCount: Int
        let maxFrameCount: Int
        let metalKernelsPerCommandBuffer: Int
        let kernelOutputPath: String?
        let debug: Bool
        let gemmStrategy: GEMMStrategy
        let enableBufferReuse: Bool
        let cooperativeEnabled: Bool
        let cooperativeLaneGroups: Bool
        let cooperativeBarrierElision: Bool
        let bpttKeepTaps: Bool
        let bpttRematerializeBroadcasts: Bool
    }

    public static func snapshot() -> Snapshot {
        Snapshot(
            backend: backend, sampleRate: sampleRate, defaultFrameCount: defaultFrameCount,
            maxFrameCount: maxFrameCount, metalKernelsPerCommandBuffer: metalKernelsPerCommandBuffer,
            kernelOutputPath: kernelOutputPath, debug: debug, gemmStrategy: gemmStrategy,
            enableBufferReuse: enableBufferReuse,
            cooperativeEnabled: DGenCooperativeConfig.enabled,
            cooperativeLaneGroups: DGenCooperativeConfig.laneGroups,
            cooperativeBarrierElision: DGenCooperativeConfig.barrierElision,
            bpttKeepTaps: DGenBPTTConfig.keepTaps,
            bpttRematerializeBroadcasts: DGenBPTTConfig.rematerializeBroadcasts)
    }

    public static func restore(_ s: Snapshot) {
        backend = s.backend
        sampleRate = s.sampleRate
        defaultFrameCount = s.defaultFrameCount
        maxFrameCount = s.maxFrameCount
        metalKernelsPerCommandBuffer = s.metalKernelsPerCommandBuffer
        kernelOutputPath = s.kernelOutputPath
        debug = s.debug
        gemmStrategy = s.gemmStrategy
        enableBufferReuse = s.enableBufferReuse
        DGenCooperativeConfig.enabled = s.cooperativeEnabled
        DGenCooperativeConfig.laneGroups = s.cooperativeLaneGroups
        DGenCooperativeConfig.barrierElision = s.cooperativeBarrierElision
        DGenBPTTConfig.keepTaps = s.bpttKeepTaps
        DGenBPTTConfig.rematerializeBroadcasts = s.bpttRematerializeBroadcasts
    }
}

// MARK: - Type Aliases for Convenience

/// Shape is an array of dimensions
public typealias Shape = [Int]

// MARK: - LazyValue Protocol

/// Base protocol for all lazy values (Tensor, Signal, SignalTensor)
public protocol LazyValue {
    /// Whether this value requires gradient computation
    var requiresGrad: Bool { get }

    /// The underlying graph node ID (internal)
    var nodeId: NodeID { get }

    /// The graph this value belongs to (internal)
    var graph: LazyGraph { get }
}

// MARK: - Backend enum (re-export from DGen if not public)

// Note: Backend is already defined in DGen, we just use it directly
