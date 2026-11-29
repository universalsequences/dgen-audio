import Foundation

public class IRContext {
  public var g: Graph
  private var varIdx = 0
  private var gradIdx = 0
  private var constantIdx = 0

  // Maps node ids to what the current "index" is for tensor-based computation
  // E.g we are on the 2nd element in tensor in a loop
  public var tensorIndices: [NodeID: Lazy] = [:]

  // Maximum gradient ID allocated (for buffer sizing)
  public var maxGradId: Int { return gradIdx }
  // Reuse constant IDs for identical values to reduce duplicate vdupq constants
  private var constantIdByValue: [Float: ConstantID] = [:]

  // Tensor register optimization:
  // - outboundTensorCells: tensor cells that must be written to memory (needed by later blocks)
  // - tensorCellToVar: maps cell IDs to computed Lazy values (register variables) within current block
  // This allows intermediate tensor values to stay in registers instead of going through memory.
  public var outboundTensorCells: Set<CellID> = []
  /// Operand cells of a fused `(sum (* a b))` plan. The fused reduce reads them
  /// from memory in the sum's own block, so their producing block must store
  /// them even when the graph shows no consumer outside that block (the only
  /// consumer, the product `mul`, is the node the fusion elides).
  public var fusedSumOperandCells: Set<CellID> = []
  public var tensorCellToVar: [CellID: Lazy] = [:]

  // Temporality data from analysis (set during compilation)
  public var frameBasedNodes: Set<NodeID> = []
  /// Maps hop-based nodes to their (hopSize, counterNodeId) info
  public var hopBasedNodes: [NodeID: (Int, NodeID)] = [:]

  // Nodes that are part of frame-dependent tensor chains (for SIMD-across-frames optimization)
  public var frameTensorChainNodes: Set<NodeID> = []

  // Scratch buffers for frame-dependent tensor chain reductions (sum)
  public struct FrameTensorChainScratch {
    public let cellId: CellID
    public let tensorSize: Int
  }
  public var frameTensorChainScratch: [NodeID: FrameTensorChainScratch] = [:]

  // Frame-aware tensor nodes: tensors with outbound dependencies in frame-based blocks
  // These get tensorSize × frameCount memory allocation
  public var frameAwareTensorNodes: Set<NodeID> = []
  public var frameAwareTensorCells: Set<CellID> = []

  // Frame-aware tensor block context:
  // When true, we're in a frame-aware tensor block with flat threading (frameCount × tensorSize threads).
  // In this mode, parallelRange should use the pre-computed element index instead of emitting loops.
  public var isInFrameAwareTensorBlock: Bool = false
  // The pre-computed element index for the current frame-aware tensor block
  public var frameAwareTensorElementIndex: Lazy?
  // The pre-computed frame index for the current frame-aware tensor block
  public var frameAwareTensorFrameIndex: Lazy?

  /// Clear tensor register tracking (call at start of each tensor block)
  public func clearTensorRegisters() {
    tensorCellToVar = [:]
  }

  /// Source recipe for a tensor whose computation can be inlined directly inside `sumAxis`.
  public enum InlineReduceSource {
    /// Skipped `mul(A, B)` producer.
    case mul(a: Tensor, b: Tensor)
    /// Skipped `expandAxis(source, axis)` producer.
    case expandAxis(source: Tensor, axis: Int)
  }

  /// Fusion scratch map used by `sumAxis` during shape-aware emission.
  ///
  /// Key: cell ID of a skipped producer tensor.
  /// Value: source recipe used to reconstruct values directly in the reduction loop.
  public var inlineReduceSources: [CellID: InlineReduceSource] = [:]

  /// Tensor compute nodes that should not emit code because their work is inlined
  /// into downstream reductions.
  public var skippedTensorComputeNodes: Set<NodeID> = []
  /// Output SSA variables for each `.circuitNewton` node (ports 0..<P), read by `.circuitNewtonPort`.
  public var circuitNewtonOutputs: [NodeID: [Lazy]] = [:]
  /// sumAxis nodes whose whole output was already written by a `matVecCall`
  /// emitted ahead of their region's element loop (C backend matmul fast path);
  /// their per-element emission is a no-op.
  public var matVecPrecomputedNodes: Set<NodeID> = []

  /// Cross-block fused `(sum (* a b))` plans, keyed by the `sum` node.
  /// Populated by SumOfMulFusionPass after tensor materialization; `.sum`
  /// emission reads both operands directly in one reduction loop instead of
  /// reading the materialized product.
  public struct FusedSumOfMulPlan {
    public let aTensor: Tensor
    public let bTensor: Tensor
    public let shape: [Int]
  }
  public var fusedSumOfMulPlans: [NodeID: FusedSumOfMulPlan] = [:]

  /// Tensor compute nodes skipped for the whole compilation (not per block):
  /// producers whose every consumer is a fused `sum` that reads the operands
  /// inline. Checked alongside `skippedTensorComputeNodes` during emission.
  public var crossBlockSkippedTensorNodes: Set<NodeID> = []

  /// Tensor `latch` nodes whose element loop is wrapped in an `if (cond > 0)`
  /// gate by the region emitter. Their emission stores the captured value
  /// unconditionally (the region-level gate replaces the per-element gswitch).
  public var gatedLatchNodes: Set<NodeID> = []

  /// Check if a node is part of a frame-dependent tensor chain
  public func isPartOfFrameTensorChain(_ nodeId: NodeID) -> Bool {
    return frameTensorChainNodes.contains(nodeId)
  }

  public init(g: Graph) {
    self.g = g
  }

  // Use Array instead of Set to maintain stable ordering for tape slot assignment
  public var globals: [VarID] = []

  // map of nodeId -> Lazy value (variable or constant)
  public var values: [NodeID: Lazy] = [:]
  public var gradients: [NodeID: GradID] = [:]
  public var constants: [ConstantID: Float] = [:]
  public var variables: [VarID: NodeID] = [:]
  public var tapeIndex: [NodeID: Int] = [:]

  public func getGlobalId(_ varId: VarID) -> Int {
    if let index = globals.firstIndex(of: varId) {
      return index
    }
    return 0
  }

  /// Allocates or reuses a constant Lazy value and optionally records it for a source node.
  ///
  /// - Parameters:
  ///   - src: Source node ID whose `ctx.values` entry should point to the constant.
  ///   - value: Constant float value.
  /// - Returns: A `Lazy.constant` with stable constant ID reuse by value.
  public func useConstant(src: NodeID?, value: Float) -> Lazy {
    if let existing = constantIdByValue[value] {
      let constant = Lazy.constant(existing, value)
      if let srcId = src { self.values[srcId] = constant }
      return constant
    }

    let constantId = self.constantIdx + 1
    self.constantIdx = constantId
    self.constants[constantId] = value
    constantIdByValue[value] = constantId

    let constant = Lazy.constant(constantId, value)
    if let srcId = src { self.values[srcId] = constant }
    return constant
  }

  /// The graph node being emitted, and the node each variable was emitted
  /// for (debug attribution of generated code; see DGEN_C_NODE_COMMENTS).
  public var currentEmitNode: NodeID? = nil
  public var variableNodes: [VarID: NodeID] = [:]
  public static let recordsVariableNodes = ProcessInfo.processInfo.environment["DGEN_C_NODE_COMMENTS"] != nil

  /// Allocates a fresh variable Lazy value and optionally records node/value ownership.
  ///
  /// - Parameters:
  ///   - src: Source node ID for value tracking in `ctx.values` and `ctx.variables`.
  ///   - trackInValues: If true, stores the new variable in `ctx.values[src]`.
  /// - Returns: A unique `Lazy.variable`.
  public func useVariable(src: NodeID?, trackInValues: Bool = true) -> Lazy {
    let varId = self.varIdx + 1
    self.varIdx = varId
    if IRContext.recordsVariableNodes, let node = src ?? currentEmitNode { variableNodes[varId] = node }
    let variable = Lazy.variable(varId, src)
    if let srcNodeId = src, trackInValues {
      self.values[srcNodeId] = variable
      self.variables[varId] = srcNodeId
    }
    return variable
  }
}
