import Foundation

public class CRenderer: Renderer {

  public struct GlobalLoadState {
    public var scalarLoaded: Bool = false
    public var simdLoaded: Bool = false
  }

  // MC support parameters supplied by CompilationPipeline.Options
  public var voiceCount: Int = 1
  public var voiceCellIdOpt: Int? = nil
  public var loadedGlobal: [Int: GlobalLoadState] = [:]
  private var loadedGlobalScopeStack: [[Int: GlobalLoadState]] = []
  private var staticGlobalVars: Set<VarID> = []
  /// Globals whose scalar load must also declare a four-lane alias because a
  /// SIMD op in the same block reads `simd<id>`. Computed in prepareSchedule;
  /// every other scalar load of a global is a self-copy and emits nothing.
  private var simdAliasGlobals: Set<VarID> = []
  /// Cross-block values that never leave one sequential frame group: they live
  /// for one iteration of its sample loop, so a scalar declared ahead of the
  /// loop carries them instead of a frame array (value type: int or float).
  private var loopLocalGlobals: [VarID: CastType] = [:]
  private var frameIndexOverride: String? = nil
  private var currentThreadCountScale: Int? = nil

  // Track whether we're inside a scaled frame loop (frameBased with threadCountScale)
  // This is set when we see beginLoop with a scaled count
  private var inScaledFrameLoop: Bool = false

  // Stack of parallel range loop variable names for threadIndex resolution
  private var parallelRangeVarStack: [String] = []
  private var activeLoopVarNames: [VarID: String] = [:]
  private var loopVarBindingStack: [VarID?] = []

  // Track the emitted type of each variable in current scope
  public enum EmittedType {
    case int_
    case float_
    case float32x4
  }
  public var varEmittedTypes: [VarID: EmittedType] = [:]

  public override init() {
  }

  public override func compile(
    scheduleItems: [ScheduleItem],
    ctx: IRContext,
    graph: Graph,
    totalMemorySlots: Int,
    name: String = "kernel"
  ) -> [CompiledKernel] {
    return scheduleItems.enumerated().map { (i, scheduleItem) in
      let kernelName = scheduleItems.count > 1 ? "\(name)_\(i)" : name
      let source = render(
        name: kernelName, scheduleItem: scheduleItem, ctx: ctx, graph: graph,
        totalMemorySlots: totalMemorySlots)

      // For C, the "buffers" are just the global arrays used
      var buffers: [String] = []

      for uop in scheduleItem.ops {
        switch uop.op {
        case .defineGlobal(let varId):
          buffers.append("t\(varId)")
        default:
          break
        }
      }

      // Ensure memory size covers special cells (e.g., voice cell) as well
      let extra = (self.voiceCellIdOpt ?? -1) + 1
      let computedMem = max(totalMemorySlots, max(1024, extra))
      return CompiledKernel(
        name: kernelName,
        source: source,
        frameOrder: scheduleItem.frameOrder,
        temporality: scheduleItem.temporality,
        buffers: buffers,
        dispatchMode: .singleThreaded,  // C execution is scalar for now
        needsReducedGradsSum: false,
        memorySize: computedMem  // Ensure at least enough for voiceCellId
      )
    }
  }

  /// Globals defined and loaded only inside one sequential frame group.
  private func findLoopLocalGlobals(
    _ uopBlocks: [BlockUOps], regions: [ScheduledRegion], ctx: IRContext
  ) -> [VarID: CastType] {
    var groupOf: [Int: Int] = [:]
    for (regionIndex, region) in regions.enumerated() {
      if case .sequentialFrameGroup(let indices) = region {
        for index in indices { groupOf[index] = regionIndex }
      }
    }
    guard !groupOf.isEmpty else { return [:] }
    // Per-call gate conditions are tested ahead of the loop; per-frame ones
    // inside it, where a loop-local value is in scope.
    var excluded = Set<VarID>()
    let frameConditions = ctx.g.sampleGateConditions
    for condition in Set(ctx.g.executionGates.values).subtracting(frameConditions) {
      if case .variable(let id, _)? = ctx.values[condition] { excluded.insert(id) }
    }
    var home: [VarID: Int] = [:]
    var types: [VarID: CastType] = [:]
    var escapes = Set<VarID>()
    for (index, block) in uopBlocks.enumerated() {
      let group = groupOf[index]
      // A value computed once per hop must hold across process calls: only
      // values produced every frame are loop-local.
      let everyFrame = block.temporality == .frameBased
      for uop in block.ops {
        switch uop.op {
        case .defineGlobal(let id) where !everyFrame:
          escapes.insert(id)
        case .defineGlobal(let id), .loadGlobal(let id):
          guard let group else { escapes.insert(id); continue }
          if let other = home[id], other != group { escapes.insert(id) }
          home[id] = group
        default:
          if case .variable(let id, _) = uop.value, group != nil {
            types[id] = uop.scalarType == .int ? .int : .float
          }
        }
      }
    }
    var result: [VarID: CastType] = [:]
    for (id, _) in home
    where !escapes.contains(id) && !excluded.contains(id) && !staticGlobalVars.contains(id)
      && !simdAliasGlobals.contains(id) && ctx.globals.contains(id) {
      result[id] = types[id] ?? .float
    }
    return result
  }

  public override func prepareSchedule(
    _ scheduleItems: inout [ScheduleItem],
    _ uopBlocks: [BlockUOps],
    _ ctx: IRContext,
    _ frameCount: Int
  ) {
    staticGlobalVars.removeAll()
    simdAliasGlobals.removeAll()
    for block in uopBlocks {
      let blockHasSimd = block.vectorWidth > 1 || block.ops.contains { $0.isSimd }
      for uop in block.ops {
        if case .loadGlobal(let varId) = uop.op, blockHasSimd {
          simdAliasGlobals.insert(varId)
        }
        guard block.temporality == .static_ else { continue }
        if case .defineGlobal(let varId) = uop.op {
          staticGlobalVars.insert(varId)
        }
      }
    }

    let scheduleItem = ScheduleItem(frameOrder: .sequential)
    scheduleItems.append(scheduleItem)

    // Add frameCount UOp that will render to function parameter
    scheduleItem.ops.append(UOp(op: .frameCount, value: .empty))
    let frameCountUOp = Lazy.variable(-1, nil)  // Special variable ID for frameCount
    let scheduledRegions = HopIslandPass.buildRegions(for: uopBlocks)
    loopLocalGlobals = findLoopLocalGlobals(uopBlocks, regions: scheduledRegions, ctx: ctx)

    // Merge adjacent blocks of the same frameOrder into a single loop to reduce passes
    var currentFrameOrder: FrameOrder? = nil
    var currentTemporality: Temporality? = nil
    var currentDispatchMode: DispatchMode? = nil
    var currentVectorWidth: Int? = nil
    var currentThreadScale: Int? = nil
    var currentDemand = ExecutionDemand.always
    var gateOpen = false
    var gateTests: [NodeID: Lazy] = [:]
    var hopCheckOpen = false  // Track if we have an open hop check conditional
    var loopOpen = false

    func scaledFrameCount(_ scale: Int?) -> Lazy {
      guard let scale, scale != 1 else { return frameCountUOp }
      let scaleConst = ctx.useConstant(src: nil, value: Float(scale))
      let dest = ctx.useVariable(src: nil, trackInValues: false)
      scheduleItem.ops.append(UOp(op: .mul(frameCountUOp, scaleConst), value: dest))
      return dest
    }

    func emitThreadCountScaleChange(_ newScale: Int?) {
      guard newScale != currentThreadScale else { return }
      if let scale = newScale {
        scheduleItem.ops.append(UOp(op: .setThreadCountScale(scale), value: .empty))
      } else {
        scheduleItem.ops.append(UOp(op: .setThreadCountScale(0), value: .empty))  // 0 means nil
      }
      currentThreadScale = newScale
    }

    func closeOpenScope() {
      if hopCheckOpen {
        scheduleItem.ops.append(UOp(op: .endHopCheck, value: .empty))
        hopCheckOpen = false
      }

      if loopOpen {
        scheduleItem.ops.append(UOp(op: .endLoop, value: .empty))
        loopOpen = false
      }
    }

    func appendHoistedCounterLoad(counterLazy: Lazy, from blocks: [BlockUOps]) {
      guard case .variable(let vid, _) = counterLazy else { return }
      for block in blocks {
        for uop in block.ops {
          if case .loadGlobal(let id) = uop.op, id == vid {
            scheduleItem.ops.append(uop)
            return
          }
        }
      }
    }

    func appendBlockOps(_ block: BlockUOps) {
      for uop in block.ops {
        // Don't skip defineGlobal - it needs to run through emit to mark loadedGlobal
        scheduleItem.ops.append(uop)
      }
    }

    func resetCurrentBlockState() {
      currentFrameOrder = nil
      currentTemporality = nil
      currentDispatchMode = nil
      currentVectorWidth = nil
    }

    let sampleConditions = ctx.g.sampleGateConditions
    // Per-frame tests made in the current sample loop (valid until it closes).
    var frameTests: [NodeID: Lazy] = [:]

    func prepareCallTests<S: Sequence>(_ conditions: S) where S.Element == NodeID {
      for id in conditions where !sampleConditions.contains(id) && gateTests[id] == nil {
        guard let value = ctx.values[id] else { preconditionFailure("missing gate condition") }
        let test = ctx.useVariable(src: nil, trackInValues: false)
        let varying: Bool
        if case .variable(let vid, _) = value { varying = !staticGlobalVars.contains(vid) }
        else { varying = false }
        scheduleItem.ops.append(UOp(op: .blockGateTest(value, frameVarying: varying), value: test))
        gateTests[id] = test
      }
    }

    func gatePredicate(_ demand: ExecutionDemand) -> Lazy {
      let conditions = Set(demand.terms.flatMap { $0 }).sorted()
      for id in conditions where sampleConditions.contains(id) && frameTests[id] == nil {
        guard let value = ctx.values[id] else { preconditionFailure("missing gate condition") }
        let test = ctx.useVariable(src: nil, trackInValues: false)
        scheduleItem.ops.append(UOp(op: .frameGateTest(value), value: test))
        frameTests[id] = test
      }
      prepareCallTests(conditions)
      // Tests are 0 or 1: a conjunction is their product, a disjunction the max.
      var predicate: Lazy? = nil
      for term in demand.terms {
        var conjunction: Lazy? = nil
        for id in term.sorted() {
          let test = frameTests[id] ?? gateTests[id]!
          guard let previous = conjunction else { conjunction = test; continue }
          let next = ctx.useVariable(src: nil, trackInValues: false)
          scheduleItem.ops.append(UOp(op: .mul(previous, test), value: next))
          conjunction = next
        }
        let value = conjunction ?? ctx.useConstant(src: nil, value: 1)
        guard let previous = predicate else { predicate = value; continue }
        let next = ctx.useVariable(src: nil, trackInValues: false)
        scheduleItem.ops.append(UOp(op: .max(previous, value), value: next))
        predicate = next
      }
      return predicate ?? ctx.useConstant(src: nil, value: 0)
    }

    func appendEventVectorBlock(_ block: BlockUOps, clock: NodeID) {
      closeOpenScope()
      resetCurrentBlockState()
      emitThreadCountScaleChange(nil)
      guard let counter = ctx.values[clock] else {
        preconditionFailure("Hop counter node \(clock) not found in ctx.values")
      }
      let zero = ctx.useConstant(src: nil, value: 0)
      let width = ctx.useConstant(src: nil, value: Float(block.vectorWidth))
      func expression(_ op: Op, type: CastType = .float) -> Lazy {
        let result = ctx.useVariable(src: nil, trackInValues: false)
        scheduleItem.ops.append(UOp(op: op, value: result, scalarType: type))
        return result
      }
      // Decide per vector, not per callback: an isolated inactive sample
      // must not scalarize hundreds of otherwise independent updates.
      // loadTape bounds the final partial vector; it never reads past the
      // callback. The SIMD path only executes complete, fully active groups.
      scheduleItem.ops.append(UOp(op: .beginLoop(frameCountUOp, block.vectorWidth), value: .empty))
      let start = expression(.frameIndex, type: .int)
      let remaining = expression(.sub(frameCountUOp, start), type: .int)
      let count = expression(.min(remaining, width), type: .int)
      var dense = expression(.gte(remaining, width))
      var active = zero
      for lane in 0..<block.vectorWidth {
        let offset = ctx.useConstant(src: nil, value: Float(lane))
        let frame = expression(.add(start, offset), type: .int)
        let clockValue = expression(.loadTape(counter, frame))
        let enabled = expression(.eq(clockValue, zero))
        dense = expression(.mul(dense, enabled))
        active = expression(.max(active, enabled))
      }
      scheduleItem.ops.append(UOp(op: .beginIf(dense), value: .empty))
      appendBlockOps(block)
      scheduleItem.ops.append(UOp(op: .endIf, value: .empty))

      let notDense = expression(.eq(dense, zero))
      let sparse = expression(.mul(active, notDense))
      scheduleItem.ops.append(UOp(op: .beginIf(sparse), value: .empty))
      let lane = ctx.useVariable(src: nil, trackInValues: false)
      scheduleItem.ops.append(UOp(op: .beginForLoop(lane, count), value: .empty))
      let frame = expression(.add(start, lane), type: .int)
      scheduleItem.ops.append(UOp(op: .setFrameIndex(frame), value: .empty))
      scheduleItem.ops.append(UOp(op: .beginHopCheck(counter), value: .empty))
      for var op in block.ops {
        op.vectorWidth = 1
        scheduleItem.ops.append(op)
      }
      scheduleItem.ops.append(UOp(op: .endHopCheck, value: .empty))
      scheduleItem.ops.append(UOp(op: .endLoop, value: .empty))
      scheduleItem.ops.append(UOp(op: .endIf, value: .empty))
      scheduleItem.ops.append(UOp(op: .endLoop, value: .empty))
    }

    /// A frame-rate SIMD block reading `eventLatch` values, split per lane
    /// group: groups without an event on any of its clocks run the SIMD body
    /// with every held value as a plain broadcast of its cell; groups with an
    /// event run the body lane by lane, where `eventLatch` stores on its frame.
    func appendEventLatchVectorBlock(_ block: BlockUOps, clocks: [Lazy]) {
      closeOpenScope()
      resetCurrentBlockState()
      emitThreadCountScaleChange(nil)
      let zero = ctx.useConstant(src: nil, value: 0)
      let width = ctx.useConstant(src: nil, value: Float(block.vectorWidth))
      func expression(_ op: Op, type: CastType = .float) -> Lazy {
        let result = ctx.useVariable(src: nil, trackInValues: false)
        scheduleItem.ops.append(UOp(op: op, value: result, scalarType: type))
        return result
      }
      scheduleItem.ops.append(UOp(op: .beginLoop(frameCountUOp, block.vectorWidth), value: .empty))
      let start = expression(.frameIndex, type: .int)
      let remaining = expression(.sub(frameCountUOp, start), type: .int)
      let count = expression(.min(remaining, width), type: .int)
      // loadTape reads 0 past the callback, so a trailing partial group takes
      // the lane path, which stops at `count`.
      var event = zero
      for lane in 0..<block.vectorWidth {
        let offset = ctx.useConstant(src: nil, value: Float(lane))
        let frame = expression(.add(start, offset), type: .int)
        for clock in clocks {
          let tick = expression(.eq(expression(.loadTape(clock, frame)), zero))
          event = expression(.max(event, tick))
        }
      }
      let quiet = expression(.eq(event, zero))
      scheduleItem.ops.append(UOp(op: .beginIf(quiet), value: .empty))
      for uop in block.ops {
        guard case .eventLatch(let cell, _, _) = uop.op else {
          scheduleItem.ops.append(uop)
          continue
        }
        var held = UOp(op: .simdBroadcastLoad(cell, zero), value: uop.value)
        held.vectorWidth = uop.vectorWidth
        scheduleItem.ops.append(held)
      }
      scheduleItem.ops.append(UOp(op: .endIf, value: .empty))
      scheduleItem.ops.append(UOp(op: .beginIf(event), value: .empty))
      let lane = ctx.useVariable(src: nil, trackInValues: false)
      scheduleItem.ops.append(UOp(op: .beginForLoop(lane, count), value: .empty))
      let frame = expression(.add(start, lane), type: .int)
      scheduleItem.ops.append(UOp(op: .setFrameIndex(frame), value: .empty))
      for var op in block.ops {
        op.vectorWidth = 1
        scheduleItem.ops.append(op)
      }
      scheduleItem.ops.append(UOp(op: .endLoop, value: .empty))
      scheduleItem.ops.append(UOp(op: .endIf, value: .empty))
      scheduleItem.ops.append(UOp(op: .endLoop, value: .empty))
    }

    func eventLatchClocks(_ block: BlockUOps) -> [Lazy] {
      var clocks: [Lazy] = []
      for uop in block.ops {
        if case .eventLatch(_, _, let clock) = uop.op, !clocks.contains(clock) {
          clocks.append(clock)
        }
      }
      return clocks
    }

    func appendNormalBlock(_ block: BlockUOps) {
      if currentDemand != block.executionDemand {
        closeOpenScope()
        if gateOpen { scheduleItem.ops.append(UOp(op: .endIf, value: .empty)); gateOpen = false }
        resetCurrentBlockState()
        currentDemand = block.executionDemand
        if currentDemand != .always {
          let predicate = gatePredicate(currentDemand)
          scheduleItem.ops.append(UOp(op: .beginIf(predicate), value: .empty))
          gateOpen = true
        }
      }
      if case .hopBased(_, let clock) = block.temporality, block.vectorWidth > 1 {
        appendEventVectorBlock(block, clock: clock)
        return
      }
      if block.temporality == .frameBased, block.vectorWidth > 1,
        block.dispatchMode.threadCountScale == nil
      {
        let clocks = eventLatchClocks(block)
        if !clocks.isEmpty {
          appendEventLatchVectorBlock(block, clocks: clocks)
          return
        }
      }
      let needsNewLoop =
        currentFrameOrder != block.frameOrder
        || currentTemporality != block.temporality
        || currentDispatchMode != block.dispatchMode
        || currentVectorWidth != block.vectorWidth

      if needsNewLoop {
        closeOpenScope()

        // Emit setThreadCountScale UOp when scale changes so emit() can track it
        emitThreadCountScaleChange(block.dispatchMode.threadCountScale)

        // Open new loop based on dispatch mode and temporality.
        // C is single-threaded, so all frame-based dispatch modes become loops.
        if block.dispatchMode == .selfManaged {
          loopOpen = false
        } else if block.temporality == .static_ {
          loopOpen = false
        } else if case .hopBased(_, let counterNodeId) = block.temporality {
          guard let counterLazy = ctx.values[counterNodeId] else {
            fatalError("Hop counter node \(counterNodeId) not found in ctx.values")
          }
          scheduleItem.ops.append(
            UOp(op: .beginLoop(frameCountUOp, block.vectorWidth), value: .empty)
          )
          // Hoist the counter's loadGlobal before beginHopCheck so the variable is declared
          appendHoistedCounterLoad(counterLazy: counterLazy, from: [block])
          scheduleItem.ops.append(UOp(op: .beginHopCheck(counterLazy), value: .empty))
          hopCheckOpen = true
          loopOpen = true
        } else {
          // frameBased: emit a loop, optionally scaled by threadCountScale
          let loopCount = scaledFrameCount(block.dispatchMode.threadCountScale)
          scheduleItem.ops.append(
            UOp(op: .beginLoop(loopCount, block.vectorWidth), value: .empty)
          )
          loopOpen = true
        }

        currentFrameOrder = block.frameOrder
        currentTemporality = block.temporality
        currentDispatchMode = block.dispatchMode
        currentVectorWidth = block.vectorWidth
      }

      appendBlockOps(block)
    }

    func appendHopIsland(_ island: HopIsland) {
      closeOpenScope()
      if gateOpen { scheduleItem.ops.append(UOp(op: .endIf, value: .empty)); gateOpen = false }
      currentDemand = .always
      emitThreadCountScaleChange(nil)
      resetCurrentBlockState()

      let islandBlocks = island.blockIndices.map { uopBlocks[$0] }
      scheduleItem.ops.append(UOp(op: .beginLoop(frameCountUOp, 1), value: .empty))

      for block in islandBlocks {
        emitThreadCountScaleChange(block.dispatchMode.threadCountScale)
        switch block.temporality {
        case .hopBased(_, let counterNodeId):
          guard let counterLazy = ctx.values[counterNodeId] else {
            fatalError("Hop counter node \(counterNodeId) not found in ctx.values")
          }
          appendHoistedCounterLoad(counterLazy: counterLazy, from: [block])
          scheduleItem.ops.append(UOp(op: .beginHopCheck(counterLazy), value: .empty))
          appendBlockOps(block)
          scheduleItem.ops.append(UOp(op: .endHopCheck, value: .empty))
        case .frameBased:
          appendBlockOps(block)
        case .static_:
          fatalError("Hop island cannot contain static blocks")
        }
      }

      emitThreadCountScaleChange(nil)
      scheduleItem.ops.append(UOp(op: .endLoop, value: .empty))
      resetCurrentBlockState()
    }

    // Fragments of one feedback region share a sample loop, even when their
    // execution demands or update clocks differ. Running a fragment across
    // the whole call first would turn a one-sample history into a block delay.
    func appendFrameGroup(_ indices: [Int]) {
      closeOpenScope()
      if gateOpen { scheduleItem.ops.append(UOp(op: .endIf, value: .empty)); gateOpen = false }
      currentDemand = .always
      resetCurrentBlockState()
      emitThreadCountScaleChange(nil)
      // Per-call predicates are ready before the loop; per-frame ones are
      // tested at the top level of the loop body, ahead of their fragment.
      var predicates = indices.map { index -> Lazy? in
        let demand = uopBlocks[index].executionDemand
        return demand == .always || demand.mentions(sampleConditions) ? nil : gatePredicate(demand)
      }
      prepareCallTests(Set(indices.flatMap { uopBlocks[$0].executionDemand.conditions }).sorted())
      var declared = Set<VarID>()
      for index in indices {
        for uop in uopBlocks[index].ops {
          guard case .defineGlobal(let id) = uop.op, let type = loopLocalGlobals[id],
            declared.insert(id).inserted else { continue }
          scheduleItem.ops.append(UOp(
            op: .declareVar(ctx.useConstant(src: nil, value: 0)), value: .variable(id, nil),
            scalarType: type))
        }
      }
      scheduleItem.ops.append(UOp(op: .beginLoop(frameCountUOp, 1), value: .empty))
      frameTests.removeAll()
      var framePredicates: [ExecutionDemand: Lazy] = [:]
      for (offset, index) in indices.enumerated() {
        let block = uopBlocks[index]
        precondition(block.vectorWidth == 1, "sequential frame groups require scalar frame loops")
        if block.executionDemand.mentions(sampleConditions) {
          if let predicate = framePredicates[block.executionDemand] {
            predicates[offset] = predicate
          } else {
            let predicate = gatePredicate(block.executionDemand)
            framePredicates[block.executionDemand] = predicate
            predicates[offset] = predicate
          }
        }
        if let predicate = predicates[offset] {
          scheduleItem.ops.append(UOp(op: .beginIf(predicate), value: .empty))
        }
        if case .hopBased(_, let clock) = block.temporality {
          guard let counter = ctx.values[clock] else {
            preconditionFailure("missing sequential frame group clock")
          }
          appendHoistedCounterLoad(counterLazy: counter, from: [block])
          scheduleItem.ops.append(UOp(op: .beginHopCheck(counter), value: .empty))
          appendBlockOps(block)
          scheduleItem.ops.append(UOp(op: .endHopCheck, value: .empty))
        } else {
          appendBlockOps(block)
        }
        if predicates[offset] != nil {
          scheduleItem.ops.append(UOp(op: .endIf, value: .empty))
        }
      }
      scheduleItem.ops.append(UOp(op: .endLoop, value: .empty))
      frameTests.removeAll()
    }

    var regionIndex = 0
    while regionIndex < scheduledRegions.count {
      switch scheduledRegions[regionIndex] {
      case .block(let index):
        var block = uopBlocks[index]
        let latchesEvents =
          block.temporality == .frameBased && block.vectorWidth > 1
          && block.ops.contains { if case .eventLatch = $0.op { return true } else { return false } }
        if latchesEvents {
          // One lane-group event test and one traversal for the whole run.
          while regionIndex + 1 < scheduledRegions.count,
            case .block(let nextIndex) = scheduledRegions[regionIndex + 1] {
            let next = uopBlocks[nextIndex]
            guard next.frameOrder == block.frameOrder,
              next.temporality == block.temporality,
              next.dispatchMode == block.dispatchMode,
              next.vectorWidth == block.vectorWidth,
              next.executionDemand == block.executionDemand else { break }
            block.ops.append(contentsOf: next.ops)
            regionIndex += 1
          }
        }
        if case .hopBased = block.temporality, block.vectorWidth > 1 {
          // Preserve the normal renderer's adjacent-loop fusion for both
          // branches. One event check and one frame traversal serve the
          // whole expression, instead of one traversal per arithmetic node.
          while regionIndex + 1 < scheduledRegions.count,
            case .block(let nextIndex) = scheduledRegions[regionIndex + 1] {
            let next = uopBlocks[nextIndex]
            guard next.frameOrder == block.frameOrder,
              next.temporality == block.temporality,
              next.dispatchMode == block.dispatchMode,
              next.vectorWidth == block.vectorWidth,
              next.executionDemand == block.executionDemand else { break }
            block.ops.append(contentsOf: next.ops)
            regionIndex += 1
          }
        }
        appendNormalBlock(block)
      case .hopIsland(let island):
        appendHopIsland(island)
      case .sequentialFrameGroup(let indices):
        appendFrameGroup(indices)
      }
      regionIndex += 1
    }

    closeOpenScope()
    if gateOpen { scheduleItem.ops.append(UOp(op: .endIf, value: .empty)) }
  }

  public override func render(
    name: String, scheduleItem: ScheduleItem, ctx: IRContext, graph: Graph,
    totalMemorySlots: Int
  ) -> String {
    frameIndexOverride = nil
    currentThreadCountScale = scheduleItem.dispatchMode.threadCountScale
    parallelRangeVarStack = []  // Reset parallel range tracking for new kernel
    activeLoopVarNames = [:]
    loopVarBindingStack = []
    inScaledFrameLoop = false  // Reset scaled frame loop tracking
    var code: [String] = []

    // The generated translation unit includes only DGen's versioned runtime
    // contract. That header, in turn, may include selected Clang resource
    // headers such as arm_neon.h and stdint.h; no Apple SDK header is allowed.
    code.append(
      """
      #include "dgen_runtime.h"

      static inline float32x4_t vfmodq_f32(float32x4_t a, float32x4_t b) {
        // a - floor(a / b) * b  (faster and correct for positive ranges)
        float32x4_t q = vdivq_f32(a, b);
        float32x4_t q_floor = vrndmq_f32(q);  // floor
        return vsubq_f32(a, vmulq_f32(b, q_floor));
      }

      static inline uint32x4_t mask_nz_f32(float32x4_t x) {
          float32x4_t zero = vdupq_n_f32(0.0f);
          // eq0 = (x == 0.0f)
          uint32x4_t eq0  = vceqq_f32(x, zero);
          // non-zero mask = bitwise NOT of eq0
          return vmvnq_u32(eq0);
      }

      static inline float32x4_t boolmask_to_float(uint32x4_t m) {
          float32x4_t ones  = vdupq_n_f32(1.0f);
          float32x4_t zeros = vdupq_n_f32(0.0f);
          // Select 1.0f where mask bits are 1, else 0.0f
          return vbslq_f32(m, ones, zeros);
      }

      static inline float32x4_t simd_and_f32(float32x4_t a, float32x4_t b) {
          uint32x4_t a_nz = mask_nz_f32(a);
          uint32x4_t b_nz = mask_nz_f32(b);
          uint32x4_t m    = vandq_u32(a_nz, b_nz);
          return boolmask_to_float(m);
      }

      static inline float32x4_t simd_or_f32(float32x4_t a, float32x4_t b) {
          uint32x4_t a_nz = mask_nz_f32(a);
          uint32x4_t b_nz = mask_nz_f32(b);
          uint32x4_t m    = vorrq_u32(a_nz, b_nz);
          return boolmask_to_float(m);
      }

      // y[M, N] = x[M, K] @ W[K, N], row-major, non-overlapping. Four rows of W
      // per pass, so each y element is loaded and stored once per four
      // multiply-adds; the j loops are contiguous and vectorize. The sum order
      // differs from the per-element reduction this replaces (results agree to
      // rounding, not bit for bit); an order-preserving variant measured 1.7x
      // slower and matched the old binaries no better, since clang had already
      // reassociated that reduction.
      static void dgen_matvec_f32(
          const float *restrict x, const float *restrict w, float *restrict y,
          int M, int K, int N) {
        for (int m = 0; m < M; ++m, x += K, y += N) {
          for (int j = 0; j < N; ++j) y[j] = 0.0f;
          int k = 0;
          for (; k + 4 <= K; k += 4) {
            const float x0 = x[k], x1 = x[k + 1], x2 = x[k + 2], x3 = x[k + 3];
            const float *restrict w0 = w + (long)k * N;
            const float *restrict w1 = w0 + N;
            const float *restrict w2 = w1 + N;
            const float *restrict w3 = w2 + N;
            for (int j = 0; j < N; ++j)
              y[j] += x0 * w0[j] + x1 * w1[j] + x2 * w2[j] + x3 * w3[j];
          }
          for (; k < K; ++k) {
            const float xk = x[k];
            const float *restrict wk = w + (long)k * N;
            for (int j = 0; j < N; ++j) y[j] += xk * wk[j];
          }
        }
      }

      static inline float32x4_t simd_xor_f32(float32x4_t a, float32x4_t b) {
          uint32x4_t a_nz = mask_nz_f32(a);
          uint32x4_t b_nz = mask_nz_f32(b);
          uint32x4_t m    = veorq_u32(a_nz, b_nz);
          return boolmask_to_float(m);
      }

      """)

    // Declare globals
    let sortedGlobals = ctx.globals.sorted()
    code.append(
      "enum { VOICE_COUNT = \(voiceCount), SCRATCH_STRIDE = \(max(512, graph.maxFrameCount)) };")
    for varId in sortedGlobals {
      code.append(
        "static float t\(varId)_g[VOICE_COUNT * SCRATCH_STRIDE] __attribute__((aligned(64))) = {0};"
      )
    }

    // Memory is now passed as parameter - calculate required size for external allocation
    let memorySize = max(totalMemorySlots, 1024)  // Minimum of 1024 for safety
    code.append("// Memory size required: \(memorySize) floats")

    // Entry point for setting parameter
    code.append(
      """

      void dgen_set_param_value_v1(int32_t cell_id, float value) {
        (void)cell_id;
        (void)value;
        //memory[cellId] = val;
      }

      """)

    code.append(
      "void dgen_process_v1(const float * const *in, float * const *out, uint32_t nframes, void *state, const DGenProcessContextV1 *context, const DGenHostServicesV1 *host) {"
    )

    // Use audiograph parameters directly - no mapping needed
    code.append("  int frameCount = (int)nframes;")
    code.append(
      "  float hostSampleRate = (context != NULL && context->abi_version == DGEN_ABI_VERSION_V1 && context->struct_size >= sizeof(DGenProcessContextV1)) ? context->sample_rate : 0.0f;"
    )
    code.append("  int i = 0;")

    loadedGlobal = [:]
    loadedGlobalScopeStack = []
    varEmittedTypes = [:]

    // Define constants and memory (sorted by constantId for deterministic output)
    for (constantId, constant) in ctx.constants.sorted(by: { $0.key < $1.key }) {
      let uop = UOp(op: .defineConstant(constantId, constant), value: .empty)
      code.append("  \(emit(uop, ctx: ctx))")
    }

    // Cast state parameter to float pointer for use in function
    code.append("  float *memory = (float*)state;")
    // Determine voice index and compute base offset for scratch arrays
    code.append("  int voiceIndex = 0;")
    if let voiceCellId = voiceCellIdOpt {
      code.append("  voiceIndex = (int)memory[\(voiceCellId)];")
    }
    code.append("  if (voiceIndex < 0) voiceIndex = 0;")
    code.append("  if (voiceIndex >= VOICE_COUNT) voiceIndex = VOICE_COUNT - 1;")
    code.append("  int _scratchBase = voiceIndex * SCRATCH_STRIDE;")
    for varId in sortedGlobals {
      code.append("  float *t\(varId) = t\(varId)_g + _scratchBase;")
    }

    // Emit ops
    var indent = 1
    for uop in scheduleItem.ops {
      var diff = 0
      switch uop.op {
      case .beginIf, .beginForLoop, .beginHopCheck:
        loadedGlobalScopeStack.append(loadedGlobal)
        diff = 1
      case .beginLoop, .beginReverseLoop:
        loadedGlobalScopeStack.append(loadedGlobal)
        diff = 1
        varEmittedTypes = [:]
        frameIndexOverride = nil  // Reset frame index override for new loop scope
        // Track if this is a scaled frame loop (used to decide if parallel range needs its own loop)
        if currentThreadCountScale != nil {
          inScaledFrameLoop = true
        }
      case .beginParallelRange:
        loadedGlobalScopeStack.append(loadedGlobal)
        // Always indent - we emit { } for scope even without a loop
        diff = 1
      case .endIf, .endHopCheck:
        if let previous = loadedGlobalScopeStack.popLast() {
          loadedGlobal = previous
        }
        indent -= 1
      case .endLoop:
        if let previous = loadedGlobalScopeStack.popLast() {
          loadedGlobal = previous
        }
        indent -= 1
        // Reset frame index override when exiting loop scope
        frameIndexOverride = nil
        // Reset scaled frame loop tracking
        inScaledFrameLoop = false
      case .endParallelRange:
        if let previous = loadedGlobalScopeStack.popLast() {
          loadedGlobal = previous
        }
        indent -= 1
        // Reset frame index override when exiting loop scope
        // since _frameIndex variable goes out of scope in C
        frameIndexOverride = nil
      default:
        break
      }

      let line = emit(uop, ctx: ctx)
      let indentStr = String(repeating: "  ", count: indent)
      code.append("\(indentStr)\(line)")
      indent += diff
    }

    // Close process function
    code.append("}")

    return code.joined(separator: "\n")
  }

  /// Render a Lazy value, optionally as an integer literal for int-typed constants
  private func emitLazyTyped(_ lazy: Lazy, ctx: IRContext, vectorWidth: Int, asInt: Bool) -> String {
    if asInt {
      if case .constant(_, let val) = lazy {
        return "\(Int(val))"
      }
      // Int-typed UOps always declare their output as `int t{id}` (see emitAssign),
      // never as `simd{id}`, even when surrounded by a SIMD block. Consumers of int
      // values must therefore reference the scalar form. Honor active loop-var
      // renames (e.g. a parallel-range counter named `simd{id}` that is itself int).
      if case .variable(let id, _) = lazy, let loopVarName = activeLoopVarNames[id] {
        return loopVarName
      }
      return emitLazy(lazy, ctx: ctx, vectorWidth: 1, isOut: false)
    }
    return emitLazy(lazy, ctx: ctx, vectorWidth: vectorWidth, isOut: false)
  }

  /// Check if a Lazy offset was emitted as an int-typed variable
  private func isIntTypedOffset(_ offset: Lazy) -> Bool {
    guard case .variable(let varId, _) = offset else { return false }
    return varEmittedTypes[varId] == .int_
  }

  /// Materialized frame offsets are vectors in a SIMD consumer even when a
  /// scalar producer/load last updated varEmittedTypes. Their lanes may wrap or
  /// jump independently; the first lane is not a proof of contiguous addresses.
  private func simdMemoryOffsetType(_ offset: Lazy, ctx: IRContext) -> EmittedType {
    switch offset {
    case .variable(let id, _):
      if ctx.globals.contains(id) && !staticGlobalVars.contains(id) { return .float32x4 }
      return varEmittedTypes[id] ?? .float32x4
    case .global(let id):
      return staticGlobalVars.contains(id) ? .float_ : .float32x4
    case .constant: return .int_
    default: return .float32x4
    }
  }

  /// Render a Lazy value using its scalar form regardless of the surrounding UOp vector width.
  /// This is required for scalar-typed memory offsets that may also have an opportunistic SIMD
  /// alias in scope; address arithmetic must use the scalar symbol, not `simd{id}`.
  private func emitScalarLazy(_ lazy: Lazy, ctx: IRContext, isOut: Bool = false) -> String {
    if case .variable(let id, _) = lazy, let loopVarName = activeLoopVarNames[id] {
      return loopVarName
    }
    return emitLazy(lazy, ctx: ctx, vectorWidth: 1, isOut: isOut)
  }

  func emit(_ uop: UOp, ctx: IRContext) -> String {
    let g = { self.emitLazy($0, ctx: ctx, vectorWidth: uop.vectorWidth, isOut: false) }
    let gi = { self.emitLazyTyped($0, ctx: ctx, vectorWidth: uop.vectorWidth, asInt: uop.scalarType == .int) }

    switch uop.op {
    case .defineConstant(let constantId, let val):
      return "float32x4_t c\(constantId) = vdupq_n_f32(\(val)f);"
    case .defineGlobal(let varId):
      // Declaration only; loadGlobal emits the SIMD variable when accessed
      return "/* t\(varId) declared globally */"
    case .hostSampleRate:
      let expr = uop.isSimd ? "vdupq_n_f32(hostSampleRate)" : "hostSampleRate"
      return emitAssign(uop, expr, ctx)

    case .add(let a, let b):
      // Int-typed arithmetic inside a SIMD block is semantically scalar
      // (one value per iteration, not per-lane) — emit scalar C and let
      // emitAssign declare the result as `int` not `float32x4_t`.
      if uop.scalarType == .int {
        return emitAssign(uop, "\(gi(a)) + \(gi(b))", ctx)
      }
      let expr = uop.isSimd ? "vaddq_f32(\(g(a)), \(g(b)))" : "\(gi(a)) + \(gi(b))"
      return emitAssign(uop, expr, ctx)

    case .mul(let a, let b):
      if uop.scalarType == .int {
        return emitAssign(uop, "\(gi(a)) * \(gi(b))", ctx)
      }
      let expr = uop.isSimd ? "vmulq_f32(\(g(a)), \(g(b)))" : "\(gi(a)) * \(gi(b))"
      return emitAssign(uop, expr, ctx)

    case .sub(let a, let b):
      if uop.scalarType == .int {
        return emitAssign(uop, "\(gi(a)) - \(gi(b))", ctx)
      }
      let expr = uop.isSimd ? "vsubq_f32(\(g(a)), \(g(b)))" : "\(gi(a)) - \(gi(b))"
      return emitAssign(uop, expr, ctx)

    case .div(let a, let b):
      // Integer values remain lane-uniform scalar temporaries even when the
      // enclosing tensor element loop is NEON-upgraded. The SIMD legality pass
      // only permits integer division when both operands are uniform, so using
      // scalar names here is both correct and avoids declaring `int` from a
      // float32x4_t expression.
      if uop.scalarType == .int {
        return emitAssign(uop, "\(gi(a)) / \(gi(b))", ctx)
      }
      // Strength-reduce division by constant to multiply by reciprocal
      switch b {
      case .constant(_, let val):
        if uop.isSimd {
          let expr = "vdivq_f32(\(g(a)), vdupq_n_f32(\(val)f))"
          return emitAssign(uop, expr, ctx)
        } else {
          let expr = "(\(g(a)) / \(val)f)"
          return emitAssign(uop, expr, ctx)
        }
      default:
        let expr = uop.isSimd ? "vdivq_f32(\(g(a)), \(g(b)))" : "\(g(a)) / \(g(b))"
        return emitAssign(uop, expr, ctx)
      }

    case .mod(let a, let b):
      // Same lane-uniform rule as integer division above.
      if uop.scalarType == .int {
        return emitAssign(uop, "\(gi(a)) % \(gi(b))", ctx)
      }
      // Fast modulo for constant denominator: a - floor(a / b) * b
      switch b {
      case .constant(_, let val):
        if uop.isSimd {
          if val == 1.0 {
            let expr = "vsubq_f32(\(g(a)), vrndmq_f32(\(g(a))))"
            return emitAssign(uop, expr, ctx)
          } else {
            let expr =
              "vsubq_f32(\(g(a)), vmulq_f32(vdupq_n_f32(\(val)f), vrndmq_f32(vdivq_f32(\(g(a)), vdupq_n_f32(\(val)f)))))"
            return emitAssign(uop, expr, ctx)
          }
        } else {
          if val == 1.0 {
            let expr = "(\(g(a)) - __builtin_floorf(\(g(a))))"
            return emitAssign(uop, expr, ctx)
          } else {
            let expr = "(\(g(a)) - __builtin_floorf(\(g(a)) / \(val)f) * \(val)f)"
            return emitAssign(uop, expr, ctx)
          }
        }
      default:
        let expr =
          uop.isSimd ? "vfmodq_f32(\(g(a)), \(g(b)))" : "fmodf(\(g(a)), \(g(b)))"
        return emitAssign(uop, expr, ctx)
      }

    case .pow(let a, let b):
      // Specialize common exponents to avoid expensive powf
      switch b {
      case .constant(_, let val):
        if val == 1.0 {
          return emitAssign(uop, "\(g(a))", ctx)
        } else if val == 2.0 {
          let expr =
            uop.isSimd ? "vmulq_f32(\(g(a)), \(g(a)))" : "(\(g(a)) * \(g(a)))"
          return emitAssign(uop, expr, ctx)
        } else if val == 3.0 {
          if uop.isSimd {
            let expr = "vmulq_f32(vmulq_f32(\(g(a)), \(g(a))), \(g(a)))"
            return emitAssign(uop, expr, ctx)
          } else {
            let expr = "(\(g(a)) * \(g(a)) * \(g(a)))"
            return emitAssign(uop, expr, ctx)
          }
        } else if val == 4.0 {
          if uop.isSimd {
            let t2 = "vmulq_f32(\(g(a)), \(g(a)))"
            let expr = "vmulq_f32(\(t2), \(t2))"
            return emitAssign(uop, expr, ctx)
          } else {
            let expr = "({ float _t=\(g(a))*\(g(a)); _t*_t; })"
            return emitAssign(uop, expr, ctx)
          }
        } else if val == 0.5 {
          let expr = uop.isSimd ? "vsqrtf(\(g(a)))" : "__builtin_sqrtf(\(g(a)))"
          return emitAssign(uop, expr, ctx)
        } else if val == 0.0 {
          let expr = uop.isSimd ? "vdupq_n_f32(1.0f)" : "1.0f"
          return emitAssign(uop, expr, ctx)
        }
        // Fallback
        let expr = uop.isSimd ? "vpowf(\(g(a)), \(g(b)))" : "powf(\(g(a)), \(g(b)))"
        return emitAssign(uop, expr, ctx)
      default:
        // If base is constant, emit exp(b * log(base)) which is faster than generic pow
        if case .constant(_, let baseVal) = a {
          if uop.isSimd {
            let expr = "vexpf(vmulq_f32(\(g(b)), vdupq_n_f32(logf(\(baseVal)f))))"
            return emitAssign(uop, expr, ctx)
          } else {
            let expr = "expf((\(g(b))) * logf(\(baseVal)f))"
            return emitAssign(uop, expr, ctx)
          }
        }
        let expr = uop.isSimd ? "vpowf(\(g(a)), \(g(b)))" : "powf(\(g(a)), \(g(b)))"
        return emitAssign(uop, expr, ctx)
      }

    // The C toolchain is freestanding, so ordinary libm names are opaque calls.
    // Explicit Clang builtins retain hardware lowering and auto-vectorization
    // under our no-errno numerical policy, without approximate replacements.
    case .min(let a, let b):
      let expr = uop.isSimd ? "vminq_f32(\(g(a)), \(g(b)))" : "__builtin_fminf(\(g(a)), \(g(b)))"
      return emitAssign(uop, expr, ctx)

    case .max(let a, let b):
      let expr = uop.isSimd ? "vmaxq_f32(\(g(a)), \(g(b)))" : "__builtin_fmaxf(\(g(a)), \(g(b)))"
      return emitAssign(uop, expr, ctx)

    case .abs(let a):
      let expr = uop.isSimd ? "vabsq_f32(\(g(a)))" : "__builtin_fabsf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .sign(let a):
      if uop.isSimd {
        // For SIMD: return -1.0 for negative, 1.0 for positive, 0.0 for zero
        let expr =
          "vbslq_f32(vcltq_f32(\(g(a)), vdupq_n_f32(0.0f)), vdupq_n_f32(-1.0f), vbslq_f32(vcgtq_f32(\(g(a)), vdupq_n_f32(0.0f)), vdupq_n_f32(1.0f), vdupq_n_f32(0.0f)))"
        return emitAssign(uop, expr, ctx)
      } else {
        // For scalar: use copysignf for efficient sign extraction
        return emitAssign(uop, "(\(g(a)) == 0.0f) ? 0.0f : copysignf(1.0f, \(g(a)))", ctx)
      }

    case .floor(let a):
      let expr = uop.isSimd ? "vrndmq_f32(\(g(a)))" : "__builtin_floorf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .ceil(let a):
      let expr = uop.isSimd ? "vrndpq_f32(\(g(a)))" : "__builtin_ceilf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .round(let a):
      let expr = uop.isSimd ? "vrndaq_f32(\(g(a)))" : "__builtin_roundf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .eventLatch(let cellId, let value, let clock):
      if uop.isSimd {
        // Events are rare: one lane-group test, then the held cell broadcast.
        // Only groups containing an event walk their lanes in frame order;
        // lanes past frameCount (a trailing partial group) never store.
        // The event value is read from its tape by lane, only in the slow
        // path. Referencing its vector would keep a load (and a register) live
        // across the whole loop for every latch.
        let valueId = extractVarId(value)
        let lane =
          ctx.globals.contains(valueId) ? "t\(valueId)[i + el_k]" : "el_v[el_k]"
        let spill =
          ctx.globals.contains(valueId) ? "" : "float el_v[4]; vst1q_f32(el_v, \(g(value)));"
        let expr = """
          ({
              float32x4_t el_out;
              float32x4_t el_clock = \(g(clock));
              if (__builtin_expect(vmaxvq_u32(vceqq_f32(el_clock, vdupq_n_f32(0.0f))) == 0u, 1)) {
                el_out = vdupq_n_f32(memory[\(cellId)]);
              } else {
                float el_c[4], el_o[4];
                vst1q_f32(el_c, el_clock);
                \(spill)
                for (int el_k = 0; el_k < 4; el_k++) {
                  if (i + el_k < frameCount && el_c[el_k] == 0.0f) memory[\(cellId)] = \(lane);
                  el_o[el_k] = memory[\(cellId)];
                }
                el_out = vld1q_f32(el_o);
              }
              el_out;
          })
          """
        return emitAssign(uop, expr, ctx)
      }
      return emitAssign(
        uop, "({ if (\(g(clock)) == 0.0f) memory[\(cellId)] = \(g(value)); memory[\(cellId)]; })", ctx)
    case .noise(let cellId):
      // Xorshift32 PRNG - better spectral properties than LCG
      // State is stored as raw uint32 bits in a float slot via memcpy
      // to avoid float round-trip truncation (float only has 23-bit mantissa,
      // which collapses the 32-bit state space into a short cycle)
      if uop.isSimd {
        // For SIMD, generate 4 random values using 4 sequential xorshift updates
        let expr = """
          ({
              uint32_t s; memcpy(&s, &memory[\(cellId)], sizeof(uint32_t));
              if (s == 0u) s = 1u;
              s ^= s << 13; s ^= s >> 17; s ^= s << 5;
              float r0 = (float)s / 4294967296.0f;
              s ^= s << 13; s ^= s >> 17; s ^= s << 5;
              float r1 = (float)s / 4294967296.0f;
              s ^= s << 13; s ^= s >> 17; s ^= s << 5;
              float r2 = (float)s / 4294967296.0f;
              s ^= s << 13; s ^= s >> 17; s ^= s << 5;
              float r3 = (float)s / 4294967296.0f;
              memcpy(&memory[\(cellId)], &s, sizeof(uint32_t));
              (float32x4_t){r0, r1, r2, r3};
          })
          """
        return emitAssign(uop, expr, ctx)
      } else {
        let expr = """
          ({
              uint32_t s; memcpy(&s, &memory[\(cellId)], sizeof(uint32_t));
              if (s == 0u) s = 1u;
              s ^= s << 13; s ^= s >> 17; s ^= s << 5;
              memcpy(&memory[\(cellId)], &s, sizeof(uint32_t));
              (float)s / 4294967296.0f;
          })
          """
        return emitAssign(uop, expr, ctx)
      }

    case .memoryRead(let base, let offset):
      if uop.isSimd {
        // Check offset type to determine how to handle it
        let offsetType = simdMemoryOffsetType(offset, ctx: ctx)

        switch offsetType {
        case .int_, .float_:
          // Offset is scalar (int or float) - use direct SIMD load
          let scalarOffsetExpr = emitScalarLazy(offset, ctx: ctx)
          return emitAssign(uop, "vld1q_f32(&memory[\(base) + (int)\(scalarOffsetExpr)])", ctx)
        case .float32x4:
          // Offset is a SIMD vector - gather 4 values from different locations
          let offsetExpr = g(offset)
          let gatherExpr = """
            (float32x4_t){
                memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 0)],
                memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 1)],
                memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 2)],
                memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 3)]
            }
            """.trimmingCharacters(in: .whitespacesAndNewlines)
          return emitAssign(uop, gatherExpr, ctx)
        }
      } else {
        if isIntTypedOffset(offset) {
          return emitAssign(uop, "memory[\(base) + \(g(offset))]", ctx)
        }
        let safeOffset = "(isfinite(\(g(offset))) ? (int) \(g(offset)) : 0)"
        return emitAssign(uop, "memory[\(base) + \(safeOffset)]", ctx)
      }

    case .broadcastScalar(let src):
      // Loop-invariant scalar hoisted into a SIMD register for an element loop.
      // The operand renders through the scalar path (t<id>, or t<id>[i] for
      // frame-scoped globals), so the broadcast picks up the current frame's value.
      let scalarExpr = emitScalarLazy(src, ctx: ctx)
      if uop.isSimd {
        return emitAssign(uop, "vdupq_n_f32(\(scalarExpr))", ctx)
      } else {
        return emitAssign(uop, scalarExpr, ctx)
      }

    case .simdBroadcastLoad(let base, let offset):
      // Scalar load + broadcast to all lanes in SIMD context.
      // Used for runtime-variable lane-uniform values (e.g. dynamic kernel weights).
      let offsetExpr = emitScalarLazy(offset, ctx: ctx)
      if uop.isSimd {
        return emitAssign(
          uop, "vdupq_n_f32(memory[\(base) + (int)\(offsetExpr)])", ctx)
      } else {
        return emitAssign(uop, "memory[\(base) + (int)\(offsetExpr)]", ctx)
      }

    case .memoryWrite(let base, let offset, let value):
      // A memoryWrite expression returns the stored sample. Preserve its UOp
      // result as well as the side effect (poke may itself feed an output).
      let result = emitAssign(uop, g(value), ctx) + "\n"
      if uop.isSimd {
        let valueExpr = g(value)
        // Check offset type to determine how to handle it
        let offsetType = simdMemoryOffsetType(offset, ctx: ctx)

        switch offsetType {
        case .int_, .float_:
          // Offset is scalar (int or float) - use direct SIMD store
          let scalarOffsetExpr = emitScalarLazy(offset, ctx: ctx)
          return result + "vst1q_f32(&memory[\(base) + (int)\(scalarOffsetExpr)], \(valueExpr));"
        case .float32x4:
          // Offset is a SIMD vector - scatter 4 values to different locations
          let offsetExpr = g(offset)
          return result + """
            memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 0)] = vgetq_lane_f32(\(valueExpr), 0);
            memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 1)] = vgetq_lane_f32(\(valueExpr), 1);
            memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 2)] = vgetq_lane_f32(\(valueExpr), 2);
            memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 3)] = vgetq_lane_f32(\(valueExpr), 3);
            """.trimmingCharacters(in: .whitespacesAndNewlines)
        }
      } else {
        let cast = isIntTypedOffset(offset) ? "" : "(int)"
        return result + "memory[\(base) + \(cast)\(g(offset))] = \(g(value));"
      }
    case .memoryAccumulate(let base, let offset, let value):
      // C kernels execute schedule items serially, so a plain add is sufficient.
      // In a frame-SIMD loop, a lane-uniform offset (the parameter-gradient
      // case) requires a horizontal reduction; lane-varying offsets scatter-add.
      if uop.isSimd {
        let valueExpr = g(value)
        let offsetType = simdMemoryOffsetType(offset, ctx: ctx)

        switch offsetType {
        case .int_, .float_:
          let scalarOffsetExpr = emitScalarLazy(offset, ctx: ctx)
          return
            "memory[\(base) + (int)\(scalarOffsetExpr)] += vaddvq_f32(\(valueExpr));"
        case .float32x4:
          let offsetExpr = g(offset)
          return """
            memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 0)] += vgetq_lane_f32(\(valueExpr), 0);
            memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 1)] += vgetq_lane_f32(\(valueExpr), 1);
            memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 2)] += vgetq_lane_f32(\(valueExpr), 2);
            memory[\(base) + (int)vgetq_lane_f32(\(offsetExpr), 3)] += vgetq_lane_f32(\(valueExpr), 3);
            """.trimmingCharacters(in: .whitespacesAndNewlines)
        }
      } else {
        let cast = isIntTypedOffset(offset) ? "" : "(int)"
        return "memory[\(base) + \(cast)\(g(offset))] += \(g(value));"
      }
    case .sin(let a):
      let expr = uop.isSimd ? "vsinf(\(g(a)))" : "sinf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .cos(let a):
      let expr = uop.isSimd ? "vcosf(\(g(a)))" : "cosf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .tan(let a):
      let expr = uop.isSimd ? "vtanf(\(g(a)))" : "tanf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .atan(let a):
      let expr = uop.isSimd ? "vatanf(\(g(a)))" : "atanf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .tanh(let a):
      let expr = uop.isSimd ? "vtanhf(\(g(a)))" : "tanhf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .exp(let a):
      let expr = uop.isSimd ? "vexpf(\(g(a)))" : "expf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .log(let a):
      let expr = uop.isSimd ? "vlogf(\(g(a)))" : "logf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .log10(let a):
      let expr =
        uop.isSimd
        ? "vmulq_f32(vlogf(\(g(a))), vdupq_n_f32((float)M_LOG10E))"  // log10(x) = ln(x) * log10(e)
        : "log10f(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .sqrt(let a):
      let expr = uop.isSimd ? "vsqrtf(\(g(a)))" : "__builtin_sqrtf(\(g(a)))"
      return emitAssign(uop, expr, ctx)

    case .and(let a, let b):
      let expr =
        uop.isSimd
        ? "simd_and_f32(\(g(a)), \(g(b)))"
        : "(((\(g(a)) != 0.0f) && (\(g(b)) != 0.0f)) ? 1.0f : 0.0f)"
      return emitAssign(uop, expr, ctx)

    case .or(let a, let b):
      let expr =
        uop.isSimd
        ? "simd_or_f32(\(g(a)), \(g(b)))"
        : "(((\(g(a)) != 0.0f) || (\(g(b)) != 0.0f)) ? 1.0f : 0.0f)"
      return emitAssign(uop, expr, ctx)

    case .xor(let a, let b):
      // XOR: true iff exactly one is non-zero
      let expr =
        uop.isSimd
        ? "simd_xor_f32(\(g(a)), \(g(b)))"
        : "((((\(g(a)) != 0.0f) ^ ((\(g(b)) != 0.0f))) ? 1.0f : 0.0f))"
      return emitAssign(uop, expr, ctx)
    case .atan2(let y, let x):
      let expr = uop.isSimd ? "vatan2f(\(g(y)), \(g(x)))" : "atan2f(\(g(y)), \(g(x)))"
      return emitAssign(uop, expr, ctx)

    case .gt(let a, let b):
      let expr =
        uop.isSimd
        ? "vbslq_f32(vcgtq_f32(\(g(a)), \(g(b))), vdupq_n_f32(1.0f), vdupq_n_f32(0.0f))"
        : "\(gi(a)) > \(gi(b))"
      return emitAssign(uop, expr, ctx)
    case .gte(let a, let b):
      let expr =
        uop.isSimd
        ? "vbslq_f32(vcgeq_f32(\(g(a)), \(g(b))), vdupq_n_f32(1.0f), vdupq_n_f32(0.0f))"
        : "\(gi(a)) >= \(gi(b))"
      return emitAssign(uop, expr, ctx)
    case .lte(let a, let b):
      let expr =
        uop.isSimd
        ? "vbslq_f32(vcleq_f32(\(g(a)), \(g(b))), vdupq_n_f32(1.0f), vdupq_n_f32(0.0f))"
        : "\(gi(a)) <= \(gi(b))"
      return emitAssign(uop, expr, ctx)
    case .lt(let a, let b):
      let expr =
        uop.isSimd
        ? "vbslq_f32(vcltq_f32(\(g(a)), \(g(b))), vdupq_n_f32(1.0f), vdupq_n_f32(0.0f))"
        : "\(gi(a)) < \(gi(b))"
      return emitAssign(uop, expr, ctx)
    case .eq(let a, let b):
      // Constant-fold equality when both operands are constants
      switch (a, b) {
      case (.constant(_, let av), .constant(_, let bv)):
        if uop.isSimd {
          let expr = (av == bv) ? "vdupq_n_f32(1.0f)" : "vdupq_n_f32(0.0f)"
          return emitAssign(uop, expr, ctx)
        } else {
          return emitAssign(uop, (av == bv) ? "1.0f" : "0.0f", ctx)
        }
      default:
        let expr =
          uop.isSimd
          ? "vbslq_f32(vceqq_f32(\(g(a)), \(g(b))), vdupq_n_f32(1.0f), vdupq_n_f32(0.0f))"
          : "\(g(a)) == \(g(b))"
        return emitAssign(uop, expr, ctx)
      }

    case .gswitch(let cond, let a, let b):
      if uop.isSimd {
        // For SIMD: use vbslq_f32 to select between a and b based on condition > 0
        let mask = "vcgtq_f32(\(g(cond)), vdupq_n_f32(0.0f))"
        let expr = "vbslq_f32(\(mask), \(g(a)), \(g(b)))"
        return emitAssign(uop, expr, ctx)
      } else {
        let condZero = isIntTypedOffset(cond) ? "0" : "0.0f"
        let expr = "\(g(cond)) > \(condZero) ? \(gi(a)) : \(gi(b))"
        return emitAssign(uop, expr, ctx)
      }
    case .delay1(let cell, let curr):
      if uop.isSimd {
        // Return delayed value, and also persist current vector into memory for next chunk
        let expr = "vextq_f32(vld1q_f32(&memory[\(cell)]), \(g(curr)), 3)"
        let assign = emitAssign(uop, expr, ctx)
        return "\(assign) vst1q_f32(&memory[\(cell)], \(g(curr)));"
      } else {
        // Scalar: read previous then write current
        let assign = emitAssign(uop, "memory[\(cell)]", ctx)
        return "\(assign) memory[\(cell)] = \(g(curr));"
      }
    case .selector(let mode, let options):
      if uop.isSimd {
        // For SIMD: if mode <= 0 return 0, if mode <= 1 return options[0], etc.
        var expr = "vdupq_n_f32(0.0f)"  // Default to 0 if mode <= 0

        // Build the selector from the end backwards
        for (i, option) in options.enumerated().reversed() {
          let threshold = "vdupq_n_f32(\(Float(i + 1))f)"
          let cond = "vcleq_f32(\(g(mode)), \(threshold))"
          expr = "vbslq_f32(\(cond), \(g(option)), \(expr))"
        }

        // Final check for mode <= 0
        let zeroVec = "vdupq_n_f32(0.0f)"
        let condZero = "vcleq_f32(\(g(mode)), \(zeroVec))"
        expr = "vbslq_f32(\(condZero), \(zeroVec), \(expr))"

        return emitAssign(uop, expr, ctx)
      } else {
        // For scalar: if mode <= 0 return 0, if mode <= 1 return options[0], etc.
        var expr = "(\(g(mode)) <= 0.0f ? 0.0f"
        for (i, option) in options.enumerated() {
          expr += " : \(g(mode)) <= \(Float(i + 1))f ? \(g(option))"
        }
        expr += " : 0.0f)"
        return emitAssign(uop, expr, ctx)
      }
    case .circuitNewton(let spec, let ins, let extraVarIds):
      let uid = extractVarId(uop.value)
      let inStrs = ins.map { g($0) }
      var code = emitCircuitNewtonCode(spec: spec, ins: inStrs, uid: uid, isMetal: false)
      code += "\n" + emitAssign(uop, "_cn\(uid)_o0", ctx)
      for (idx, vid) in extraVarIds.enumerated() {
        let extraUOp = UOp(
          op: .identity(.empty), value: .variable(vid, nil), vectorWidth: uop.vectorWidth)
        code += "\n" + emitAssign(extraUOp, "_cn\(uid)_o\(idx + 1)", ctx)
      }
      return code

    case .store(let cell, let val):
      if uop.isSimd {
        // For SIMD: store all 4 vector elements to consecutive memory slots
        return "vst1q_f32(&memory[\(cell)], \(g(val)));"
      } else {
        return "memory[\(cell)] = \(g(val));"
      }
    case .load(let cell):
      if uop.isSimd {
        // For SIMD: load 4 consecutive memory slots into vector
        return emitAssign(uop, "vld1q_f32(&memory[\(cell)])", ctx)
      } else {
        return emitAssign(uop, "memory[\(cell)]", ctx)
      }
    case .loadTape(let val, let offset):
      // C globals are emitted as one `t<id>` frame array per variable; there is
      // no Metal-style two-dimensional `tape` argument in the C ABI.
      let sourceId = extractVarId(val)
      let source = "t\(sourceId)"
      let rawOffset = emitScalarLazy(offset, ctx: ctx)
      // Integer frame offsets cannot be NaN/Inf. The floating classifier is
      // deliberately opaque under fast-math, so applying it to integers also
      // prevents vectorization of independent tensor lanes.
      let index = isIntTypedOffset(offset)
        ? rawOffset : "(isfinite(\(rawOffset)) ? (int)\(rawOffset) : 0)"
      let bounded =
        "(\(index) < 0 || \(index) >= frameCount) ? 0.0f : \(source)[\(index)]"
      return emitAssign(uop, bounded, ctx)
    case .blockGateTest(let condition, let varying):
      let dest = extractVarId(uop.value)
      varEmittedTypes[dest] = .float_
      if case .variable(let id, _) = condition, ctx.globals.contains(id) {
        if varying {
          return "float t\(dest) = 0.0f; for (int _gateFrame = 0; _gateFrame < frameCount; ++_gateFrame) { if (t\(id)[_gateFrame] > 0.0f) { t\(dest) = 1.0f; break; } }"
        }
        return "float t\(dest) = t\(id)[0] > 0.0f;"
      }
      return "float t\(dest) = \(g(condition)) > 0.0f;"
    case .frameGateTest(let condition):
      let dest = extractVarId(uop.value)
      varEmittedTypes[dest] = .float_
      if case .variable(let id, _) = condition, ctx.globals.contains(id),
        loopLocalGlobals[id] == nil {
        let index = staticGlobalVars.contains(id) ? "0" : (frameIndexOverride ?? "i")
        return "float t\(dest) = t\(id)[\(index)] > 0.0f;"
      }
      return "float t\(dest) = \(g(condition)) > 0.0f;"
    case .beginIf(let cond): return "if (\(g(cond))) {"
    case .endIf: return "}"

    case .mutate(let a, let b):
      return "\(emitLazy(a, ctx: ctx, vectorWidth: uop.vectorWidth, isOut: true)) = \(g(b));"

    case .input(let channel):
      let idxExpr = frameIndexOverride ?? "i"
      if uop.isSimd {
        // For SIMD: load 4 consecutive memory slots into vector
        let ptr = "in[\(channel)] + i"
        return emitAssign(uop, "vld1q_f32(\(ptr))", ctx)
      } else {
        let addr = "in[\(channel)][\(idxExpr)]"
        return emitAssign(uop, "\(addr)", ctx)
      }
    case .output(let channel, let val):
      let idxExpr = frameIndexOverride ?? "i"
      if uop.isSimd {
        if frameIndexOverride != nil {
          let idx = "(int)(\(idxExpr))"
          return "out[\(channel)][\(idx)] = dgen_sanitize_f32(\(g(val)));"
        } else {
          let ptr = "out[\(channel)] + i"
          return "vst1q_f32(\(ptr), dgen_sanitize_f32x4(\(g(val))));"
        }
      } else {
        let baseIdx = "i"
        let idx =
          frameIndexOverride
          ?? (currentThreadCountScale == nil
            ? baseIdx : "(\(baseIdx) / \(currentThreadCountScale!))")
        let addr = "out[\(channel)][\(idx)]"
        return "\(addr) = dgen_sanitize_f32(\(g(val)));"
      }

    case .beginLoop(let iters, let step):
      loopVarBindingStack.append(nil)
      return "for (int i = 0; i < \(g(iters)); i += \(step)) {"
    case .beginReverseLoop(let iters):
      loopVarBindingStack.append(nil)
      return "for (int i = \(g(iters)) - 1; i >= 0; i--) {"
    case .beginForLoop(let loopVar, let count):
      guard case .variable(let varId, _) = loopVar else {
        fatalError("beginForLoop requires variable")
      }
      activeLoopVarNames[varId] = "t\(varId)"
      varEmittedTypes[varId] = .int_
      loopVarBindingStack.append(varId)
      // Emit count as integer to avoid "t < 33.0" in loop bounds
      let countStr: String
      if case .constant(_, let val) = count {
        countStr = "\(Int(val))"
      } else {
        countStr = "(int)\(g(count))"
      }
      return "for (int t\(varId) = 0; t\(varId) < \(countStr); t\(varId)++) {"
    case .endLoop:
      if let boundVarId = loopVarBindingStack.popLast() ?? nil {
        activeLoopVarNames.removeValue(forKey: boundVarId)
      }
      return "}"

    case .threadIndex:
      // In C, threadIndex maps to the loop variable
      // Use the parallel range loop variable if inside one, otherwise 'i'
      let loopVar = parallelRangeVarStack.last ?? "i"
      // For SIMD, create a vector of sequential indices: {idx, idx+1, idx+2, idx+3}
      if uop.isSimd {
        let varId = extractVarId(uop.value)
        varEmittedTypes[varId] = .float32x4
        let lhs = emitLazy(uop.value, ctx: ctx, vectorWidth: uop.vectorWidth, isOut: true)
        return
          "float32x4_t \(lhs) = (float32x4_t){(float)\(loopVar), (float)(\(loopVar)+1), (float)(\(loopVar)+2), (float)(\(loopVar)+3)};"
      } else {
        return emitAssign(uop, loopVar, ctx)
      }

    case .setThreadCountScale(let scale):
      // Update currentThreadCountScale dynamically as we process UOps
      currentThreadCountScale = scale > 0 ? scale : nil
      return "/* setThreadCountScale(\(scale)) */"

    case .setFrameIndex(let idx):
      let expr = g(idx)
      frameIndexOverride = "_frameIndex"
      return "int _frameIndex = (int)(\(expr));"

    case .frameIndex:
      // SIMD signal math needs the four actual frame numbers, not a reference
      // to an undeclared `simd<id>` alias of the scalar loop counter. Keep the
      // scalar alias too for address arithmetic in mixed scalar/SIMD blocks.
      if uop.isSimd, frameIndexOverride == nil {
        let id = extractVarId(uop.value)
        varEmittedTypes[id] = .int_
        // Inside a width-4 element loop (`beginParallelRange` names its counter
        // `simd<id>` exactly when incr == 4) the lanes are tensor elements, so
        // the frame index is lane-uniform; only frame-lane SIMD wants the ramp.
        let elementLanes = parallelRangeVarStack.last?.hasPrefix("simd") == true
        let vec =
          elementLanes
          ? "vdupq_n_f32((float)i)"
          : "vaddq_f32(vdupq_n_f32((float)i), (float32x4_t){0.0f, 1.0f, 2.0f, 3.0f})"
        return "int t\(id) = i; float32x4_t simd\(id) = \(vec);"
      }
      // Use i for C scalar blocks, matching Metal's behavior.
      return emitAssign(uop, frameIndexOverride ?? "i", ctx)

    case .identity(let a):
      let expr = uop.isSimd ? "\(g(a))" : "\(gi(a))"
      return emitAssign(uop, expr, ctx)

    case .cast(let expr, let castType):
      if uop.isSimd {
        // Signal lanes stay float vectors, including integer-valued gather
        // offsets. A scalar C cast cannot convert four independent indices.
        let converted = castType == .int
          ? "vcvtq_f32_s32(vcvtq_s32_f32(\(g(expr))))" : g(expr)
        var vectorOp = uop
        vectorOp.scalarType = .float
        return emitAssign(vectorOp, converted, ctx)
      }
      let typeStr = castType == .int ? "int" : "float"
      return emitAssign(
        uop, "(\(typeStr))\(g(expr))", ctx,
        forceFloatType: true)
    case .declareVar(let value):
      // Declares and initializes a variable: float t = value;
      let declared = extractVarId(uop.value)
      if let type = loopLocalGlobals[declared] {
        varEmittedTypes[declared] = type == .int ? .int_ : .float_
        return "\(type == .int ? "int" : "float") l\(declared) = \(type == .int ? "0" : "0.0f");"
      }
      return emitAssign(uop, g(value), ctx)

    case .frameCount: return "/* frameCount available as function parameter */"

    case .loadGlobal(let id) where loopLocalGlobals[id] != nil:
      return CRenderer.nodeComments ? "/* t\(id) loop-local */" : ""
    case .loadGlobal(let id):
      // Compute the correct index - use scaled index when in a scaled frame loop
      let baseIdx = "i"
      let idx =
        frameIndexOverride
        ?? (currentThreadCountScale == nil ? baseIdx : "(\(baseIdx) / \(currentThreadCountScale!))")

      var state = loadedGlobal[id] ?? GlobalLoadState()

      if uop.isSimd {
        guard !state.simdLoaded else {
          return "/* skip simd load */"
        }
        state.simdLoaded = true
        loadedGlobal[id] = state

        if staticGlobalVars.contains(id) {
          return "float32x4_t simd\(id) = vdupq_n_f32(t\(id)[0]);"
        }
        return "float32x4_t simd\(id) = vld1q_f32(t\(id) + \(idx));"
      } else {
        var lines: [String] = []

        // A SIMD alias is only reachable from SIMD ops in the same block; in a
        // scalar block it would be a dead 4-lane load.
        if !state.simdLoaded && simdAliasGlobals.contains(id) {
          if staticGlobalVars.contains(id) {
            lines.append("float32x4_t simd\(id) = vdupq_n_f32(t\(id)[0]); /* extra */")
          } else {
            lines.append("float32x4_t simd\(id) = vld1q_f32(t\(id) + \(idx)); /* extra */")
          }
          state.simdLoaded = true
        }

        if !state.scalarLoaded {
          // Scalar references to a global render as `t<id>[i]` (or `t<id>[0]`
          // for static globals) directly, so the "load" is a self-copy. Keep
          // the emitAssign call for its type bookkeeping but drop the text.
          let source = staticGlobalVars.contains(id) ? "t\(id)[0]" : "t\(id)[\(idx)]"
          let assign = emitAssign(uop, source, ctx)
          let isSelfCopy = assign == "\(source) = \(source);"
          let isStaticBroadcast = staticGlobalVars.contains(id) && assign.hasSuffix("= \(source);")
            && !assign.hasPrefix("int ")
          if !isSelfCopy && !isStaticBroadcast {
            lines.append(assign)
          }
          state.scalarLoaded = true
        }

        loadedGlobal[id] = state

        guard !lines.isEmpty else {
          return "/* skip scalar load */"
        }

        if staticGlobalVars.contains(id) {
          return lines.joined(separator: "\n    ")
        } else {
          return lines.joined(separator: "\n    ")
        }
      }

    // Parallel range - for C, render as a simple for loop
    // For static tensor ops, this could be outside frame loop (future optimization)
    case .beginParallelRange(let count, var incr):
      // For scalar blocks, always use incr=1 even if the UOp specifies incr=4
      // This fixes the mismatch where a scalar block has a SIMD parallel range
      if !uop.isSimd {
        incr = 1
      }
      let pre = incr == 4 ? "simd" : "t"
      guard case .variable(let varId, _) = uop.value else {
        fatalError("beginParallelRange requires variable")
      }
      // Track this as an int loop counter
      varEmittedTypes[varId] = .int_

      // When inside a scaled frame loop (frameBased block with threadCountScale),
      // the outer frame loop already iterates over all thread indices,
      // so we don't need another loop here.
      // The threadIndex will use 'i' from the outer loop instead.
      if inScaledFrameLoop {
        // No loop needed - outer frame loop covers all iterations
        // Push "i" so threadIndex knows to use the frame loop variable
        parallelRangeVarStack.append("i")
        loopVarBindingStack.append(nil)
        // Still emit { } to create a scope for local variables like _frameIndex
        return "{ /* parallel range covered by scaled frame loop */"
      }

      // Push loop variable name onto stack for threadIndex resolution
      let loopVarName = "\(pre)\(varId)"
      parallelRangeVarStack.append(loopVarName)
      activeLoopVarNames[varId] = loopVarName
      loopVarBindingStack.append(varId)
      return
        "for (int \(loopVarName) = 0; \(loopVarName) < \(count); \(loopVarName)+=\(incr)) {"
    case .endParallelRange:
      // Pop the loop variable from the stack
      if !parallelRangeVarStack.isEmpty {
        parallelRangeVarStack.removeLast()
      }
      if let boundVarId = loopVarBindingStack.popLast() ?? nil {
        activeLoopVarNames.removeValue(forKey: boundVarId)
      }
      // Always emit closing brace - we emit { } for scope even without loop
      return "}"

    // Hop-based execution: only run block when counter == 0
    case .beginHopCheck(let cond):
      return "if (\(g(cond)) == 0.0f) {"
    case .endHopCheck:
      return "}"

    // Threadgroup shared memory (stack arrays on CPU)
    case .threadgroupArrayDecl(let scratchId, let size):
      return "float scratch_\(scratchId)[\(size)];"
    case .threadgroupRead(let scratchId, let offset):
      let cast = isIntTypedOffset(offset) ? "" : "(int)"
      return emitAssign(uop, "scratch_\(scratchId)[\(cast)\(g(offset))]", ctx)
    case .threadgroupWrite(let scratchId, let offset, let value):
      let cast = isIntTypedOffset(offset) ? "" : "(int)"
      return "scratch_\(scratchId)[\(cast)\(g(offset))] = \(g(value));"

    case .partitionedSpectralMACCall(
      let K, let N,
      let partitionIdxCell,
      let ringReCell, let ringImCell,
      let irReCell, let irImCell,
      let reOutCell, let imOutCell):
      // Zero the output, then K host calls that each process a complete
      // N-element complex multiply-accumulate buffer.
      return """
        {
          int _dgen_p = (int)memory[\(partitionIdxCell)];
          memset(&memory[\(reOutCell)], 0, \(N) * sizeof(float));
          memset(&memory[\(imOutCell)], 0, \(N) * sizeof(float));
          if (host != NULL &&
              host->abi_version == DGEN_ABI_VERSION_V1 &&
              host->struct_size >= sizeof(DGenHostServicesV1) &&
              host->complex_multiply_accumulate_fn != NULL) {
            for (int _dgen_k = 0; _dgen_k < \(K); _dgen_k++) {
              int _dgen_ring_off = (_dgen_p + \(K) - _dgen_k) * \(N);
              int _dgen_ir_off = _dgen_k * \(N);
              host->complex_multiply_accumulate_fn(
                &memory[\(ringReCell) + _dgen_ring_off],
                &memory[\(ringImCell) + _dgen_ring_off],
                &memory[\(irReCell) + _dgen_ir_off],
                &memory[\(irImCell) + _dgen_ir_off],
                &memory[\(reOutCell)],
                &memory[\(imOutCell)],
                \(N)u);
            }
          }
        }
        """

    case .matVecCall(
      let M, let K, let N, let xCell, let xOffset, let wCell, let wOffset, let yCell, let yOffset,
      let gate):
      let xo = emitScalarLazy(xOffset, ctx: ctx)
      let wo = emitScalarLazy(wOffset, ctx: ctx)
      let yo = emitScalarLazy(yOffset, ctx: ctx)
      let gateExpr = emitScalarLazy(gate, ctx: ctx)
      return """
        if (\(gateExpr) != 0.0f) {
          dgen_matvec_f32(&memory[\(xCell) + (int)\(xo)], &memory[\(wCell) + (int)\(wo)], &memory[\(yCell) + (int)\(yo)], \(M), \(K), \(N));
        } else {
          for (int _mv = 0; _mv < \(M * N); ++_mv) memory[\(yCell) + (int)\(yo) + _mv] = 0.0f;
        }
        """

    case .acceleratedFFTCall(let log2N, let reCell, let imCell, let inverse):
      let operation = inverse ? "fft_inverse_fn" : "fft_forward_fn"
      // Lazy-init a per-log2N FFTSetup using an atomic static so concurrent
      // per-voice worker threads sharing one dylib image never data-race.
      // FFT_CALL_USES: re=\(reCell), im=\(imCell) — keeps cell refs visible to
      // textual search tools without affecting generated semantics.
      return """
        {
          static DGenFFTSetupV1 _dgen_fft_setup_\(log2N) = NULL;
          if (host != NULL &&
              host->abi_version == DGEN_ABI_VERSION_V1 &&
              host->struct_size >= sizeof(DGenHostServicesV1) &&
              host->fft_setup_create_fn != NULL &&
              host->\(operation) != NULL) {
            DGenFFTSetupV1 _fft_setup = __atomic_load_n(&_dgen_fft_setup_\(log2N), __ATOMIC_ACQUIRE);
            if (_fft_setup == NULL) {
              _fft_setup = host->fft_setup_create_fn(\(log2N)u);
              if (_fft_setup != NULL) {
                __atomic_store_n(&_dgen_fft_setup_\(log2N), _fft_setup, __ATOMIC_RELEASE);
              }
            }
            if (_fft_setup != NULL) {
              host->\(operation)(
                _fft_setup,
                &memory[\(reCell)],
                &memory[\(imCell)],
                \(log2N)u);
            }
          }
        }
        """

    default:
      return "/* \(uop.prettyDescription()) */"
    }
  }

  func emitLazy(_ lazy: Lazy, ctx: IRContext, vectorWidth: Int, isOut: Bool) -> String {
    switch lazy {
    case .constant(let constantId, let val):
      return vectorWidth > 1 ? "c\(constantId)" : "\(val)"
    case .variable(let id, _):
      if id == -1 {  // Special case for frameCount
        return "frameCount"
      } else if loopLocalGlobals[id] != nil {
        return "l\(id)"
      } else if ctx.globals.contains(id) {
        if vectorWidth > 1 {
          return isOut ? "t\(id) + i" : "simd\(id)"
        } else {
          if !isOut, staticGlobalVars.contains(id) {
            return "t\(id)[0]"
          }
          let baseIdx = "i"
          let idx =
            frameIndexOverride
            ?? (currentThreadCountScale == nil
              ? baseIdx : "(\(baseIdx) / \(currentThreadCountScale!))")
          return "t\(id)[\(idx)]"
        }
      } else {
        if vectorWidth > 1 {
          return "simd\(id)"
        } else {
          return "t\(id)"
        }
      }
    case .global(let id):
      if loopLocalGlobals[id] != nil { return "l\(id)" }
      // Global variables are always accessed through global buffers
      if vectorWidth > 1 {
        return isOut ? "t\(id) + i" : "simd\(id)"
      } else {
        if !isOut, staticGlobalVars.contains(id) {
          return "t\(id)[0]"
        }
        let baseIdx = "i"
        let idx =
          frameIndexOverride
          ?? (currentThreadCountScale == nil
            ? baseIdx : "(\(baseIdx) / \(currentThreadCountScale!))")
        return "t\(id)[\(idx)]"
      }
    default:
      return "/* unknown lazy */"
    }
  }

  private static let nodeComments = IRContext.recordsVariableNodes

  func emitAssign(_ uop: UOp, _ expr: String, _ ctx: IRContext, forceFloatType: Bool = false)
    -> String
  {
    let line = emitAssignLine(uop, expr, ctx, forceFloatType: forceFloatType)
    if CRenderer.nodeComments, case .variable(let id, _) = uop.value, let node = ctx.variableNodes[id] {
      return line + " /*n\(node)*/"
    }
    return line
  }

  private func emitAssignLine(_ uop: UOp, _ expr: String, _ ctx: IRContext, forceFloatType: Bool)
    -> String
  {
    let varId = extractVarId(uop.value)
    if loopLocalGlobals[varId] != nil {
      return "l\(varId) = \(expr);"
    }
    let isGlobal = ctx.globals.contains(varId)

    // Int-typed UOps stay scalar `int` even when surrounded by a SIMD block.
    // The value is lane-uniform (one per iteration), typically feeding memoryRead
    // offsets where the scalar-int path produces clean contiguous loads.
    // Force scalar naming (`t<id>`) so consumers using `emitScalarLazy` resolve
    // to the same identifier.
    if uop.scalarType == .int && !forceFloatType {
      varEmittedTypes[varId] = .int_
      let lhs = emitLazy(uop.value, ctx: ctx, vectorWidth: 1, isOut: true)
      if isGlobal {
        return "\(lhs) = \(expr);"
      }
      return "int \(lhs) = \(expr);"
    }

    if uop.isSimd {
      // Track type as float32x4 (or float if forced)
      varEmittedTypes[varId] = forceFloatType ? .float_ : .float32x4

      if isGlobal {
        // For global variables, we need both a local variable declaration
        // AND a store to the global buffer for cross-block transfer
        let localVar = "simd\(varId)"
        let globalStore = emitLazy(uop.value, ctx: ctx, vectorWidth: uop.vectorWidth, isOut: true)
        // Record that simd<varId> is now declared in this scope so subsequent
        // loadGlobal emissions (scalar "extra" path or another SIMD load) don't
        // re-declare it.
        var state = loadedGlobal[varId] ?? GlobalLoadState()
        state.simdLoaded = true
        loadedGlobal[varId] = state
        return "float32x4_t \(localVar) = \(expr); vst1q_f32(\(globalStore), \(localVar));"
      } else {
        let lhs = emitLazy(uop.value, ctx: ctx, vectorWidth: uop.vectorWidth, isOut: true)
        let type = forceFloatType ? "float" : "float32x4_t"
        return "\(type) \(lhs) = \(expr);"
      }
    } else {
      // Use scalarType from UOp for int/float distinction
      let isInt = !forceFloatType && uop.scalarType == .int
      varEmittedTypes[varId] = isInt ? .int_ : .float_

      let lhs = emitLazy(
        uop.value, ctx: ctx, vectorWidth: uop.vectorWidth, isOut: true)
      if isGlobal {
        return "\(lhs) = \(expr);"
      }
      let typeStr = isInt ? "int" : "float"
      return "\(typeStr) \(lhs) = \(expr);"
    }
  }
}
