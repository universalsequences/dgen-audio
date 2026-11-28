import Foundation

extension LazyOp {
  func emitStateOp(b: IRBuilder, ctx: IRContext, g: Graph, node: Node, inputs: [Lazy], nodeId: NodeID) throws {
    switch self {
    case .memoryRead(let cellId):
      guard inputs.count == 1 else {
        throw DGenError.insufficientInputs(
          operator: "memoryRead", expected: 1, actual: inputs.count)
      }
      if g.tensorGradCarryCells.contains(cellId) {
        // Vector-width grad carry cell: per-element read into the output
        // tensor, mirroring the historyRead tensor branch. The offset input
        // (inputs[0]) is an ordering dependency only.
        let outputTensorId = g.nodeToTensor[nodeId]!
        let outputCellId = g.tensors[outputTensorId]!.cellId
        guard let index = ctx.tensorIndices[nodeId] else {
          throw DGenError.insufficientInputs(
            operator: "memoryRead", expected: 1, actual: inputs.count)
        }
        let idx = b.value(index, scalarType: .int)
        let value = b.tload(cellId, idx)
        _ = b.tstore(outputCellId, idx, value)
        ctx.values[nodeId] = .empty
      } else if g.boundedIndexNodes.contains(node.inputs[0]) {
        b.use(val: b.memoryRead(cellId, b.cast(b.value(inputs[0]), to: .int)))
      } else {
        b.use(val: b.memoryRead(cellId, b.value(inputs[0])))
      }
    case .memoryWrite(let cellId):
      guard inputs.count == 2 else {
        throw DGenError.insufficientInputs(
          operator: "memoryWrite", expected: 2, actual: inputs.count)
      }
      if g.tensorGradCarryCells.contains(cellId) {
        // Vector-width grad carry cell: per-element copy from the value
        // input's tensor into the carry cell, mirroring the historyWrite
        // tensor branch. The offset input (inputs[0]) is a dependency only.
        let valueTensorId = g.nodeToTensor[node.inputs[1]]!
        let valueCellId = g.tensors[valueTensorId]!.cellId
        guard let index = ctx.tensorIndices[nodeId] else {
          throw DGenError.insufficientInputs(
            operator: "memoryWrite", expected: 2, actual: inputs.count)
        }
        let idx = b.value(index, scalarType: .int)
        let value = b.tload(valueCellId, idx)
        _ = b.memoryWrite(cellId, b.cast(idx, to: .int), value)
        ctx.values[nodeId] = .empty
      } else if let stride = g.laneRingStride(node) {
        // Per-lane ring write (bufferView lanes:): element e of the [lanes]
        // value goes to e * stride + offset.
        guard let index = ctx.tensorIndices[nodeId] else {
          throw DGenError.tensorError(op: "memoryWrite", reason: "per-lane ring write has no element index")
        }
        let e = b.value(index, scalarType: .int)
        let offset = b.cast(b.value(inputs[0]), to: .int)
        let slot = e * b.intConstant(stride) + offset
        _ = b.memoryWrite(cellId, slot, try b.readInput(node, inputs, at: 1))
        ctx.values[nodeId] = .empty
      } else {
        b.use(val: b.memoryWrite(cellId, b.value(inputs[0]), b.value(inputs[1])))
      }
    case .memoryAccumulate(let cellId):
      guard inputs.count == 2 else {
        throw DGenError.insufficientInputs(
          operator: "memoryAccumulate", expected: 2, actual: inputs.count)
      }
      b.use(val: b.memoryAccumulate(cellId, b.value(inputs[0]), b.value(inputs[1])))
    case .memoryCellSum(let cellId, let size):
      // Sum all elements in a memory cell
      let acc = b.float(0.0)
      b.loop(size) { i in
        let val = b.memoryRead(cellId, b.cast(i, to: .int))
        acc.accumulate(val)
      }
      b.use(val: acc.value)
    case .tensorAccumulate(let cellId):
      // Atomically add each tensor element to a memory cell
      guard node.inputs.count == 1 else {
        throw DGenError.insufficientInputs(
          operator: "tensorAccumulate", expected: 1, actual: node.inputs.count)
      }

      let tensorInput = node.inputs[0]
      guard let inputNode = g.nodes[tensorInput],
        case .tensor(let shape) = inputNode.shape,
        let tensorId = g.nodeToTensor[tensorInput],
        let tensor = g.tensors[tensorId]
      else {
        throw DGenError.tensorError(op: "tensorAccumulate", reason: "requires tensor input")
      }

      let size = shape.reduce(1, *)

      if ctx.frameAwareTensorCells.contains(tensor.cellId),
        let (tensorSize, frameCount) = ctx.g.frameAwareCells[tensor.cellId]
      {
        // Frame-aware: sum across all frames (each at frameIdx * tensorSize + elemIdx).
        // Each parallel lane owns one elemIdx, so reduce locally first, then do a single
        // accumulate to avoid frameCount atomics per element.
        // A view (matmul's backward hands a weight its gradient as a transpose
        // of the per-frame [N,K] product tape) must map each element through
        // its transform chain; reading the base flat would return it transposed.
        let tensorSizeInt = b.intConstant(tensorSize)
        func sumFrames(at baseIdx: Expr) -> Expr {
          let localSum = b.float(0.0)
          b.loop(frameCount) { frameIdx in
            let readPos = b.cast(frameIdx, to: .int) * tensorSizeInt + baseIdx
            localSum.accumulate(b.memoryRead(tensor.cellId, readPos))
          }
          return localSum.value
        }
        b.parallelRange(size) { elemIdx in
          let elemIdxInt = b.cast(elemIdx, to: .int)
          // The view->base mapping depends only on the element: emit it once,
          // outside the frame loop (a padded-out element skips the loop: 0).
          let sum = tensor.transforms.isEmpty
            ? sumFrames(at: elemIdxInt)
            : b.tensorRead(tensor, indices: b.flatToMultiIndex(elemIdxInt, shape)) { baseIdx in
              sumFrames(at: b.cast(baseIdx, to: .int))
            }
          _ = b.memoryWrite(cellId, elemIdxInt, sum)
        }
      } else if !tensor.transforms.isEmpty {
        // Use tensorRead to walk the transform chain
        b.parallelRange(size) { idx in
          let indices = b.flatToMultiIndex(b.cast(idx, to: .float), shape)
          let val = b.tensorRead(tensor, indices: indices)
          _ = b.memoryAccumulate(cellId, b.cast(idx, to: .int), val)
        }
      } else {
        // Direct linear read (no transforms, no frame awareness)
        b.parallelRange(size) { idx in
          let val = b.memoryRead(tensor.cellId, b.cast(idx, to: .int))
          _ = b.memoryAccumulate(cellId, b.cast(idx, to: .int), val)
        }
      }

      ctx.values[nodeId] = .empty

    case .chunkPartialsReduceToCell(
      let targetCell, let M, let N, let chunkCount, let outputTransposed):
      guard node.inputs.count == 1,
        let partialTensorId = g.nodeToTensor[node.inputs[0]],
        let partialTensor = g.tensors[partialTensorId]
      else {
        throw DGenError.tensorError(
          op: "chunkPartialsReduceToCell", reason: "could not resolve partial tensor")
      }

      let partialCell = partialTensor.cellId
      let elementCount = M * N
      b.parallelRange(elementCount) { elemIdx in
        let sum = b.float(0.0)
        // Pass 2 reduction order is fixed [0..chunkCount), so this path is deterministic.
        // One thread owns one output element and writes exactly once (no atomics).
        b.loop(chunkCount) { chunkIdx in
          let readPos = chunkIdx * b.intConstant(elementCount) + elemIdx
          let val = b.memoryRead(partialCell, readPos)
          sum.accumulate(val)
        }
        if outputTransposed {
          let row = elemIdx / b.intConstant(N)
          let col = elemIdx % b.intConstant(N)
          let targetIdx = col * b.intConstant(M) + row
          _ = b.memoryWrite(targetCell, targetIdx, sum.value)
        } else {
          _ = b.memoryWrite(targetCell, elemIdx, sum.value)
        }
      }

      ctx.values[nodeId] = .empty

    case .historyWrite(let cellId):
      // Unified history write - handles both scalar and tensor based on cellToTensor mapping
      // historyWrite is pass-through: stores value AND outputs it for downstream use.
      // This ensures historyWrite is in the computation graph for correct BPTT.
      if let tensorId = g.cellToTensor[cellId], g.tensors[tensorId] != nil {
        // Tensor write: copy from input tensor to history cell
        guard node.inputs.count >= 1 else {
          throw DGenError.insufficientInputs(
            operator: "historyWrite", expected: 1, actual: node.inputs.count)
        }
        let inputTensorId = g.nodeToTensor[node.inputs[0]]!
        let inputCellId = g.tensors[inputTensorId]!.cellId

        guard let index = ctx.tensorIndices[nodeId] else {
          throw DGenError.insufficientInputs(
            operator: "historyWrite", expected: 1, actual: node.inputs.count)
        }
        let idx = b.value(index, scalarType: .int)
        // tload for cached register, but ALWAYS write - history persists across frames
        let value = b.tload(inputCellId, idx)
        _ = b.memoryWrite(cellId, b.cast(idx, to: .int), value)
        // Pass-through: output is same as input tensor
        ctx.values[nodeId] = .empty
      } else {
        // Scalar write + pass-through. Optional 2nd input is a reset signal:
        // when high, store 0 instead of the value (clears feedback on trigger).
        guard inputs.count >= 1 else {
          throw DGenError.insufficientInputs(
            operator: "history write", expected: 1, actual: inputs.count)
        }
        let inputVal = b.value(inputs[0])
        let storedVal: Expr
        if inputs.count >= 2 {
          let resetVal = b.value(inputs[1])
          storedVal = b.gswitch(resetVal > b.constant(0.0), b.constant(0.0), inputVal)
        } else {
          storedVal = inputVal
        }
        _ = b.store(cellId, storedVal)
        // Pass-through: output the (unreset) input value so downstream ops can use it
        b.use(val: inputVal)
      }
    case .param(let cellId):
      if (g.cellAllocationSizes[cellId] ?? 1) > 1 {
        b.use(val: b.load(cellId))
      } else {
        b.use(val: b.simdBroadcastLoad(cellId, b.intConstant(0)))
      }
    case .historyReadWrite(let cellId):
      // for simd its beyond just this -- we need to ensure that we shift the results 1
      guard inputs.count == 1 else {
        throw DGenError.insufficientInputs(
          operator: "history write", expected: 1, actual: inputs.count)
      }
      b.use(val: u_historyWrite(cellId: cellId, b.value(inputs[0]))(b))
    case .historyRead(let cellId):
      // Unified history read - handles both scalar and tensor based on cellToTensor mapping
      if let tensorId = g.cellToTensor[cellId], g.tensors[tensorId] != nil {
        // Tensor read: copy from history cell to output tensor
        let outputTensorId = g.nodeToTensor[node.id]!
        let outputCellId = g.tensors[outputTensorId]!.cellId

        guard let index = ctx.tensorIndices[nodeId] else {
          throw DGenError.insufficientInputs(
            operator: "historyWrite", expected: 1, actual: node.inputs.count)
        }
        let idx = b.value(index, scalarType: .int)
        let value = b.tload(cellId, idx)
        _ = b.tstore(outputCellId, idx, value)
        // Register placeholder for downstream ops
        ctx.values[nodeId] = .empty
      } else {
        // Scalar read
        b.use(val: b.load(cellId))
      }
    case .latch(let cellId):
      guard inputs.count == 2 else {
        throw DGenError.insufficientInputs(
          operator: "latch", expected: 2, actual: inputs.count)
      }

      // Check if we're in a tensor context
      if let tensorIndex = ctx.tensorIndices[nodeId] {
        // Tensor latch: read inputs from tensors, use indexed state
        // Mark as requiring scalar execution - latch state updates sample-by-sample

        // Output-aliased latch: TensorMemoryMaterializationPass pointed the
        // output tensor at the persistent state cell, so consumers read the
        // cell directly and no frame-major output copy exists.
        let outputAliasesState =
          g.nodeToTensor[nodeId].flatMap({ g.tensors[$0] })?.cellId == cellId

        if ctx.gatedLatchNodes.contains(nodeId) {
          // The region emitter wrapped this element loop in `if (cond > 0)`:
          // the loop only runs on capture frames, so store unconditionally.
          let value = try b.readInput(node, inputs, at: 0)
          let idx = b.value(tensorIndex, scalarType: .int)
          _ = b.memoryWrite(cellId, b.cast(idx, to: .int), value)
          ctx.values[nodeId] = .empty
          return
        }

        let idx = b.value(tensorIndex, scalarType: .int)
        let zero = b.constant(0.0)
        let cond = try b.readInput(node, inputs, at: 1)

        if outputAliasesState {
          // Aliased output: the persistent cell IS the output. Only capture
          // frames need any work — the value read (often a hop-gated
          // producer's scratch) and the store happen inside the gate, and
          // clang unswitches the loop-invariant condition out of the loop.
          try b.if_(cond > zero) {
            let value = try b.readInput(node, inputs, at: 0)
            _ = b.memoryWrite(cellId, b.cast(idx, to: .int), value)
          }
          ctx.values[nodeId] = .empty
          return
        }

        // Separate output tensor. When it is a memory-backed frame-aware cell,
        // gate the work per frame: capture frames store value into both the
        // state cell and the output slice; held frames copy the cell into the
        // output slice (fresh-on-trigger / held-otherwise semantics, same as
        // the gswitch form, minus the per-frame value read and cell rewrite).
        // clang unswitches the loop-invariant cond into two clean loops.
        if let outTensor = g.nodeToTensor[nodeId].flatMap({ g.tensors[$0] }),
          ctx.outboundTensorCells.contains(outTensor.cellId),
          ctx.frameAwareTensorCells.contains(outTensor.cellId),
          let (outSize, _) = g.frameAwareCells[outTensor.cellId]
        {
          try b.if_(cond > zero) {
            let value = try b.readInput(node, inputs, at: 0)
            _ = b.memoryWrite(cellId, b.cast(idx, to: .int), value)
            _ = b.frameAwareTensorWrite(
              cellId: outTensor.cellId, tensorSize: outSize, elemIdx: idx, value: value)
          }
          b.if_(cond <= zero) {
            let held = b.memoryRead(cellId, b.cast(idx, to: .int))
            _ = b.frameAwareTensorWrite(
              cellId: outTensor.cellId, tensorSize: outSize, elemIdx: idx, value: held)
          }
          ctx.values[nodeId] = .empty
          return
        }

        // Fallback (register-consumed or non-frame-aware output): original
        // branchless form.
        let value = try b.readInput(node, inputs, at: 0)

        // Load current latched value from indexed position
        let latched = b.memoryRead(cellId, b.cast(idx, to: .int))

        // If cond > 0, store new value; else keep latched
        // Use gswitch for SIMD compatibility
        let newLatched = b.gswitch(cond > zero, value, latched)

        // Store the result
        _ = b.memoryWrite(cellId, b.cast(idx, to: .int), newLatched)

        // Output the fresh value — matches scalar `.latch` semantics where
        // the result is `value` on trigger frames and `old cell` otherwise
        // (u_latch's `mutate(latched, to: value)`). Without this the tensor
        // latch lags the scalar version by one hop.
        try b.writeOutput(node, newLatched)
      } else {
        // Scalar latch: use original implementation
        let value = b.value(inputs[0])
        let cond = b.value(inputs[1])
        b.use(val: u_latch(cellId, value: value, cond: cond)(b))
      }
    case .changed(let previousCell, let seenCell):
      guard inputs.count == 1 else {
        throw DGenError.insufficientInputs(operator: "changed", expected: 1, actual: inputs.count)
      }
      let x = b.value(inputs[0])
      let previous = b.load(previousCell)
      let seen = b.load(seenCell)
      let one = b.constant(1)
      let result = b.max(one - (x == previous), seen == b.constant(0))
      _ = b.store(previousCell, x)
      _ = b.store(seenCell, one)
      b.use(val: result)
    case .eventLatch(let cellId):
      guard inputs.count == 2 else {
        throw DGenError.insufficientInputs(
          operator: "eventLatch", expected: 2, actual: inputs.count)
      }
      guard ctx.tensorIndices[nodeId] == nil else {
        throw DGenError.compilationFailed("eventLatch supports scalar values only")
      }
      b.use(val: b.eventLatch(cellId, value: b.value(inputs[0]), clock: b.value(inputs[1])))
    case .accum(let cellId):
      guard inputs.count == 4 else {
        throw DGenError.insufficientInputs(
          operator: "accum", expected: 4, actual: inputs.count)
      }

      // Check if we're in a tensor context
      if let tensorIndex = ctx.tensorIndices[nodeId] {
        // Tensor accum: read inputs from tensors, use indexed state
        // Mark as requiring scalar execution - accum state accumulates sample-by-sample

        let incr = try b.readInput(node, inputs, at: 0)
        let reset = try b.readInput(node, inputs, at: 1)
        let min = try b.readInput(node, inputs, at: 2)
        let max = try b.readInput(node, inputs, at: 3)
        let idx = b.value(tensorIndex, scalarType: .int)

        let zero = b.constant(0.0)
        let span = max - min

        // Load current state from indexed position
        let prevAcc = b.memoryRead(cellId, b.cast(idx, to: .int))

        let nextCand = prevAcc + incr
        let next = b.gswitch(reset > zero, min, nextCand)

        // Modulo wrap to [min, max)
        let rel = next - min
        let k = b.floor(rel / span)
        let wBase = next - (k * span)

        // Correct if >= max, using gswitch for SIMD compatibility
        let corrected = b.gswitch(wBase >= max, wBase - span, wBase)

        // Reset override using gswitch
        let finalValue = b.gswitch(reset > zero, min, corrected)

        // Store final value
        _ = b.memoryWrite(cellId, b.cast(idx, to: .int), finalValue)

        // Output the previous value (like scalar accum)
        try b.writeOutput(node, prevAcc)
      } else {
        func constant(_ index: Int) -> Float? {
          guard case .constant(let value)? = g.nodes[node.inputs[index]]?.op else { return nil }
          return value
        }
        let (incr, reset, min, max) = b.values(inputs, count: 4)
        if let step = constant(0), constant(2) == 0, let top = constant(3), step >= 0, step <= top {
          // A counter from 0 that steps at most one span: the state stays in
          // [0, top), so one compare replaces the modulo.
          let acc = b.load(cellId, b.nodeId)
          let next = acc + incr
          let wrapped = b.gswitch(next >= max, next - max, next)
          _ = b.store(cellId, b.gswitch(reset > b.constant(0.0), min, wrapped))
          b.use(val: acc)
        } else {
          b.use(val: u_accum(cellId, incr: incr, reset: reset, min: min, max: max)(b))
        }
      }
    case .click(let cellId):
      guard inputs.count == 0 else {
        throw DGenError.insufficientInputs(
          operator: "click", expected: 0, actual: inputs.count)
      }
      b.use(val: u_click(cellId)(b))
    case .noise(let cellId):
      guard inputs.count == 0 else {
        throw DGenError.insufficientInputs(
          operator: "noise", expected: 0, actual: inputs.count)
      }
      b.use(val: u_noise(cellId)(b))
    case .phasor(let cellId):
      guard inputs.count == 2 else {
        throw DGenError.insufficientInputs(
          operator: "phasor", expected: 2, actual: inputs.count)
      }

      // Check if we're in a tensor context
      if let tensorIndex = ctx.tensorIndices[nodeId] {
        // Tensor phasor: read freq from tensor, use indexed state
        // Mark as requiring scalar execution - phasor state accumulates sample-by-sample

        let freq = try b.readInput(node, inputs, at: 0)
        let reset = try b.readInput(node, inputs, at: 1)
        let idx = b.value(tensorIndex, scalarType: .int)

        // Phasor accumulator logic with indexed state
        // Uses gswitch instead of if statements for SIMD compatibility
        let sampleRate = b.hostSampleRate()
        let incr = freq / sampleRate
        let zero = b.constant(0.0)
        let one = b.constant(1.0)

        // Load current state from indexed position
        let prevPhase = b.memoryRead(cellId, b.cast(idx, to: .int))

        let nextCand = prevPhase + incr
        let next = b.gswitch(reset > zero, zero, nextCand)

        // Modulo wrap to [0, 1)
        let k = b.floor(next)
        let wBase = next - k

        // Correct if >= 1, using gswitch for SIMD compatibility
        let corrected = b.gswitch(wBase >= one, wBase - one, wBase)

        // Reset override using gswitch
        let finalValue = b.gswitch(reset > zero, zero, corrected)

        // Store final value
        _ = b.memoryWrite(cellId, b.cast(idx, to: .int), finalValue)

        // Output the previous value (like scalar phasor)
        try b.writeOutput(node, prevPhase)
      } else {
        // Scalar phasor: use original implementation
        let (freq, reset) = b.values(inputs, count: 2)
        b.use(val: u_phasor(cellId, freq: freq, reset: reset)(b))
      }
    case .deterministicPhasor:
      // Stateless phasor for constant frequency - fully parallelizable
      // phase = fmod(freq / sampleRate * threadIndex, 1.0)
      guard inputs.count == 1 else {
        throw DGenError.insufficientInputs(
          operator: "deterministicPhasor", expected: 1, actual: inputs.count)
      }
      // Use emitUnaryOp to handle both scalar and tensor cases
      try emitUnaryOp(b: b, g: g, node: node, inputs: inputs) { freq in
        let sampleRate = b.hostSampleRate()
        // Use currentFrameIndex which returns the correct frame index in both normal
        // and frame-aware tensor blocks
        let frameIdx = b.currentFrameIndex()
        // Compute phase directly: (freq / sampleRate * frameIndex) mod 1.0
        let phaseIncrement = freq / sampleRate
        let rawPhase = phaseIncrement * frameIdx
        return rawPhase - b.floor(rawPhase)  // fmod equivalent for positive values
      }
    case .gradDeterministicPhasor:
      // Gradient for deterministic phasor: d(phase)/d(freq) = frameIndex / sampleRate
      // inputs: [gradOutput, sampleRate]
      // Use currentFrameIndex() - matches forward pass which uses currentFrameIndex() for tensor contexts
      guard inputs.count == 2 else { fatalError("gradDeterministicPhasor requires 2 inputs") }
      try emitBinaryOp(b: b, g: g, node: node, inputs: inputs) { gradOut, sampleRate in
        let frameIdx = b.currentFrameIndex()
        let gradFreq = gradOut * frameIdx / sampleRate
        return gradFreq
      }
    case .output(let outputNumber):
      guard inputs.count == 1 else {
        throw DGenError.insufficientInputs(
          operator: "output", expected: 1, actual: inputs.count)
      }
      // Walk through seq nodes to find the actual value source.
      // backward() chains gradient side effects via seq(sideEffect, lossNode),
      // so the output's direct input may be a seq rather than the loss tensor.
      var sourceId = node.inputs[0]
      while let srcNode = ctx.g.nodes[sourceId], case .seq = srcNode.op,
        let lastInput = srcNode.inputs.last
      {
        sourceId = lastInput
      }

      // If the source is a shape-[1] tensor, read from its memory cell
      // instead of referencing a variable that may live in another kernel scope.
      // For tensors with more than one element, error out — .output() emits one
      // scalar per frame, so a frame-rate conversion (e.g. overlapAdd) is required.
      let outputValue: Expr
      if let srcNode = ctx.g.nodes[sourceId],
        case .tensor(let shape) = srcNode.shape,
        let tensorId = ctx.g.nodeToTensor[sourceId],
        let tensor = ctx.g.tensors[tensorId]
      {
        let size = shape.reduce(1, *)
        if size == 1 {
          outputValue = b.memoryRead(tensor.cellId, b.cast(b.constant(0), to: .int))
        } else {
          throw DGenError.tensorError(
            op: "output",
            reason:
              "output expects a scalar signal, got tensor of shape \(shape) (size \(size)). "
              + "To emit a frame-rate signal from a tensor (e.g. after ifft), add an "
              + "overlapAdd node: `ifft -> overlapAdd @windowSize \(size) @hopSize <H> -> out`."
          )
        }
      } else {
        outputValue = b.value(inputs[0])
      }
      b.use(val: b.output(outputNumber, outputValue))
    case .input(let inputNumber):
      b.use(val: b.input(inputNumber))
    case .seq:
      // Sequential execution - assumes all input nodes have been emitted in topological order
      // This operator simply returns the value of the last input
      guard node.inputs.count >= 2 else {
        throw DGenError.insufficientInputs(
          operator: "seq", expected: 2, actual: node.inputs.count)
      }

      // Use the value of the last input node (all inputs should already be emitted)
      if let lastInputId = node.inputs.last,
        let lastValue = ctx.values[lastInputId]
      {
        b.use(val: b.value(lastValue))
      } else {
        throw DGenError.insufficientInputs(
          operator: "seq", expected: node.inputs.count,
          actual: node.inputs.compactMap { ctx.values[$0] }.count)
      }

    default: break
    }
  }
}
