import DGen
import Foundation

// MARK: - Transformer & KV-Cache building blocks
//
// Composed cleanly over DGen's core tensor, view, reduction, and history
// primitives so they work on both C (realtime DSP) and Metal (GPU / autograd)
// without introducing backend-specific hacks.

// MARK: - SiLU / Swish activation

/// SiLU (Swish) activation: `x * sigmoid(x)`.
public func silu(_ x: Signal) -> Signal {
  x * sigmoid(x)
}

/// SiLU (Swish) activation on a static tensor.
public func silu(_ x: Tensor) -> Tensor {
  x * sigmoid(x)
}

/// SiLU (Swish) activation on a frame-varying tensor.
public func silu(_ x: SignalTensor) -> SignalTensor {
  x * sigmoid(x)
}

// MARK: - RMSNorm

/// Root Mean Square Layer Normalization along the last axis:
/// `x / sqrt(mean(x^2, axis: -1) + eps) * weight`.
///
/// `weight` may have shape `[D]` or any shape with trailing dim `D` and leading
/// unit dimensions (e.g. `[1, D]`).
public func rmsNorm(_ x: Tensor, weight: Tensor, eps: Float = 1e-5) throws -> Tensor {
  guard x.shape.count >= 2 else {
    throw DGenError.tensorError(op: "rmsNorm", reason: "requires rank >= 2 tensor, got \(x.shape)")
  }
  let dim = x.shape.last!
  guard weight.size == dim else {
    throw DGenError.tensorError(
      op: "rmsNorm", reason: "weight size \(weight.size) does not match last dim \(dim)")
  }
  let meanSq = (x * x).mean(axis: -1)
  var bcShape = meanSq.shape
  bcShape.append(1)
  let invRms = 1.0 / sqrt(meanSq.reshape(bcShape).expand(x.shape) + eps)
  let wShape = Array(repeating: 1, count: x.shape.count - 1) + [dim]
  let wExpanded = weight.reshape(wShape).expand(x.shape)
  return x * invRms * wExpanded
}

/// Root Mean Square Layer Normalization along the last axis on a `SignalTensor`.
public func rmsNorm(_ x: SignalTensor, weight: Tensor, eps: Float = 1e-5) throws -> SignalTensor {
  guard x.shape.count >= 2 else {
    throw DGenError.tensorError(op: "rmsNorm", reason: "requires rank >= 2 signalTensor, got \(x.shape)")
  }
  let dim = x.shape.last!
  guard weight.size == dim else {
    throw DGenError.tensorError(
      op: "rmsNorm", reason: "weight size \(weight.size) does not match last dim \(dim)")
  }
  let meanSq = (x * x).mean(axis: -1)
  var bcShape = meanSq.shape
  bcShape.append(1)
  let invRms = 1.0 / sqrt(meanSq.reshape(bcShape).expand(x.shape) + eps)
  let wShape = Array(repeating: 1, count: x.shape.count - 1) + [dim]
  let wExpanded = SignalTensor.lift(weight.reshape(wShape).expand(x.shape))
  return x * invRms * wExpanded
}

// MARK: - Rotary Positional Embeddings (RoPE)

/// Standard half-split Rotary Positional Embeddings (LLaMA / HuggingFace `rotate_half`):
/// splits the last axis `D` (even) into `(x1, x2)` of size `D/2`, computes
/// `theta_i = pos * scale * base^(-2i / D)`, and returns
/// `concat(x1 * cos(theta) - x2 * sin(theta), x2 * cos(theta) + x1 * sin(theta))`.
public func rope(
  _ x: SignalTensor, pos: Signal, base: Float = 10000.0, scale: Float = 1.0
) throws -> SignalTensor {
  guard x.shape.count >= 2 else {
    throw DGenError.tensorError(op: "rope", reason: "requires rank >= 2 signalTensor, got \(x.shape)")
  }
  let dim = x.shape.last!
  guard dim >= 2, dim % 2 == 0 else {
    throw DGenError.tensorError(op: "rope", reason: "last dimension must be even and >= 2, got \(dim)")
  }
  let half = dim / 2
  let ndim = x.shape.count
  let invFreqData: [Float] = (0..<half).map { i in
    scale * powf(base, -2.0 * Float(i) / Float(dim))
  }
  let halfShape = Array(x.shape.dropLast()) + [half]
  let freqShape = Array(repeating: 1, count: ndim - 1) + [half]
  let invFreq = Tensor(invFreqData).reshape(freqShape)
  let angles = (invFreq * pos).expand(halfShape)
  let c = cos(angles)
  let s = sin(angles)

  var loRanges: [(Int, Int)?] = Array(repeating: nil, count: ndim - 1)
  loRanges.append((0, half))
  var hiRanges: [(Int, Int)?] = Array(repeating: nil, count: ndim - 1)
  hiRanges.append((half, dim))

  let x1 = x.shrink(loRanges)
  let x2 = x.shrink(hiRanges)
  let y1 = x1 * c - x2 * s
  let y2 = x2 * c + x1 * s

  let padLo = Array(repeating: (0, 0), count: ndim - 1) + [(0, half)]
  let padHi = Array(repeating: (0, 0), count: ndim - 1) + [(half, 0)]
  return y1.pad(padLo) + y2.pad(padHi)
}

/// Static-position RoPE overload for `Tensor`.
public func rope(
  _ x: Tensor, pos: Float, base: Float = 10000.0, scale: Float = 1.0
) throws -> Tensor {
  guard x.shape.count >= 2 else {
    throw DGenError.tensorError(op: "rope", reason: "requires rank >= 2 tensor, got \(x.shape)")
  }
  let dim = x.shape.last!
  guard dim >= 2, dim % 2 == 0 else {
    throw DGenError.tensorError(op: "rope", reason: "last dimension must be even and >= 2, got \(dim)")
  }
  let half = dim / 2
  let ndim = x.shape.count
  let angleData: [Float] = (0..<half).map { i in
    pos * scale * powf(base, -2.0 * Float(i) / Float(dim))
  }
  let halfShape = Array(x.shape.dropLast()) + [half]
  let freqShape = Array(repeating: 1, count: ndim - 1) + [half]
  let angles = Tensor(angleData).reshape(freqShape).expand(halfShape)
  let c = cos(angles)
  let s = sin(angles)

  var loRanges: [(Int, Int)?] = Array(repeating: nil, count: ndim - 1)
  loRanges.append((0, half))
  var hiRanges: [(Int, Int)?] = Array(repeating: nil, count: ndim - 1)
  hiRanges.append((half, dim))

  let x1 = x.shrink(loRanges)
  let x2 = x.shrink(hiRanges)
  let y1 = x1 * c - x2 * s
  let y2 = x2 * c + x1 * s

  let padLo = Array(repeating: (0, 0), count: ndim - 1) + [(0, half)]
  let padHi = Array(repeating: (0, 0), count: ndim - 1) + [(half, 0)]
  return y1.pad(padLo) + y2.pad(padHi)
}

// MARK: - StreamingLLM KV Cache Update

/// Updates a persistent `[H, T, D]` KV cache tensor (or `[1, T, 1]` metadata cache)
/// with a new `[H, 1, D]` slice at the slot determined by `step`, supporting:
/// - **StreamingLLM Attention Sinks** (`sinks` pinned front slots `0..<sinks`,
///   rolling ring buffer over `sinks..<T`),
/// - **Live Cache Freeze** (`writeEnable <= 0` holds the entire cache unchanged),
/// - **Hard Reset** (`reset > 0` clears all prior slots and writes `newRow` into slot 0).
public func kvCacheUpdate(
  cache: SignalTensor,
  newRow: SignalTensor,
  step: Signal,
  writeEnable: Signal,
  reset: Signal,
  sinks: Int = 0
) throws -> SignalTensor {
  guard cache.shape.count == 3, newRow.shape.count == 3 else {
    throw DGenError.tensorError(
      op: "kvCacheUpdate",
      reason: "requires 3D [H, T, D] cache and [H, 1, D] newRow, got \(cache.shape) and \(newRow.shape)")
  }
  let H = cache.shape[0]
  let T = cache.shape[1]
  let D = cache.shape[2]
  guard newRow.shape == [H, 1, D] else {
    throw DGenError.tensorError(
      op: "kvCacheUpdate",
      reason: "newRow shape \(newRow.shape) must be [\(H), 1, \(D)] to match cache \(cache.shape)")
  }
  guard sinks >= 0, sinks < T else {
    throw DGenError.tensorError(
      op: "kvCacheUpdate",
      reason: "@sinks (\(sinks)) must be in 0..<\(T)")
  }

  let isReset = reset > 0.5
  let isWrite = writeEnable > 0.5
  let shouldWrite = max(isReset, isWrite)

  let clampedStep = floor(max(step, 0.0))
  let effectiveStep = gswitch(isReset, 0.0, clampedStep)

  let targetSlot: Signal
  if sinks == 0 {
    targetSlot = mod(effectiveStep, Double(T))
  } else {
    let window = Double(T - sinks)
    let sinkD = Double(sinks)
    let sinkF = Float(sinks)
    let inSink = effectiveStep < sinkD
    let ringSlot = sinkF + mod(max(effectiveStep - sinkF, 0.0), window)
    targetSlot = gswitch(inSink, effectiveStep, ringSlot)
  }

  // Build [1, T, 1] one-hot slot mask: |slot_idx - targetSlot| < 0.5.
  let slotIndices = Tensor((0..<T).map { Float($0) }).reshape([1, T, 1])
  let diff = abs(slotIndices - targetSlot)
  let slotMatchNode = diff.graph.node(.lt, [diff.nodeId, diff.graph.node(.constant(0.5))])
  let slotMatch = SignalTensor(nodeId: slotMatchNode, graph: diff.graph, shape: [1, T, 1])

  let writeMask = (slotMatch * shouldWrite).expand([H, T, D])
  let keepOld = (1.0 - isReset) * (1.0 - writeMask)
  let newExpanded = newRow.expand([H, T, D])
  return cache * keepOld + newExpanded * writeMask
}

// MARK: - Scaled Dot-Product Attention (SDPA)

/// Multi-head Scaled Dot-Product Attention:
/// `q: [H, M, Dh]`, `k: [H, T, Dh]`, `v: [H, T, Dh]` -> `(out: [H, M, Dh], weights: [H, M, T])`.
///
/// Supports optional additive attention `bias` (`[H, M, T]`, `[1, M, T]`, or `[1, 1, T]`)
/// for causal masking / validity masking / ALiBi / sink boosts, and optional live
/// `temperature` scaling (`scores / max(temp, 0.05)`).
public func sdpa(
  q: SignalTensor,
  k: SignalTensor,
  v: SignalTensor,
  bias: SignalTensor? = nil,
  temperature: Signal? = nil,
  scale: Float? = nil
) throws -> (output: SignalTensor, weights: SignalTensor) {
  guard q.shape.count == 3, k.shape.count == 3, v.shape.count == 3 else {
    throw DGenError.tensorError(
      op: "sdpa",
      reason: "requires 3D [H, M, Dh], [H, T, Dh], [H, T, Dh], got \(q.shape), \(k.shape), \(v.shape)")
  }
  let H = q.shape[0]
  let M = q.shape[1]
  let Dh = q.shape[2]
  let T = k.shape[1]
  guard k.shape == [H, T, Dh], v.shape[0] == H, v.shape[1] == T else {
    throw DGenError.tensorError(
      op: "sdpa",
      reason: "incompatible shapes q=\(q.shape), k=\(k.shape), v=\(v.shape)")
  }

  let invScale = scale ?? (1.0 / sqrtf(Float(Dh)))
  let kT = k.transpose([0, 2, 1])  // [H, Dh, T]
  var scores = (try q.matmul(kT)) * invScale  // [H, M, T]

  if let temp = temperature {
    let safeTemp = max(temp, 0.05)
    scores = scores / safeTemp
  }

  if let bias = bias {
    let expandedBias: SignalTensor
    if bias.shape == [H, M, T] {
      expandedBias = bias
    } else if bias.shape.count == 3,
      (bias.shape[0] == 1 || bias.shape[0] == H),
      (bias.shape[1] == 1 || bias.shape[1] == M),
      (bias.shape[2] == 1 || bias.shape[2] == T)
    {
      expandedBias = bias.expand([H, M, T])
    } else {
      throw DGenError.tensorError(
        op: "sdpa",
        reason: "@bias shape \(bias.shape) cannot broadcast to scores shape [\([H, M, T])]")
    }
    scores = scores + expandedBias
  }

  let weights = scores.softmax(axis: -1)  // [H, M, T]
  let output = try weights.matmul(v)      // [H, M, Dv]
  return (output: output, weights: weights)
}
