import Foundation
import XCTest

@testable import DGen
@testable import DGenLazy
@testable import DGenLisp

/// End-to-end verification of first-class Transformer & StreamingLLM KV-cache
/// operators in DGen / DGenLisp:
/// - N-D batched `matmul` (`[H, M, K] @ [H, K, N]`)
/// - `softmax` on `SignalTensor`
/// - `silu`, `rms-norm`, `rope`
/// - `kv-cache-update` (attention sinks, rolling ring, live freeze, hard reset)
/// - `sdpa` (scaled dot-product attention with additive bias, temperature, weights)
/// - Full hop-gated Transformer block with persistent KV cache verified against
///   an exact Swift numerical reference.
final class TransformerKVCacheTests: DGenTestCase {
  private var savedConfig: (Backend, Float, Int)!

  override func setUpWithError() throws {
    try super.setUpWithError()
    savedConfig = (DGenConfig.backend, DGenConfig.sampleRate, DGenConfig.maxFrameCount)
    DGenConfig.backend = .c
    DGenConfig.sampleRate = 44100
    DGenConfig.maxFrameCount = 128
  }

  override func tearDownWithError() throws {
    (DGenConfig.backend, DGenConfig.sampleRate, DGenConfig.maxFrameCount) = savedConfig
    LazyGraphContext.reset()
    try super.tearDownWithError()
  }

  private func render(_ source: String, frames: Int = 128, blockSize: Int = 64) throws -> [Float] {
    LazyGraphContext.reset()
    let evaluator = LispEvaluator()
    try evaluator.evaluate(nodes: parseSource(source))
    for output in evaluator.outputs {
      LazyGraphContext.current.addOutput(output.signal, channel: output.channel)
    }
    let result = try CompilationPipeline.compile(
      graph: LazyGraphContext.current.graph, backend: .c,
      options: .init(frameCount: blockSize, debug: false))
    let kernel = CCompiledKernel(
      source: result.kernels.map { $0.source }.joined(separator: "\n\n"),
      cellAllocations: result.cellAllocations, memorySize: result.totalMemorySlots,
      defaultHostSampleRate: 44100)
    try kernel.compileAndLoad()
    defer { kernel.cleanup() }
    let count = max(1024, result.totalMemorySlots)
    let memory = UnsafeMutablePointer<Float>.allocate(capacity: count)
    memory.initialize(repeating: 0, count: count)
    let output = UnsafeMutablePointer<Float>.allocate(capacity: blockSize)
    output.initialize(repeating: 0, count: blockSize)
    defer { memory.deallocate(); output.deallocate() }
    DGen.injectTensorData(result: result, memory: memory)
    let process = try XCTUnwrap(kernel.getProcessFunction())
    let outputs: [UnsafeMutablePointer<Float>?] = [output]
    var context = DGenProcessContextV1(sampleRate: 44100)
    var audio: [Float] = []
    while audio.count < frames {
      let n = min(blockSize, frames - audio.count)
      outputs.withUnsafeBufferPointer { op in
        withUnsafePointer(to: &context) { cp in
          process(nil, op.baseAddress, UInt32(n), memory, UnsafeRawPointer(cp), nil)
        }
      }
      audio.append(contentsOf: UnsafeBufferPointer(start: output, count: n))
    }
    return audio
  }

  // MARK: - 1. Batched 3D matmul on SignalTensor

  func testBatched3DMatmulSignalTensor() throws {
    // 2 heads: A[2, 1, 2] @ B[2, 2, 2] -> C[2, 1, 2]
    // Frame-varying scale s = (t + 1)
    let source = """
      (def t (accum 1 0 0 16))
      (def s (+ t 1))
      (def a (* s (tensor @shape [2 1 2] @data [1 2 3 4])))
      (def b (tensor @shape [2 2 2] @data [1 0 0 2 2 1 1 3]))
      (def c (matmul a b))
      (def w (tensor @shape [2 1 2] @data [1 10 100 1000]))
      (out (sum (* c w)) 1)
      """
    // Head 0: [1, 2] @ [[1,0],[0,2]] = [1, 4] -> weighted: 1 + 40 = 41
    // Head 1: [3, 4] @ [[2,1],[1,3]] = [10, 15] -> weighted: 1000 + 15000 = 16000
    // Total per unit s: 16041
    let audio = try render(source, frames: 16, blockSize: 16)
    for i in 0..<16 {
      let expected = Float(i + 1) * 16041.0
      XCTAssertEqual(audio[i], expected, accuracy: 1e-1, "frame \(i)")
    }
  }

  // MARK: - 2. SignalTensor softmax + rms-norm + silu

  func testSoftmaxRMSNormSiLUOnSignalTensor() throws {
    let source = """
      (def t (accum 1 0 0 8))
      (def x (* (+ t 1) (tensor @shape [1 4] @data [1.0 -2.0 3.0 0.5])))
      (def w (tensor @shape [4] @data [1.0 0.5 2.0 1.5]))
      (def n (rms-norm x w @eps 1e-5))
      (def act (silu n))
      (def sm (softmax act @axis -1))
      (def probe-w (tensor @shape [1 4] @data [1 2 3 4]))
      (out (sum (* sm probe-w)) 1)
      """
    let audio = try render(source, frames: 8, blockSize: 8)
    let base: [Float] = [1.0, -2.0, 3.0, 0.5]
    let w: [Float] = [1.0, 0.5, 2.0, 1.5]
    let pw: [Float] = [1, 2, 3, 4]
    for i in 0..<8 {
      let s = Float(i + 1)
      let x = base.map { $0 * s }
      let meanSq = x.reduce(0) { $0 + $1 * $1 } / 4.0
      let invRms = 1.0 / sqrtf(meanSq + 1e-5)
      let n = zip(x, w).map { $0 * invRms * $1 }
      let act = n.map { v in v / (1.0 + expf(-v)) }
      let m = act.max()!
      let exps = act.map { expf($0 - m) }
      let sumE = exps.reduce(0, +)
      let sm = exps.map { $0 / sumE }
      let expected = zip(sm, pw).reduce(0) { $0 + $1.0 * $1.1 }
      XCTAssertEqual(audio[i], expected, accuracy: 1e-4, "frame \(i)")
    }
  }

  // MARK: - 3. RoPE with frame-varying position

  func testRoPEHalfSplit() throws {
    let source = """
      (def pos (accum 1 0 0 8))
      (def x (tensor @shape [1 1 4] @data [1.0 2.0 3.0 4.0]))
      (def r (rope x pos @base 100.0 @scale 0.5))
      (def pw (tensor @shape [1 1 4] @data [1 10 100 1000]))
      (out (sum (* r pw)) 1)
      """
    let audio = try render(source, frames: 8, blockSize: 8)
    let x: [Float] = [1, 2, 3, 4]
    let pw: [Float] = [1, 10, 100, 1000]
    for i in 0..<8 {
      let pos = Float(i)
      let inv0 = 0.5 * powf(100.0, 0.0)
      let inv1 = 0.5 * powf(100.0, -0.5)
      let a0 = pos * inv0
      let a1 = pos * inv1
      let y: [Float] = [
        x[0] * cosf(a0) - x[2] * sinf(a0),
        x[1] * cosf(a1) - x[3] * sinf(a1),
        x[2] * cosf(a0) + x[0] * sinf(a0),
        x[3] * cosf(a1) + x[1] * sinf(a1),
      ]
      let expected = zip(y, pw).reduce(0) { $0 + $1.0 * $1.1 }
      XCTAssertEqual(audio[i], expected, accuracy: 1e-3, "frame \(i)")
    }
  }

  // MARK: - 4. StreamingLLM KV Cache Update (Sinks + Ring + Freeze + Reset)

  func testKVCacheUpdateSinksFreezeAndReset() throws {
    // T = 4 slots, S = 2 attention sinks (slots 0, 1 pinned; slots 2, 3 rolling).
    // Step sequence (0..7):
    //   step 0: write val=1 -> [1, 0, 0, 0]
    //   step 1: write val=2 -> [1, 2, 0, 0]
    //   step 2: write val=3 -> [1, 2, 3, 0]
    //   step 3: write val=4 -> [1, 2, 3, 4]
    //   step 4: write val=5 -> [1, 2, 5, 4]  (sinks 0,1 pinned! slot 2 overwritten!)
    //   step 5: FREEZE (write_en=0), val=6 -> [1, 2, 5, 4] (unchanged!)
    //   step 6: RESET (reset=1), val=7 -> [7, 0, 0, 0] (cleared + slot 0 written!)
    //   step 7: write val=8 (step=1 after reset) -> [7, 8, 0, 0]
    // Output weighted sum [1, 10, 100, 1000] verifies EVERY slot!
    let source = """
      (def t (accum 1 0 0 16))
      (def val (+ t 1))
      (def is-freeze (eq t 5))
      (def is-reset (eq t 6))
      (def write-en (- 1 is-freeze))
      (def step (gswitch (gte t 6) (- t 6) t))
      (make-history cache @shape [1 4 1])
      (def prev (read-history cache))
      (def row (* val (tensor @shape [1 1 1] @data [1])))
      (def next (kv-cache-update prev row step write-en is-reset @sinks 2))
      (write-history cache next)
      (def pw (tensor @shape [1 4 1] @data [1 10 100 1000]))
      (out (sum (* next pw)) 1)
      """
    let audio = try render(source, frames: 8, blockSize: 8)
    let expected: [Float] = [
      1,         // [1, 0, 0, 0]
      21,        // [1, 2, 0, 0]
      321,       // [1, 2, 3, 0]
      4321,      // [1, 2, 3, 4]
      4521,      // [1, 2, 5, 4]  sinks 0,1 preserved!
      4521,      // [1, 2, 5, 4]  frozen!
      7,         // [7, 0, 0, 0]  reset!
      87,        // [7, 8, 0, 0]  post-reset step 1!
    ]
    for i in 0..<expected.count {
      XCTAssertEqual(audio[i], expected[i], accuracy: 1e-3, "step \(i)")
    }
  }

  // MARK: - 5. End-to-End Hop-Gated Multi-Head Causal Transformer Layer with KV Cache

  func testHopGatedTransformerLayerWithKVCacheMatchesReference() throws {
    // 2 heads, head_dim = 4 (d_model = 8), KV cache T = 4 with S = 1 sink, hop = 8.
    // Tests RMSNorm -> Q/K/V matmul -> RoPE -> kv-cache-update (hop-gated!) ->
    // validity mask -> SDPA (with bias & temp) -> Wo -> residual -> RMSNorm -> SwiGLU -> residual!
    let hop = 8
    let dModel = 8
    let nHeads = 2
    let headDim = 4
    let cacheLen = 4
    let sinks = 1
    let dFF = 8

    func detWeights(_ count: Int, seed: Int) -> [Float] {
      (0..<count).map { i in
        let x = Float((i * 17 + seed * 31) % 23) - 11.0
        return x * 0.08
      }
    }
    func fmt(_ arr: [Float]) -> String {
      arr.map { String(format: "%.6f", $0) }.joined(separator: " ")
    }

    let ln1W = [Float](repeating: 1.0, count: dModel)
    let ln2W = [Float](repeating: 1.0, count: dModel)
    let wq = detWeights(dModel * dModel, seed: 1)
    let wk = detWeights(dModel * dModel, seed: 2)
    let wv = detWeights(dModel * dModel, seed: 3)
    let wo = detWeights(dModel * dModel, seed: 4)
    let wGate = detWeights(dModel * dFF, seed: 5)
    let wUp = detWeights(dModel * dFF, seed: 6)
    let wDown = detWeights(dFF * dModel, seed: 7)
    let outProj: [Float] = [1, 2, 3, 4, 5, 6, 7, 8]

    let source = """
      (def hop-tick (eq (accum 1 0 0 \(hop)) 0))
      (make-history step-h @shape [1] @hop \(hop))
      (def step-t (read-history step-h))
      (def step (sum step-t))
      (write-history step-h (+ step-t 1))

      (def x (* (+ step 1) (tensor @shape [1 \(dModel)] @data [0.2 -0.3 0.5 -0.1 0.4 0.1 -0.2 0.3])))
      (def h (rms-norm x (tensor @shape [\(dModel)] @data [\(fmt(ln1W))])))
      (def q (rope (reshape (matmul h (tensor @shape [\(dModel) \(dModel)] @data [\(fmt(wq))])) @shape [\(nHeads) 1 \(headDim)]) step))
      (def kn (rope (reshape (matmul h (tensor @shape [\(dModel) \(dModel)] @data [\(fmt(wk))])) @shape [\(nHeads) 1 \(headDim)]) step))
      (def vn (reshape (matmul h (tensor @shape [\(dModel) \(dModel)] @data [\(fmt(wv))])) @shape [\(nHeads) 1 \(headDim)]))

      (make-history kh @shape [\(nHeads) \(cacheLen) \(headDim)] @hop \(hop))
      (make-history vh @shape [\(nHeads) \(cacheLen) \(headDim)] @hop \(hop))
      (make-history validh @shape [1 \(cacheLen) 1] @hop \(hop))

      (def kc (write-history kh (kv-cache-update (read-history kh) kn step 1 0 @sinks \(sinks))))
      (def vc (write-history vh (kv-cache-update (read-history vh) vn step 1 0 @sinks \(sinks))))
      (def valid (write-history validh (kv-cache-update (read-history validh) (tensor @shape [1 1 1] @data [1]) step 1 0 @sinks \(sinks))))
      (def mask (* (- 1 (reshape valid @shape [1 1 \(cacheLen)])) -1000000.0))

      (def (attn-out attn-w) (sdpa q kc vc @bias mask @temp 1.2 @return-weights true))
      (def x1 (+ x (matmul (reshape attn-out @shape [1 \(dModel)]) (tensor @shape [\(dModel) \(dModel)] @data [\(fmt(wo))]))))
      (def h2 (rms-norm x1 (tensor @shape [\(dModel)] @data [\(fmt(ln2W))])))
      (def gate (silu (matmul h2 (tensor @shape [\(dModel) \(dFF)] @data [\(fmt(wGate))]))))
      (def up (matmul h2 (tensor @shape [\(dModel) \(dFF)] @data [\(fmt(wUp))])))
      (def x2 (+ x1 (matmul (* gate up) (tensor @shape [\(dFF) \(dModel)] @data [\(fmt(wDown))]))))

      (def y-hop (sum (* x2 (tensor @shape [1 \(dModel)] @data [\(fmt(outProj))]))))
      (out (latch y-hop hop-tick) 1)
      """

    let numHops = 6
    let audio = try render(source, frames: numHops * hop, blockSize: 64)

    // Exact Swift reference implementation
    func refMatmul(_ a: [Float], _ b: [Float], _ M: Int, _ K: Int, _ N: Int) -> [Float] {
      var c = [Float](repeating: 0, count: M * N)
      for m in 0..<M {
        for n in 0..<N {
          var acc: Float = 0
          for k in 0..<K { acc += a[m * K + k] * b[k * N + n] }
          c[m * N + n] = acc
        }
      }
      return c
    }
    func refRMSNorm(_ x: [Float], _ w: [Float]) -> [Float] {
      let meanSq = x.reduce(0) { $0 + $1 * $1 } / Float(x.count)
      let inv = 1.0 / sqrtf(meanSq + 1e-5)
      return zip(x, w).map { $0 * inv * $1 }
    }
    func refRoPE(_ v: [Float], pos: Float, dim: Int) -> [Float] {
      let half = dim / 2
      var out = [Float](repeating: 0, count: dim)
      for i in 0..<half {
        let angle = pos * powf(10000.0, -2.0 * Float(i) / Float(dim))
        let c = cosf(angle), s = sinf(angle)
        out[i] = v[i] * c - v[i + half] * s
        out[i + half] = v[i + half] * c + v[i] * s
      }
      return out
    }

    var kCache = [[[Float]]](
      repeating: [[Float]](repeating: [Float](repeating: 0, count: headDim), count: cacheLen),
      count: nHeads)
    var vCache = kCache
    var validCache = [Float](repeating: 0, count: cacheLen)
    let xBase: [Float] = [0.2, -0.3, 0.5, -0.1, 0.4, 0.1, -0.2, 0.3]

    for step in 0..<numHops {
      let x = xBase.map { $0 * Float(step + 1) }
      let h = refRMSNorm(x, ln1W)
      let qFlat = refMatmul(h, wq, 1, dModel, dModel)
      let kFlat = refMatmul(h, wk, 1, dModel, dModel)
      let vFlat = refMatmul(h, wv, 1, dModel, dModel)

      let slot = step < sinks ? step : sinks + ((step - sinks) % (cacheLen - sinks))
      validCache[slot] = 1.0

      var attnFlat = [Float](repeating: 0, count: dModel)
      for head in 0..<nHeads {
        let qh = refRoPE(Array(qFlat[head * headDim ..< (head + 1) * headDim]), pos: Float(step), dim: headDim)
        let kh = refRoPE(Array(kFlat[head * headDim ..< (head + 1) * headDim]), pos: Float(step), dim: headDim)
        let vh = Array(vFlat[head * headDim ..< (head + 1) * headDim])
        kCache[head][slot] = kh
        vCache[head][slot] = vh

        var scores = [Float](repeating: 0, count: cacheLen)
        let scale = 1.0 / (sqrtf(Float(headDim)) * 1.2)
        for t in 0..<cacheLen {
          var dot: Float = 0
          for d in 0..<headDim { dot += qh[d] * kCache[head][t][d] }
          scores[t] = dot * scale + (1.0 - validCache[t]) * (-1_000_000.0)
        }
        let m = scores.max()!
        let exps = scores.map { expf($0 - m) }
        let sumE = exps.reduce(0, +)
        let weights = exps.map { $0 / sumE }
        for d in 0..<headDim {
          var acc: Float = 0
          for t in 0..<cacheLen { acc += weights[t] * vCache[head][t][d] }
          attnFlat[head * headDim + d] = acc
        }
      }

      let oProj = refMatmul(attnFlat, wo, 1, dModel, dModel)
      let x1 = zip(x, oProj).map(+)
      let h2 = refRMSNorm(x1, ln2W)
      let gate = refMatmul(h2, wGate, 1, dModel, dFF).map { $0 / (1.0 + expf(-$0)) }
      let up = refMatmul(h2, wUp, 1, dModel, dFF)
      let ffn = refMatmul(zip(gate, up).map(*), wDown, 1, dFF, dModel)
      let x2 = zip(x1, ffn).map(+)
      let expected = zip(x2, outProj).reduce(0) { $0 + $1.0 * $1.1 }

      // Every frame inside this hop should hold the exact latched Transformer output!
      for offset in 0..<hop {
        let frame = step * hop + offset
        XCTAssertEqual(
          audio[frame], expected, accuracy: 1e-3,
          "hop \(step) frame \(frame): got \(audio[frame]) expected \(expected)")
      }
    }
  }
}
