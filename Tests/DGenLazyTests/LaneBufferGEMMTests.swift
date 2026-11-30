import DGen
import XCTest
@testable import DGenLazy

/// A per-lane FIR (`SignalTensor.buffer`) feeding an LSTM: the GEMM rewrite
/// of the LSTM's input projection leaves dead reshape nodes sharing the FIR
/// sum's lazy cell. Tensor allocation once attributed the cell to such a dead
/// node, allocated it without per-frame storage, and every frame of the
/// frame-parallel FIR kernel raced on one [lanes] slot.
final class LaneBufferGEMMTests: DGenTestCase {
  func testPerLaneFIRIntoLSTMMatchesFusedReference() throws {
    let W = 64, T = 512, B = 4
    let saved = DGenConfig.maxFrameCount
    DGenConfig.maxFrameCount = T
    defer { DGenConfig.maxFrameCount = saved }
    var rng = WeightInitRNG(9)
    let input = (0..<(T * B)).map { _ in rng.uniform(-0.5, 0.5) }
    let taps = (0..<W).map { _ in rng.uniform(-0.1, 0.1) }
    // CPU FIR, window order (taps[W-1] multiplies the newest sample).
    var laneMajor = [Float](repeating: 0, count: T * B)
    for f in 0..<T {
      for l in 0..<B {
        var e: Float = 0
        for k in 0..<W where f - k >= 0 { e += taps[W - 1 - k] * input[(f - k) * B + l] }
        laneMajor[l * T + f] = e
      }
    }
    let fused = try FusedLSTM(hidden: 4, layers: 1, batch: B, frames: T, seed: 3)
    fused.resetState()
    let reference = fused.forward(laneMajor)

    LazyGraphContext.reset()
    let row = floor(
      Signal.phasor(DGenLazy.Tensor([DGenConfig.sampleRate / (2 * Float(T))])).sum()
        * (2 * Float(T)) + 0.5)
    let x = DGenLazy.Tensor(input).reshape([T, B]).sampleRow(row)
    let fir = (x.buffer(size: W)
      * SignalTensor.lift(DGenLazy.Tensor(taps).reshape([1, W]).expand([B, W]))).sum(axis: 1)
    let y = try LSTMModel(hidden: 4, layers: 1, seed: 3)(fir).realize(frames: T)
    var worst: Float = 0
    for f in 0..<T { for l in 0..<B { worst = max(worst, abs(y[f * B + l] - reference[l * T + f])) } }
    XCTAssertLessThan(worst, 1e-5)
  }

  /// An LSTM feeding a downstream per-lane FIR (`SignalTensor.buffer`): gradients
  /// must flow through the per-lane buffer back into the LSTM weights (and into
  /// the FIR taps), matching central finite differences.
  func testLSTMIntoPerLaneFIRGradientsMatchFiniteDifferences() throws {
    let W = 6, T = 64, B = 3, H = 3
    DGenConfig.backend = .metal
    DGenConfig.sampleRate = 48000
    DGenConfig.maxFrameCount = 256
    var rng = WeightInitRNG(17)
    let input = (0..<(T * B)).map { _ in rng.uniform(-0.7, 0.7) }
    let taps0: [Float] = [0.05, -0.15, 0.25, -0.1, 0.4, 0.8]

    func buildLoss(weights: [String: [Float]], taps: [Float]) -> (LSTMModel, DGenLazy.Tensor, Signal) {
      let row = floor(
        Signal.phasor(DGenLazy.Tensor([DGenConfig.sampleRate / (2 * Float(T))])).sum()
          * (2 * Float(T)) + 0.5)
      let x = DGenLazy.Tensor(input).reshape([T, B]).sampleRow(row)
      let m = LSTMModel(hidden: H, layers: 1, seed: 5)
      m.load(weights)
      let tParam = DGenLazy.Tensor.param([1, W], data: taps)
      let h = m(x)
      let y = (h.buffer(size: W) * SignalTensor.lift(tParam.expand([B, W]))).sum(axis: 1)
      let d = y - 0.05
      return (m, tParam, (d * d).sum() / Float(T))
    }

    LazyGraphContext.reset()
    let base = LSTMModel.initialParams(hidden: H, layers: 1, seed: 5)
    let (m, tParam, loss) = buildLoss(weights: base, taps: taps0)
    _ = try loss.backward(frames: T)
    let tapsGrad = try XCTUnwrap(tParam.grad?.getData())
    var lstmGrads: [String: [Float]] = [:]
    for (n, p) in m.namedParameters { lstmGrads[n] = try XCTUnwrap(p.grad?.getData(), n) }

    func eval(_ w: [String: [Float]], _ t: [Float]) throws -> Float {
      LazyGraphContext.reset()
      return try buildLoss(weights: w, taps: t).2.realize(frames: T).reduce(0, +)
    }

    let eps: Float = 1e-2
    for i in [0, 2, W - 1] {
      var tp = taps0, tm = taps0
      tp[i] += eps; tm[i] -= eps
      let fd = (try eval(base, tp) - eval(base, tm)) / (2 * eps)
      let err = abs(tapsGrad[i] - fd) / max(abs(fd), abs(tapsGrad[i]), 1e-4)
      XCTAssertLessThan(err, 0.03, "taps[\(i)] ad \(tapsGrad[i]) fd \(fd)")
    }
    for name in ["l0.wx", "l0.wh", "l0.b", "head.w", "head.b"] {
      let g = try XCTUnwrap(lstmGrads[name], name)
      for i in Array(Set([0, g.count / 2, g.count - 1])).sorted() {
        var wp = base, wm = base
        wp[name]![i] += eps; wm[name]![i] -= eps
        let fd = (try eval(wp, taps0) - eval(wm, taps0)) / (2 * eps)
        let err = abs(g[i] - fd) / max(abs(fd), abs(g[i]), 1e-4)
        XCTAssertLessThan(err, 0.04, "\(name)[\(i)] ad \(g[i]) fd \(fd)")
      }
    }
  }
}
