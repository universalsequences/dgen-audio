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
}
