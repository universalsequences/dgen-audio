#if canImport(Metal)
import DGen
import XCTest

@testable import DGenLazy

/// The fused Metal LSTM must agree with the graph-built `LSTMModel` (whose
/// BPTT is pinned to finite differences in LSTMGradientTests) on outputs and
/// on every parameter gradient, for 1- and 2-layer stacks.
final class FusedLSTMTests: DGenTestCase {
  override func setUp() {
    super.setUp()
    DGenConfig.backend = .metal
    DGenConfig.sampleRate = 48000
    DGenConfig.maxFrameCount = 512
  }
  override func tearDown() { DGenConfig.maxFrameCount = 4096; super.tearDown() }

  /// Reference: LSTMModel over a [T, B] input table, loss sum((y - 0.05)^2).
  private func reference(hidden: Int, layers: Int, x: [Float], B: Int, T: Int)
    throws -> (y: [Float], grads: [String: [Float]])
  {
    LazyGraphContext.reset()
    var tm = [Float](repeating: 0, count: T * B)  // time-major for sampleRow
    for b in 0..<B { for t in 0..<T { tm[t * B + b] = x[b * T + t] } }
    let table = DGenLazy.Tensor(tm).reshape([T, B])
    let m = LSTMModel(hidden: hidden, layers: layers, seed: 9)
    let rampHz = DGenConfig.sampleRate / (2 * Float(T))
    let ph = floor(Signal.phasor(DGenLazy.Tensor([rampHz])).sum() * (2 * Float(T)) + 0.5)
    let yt = m(table.sampleRow(ph))
    let d = yt - 0.05
    _ = try (d * d).sum().backward(frames: T)
    var grads: [String: [Float]] = [:]
    for (n, t) in m.namedParameters { grads[n] = t.grad?.getData() ?? [] }
    // Forward values: rebuild and realize the per-lane outputs.
    LazyGraphContext.reset()
    let table2 = DGenLazy.Tensor(tm).reshape([T, B])
    let m2 = LSTMModel(hidden: hidden, layers: layers, seed: 9)
    let ph2 = floor(Signal.phasor(DGenLazy.Tensor([rampHz])).sum() * (2 * Float(T)) + 0.5)
    let yt2 = m2(table2.sampleRow(ph2))
    var y = [Float](repeating: 0, count: B * T)
    for b in 0..<B {
      let lane = try yt2.shrink([(b, b + 1)]).sum().realize(frames: T)
      LazyGraphContext.current.clearComputationGraph()
      for t in 0..<T { y[b * T + t] = lane[t] }
      if b + 1 < B { break }  // lane 0 only after the first realize (graph cleared)
    }
    return (y, grads)
  }

  private func check(hidden: Int, layers: Int, batch B: Int = 3) throws {
    let T = 128
    var rng = WeightInitRNG(42)
    let x = (0..<(B * T)).map { _ in rng.uniform(-0.9, 0.9) }
    let ref = try reference(hidden: hidden, layers: layers, x: x, B: B, T: T)

    let f = try FusedLSTM(hidden: hidden, layers: layers, batch: B, frames: T, seed: 9)
    f.resetState()
    let y = f.forward(x)
    // Lane 0 forward check.
    var maxErr: Float = 0
    for t in 0..<T { maxErr = max(maxErr, abs(y[t] - ref.y[t])) }
    XCTAssertLessThan(maxErr, 1e-4, "forward mismatch \(maxErr)")
    let g = f.backward(y.map { 2 * ($0 - 0.05) })
    for (name, rg) in ref.grads.sorted(by: { $0.key < $1.key }) {
      let fg = try XCTUnwrap(g[name], name)
      XCTAssertEqual(fg.count, rg.count, name)
      let scale = max(rg.map { abs($0) }.max() ?? 0, 1e-6)
      let err = zip(fg, rg).map { abs($0 - $1) }.max()! / scale
      XCTAssertLessThan(err, 1e-3, "\(layers)L grad \(name): rel err \(err)")
    }
  }

  func testSingleLayerMatchesGraphLSTM() throws { try check(hidden: 5, layers: 1) }
  func testTwoLayerMatchesGraphLSTM() throws { try check(hidden: 4, layers: 2) }
  /// 8-aligned hidden and batch: the weight-gradient matmuls become real GEMMs
  /// (cross-frame accumulate fusion) instead of per-frame materialized products.
  func testAlignedSizesMatchGraphLSTM() throws { try check(hidden: 8, layers: 1, batch: 8) }
}
#endif
