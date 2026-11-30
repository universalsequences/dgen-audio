import DGen
import XCTest

@testable import DGenLazy

/// `carryRecurrentState`: forward recurrent state survives between runs so a
/// long stream trains in consecutive chunks (truncated BPTT).
final class StreamingStateTests: DGenTestCase {
  private let N = 96, B = 2

  override func setUp() {
    super.setUp()
    DGenConfig.backend = .metal
    DGenConfig.sampleRate = 48000
    DGenConfig.maxFrameCount = 512
  }
  override func tearDown() {
    LazyGraphContext.current.carryRecurrentState = false
    DGenConfig.maxFrameCount = 4096
    super.tearDown()
  }

  private func stream(_ frames: Int) -> [Float] {
    var rng = WeightInitRNG(5)
    return (0..<(frames * B)).map { _ in rng.uniform(-0.8, 0.8) }  // frame-major [frames, B]
  }

  /// Per-lane input for frames [start, start+n) of a frame-major stream.
  private func chunk(_ data: [Float], start: Int, n: Int) -> SignalTensor {
    let slice = Array(data[(start * B)..<((start + n) * B)])
    let rampHz = DGenConfig.sampleRate / (2 * Float(n))
    let ph = floor(Signal.phasor(DGenLazy.Tensor([rampHz])).sum() * (2 * Float(n)) + 0.5)
    return DGenLazy.Tensor(slice).reshape([n, B]).sampleRow(ph)
  }

  private func filterOut(_ x: SignalTensor) -> SignalTensor {
    x.biquad(cutoff: 900, resonance: 2, gain: 1, mode: 0)
  }

  func testChunkedRunMatchesOneLongRun() throws {
    let data = stream(2 * N)
    LazyGraphContext.reset()
    let m = LSTMModel(hidden: 4, layers: 1, seed: 2)
    let whole = try m(filterOut(chunk(data, start: 0, n: 2 * N))).realize(frames: 2 * N)

    LazyGraphContext.reset()
    let m2 = LSTMModel(hidden: 4, layers: 1, seed: 2)
    let g = LazyGraphContext.current
    g.carryRecurrentState = true
    g.resetRecurrentState()
    var parts: [Float] = []
    for c in 0..<2 {
      g.clearComputationGraph()
      parts += try m2(filterOut(chunk(data, start: c * N, n: N))).realize(frames: N)
    }
    let err = zip(parts, whole).map { abs($0 - $1) }.max()!
    XCTAssertLessThan(err, 1e-4, "chunked vs whole max diff \(err)")
  }

  /// Training runs (backward) must leave the same forward state behind as a
  /// plain forward run: chunk losses from carried backward() calls equal the
  /// per-chunk losses of one long forward pass.
  func testBackwardRunsCarryTheForwardState() throws {
    let data = stream(2 * N)
    LazyGraphContext.reset()
    let whole = LSTMModel(hidden: 4, layers: 1, seed: 2)
    let y = try whole(chunk(data, start: 0, n: 2 * N)).realize(frames: 2 * N)
    var expected: [Float] = [0, 0]
    for f in 0..<(2 * N) { for b in 0..<B { let d = y[f * B + b] - 0.05; expected[f / N] += d * d } }

    LazyGraphContext.reset()
    let m = LSTMModel(hidden: 4, layers: 1, seed: 2)
    let g = LazyGraphContext.current
    g.carryRecurrentState = true
    g.resetRecurrentState()
    for c in 0..<2 {
      g.clearComputationGraph()
      let d = m(chunk(data, start: c * N, n: N)) - 0.05
      let loss = try (d * d).sum().backward(frames: N).reduce(0, +)
      XCTAssertEqual(loss, expected[c], accuracy: 1e-3 * max(1, expected[c]), "chunk \(c)")
    }
  }

  func testTruncatedBPTTGradientMatchesFiniteDifference() throws {
    let data = stream(2 * N)
    LazyGraphContext.reset()
    let m = LSTMModel(hidden: 4, layers: 1, seed: 2)
    let g = LazyGraphContext.current
    g.carryRecurrentState = true
    func lossRun(_ c: Int) throws -> Float {
      g.clearComputationGraph()
      let d = m(chunk(data, start: c * N, n: N)) - 0.05
      return try (d * d).sum().backward(frames: N).reduce(0, +)
    }
    let base = m.snapshot()
    // Autograd for chunk 1 with chunk 0's state carried in.
    g.resetRecurrentState()
    _ = try lossRun(0)
    for (_, t) in m.namedParameters { t.grad = nil }
    _ = try lossRun(1)
    let name = "l0.wh"
    let ad = try XCTUnwrap(m.namedParameters.first { $0.0 == name }?.1.grad?.getData())
    // FD: chunk 0 always at base params (its state is a constant under
    // truncation), chunk 1 at perturbed params.
    for i in [0, 7, 40] {
      var vals: [Float] = []
      for eps: Float in [1e-2, -1e-2] {
        m.load(base)
        g.resetRecurrentState()
        _ = try lossRun(0)
        var p = base
        p[name]![i] += eps
        m.load(p)
        vals.append(try lossRun(1))
      }
      let fd = (vals[0] - vals[1]) / 2e-2
      XCTAssertLessThan(abs(ad[i] - fd) / max(abs(fd), abs(ad[i]), 1e-4), 0.03, "\(name)[\(i)] ad \(ad[i]) fd \(fd)")
    }
    m.load(base)
  }

  /// Streaming must also carry circular `bufferView` rings and their write
  /// cursors, so a hybrid FIR + LSTM patch produces identical output across
  /// carried chunks as in one uninterrupted run.
  func testChunkedFIRPlusLSTMMatchesOneLongRun() throws {
    let W = 16
    let data = stream(2 * N)
    var rng = WeightInitRNG(31)
    let taps = (0..<W).map { _ in rng.uniform(-0.2, 0.2) }
    func runStage(_ m: LSTMModel, _ x: SignalTensor) -> SignalTensor {
      let fir = (x.buffer(size: W)
        * SignalTensor.lift(DGenLazy.Tensor(taps).reshape([1, W]).expand([B, W]))).sum(axis: 1)
      return m(fir)
    }

    LazyGraphContext.reset()
    let m = LSTMModel(hidden: 4, layers: 1, seed: 2)
    let whole = try runStage(m, chunk(data, start: 0, n: 2 * N)).realize(frames: 2 * N)

    LazyGraphContext.reset()
    let m2 = LSTMModel(hidden: 4, layers: 1, seed: 2)
    let g = LazyGraphContext.current
    g.carryRecurrentState = true
    g.resetRecurrentState()
    var parts: [Float] = []
    for c in 0..<2 {
      g.clearComputationGraph()
      parts += try runStage(m2, chunk(data, start: c * N, n: N)).realize(frames: N)
    }
    let err = zip(parts, whole).map { abs($0 - $1) }.max()!
    XCTAssertLessThan(err, 1e-4, "chunked FIR+LSTM vs whole max diff \(err)")
  }
}
