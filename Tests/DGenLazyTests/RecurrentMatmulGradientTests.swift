import DGen
import XCTest

@testable import DGenLazy

/// BPTT through tensor recurrences whose step mixes elements (matmul), the
/// pattern of every audio-rate RNN: h[t] = f(x[t] + h[t-1] @ W).
///
/// Regression for the recurrence-closure bug: the matmul adjoint's per-frame
/// `sumAxis` was treated as a closure boundary, splitting the reverse loop
/// across forward-ordered kernels and silently truncating BPTT.
final class RecurrentMatmulGradientTests: DGenTestCase {
  private let frames = 64, B = 2, H = 3

  override func setUp() {
    super.setUp()
    DGenConfig.backend = .metal
    DGenConfig.sampleRate = 48000
    DGenConfig.maxFrameCount = 512
  }
  override func tearDown() {
    DGenConfig.maxFrameCount = 4096
    DGenConfig.kernelOutputPath = nil
    super.tearDown()
  }

  private func drive() -> SignalTensor {
    let s = DGenLazy.sin(
      SignalTensor.statefulPhasor(DGenLazy.Tensor([700.0, 1900.0]) * Signal.constant(1.0)) * (2.0 * Float.pi))
    return s * SignalTensor.lift(DGenLazy.Tensor([0.9, 0.4]))
  }

  /// Max relative error between autograd and central finite differences over
  /// every parameter entry.
  private func maxRelError(
    shape: Shape, initial v0: [Float], _ build: @escaping (DGenLazy.Tensor) -> SignalTensor
  ) throws -> Float {
    func loss(_ v: [Float]) -> Signal {
      let d = build(DGenLazy.Tensor.param(shape, data: v)) - 0.05
      return (d * d).sum() / Float(frames)
    }
    LazyGraphContext.reset()
    let p = DGenLazy.Tensor.param(shape, data: v0)
    let d = build(p) - 0.05
    _ = try ((d * d).sum() / Float(frames)).backward(frames: frames)
    let g = try XCTUnwrap(p.grad?.getData())
    var worst: Float = 0
    for i in 0..<v0.count {
      var a = v0, b = v0
      a[i] += 1e-2
      b[i] -= 1e-2
      LazyGraphContext.reset()
      let la = try loss(a).realize(frames: frames).reduce(0, +)
      LazyGraphContext.reset()
      let lb = try loss(b).realize(frames: frames).reduce(0, +)
      let fd = (la - lb) / 2e-2
      worst = max(worst, abs(g[i] - fd) / max(abs(fd), abs(g[i]), 1e-3))
    }
    return worst
  }

  private var w0: [Float] { (0..<(H * H)).map { Float($0 % 5) * 0.15 - 0.3 } }

  func testLinearMatmulRecurrence() throws {
    let err = try maxRelError(shape: [H, H], initial: w0) { w in
      let hs = TensorHistory(shape: [self.B, self.H], requiresGrad: true)
      let x = self.drive().reshape([self.B, 1]).expand([self.B, self.H])
      return hs.write(x + (try! hs.read().matmul(w)))
    }
    XCTAssertLessThan(err, 0.01)
  }

  func testTanhMatmulRecurrence() throws {
    let err = try maxRelError(shape: [H, H], initial: w0) { w in
      let hs = TensorHistory(shape: [self.B, self.H], requiresGrad: true)
      let x = self.drive().reshape([self.B, 1]).expand([self.B, self.H])
      return hs.write(DGenLazy.tanh(x + (try! hs.read().matmul(w))))
    }
    XCTAssertLessThan(err, 0.01)
  }

  func testCoupledElementwiseHistories() throws {
    let err = try maxRelError(shape: [1, H], initial: [0.5, -0.3, 0.7]) { w in
      let cs = TensorHistory(shape: [self.B, self.H], requiresGrad: true)
      let hs = TensorHistory(shape: [self.B, self.H], requiresGrad: true)
      let x = self.drive().reshape([self.B, 1]).expand([self.B, self.H])
      let c = cs.write(cs.read() * 0.5 + x * SignalTensor.lift(w.expand([self.B, self.H])) + hs.read() * 0.3)
      return hs.write(DGenLazy.tanh(c))
    }
    XCTAssertLessThan(err, 0.01)
  }

  /// A [1] parameter broadcast to [B] lanes: the broadcast adjoint fully
  /// reduces a rank-1 gradient, which used to reshape a scalar (wrong grads)
  /// or emit a rank-0 sumAxis (compile failure). Explicit expand and implicit
  /// broadcasting both covered.
  func testRankOneImplicitBroadcastRecurrence() throws {
    let err = try maxRelError(shape: [1], initial: [0.6]) { w in
      let hs = TensorHistory(shape: [self.B], requiresGrad: true)
      let r = hs.write(DGenLazy.tanh(self.drive() + hs.read() * SignalTensor.lift(w)))
      return r.reshape([self.B, 1])
    }
    XCTAssertLessThan(err, 0.01)
  }

  func testRankOneBroadcastRecurrence() throws {
    let err = try maxRelError(shape: [1], initial: [0.6]) { w in
      let hs = TensorHistory(shape: [self.B], requiresGrad: true)
      let r = hs.write(DGenLazy.tanh(self.drive() + hs.read() * SignalTensor.lift(w.expand([self.B]))))
      return r.reshape([self.B, 1])
    }
    XCTAssertLessThan(err, 0.01)
  }

  /// The same graph must compile to byte-identical kernels on every build:
  /// training loops rebuild the graph each step and rely on the compile and
  /// runtime caches, which key on kernel source. Dictionary-order iteration in
  /// gradient construction / BPTT emission / buffer reuse used to permute cell
  /// ids and memory offsets, so every step recompiled.
  func testRecurrentTrainingGraphCompilesDeterministically() throws {
    let dir = FileManager.default.temporaryDirectory
    var sources: [String] = []
    for run in 0..<3 {
      LazyGraphContext.reset()
      let path = dir.appendingPathComponent("dgen-determinism-\(ProcessInfo.processInfo.processIdentifier)-\(run).metal").path
      DGenConfig.kernelOutputPath = path
      let m = LSTMModel(hidden: 4, layers: 1, seed: 3)
      let d = m(drive()) - 0.05
      _ = try (d * d).sum().backward(frames: frames)
      DGenConfig.kernelOutputPath = nil
      sources.append(try String(contentsOfFile: path, encoding: .utf8))
      try? FileManager.default.removeItem(atPath: path)
    }
    XCTAssertEqual(sources[0], sources[1])
    XCTAssertEqual(sources[1], sources[2])
  }
}
