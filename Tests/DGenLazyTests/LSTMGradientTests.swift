import DGen
import XCTest

@testable import DGenLazy

/// BPTT through the NAM-style `LSTMModel`: autograd must match central finite
/// differences for every weight group (input, recurrent, bias, head), across
/// one and two stacked layers, and Adam must pull a student toward a teacher.
final class LSTMGradientTests: DGenTestCase {
  private let frames = 96
  private let lanes = 2
  private let hidden = 3

  override func setUp() {
    super.setUp()
    DGenConfig.backend = .metal
    DGenConfig.sampleRate = 48000
    DGenConfig.maxFrameCount = 512
    LazyGraphContext.reset()
  }

  override func tearDown() {
    DGenConfig.maxFrameCount = 4096
    super.tearDown()
  }

  private func drive() -> SignalTensor {
    // Two lanes of different-frequency, different-level sines (rich enough to
    // exercise the gates' nonlinear range).
    let freqs = Tensor([700.0, 1900.0])
    let s = DGenLazy.sin(SignalTensor.statefulPhasor(freqs * Signal.constant(1.0)) * (2.0 * Float.pi))
    return s * SignalTensor.lift(Tensor([0.9, 0.4]))
  }

  private func loss(_ m: LSTMModel) -> Signal {
    let d = m(drive()) - 0.05
    return (d * d).sum() / Float(frames)
  }

  private func evalLoss(layers: Int, values: [String: [Float]]) throws -> Float {
    LazyGraphContext.reset()
    let m = LSTMModel(hidden: hidden, layers: layers, seed: 3)
    m.load(values)
    return try loss(m).realize(frames: frames).reduce(0, +)
  }

  private func checkGradients(layers: Int) throws {
    LazyGraphContext.reset()
    let m = LSTMModel(hidden: hidden, layers: layers, seed: 3)
    let base = m.snapshot()
    _ = try loss(m).backward(frames: frames)
    var grads: [String: [Float]] = [:]
    for (n, t) in m.namedParameters { grads[n] = try XCTUnwrap(t.grad?.getData(), "no grad for \(n)") }

    var checked = 0
    for (name, g) in grads.sorted(by: { $0.key < $1.key }) {
      // A few indices per group, including a forget-gate bias entry.
      let idxs = Array(Set([0, g.count / 2, g.count - 1, min(hidden, g.count - 1)])).sorted()
      for i in idxs {
        let eps: Float = 1e-2
        var plus = base, minus = base
        plus[name]![i] += eps
        minus[name]![i] -= eps
        let fd = (try evalLoss(layers: layers, values: plus) - evalLoss(layers: layers, values: minus)) / (2 * eps)
        let err = abs(g[i] - fd) / max(abs(fd), abs(g[i]), 1e-4)
        XCTAssertLessThan(err, 0.05, "\(layers)L \(name)[\(i)]: autograd \(g[i]) fd \(fd)")
        checked += 1
      }
    }
    XCTAssertGreaterThan(checked, 10)
  }

  func testSingleLayerGradientsMatchFiniteDifferences() throws { try checkGradients(layers: 1) }

  func testTwoLayerGradientsMatchFiniteDifferences() throws { try checkGradients(layers: 2) }

  func testStudentLearnsTeacher() throws {
    LazyGraphContext.reset()
    let teacher = LSTMModel(hidden: hidden, layers: 1, seed: 11)
    let student = LSTMModel(hidden: hidden, layers: 1, seed: 5)
    // Teacher weights are constants for the student's graph.
    let teacherValues = teacher.snapshot()
    let opt = Adam(params: student.parameters, lr: 0.02)
    var first: Float = 0, last: Float = 0
    for step in 0..<150 {
      LazyGraphContext.current.clearComputationGraph()
      let t = LSTMModel(hidden: hidden, layers: 1, seed: 11)
      t.load(teacherValues)
      let x = drive()
      let d = student(x) - t(x)
      let l = try ((d * d).sum() / Float(frames)).backward(frames: frames).reduce(0, +)
      if step == 0 { first = l }
      last = l
      opt.step()
      opt.zeroGrad()
    }
    print("LSTM student loss \(first) -> \(last)")
    XCTAssertLessThan(last, first * 0.1)
  }
}
