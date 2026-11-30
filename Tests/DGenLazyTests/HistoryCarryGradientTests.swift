import DGen
import XCTest

@testable import DGenLazy

/// BPTT through histories in the forms a patch writes them: a state read in
/// two separate expressions, and a state whose write is a statement (its value
/// reaches the loss only through the next frame). Each gradient is checked
/// against central finite differences.
///
/// Both forms used to give wrong gradients: every read of a cell wrote its own
/// carry (the last write won, dropping the other reads' share), and the zero
/// seed of a statement write was a constant, which made that write's carry read
/// frame-invariant, so it was hoisted out of the reverse-time loop (wrong-sign
/// gradients for trapezoidal capacitor companions in `(circuit ...)`).
final class HistoryCarryGradientTests: DGenTestCase {
  private let frames = 1024
  private let lanes = 4  // the per-lane levels below have one entry per lane

  override func setUp() {
    super.setUp()
    DGenConfig.maxFrameCount = frames
    LazyGraphContext.reset()
  }

  /// A per-lane input: a sine at a different level in each lane.
  private func input() -> SignalTensor {
    let s = sin(Signal.phasor(Signal.constant(220.0)) * Float(2 * Double.pi))
    return Tensor([0.2, 0.5, 1.0, 1.5]) * s
  }

  private func target() -> SignalTensor {
    let s = sin(Signal.phasor(Signal.constant(220.0)) * Float(2 * Double.pi) + 0.4)
    return Tensor([0.1, 0.2, 0.3, 0.4]) * s
  }

  /// Loss summed over frames and lanes, and the gradient w.r.t. the log-parameter.
  private func evaluate(_ logParam: Float, _ model: (Signal, SignalTensor) -> SignalTensor) throws
    -> (loss: Float, grad: Float)
  {
    LazyGraphContext.reset()
    let p = Signal.param(logParam)
    let e = model(DGenLazy.exp(p), input()) - target()
    let loss = (e * e).sum()
    let total = try loss.backward(frames: frames).reduce(0, +)
    return (total, p.grad?.data ?? .nan)
  }

  private func assertMatchesFiniteDifference(
    _ logParam: Float, file: StaticString = #filePath, line: UInt = #line,
    _ model: @escaping (Signal, SignalTensor) -> SignalTensor
  ) throws {
    let (_, grad) = try evaluate(logParam, model)
    let h: Float = 1e-2
    let fd = (try evaluate(logParam + h, model).loss - evaluate(logParam - h, model).loss) / (2 * h)
    XCTAssertEqual(grad, fd, accuracy: max(abs(fd) * 0.02, 1e-6), "backprop \(grad) vs finite difference \(fd)",
                   file: file, line: line)
  }

  /// y += a (x - y), with the previous y read twice (two read nodes of one cell).
  func testTwoReadsOfOneHistorySumTheirCarries() throws {
    try assertMatchesFiniteDifference(Foundation.log(0.05)) { a, x in
      let y = TensorHistory(shape: [self.lanes])
      let next = y.read() + (x - y.read()) * a
      y.write(next)
      return next
    }
  }

  /// A trapezoidal RC low-pass as a capacitor companion: voltage and current
  /// histories, the current written as a statement and read next frame.
  func testStatementWriteCarriesThroughCoupledHistories() throws {
    try assertMatchesFiniteDifference(2.0) { g, x in
      let v = TensorHistory(shape: [self.lanes]), i = TensorHistory(shape: [self.lanes])
      let h = v.read() * g + i.read()
      let vn = (x + h) / (g + 1)
      v.write(vn)
      i.write(vn * g - h)
      return vn
    }
  }

  /// The same companion with scalar histories (their BPTT path was not affected;
  /// this guards it).
  func testStatementWriteCarriesThroughCoupledScalarHistories() throws {
    try assertMatchesFiniteDifference(2.0) { g, x in
      let xs = x.sum()
      let (v, writeV) = Signal.history()
      let (i, writeI) = Signal.history()
      let h = v * g + i
      let vn = (xs + h) / (g + 1)
      _ = writeV(vn)
      _ = writeI(vn * g - h)
      return Tensor([Float](repeating: 1, count: self.lanes)) * vn
    }
  }
}
