import DGen
import XCTest

@testable import DGenLazy

/// A population of parameter sets trained as lanes of one graph: a parameter
/// of shape [S] broadcast to S blocks of B lanes ([S] -> [S, 1] -> [S, B] ->
/// [S * B]). Each element's gradient must be the gradient of its own block's
/// loss, checked against central finite differences through a recurrence (a
/// trapezoidal RC companion, as in a `(circuit ...)` capacitor).
final class PopulationParamGradientTests: DGenTestCase {
  private let frames = 1024
  private let starts = 2
  private let lanesPerStart = 2

  override func setUp() {
    super.setUp()
    DGenConfig.maxFrameCount = frames
    LazyGraphContext.reset()
  }

  private func evaluate(_ logParams: [Float]) throws -> (loss: Float, grads: [Float]) {
    LazyGraphContext.reset()
    let s = starts, b = lanesPerStart
    let p = Tensor.param([s], data: logParams)
    let g = DGenLazy.exp(p).reshape([s, 1]).expand([s, b]).reshape([s * b])
    let phase = Signal.phasor(Signal.constant(220.0)) * Float(2 * Double.pi)
    let x = Tensor([0.2, 1.0, 0.5, 1.5]) * sin(phase)
    let target = Tensor([0.1, 0.3, 0.2, 0.4]) * sin(phase + 0.4)
    let v = TensorHistory(shape: [s * b]), i = TensorHistory(shape: [s * b])
    let h = v.read() * g + i.read()
    let vn = (x + h) * (Float(1) / (g + Float(1)))
    v.write(vn)
    i.write(vn * g - h)
    let e = vn - target
    let total = try (e * e).sum().backward(frames: frames).reduce(0, +)
    return (total, p.grad?.getData() ?? [])
  }

  func testEachElementGetsItsOwnBlocksGradient() throws {
    let at: [Float] = [2.0, 0.5]
    let (_, grads) = try evaluate(at)
    XCTAssertEqual(grads.count, starts)
    let h: Float = 1e-2
    for k in 0..<starts {
      var up = at, down = at
      up[k] += h
      down[k] -= h
      let fd = (try evaluate(up).loss - evaluate(down).loss) / (2 * h)
      XCTAssertGreaterThan(abs(fd), 1e-2, "start \(k): the loss must depend on its own element")
      XCTAssertEqual(grads[k], fd, accuracy: max(abs(fd) * 0.02, 1e-6),
                     "start \(k): backprop \(grads[k]) vs finite difference \(fd)")
    }
  }
}
