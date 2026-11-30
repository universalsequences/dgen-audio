import DGen
import XCTest

@testable import DGenLazy

/// `implicitSolve`: Newton iterations without gradients plus one IFT step give
/// the exact solution value and exact implicit gradients (vs finite
/// differences), for a static implicit nonlinearity and for an implicit
/// recurrence (a circuit-style per-sample solve that depends on state).
final class ImplicitSolveTests: DGenTestCase {
  private let frames = 128

  override func setUp() {
    super.setUp()
    DGenConfig.backend = .metal
    DGenConfig.sampleRate = 48000
    DGenConfig.maxFrameCount = 512
  }
  override func tearDown() { DGenConfig.maxFrameCount = 4096; super.tearDown() }

  private func drive() -> Signal { DGenLazy.sin(Signal.phasor(Signal.constant(700)) * (2 * Float.pi)) * 0.8 }

  /// y + a·tanh(b·y) = x  (an implicit soft clipper)
  private func staticLoss(_ a: Signal, _ b: Signal) -> Signal {
    let x = drive()
    let y = implicitSolve(initial: x, iterations: 6,
      f: { y in y + a * DGenLazy.tanh(b * y) - x },
      dfdy: { y in let t = DGenLazy.tanh(b * y); return 1 + a * b * (1 - t * t) })
    return mse(y, Signal.constant(0.1))
  }

  /// y[n] − y[n−1] = k·(x[n] − tanh(d·y[n]))  (backward-Euler diode-ish RC)
  private func statefulLoss(_ k: Signal, _ d: Signal) -> Signal {
    let x = drive()
    let (prev, write) = Signal.history()
    let y = implicitSolve(initial: prev, iterations: 6,
      f: { y in y - prev - k * (x - DGenLazy.tanh(d * y)) },
      dfdy: { y in let t = DGenLazy.tanh(d * y); return 1 + k * d * (1 - t * t) })
    _ = write(y)
    return mse(y, Signal.constant(0.1))
  }

  private func check(_ build: (Signal, Signal) -> Signal, _ p0: (Float, Float)) throws {
    LazyGraphContext.reset()
    let a = Signal.param(p0.0), b = Signal.param(p0.1)
    _ = try build(a, b).backward(frames: frames)
    let ad = [a.grad?.data ?? .nan, b.grad?.data ?? .nan]
    for (i, eps) in [(0, Float(1e-3)), (1, Float(1e-3))] {
      func value(_ da: Float, _ db: Float) throws -> Float {
        LazyGraphContext.reset()
        return try build(Signal.param(p0.0 + da), Signal.param(p0.1 + db)).realize(frames: frames).reduce(0, +)
      }
      let fd = i == 0 ? (try value(eps, 0) - value(-eps, 0)) / (2 * eps)
        : (try value(0, eps) - value(0, -eps)) / (2 * eps)
      XCTAssertLessThan(abs(ad[i] - fd) / max(abs(fd), abs(ad[i]), 1e-4), 0.02, "param \(i): ad \(ad[i]) fd \(fd)")
    }
  }

  func testStaticImplicitNonlinearityGradients() throws { try check(staticLoss, (1.5, 2.0)) }
  func testImplicitRecurrenceGradients() throws { try check(statefulLoss, (0.3, 3.0)) }

  /// detach() passes the value but blocks the gradient.
  func testDetachStopsGradient() throws {
    LazyGraphContext.reset()
    let a = Signal.param(0.7), b = Signal.param(0.4)
    let x = drive()
    let loss = mse(a.detach() * x + b * x, Signal.constant(0))
    let values = try loss.backward(frames: frames)
    XCTAssertEqual(a.grad?.data ?? 0, 0, accuracy: 1e-9)
    XCTAssertGreaterThan(abs(b.grad?.data ?? 0), 1e-3)
    LazyGraphContext.reset()
    let plain = try mse(Signal.param(0.7) * drive() + Signal.param(0.4) * drive(), Signal.constant(0)).realize(frames: frames)
    XCTAssertEqual(values.reduce(0, +), plain.reduce(0, +), accuracy: 1e-4)
  }

  /// The returned value solves the equation (residual ~ 0).
  func testSolutionSatisfiesEquation() throws {
    LazyGraphContext.reset()
    let x = drive()
    let a = Signal.constant(1.5), b = Signal.constant(2)
    let y = implicitSolve(initial: x, iterations: 6,
      f: { y in y + a * DGenLazy.tanh(b * y) - x },
      dfdy: { y in let t = DGenLazy.tanh(b * y); return 1 + a * b * (1 - t * t) })
    let residual = try abs(y + a * DGenLazy.tanh(b * y) - x).realize(frames: frames)
    XCTAssertLessThan(residual.max() ?? 1, 1e-5)
  }
}
