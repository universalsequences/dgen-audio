import DGen
import XCTest

@testable import DGenLazy

/// Cooperative-threadgroup emission must not change any gradient: a shared
/// scalar filter parameter broadcast across lanes (whose gradient is a
/// cross-lane sum) feeding an LSTM recurrence is compiled with cooperative
/// mode on and off, and both must match central finite differences.
final class CooperativeParityTests: DGenTestCase {
  private let frames = 128, B = 4

  override func setUp() {
    super.setUp()
    DGenConfig.backend = .metal
    DGenConfig.sampleRate = 48000
    DGenConfig.maxFrameCount = 512
  }
  override func tearDown() {
    DGenCooperativeConfig.enabled = true
    DGenConfig.maxFrameCount = 4096
    super.tearDown()
  }

  private func loss(cutoff: Signal, gain: Signal) -> Signal {
    let freqs = DGenLazy.Tensor([300.0, 700.0, 1500.0, 2900.0])
    let x = DGenLazy.sin(SignalTensor.statefulPhasor(freqs * Signal.constant(1.0)) * (2.0 * Float.pi)) * 0.8
    let f = x.biquad(cutoff: cutoff, resonance: Signal.constant(0.9), gain: Signal.constant(1), mode: Signal.constant(0))
    let m = LSTMModel(hidden: 4, layers: 1, seed: 7)
    let d = m(f * gain) - 0.03
    return (d * d).sum() / Float(frames)
  }

  private func grads() throws -> (Float, Float) {
    LazyGraphContext.reset()
    let c = Signal.param(900), g = Signal.param(1.3)
    _ = try loss(cutoff: c, gain: g).backward(frames: frames)
    return (c.grad?.data ?? .nan, g.grad?.data ?? .nan)
  }

  private func fd(_ which: Int) throws -> Float {
    func value(_ c: Float, _ g: Float) throws -> Float {
      LazyGraphContext.reset()
      return try loss(cutoff: Signal.param(c), gain: Signal.param(g)).realize(frames: frames).reduce(0, +)
    }
    let (ec, eg): (Float, Float) = which == 0 ? (2, 0) : (0, 0.005)
    return (try value(900 + ec, 1.3 + eg) - value(900 - ec, 1.3 - eg)) / (2 * (which == 0 ? ec : eg))
  }

  func testSharedScalarParamGradientsMatchWithAndWithoutCooperative() throws {
    let coop = try grads()
    DGenCooperativeConfig.enabled = false
    let serial = try grads()
    DGenCooperativeConfig.enabled = true
    let fdC = try fd(0), fdG = try fd(1)
    func rel(_ a: Float, _ b: Float) -> Float { abs(a - b) / max(abs(a), abs(b), 1e-6) }
    XCTAssertLessThan(rel(coop.0, serial.0), 1e-3, "cutoff coop \(coop.0) serial \(serial.0)")
    XCTAssertLessThan(rel(coop.1, serial.1), 1e-3, "gain coop \(coop.1) serial \(serial.1)")
    XCTAssertLessThan(rel(coop.0, fdC), 0.03, "cutoff coop \(coop.0) fd \(fdC)")
    XCTAssertLessThan(rel(coop.1, fdG), 0.03, "gain coop \(coop.1) fd \(fdG)")
  }
}
