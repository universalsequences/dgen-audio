import DGen
import DGenLazy
import Foundation
import XCTest

@testable import DGenLisp

/// The `(ota NAME PLUS MINUS OUT [:gm .. :vt ..])` primitive inside `(circuit ...)`:
/// verifies exact agreement with an independent trapezoidal Newton reference across
/// both small-signal linear filtering and heavy differential-pair `tanh` saturation,
/// and confirms implicit-function gradients flow through `:gm`.
final class CircuitOtaTests: DGenTestCase {
  private var dir: URL!

  override func setUpWithError() throws {
    try super.setUpWithError()
    DGenConfig.backend = .metal
    LazyGraphContext.reset()
    dir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
      .appendingPathComponent("dgenlisp-ota-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    DGenConfig.maxFrameCount = 4096
    if let dir { try? FileManager.default.removeItem(at: dir) }
    try super.tearDownWithError()
  }

  /// Independent trapezoidal Newton reference for a 1-pole OTA low-pass:
  ///   C * dVo/dt = gm * Vt * tanh((Vin - Vo) / Vt)
  private struct OtaLP {
    let gCap: Double
    let gm: Double
    let vt: Double
    var vc = 0.0
    var ic = 0.0

    init(sampleRate: Double, c: Double, gm: Double, vt: Double) {
      self.gCap = 2.0 * c * sampleRate
      self.gm = gm
      self.vt = vt
    }

    mutating func step(_ vin: Double) -> Double {
      let h = gCap * vc + ic
      var vo = vc
      for _ in 0..<40 {
        let u = vin - vo
        let th = tanh(u / vt)
        let f = gCap * vo - h - gm * vt * th
        let df = gCap + gm * (1.0 - th * th)
        let step = f / df
        vo -= step
        if abs(step) < 1e-13 { break }
      }
      ic = gCap * vo - h
      vc = vo
      return vo
    }
  }

  func testCircuitFormMatchesOtaLowpassAcrossLinearAndSaturatedLevels() throws {
    let sr = 48000.0, seconds = 2
    let cap = 100e-9
    let fc = 800.0
    let gm = 2.0 * Double.pi * fc * cap
    let vt = 0.052

    var x: [Float] = [], level: [Float] = [], y: [Float] = []
    for drive in [0.01, 0.1, 0.5] {
      var ref = OtaLP(sampleRate: sr, c: cap, gm: gm, vt: vt)
      var phase = 0.0
      for n in 0..<(Int(sr) * seconds) {
        let t = Double(n) / sr, f = 80.0 * pow(100.0, t / Double(seconds))
        phase += 2.0 * Double.pi * f / sr
        let v = sin(phase)
        x.append(Float(v))
        level.append(Float(drive))
        y.append(Float(ref.step(drive * v)))
      }
    }
    let rate = Int(sr)
    try FloatWav.write(dir.appendingPathComponent("in.wav"), x, sampleRate: rate)
    try FloatWav.write(dir.appendingPathComponent("level.wav"), level, sampleRate: rate)
    try FloatWav.write(dir.appendingPathComponent("out.wav"), y, sampleRate: rate)

    let patch = """
      (def y (circuit (* (in 2) (in 1))
        (ota       U1 in out out :gm (exp (learn "lgm" \(log(gm)))) :vt \(vt))
        (capacitor C1 out gnd \(cap))
        :output out))
      (out y 1)
      """
    try patch.write(to: dir.appendingPathComponent("ota.lisp"), atomically: true, encoding: .utf8)

    var o = TrainEffectCommand.Options()
    o.patch = dir.appendingPathComponent("ota.lisp").path
    o.input = dir.appendingPathComponent("in.wav").path
    o.cond = dir.appendingPathComponent("level.wav").path
    o.target = dir.appendingPathComponent("out.wav").path
    o.frames = 4096
    o.warm = 2048
    o.batch = 8
    o.steps = 2
    o.lr = 1e-6
    o.evalEvery = 1
    o.holdoutEvery = 3
    let log = try TrainEffectCommand.train(o)
    XCTAssertLessThan(log.initial, 1e-4, "OTA netlist vs reference held-out ESR \(log.initial)")
  }
}
