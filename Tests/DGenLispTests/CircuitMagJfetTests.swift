import DGen
import DGenLazy
import Foundation
import XCTest

@testable import DGenLisp

/// Verifies the `(inductor ...)`, `(transformer ...)`, and `(jfet ...)` circuit primitives
/// against independent Swift physics references (linear RL/RLC, frequency-dependent saturating
/// iron-core transformer with turns ratio, and symmetric Shichman-Hodges 1176 shunt-FET
/// attenuator) across both linear and heavily nonlinear operating regions.
final class CircuitMagJfetTests: DGenTestCase {
  private var dir: URL!

  override func setUpWithError() throws {
    try super.setUpWithError()
    DGenConfig.backend = .metal
    LazyGraphContext.reset()
    dir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
      .appendingPathComponent("dgenlisp-mag-jfet-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    DGenConfig.maxFrameCount = 4096
    if let dir { try? FileManager.default.removeItem(at: dir) }
    try super.tearDownWithError()
  }

  private func evalAgainstReference(
    patch: String,
    name: String,
    x: [Float],
    cond: [Float],
    target: [Float],
    sampleRate: Int = 48000,
    maxEsr: Float
  ) throws {
    let sub = dir.appendingPathComponent(name, isDirectory: true)
    try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: true)
    try FloatWav.write(sub.appendingPathComponent("in.wav"), x, sampleRate: sampleRate)
    try FloatWav.write(sub.appendingPathComponent("cond.wav"), cond, sampleRate: sampleRate)
    try FloatWav.write(sub.appendingPathComponent("out.wav"), target, sampleRate: sampleRate)
    let pURL = sub.appendingPathComponent("c.lisp")
    try patch.write(to: pURL, atomically: true, encoding: .utf8)

    var o = TrainEffectCommand.Options()
    o.patch = pURL.path
    o.input = sub.appendingPathComponent("in.wav").path
    o.cond = sub.appendingPathComponent("cond.wav").path
    o.target = sub.appendingPathComponent("out.wav").path
    o.frames = 4096
    o.warm = 2048
    o.batch = 8
    o.steps = 1
    o.lr = 1e-9
    o.evalEvery = 1
    o.holdoutEvery = 3
    let log = try TrainEffectCommand.train(o)
    XCTAssertLessThan(log.initial, maxEsr, "\(name) netlist vs reference held-out ESR \(log.initial)")
  }

  /// Independent trapezoidal reference for a series-R + shunt-L high-pass filter.
  func testLinearInductorMatchesTrapezoidalReference() throws {
    let sr = 48000.0, T = 1.0 / sr, R = 1000.0, L = 0.1
    let gL = T / (2.0 * L)
    let gR = 1.0 / R
    var iPrev = 0.0, vPrev = 0.0
    var x: [Float] = [], cond: [Float] = [], y: [Float] = []
    var phase = 0.0
    let nTotal = Int(sr) * 4
    for n in 0..<nTotal {
      let t = Double(n) / sr, f = 60.0 * pow(150.0, t / 4.0)
      phase += 2.0 * Double.pi * f / sr
      let vin = sin(phase)
      let h = iPrev + gL * vPrev
      // (v - vin) * gR + gL * v + h = 0 -> v = (gR * vin - h) / (gR + gL)
      let v = (gR * vin - h) / (gR + gL)
      iPrev = gL * v + h
      vPrev = v
      x.append(Float(vin))
      cond.append(1.0)
      y.append(Float(v))
    }
    let patch = """
      (def y (circuit (in 1)
        (resistor R1 in out \(R))
        (inductor L1 out gnd (exp (learn "lL" \(log(L)))))
        :output out))
      (out y 1)
      """
    try evalAgainstReference(patch: patch, name: "inductor", x: x, cond: cond, target: y, maxEsr: 1e-4)
  }

  /// Independent trapezoidal Newton reference for a saturating step-up audio transformer:
  /// source Rs -> primary (P1, gnd), coupled with ratio=2, rw=50, rc=10k, L=0.5 H, Isat=10 mA -> RL=10k.
  /// Driven with 50 Hz (heavy iron flux saturation!) + 1 kHz (clean!).
  func testSaturatingTransformerMatchesReferenceAndSaturatesBass() throws {
    let sr = 48000.0, T = 1.0 / sr
    let rs = 600.0, rl = 10000.0, l = 0.5, ratio = 2.0, isat = 0.0015, rw = 50.0, rc = 10000.0
    let phiSat = l * isat
    // Equivalent linear conductance seen across primary: gP = 1/rs + 1/rc + ratio^2 / (rl + rw)
    let gSecRef = (ratio * ratio) / (rl + rw)
    let gP = 1.0 / rs + 1.0 / rc + gSecRef
    let secGain = ratio * rl / (rl + rw)

    var phiPrev = 0.0, vpPrev = 0.0
    var x: [Float] = [], cond: [Float] = [], y: [Float] = []
    var maxSat50 = 0.0, maxLin1k = 0.0
    for block in 0..<4 {
      let freq = (block % 2 == 0) ? 50.0 : 1000.0
      let amp = (block < 2) ? 0.5 : 4.0
      for n in 0..<Int(sr) {
        let vin = amp * sin(2.0 * Double.pi * freq * Double(n) / sr)
        let phiBase = phiPrev + 0.5 * T * vpPrev
        var vp = vpPrev
        for _ in 0..<40 {
          let z = (phiBase + 0.5 * T * vp) / phiSat
          let sh = sinh(z), ch = cosh(z)
          let f = gP * vp - vin / rs + isat * sh
          let df = gP + (0.5 * T / l) * ch
          let step = f / df
          vp -= step
          if abs(step) < 1e-13 { break }
        }
        phiPrev = phiBase + 0.5 * T * vp
        vpPrev = vp
        let vs = secGain * vp
        if block == 2 && n > Int(sr) / 2 { maxSat50 = max(maxSat50, abs(phiPrev / phiSat)) }
        if block == 3 && n > Int(sr) / 2 { maxLin1k = max(maxLin1k, abs(phiPrev / phiSat)) }
        x.append(Float(vin))
        cond.append(1.0)
        y.append(Float(vs))
      }
    }
    // Verify our test genuinely exercises low-frequency flux saturation (|phi/phiSat| > 2 at 50 Hz, < 0.8 at 1 kHz)
    XCTAssertGreaterThan(maxSat50, 2.0, "expected strong 50 Hz iron flux saturation")
    XCTAssertLessThan(maxLin1k, 0.8, "expected much cleaner 1 kHz flux")

    let patch = """
      (def y (circuit (in 1)
        (resistor    Rs in p1 \(rs))
        (transformer T1 p1 gnd s1 gnd :l (exp (learn "lL" \(log(l)))) :ratio \(ratio) :isat \(isat) :rw \(rw) :rc \(rc) :hys 0.0)
        (resistor    RL s1 gnd \(rl))
        :output s1))
      (out y 1)
      """
    try evalAgainstReference(patch: patch, name: "transformer", x: x, cond: cond, target: y, maxEsr: 5e-4)
  }

  /// Independent Newton reference for an 1176-style shunt JFET variable attenuator:
  /// R_in = 10 kOhm from in -> drain, JFET (gate biased at -1.0 V, drain -> source=gnd),
  /// exercising both positive and negative Vds ohmic conduction + quadratic FET distortion!
  func testShuntJfetAttenuatorMatchesShichmanHodgesReference() throws {
    let sr = 48000.0
    let rin = 10000.0, vg = -1.0, beta = 1.5e-3, vp = 2.0, lam = 0.01, isat = 1e-13, nvt = 0.02585
    let ks = 20.0 / vp
    func sp(_ z: Double) -> Double { max(z, 0) + log(1 + exp(-abs(z))) }
    func sig(_ z: Double) -> Double { 0.5 * (1 + tanh(0.5 * z)) }

    var x: [Float] = [], cond: [Float] = [], y: [Float] = []
    var vd = 0.0
    for block in 0..<4 {
      let amp = (block < 2) ? 0.1 : 1.5
      for n in 0..<Int(sr) {
        let vin = amp * sin(2.0 * Double.pi * 220.0 * Double(n) / sr)
        for _ in 0..<50 {
          let vgs = vg, vgd = vg - vd
          let za = ks * (vgs + vp), zb = ks * (vgd + vp)
          let a = sp(za) / ks, b = sp(zb) / ks
          let r = sqrt(vd * vd + 1e-6), m = 1.0 + lam * r
          let cBase = beta * (a * a - b * b)
          let ids = cBase * m
          let dIds_dVd = 2.0 * beta * b * sig(zb) * m + cBase * lam * (vd / r)
          let igd = isat * (exp(min(vgd / nvt, 30.0)) - 1.0)
          let dIgd_dVd = -(isat / nvt) * exp(min(vgd / nvt, 30.0))
          // KCL at drain: (vd - vin)/rin + ids - igd = 0
          let f = (vd - vin) / rin + ids - igd
          let df = 1.0 / rin + dIds_dVd - dIgd_dVd
          let step = f / df
          vd -= step
          if abs(step) < 1e-13 { break }
        }
        x.append(Float(vin))
        cond.append(1.0)
        y.append(Float(vd))
      }
    }
    let patch = """
      (def y (circuit (in 1)
        (supply   vgate \(vg))
        (resistor Rin in d \(rin))
        (jfet     J1  vgate d gnd :beta (exp (learn "lbeta" \(log(beta)))) :vp \(vp) :lambda \(lam) :is \(isat) :nvt \(nvt))
        :output d))
      (out y 1)
      """
    try evalAgainstReference(patch: patch, name: "jfet", x: x, cond: cond, target: y, maxEsr: 2e-4)
  }
}
