import DGen
import DGenLazy
import Foundation
import XCTest

@testable import DGenLisp

/// The `(circuit ...)` form with an op-amp macromodel and a diode pair: a
/// slew-limited op-amp gain stage into a hard diode clipper, tone filter and
/// output coupling. The netlist must match an independent Swift port of the
/// reference engine on loud, fast material (slew limiting, rail clipping,
/// sharp polarity flips at the diodes), where Newton convergence is hardest.
final class CircuitOpampTests: DGenTestCase {
  private var dir: URL!

  override func setUpWithError() throws {
    try super.setUpWithError()
    DGenConfig.backend = .metal
    LazyGraphContext.reset()
    dir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
      .appendingPathComponent("dgenlisp-opamp-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    DGenConfig.maxFrameCount = 4096
    if let dir { try? FileManager.default.removeItem(at: dir) }
    try super.tearDownWithError()
  }

  private enum C {
    static let Cin = 22e-9, Rb = 1e6, Rf = 10e3, Cf = 100e-12, R1 = 517.0, C1 = 2.2e-6
    static let R2 = 560.0, C2 = 4.7e-6, SR = 0.3e6, GBW = 1e6, Vmax = 3.5
    static let Cc = 4.7e-6, Rs = 1e3, Is = 2.52e-9, nVt = 1.752 * 25.85e-3
    static let Rt = 1.5e3, Ct = 3.3e-9, Co = 1e-6, Ro = 100e3
  }

  /// Swift port of the reference discrete stage (Cf backward Euler, the rest
  /// trapezoidal; scalar Newton on the op-amp output, then the diode node).
  private struct Stage {
    let T: Double
    var vcin = 0.0, iin = 0.0, vo = 0.0, dvo = 0.0, vf = 0.0
    var vc1 = 0.0, i1 = 0.0, vc2 = 0.0, i2 = 0.0, vcc = 0.0, ic = 0.0, vct = 0.0, it = 0.0
    var vco = 0.0, io = 0.0, vd = 0.0
    init(sampleRate: Double) { T = 1 / sampleRate }

    mutating func step(_ e: Double) -> Double {
      let period = T
      func g(_ cap: Double) -> Double { 2 * cap / period }
      let gin = g(C.Cin), g1 = g(C.C1), g2 = g(C.C2), gc = g(C.Cc), gt = g(C.Ct), go = g(C.Co), gf = C.Cf / T
      let kin = C.Rb / (C.Rb + 1 / gin), y1 = 1 / (C.R1 + 1 / g1), y2 = 1 / (C.R2 + 1 / g2)
      let d = 1 / C.Rf + gf + y1 + y2, alpha = (1 / C.Rf + gf) / d
      let rs = C.Rs + 1 / gc, yt = 1 / (C.Rt + 1 / gt), ko = C.Ro / (C.Ro + 1 / go)
      let vl = C.SR / (2 * Double.pi * C.GBW)
      let hin = vcin + iin / gin
      let vp = (e - hin) * kin
      let iinN = vp / C.Rb
      vcin = hin + iinN / gin; iin = iinN
      let h1 = vc1 + i1 / g1, h2 = vc2 + i2 / g2
      let beta = (y1 * h1 + y2 * h2 - gf * vf) / d
      let half = 0.5 * T, base = vo + half * dvo, k = half * C.SR, fb = alpha / vl
      var v = vo + 2 * half * dvo, th = 0.0
      for _ in 0..<30 {
        th = tanh((vp - beta) / vl - fb * v)
        let dth = (1 - th * th) * fb
        v -= (v - base - k * th) / (1 + k * dth)
      }
      th = tanh((vp - beta) / vl - fb * v)
      var slope = C.SR * th
      if abs(v) > C.Vmax { v = v > 0 ? C.Vmax : -C.Vmax; slope = 0 }
      vo = v; dvo = slope
      let vm = alpha * vo + beta
      vf = vo - vm
      let i1N = (vm - h1) * y1, i2N = (vm - h2) * y2
      vc1 = h1 + i1N / g1; i1 = i1N
      vc2 = h2 + i2N / g2; i2 = i2N
      let hc = vcc + ic / gc, ht = vct + it / gt, u = vo - hc
      // Diode node: (u - vd)/rs = Is (e^{vd/n} - e^{-vd/n}) + (vd - ht) yt, safeguarded Newton.
      var lo = -2.0, hi = 2.0, x = min(max(vd, lo), hi)
      for _ in 0..<100 {
        let ep = exp(x / C.nVt), en = exp(-x / C.nVt)
        let f = (u - x) / rs - (x - ht) * yt - C.Is * (ep - en)
        let df = -1 / rs - yt - C.Is * (ep + en) / C.nVt
        if f > 0 { lo = x } else { hi = x }
        var nx = x - f / df
        if !(nx > lo && nx < hi) { nx = 0.5 * (lo + hi) }
        if abs(nx - x) < 1e-14 { x = nx; break }
        x = nx
      }
      vd = x
      let icN = (u - vd) / rs, itN = (vd - ht) * yt
      vcc = hc + icN / gc; ic = icN
      vct = ht + itN / gt; it = itN
      let ho = vco + io / go
      let out = (vct - ho) * ko
      let ioN = out / C.Ro
      vco = ho + ioN / go; io = ioN
      return out
    }
  }

  func testCircuitFormMatchesOpampClipperOnLoudMaterial() throws {
    let sr = 48000.0, seconds = 3
    var x: [Float] = [], level: [Float] = [], y: [Float] = []
    for drive in [0.01, 0.05, 0.25] {
      var stage = Stage(sampleRate: sr)
      var phase = 0.0
      for n in 0..<(Int(sr) * seconds) {
        // A rising sweep 100 Hz -> 12 kHz: slew limiting and diode flips at the top.
        let t = Double(n) / sr, f = 100 * pow(120, t / Double(seconds))
        phase += 2 * Double.pi * f / sr
        let v = sin(phase)
        x.append(Float(v)); level.append(Float(drive))
        y.append(Float(stage.step(drive * v) / 0.6))
      }
    }
    let rate = Int(sr)
    try FloatWav.write(dir.appendingPathComponent("in.wav"), x, sampleRate: rate)
    try FloatWav.write(dir.appendingPathComponent("level.wav"), level, sampleRate: rate)
    try FloatWav.write(dir.appendingPathComponent("out.wav"), y, sampleRate: rate)
    let patch = """
      (def y (circuit (* (in 2) (in 1))
        (capacitor Cin in  p   \(C.Cin))
        (resistor  Rb  p   gnd \(C.Rb))
        (opamp     U1  p   m   o :sr \(C.SR) :gbw \(C.GBW) :vmax \(C.Vmax))
        (resistor  Rf  m   o   (exp (learn "lRf" \(log(C.Rf)))))
        (capacitor Cf  m   o   \(C.Cf) :method euler)
        (resistor  R1  m   n1  \(C.R1))
        (capacitor C1  n1  gnd \(C.C1))
        (resistor  R2  m   n2  \(C.R2))
        (capacitor C2  n2  gnd \(C.C2))
        (capacitor Cc  o   c   \(C.Cc))
        (resistor  Rs  c   d   \(C.Rs))
        (diode     Dp  d   gnd :is \(C.Is) :nvt \(C.nVt))
        (diode     Dn  gnd d   :is \(C.Is) :nvt \(C.nVt))
        (resistor  Rt  d   t   \(C.Rt))
        (capacitor Ct  t   gnd \(C.Ct))
        (capacitor Co  t   u   \(C.Co))
        (resistor  Ro  u   gnd \(C.Ro))
        :output u))
      (out (/ y 0.6) 1)
      """
    try patch.write(to: dir.appendingPathComponent("clip.lisp"), atomically: true, encoding: .utf8)
    var o = TrainEffectCommand.Options()
    o.patch = dir.appendingPathComponent("clip.lisp").path
    o.input = dir.appendingPathComponent("in.wav").path
    o.cond = dir.appendingPathComponent("level.wav").path
    o.target = dir.appendingPathComponent("out.wav").path
    o.frames = 4096
    o.warm = 2048
    o.batch = 8
    o.steps = 1
    o.lr = 1e-9
    o.evalEvery = 1
    o.holdoutEvery = 3
    let log = try TrainEffectCommand.train(o)
    XCTAssertLessThan(log.initial, 0.005, "netlist vs reference held-out ESR \(log.initial)")
  }
}
