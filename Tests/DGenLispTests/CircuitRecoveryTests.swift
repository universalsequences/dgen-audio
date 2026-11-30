import DGen
import DGenLazy
import Foundation
import XCTest

@testable import DGenLisp

/// End-to-end circuit identification: a 12AX7 common-cathode stage (the
/// discrete algorithm of a reference engine: trapezoidal capacitor companions,
/// grid current, a 2x2 Newton solve on Vgk/Vak) written in dgenlisp, with
/// component values declared by `(learn ...)`. Trained on audio from an
/// independent Swift port of the same stage, train-effect recovers the plate
/// and cathode resistors from wrong starting values. This exercises per-lane
/// state, implicit-solve gradients (Newton under `detach` plus one corrected
/// step) and the shared-node graph that keeps the unrolled solve small.
final class CircuitRecoveryTests: DGenTestCase {
  private var dir: URL!

  override func setUpWithError() throws {
    try super.setUpWithError()
    DGenConfig.backend = .metal
    LazyGraphContext.reset()
    dir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
      .appendingPathComponent("dgenlisp-circuit-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    DGenConfig.maxFrameCount = 4096
    if let dir { try? FileManager.default.removeItem(at: dir) }
    try super.tearDownWithError()
  }

  /// Dempwolf-Zoelzer 12AX7 constants and the stage's component values.
  private enum Tube {
    static let G = 2.242e-3, C = 3.40, mu = 103.2, gamma = 1.26
    static let Gg = 6.177e-4, Cg = 9.901, xi = 1.314, Ig0 = 8.025e-8
  }
  /// The coupling and bypass capacitors are 10x smaller than in the reference
  /// stage (2-3 ms time constants instead of 20-33 ms) so a 21 ms warm-up
  /// settles the operating point a wrong Rp/Rk moves; otherwise the loss is
  /// dominated by that transient. Recovering those slow corners needs
  /// snippets several of their time constants long.
  private struct Circuit {
    var Vb = 300.0, Rp = 100e3, Rk = 1.5e3, Ck = 2.2e-6, Rs = 38e3, Cin = 2.2e-9
    var Rg = 1e6, Rgs = 68e3, Cout = 2.2e-9, RL = 1e6, Cl = 100e-12
  }

  private static func softplus(_ x: Double) -> Double { x > 0 ? x + log1p(exp(-x)) : log1p(exp(x)) }

  /// Swift port of the reference discrete stage (state starts at zero; settle first).
  private struct Stage {
    let c: Circuit
    let gcin, gck, gcout, gcl, ka, rgth, zk, rl, rpth: Double
    var vgk = 0.0, vak = 0.0
    var vcin = 0.0, icin = 0.0, vck = 0.0, ick = 0.0, vcout = 0.0, icout = 0.0, vcl = 0.0, icl = 0.0

    init(_ c: Circuit, sampleRate: Double) {
      self.c = c
      let T = 1 / sampleRate
      gcin = 2 * c.Cin / T; gck = 2 * c.Ck / T; gcout = 2 * c.Cout / T; gcl = 2 * c.Cl / T
      let ra = c.Rs + 1 / gcin
      let rb = ra * c.Rg / (ra + c.Rg)
      ka = c.Rg / (ra + c.Rg)
      rgth = rb + c.Rgs
      zk = 1 / (1 / c.Rk + gck)
      rl = c.RL + 1 / gcout
      rpth = 1 / (1 / c.Rp + 1 / rl + gcl)
    }

    mutating func step(_ e: Double) -> Double {
      let hin = vcin + icin / gcin, hk = vck + ick / gck, hout = vcout + icout / gcout
      let eg = ka * (e - hin), hcl = gcl * vcl + icl
      let ep = rpth * (c.Vb / c.Rp + hout / rl + hcl), vk0 = zk * gck * hk
      func currents(_ vg: Double, _ va: Double) -> (ik: Double, dik: Double, ig: Double, dig: Double) {
        let sg = Tube.C * (va / Tube.mu + vg), lg = softplus(sg) / Tube.C
        let sq = Tube.Cg * vg, lq = softplus(sq) / Tube.Cg
        return (Tube.G * pow(lg, Tube.gamma),
                Tube.G * Tube.gamma * pow(lg, Tube.gamma - 1) / (1 + exp(-sg)),
                Tube.Gg * pow(lq, Tube.xi) + Tube.Ig0,
                Tube.Gg * Tube.xi * pow(lq, Tube.xi - 1) / (1 + exp(-sq)))
      }
      for _ in 0..<8 {
        let (ik, dik, ig, dig) = currents(vgk, vak), dika = dik / Tube.mu
        let f1 = eg - rgth * ig - zk * ik - vk0 - vgk
        let f2 = ep - rpth * (ik - ig) - zk * ik - vk0 - vak
        let a11 = -rgth * dig - zk * dik - 1, a12 = -zk * dika
        let a21 = -rpth * (dik - dig) - zk * dik, a22 = -rpth * dika - zk * dika - 1
        let det = a11 * a22 - a12 * a21
        vgk = min(vgk - (f1 * a22 - f2 * a12) / det, max(vgk, -3) + 0.5)
        vak = min(max(vak - (a11 * f2 - a21 * f1) / det, 0), 2 * c.Vb)
      }
      let (ik, _, ig, _) = currents(vgk, vak)
      let vk = vk0 + zk * ik, vp = vak + vk, vg = vgk + vk
      let icinN = (vg + ig * c.Rgs) / c.Rg + ig
      vcin = hin + icinN / gcin; icin = icinN
      vck = vk; ick = ik - vk / c.Rk
      let icoutN = (vp - hout) / rl
      vcout = hout + icoutN / gcout; icout = icoutN
      vcl = vp; icl = gcl * vp - hcl
      return vp - vcout
    }
  }

  /// The same stage in dgenlisp. `learned` maps component names to their
  /// starting values; the rest are constants. States are deviations from `rest`.
  private static func patch(learned: [String: Double], rest: Stage, sampleRate: Double) -> String {
    let c = Circuit()
    func comp(_ name: String, _ value: Double) -> String {
      learned[name].map { "(exp (learn \"l\(name)\" \(log($0))))" } ?? "\(value)"
    }
    var l: [String] = []
    l.append("(def e (* (in 2) (in 1)))")
    for (n, v) in [("Rp", c.Rp), ("Rk", c.Rk), ("Ck", c.Ck), ("Cin", c.Cin), ("Cout", c.Cout), ("Cl", c.Cl)] {
      l.append("(def \(n) \(comp(n, v)))")
    }
    let T = 1 / sampleRate
    l.append("(def Rs \(c.Rs)) (def Rg \(c.Rg)) (def Rgs \(c.Rgs)) (def RL \(c.RL)) (def Vb \(c.Vb))")
    l.append("(def gcin (/ (* 2 Cin) \(T))) (def gck (/ (* 2 Ck) \(T))) (def gcout (/ (* 2 Cout) \(T))) (def gcl (/ (* 2 Cl) \(T)))")
    l.append("(def ra (+ Rs (/ 1 gcin))) (def rb (/ (* ra Rg) (+ ra Rg))) (def ka (/ Rg (+ ra Rg)))")
    l.append("(def rgth (+ rb Rgs)) (def zk (/ 1 (+ (/ 1 Rk) gck))) (def rl (+ RL (/ 1 gcout)))")
    l.append("(def rpth (/ 1 (+ (+ (/ 1 Rp) (/ 1 rl)) gcl)))")
    let restValues: [(String, Double)] = [
      ("vcin", rest.vcin), ("icin", rest.icin), ("vck", rest.vck), ("ick", rest.ick),
      ("vcout", rest.vcout), ("icout", rest.icout), ("vcl", rest.vcl), ("icl", rest.icl),
      ("vgk", rest.vgk), ("vak", rest.vak),
    ]
    for (s, v) in restValues {
      l.append("(make-history h\(s)) (def \(s)0 (+ \(v) (read-history h\(s))))")
    }
    l.append("(def hin (+ vcin0 (/ icin0 gcin))) (def hk (+ vck0 (/ ick0 gck))) (def hout (+ vcout0 (/ icout0 gcout)))")
    l.append("(def eg (* ka (- e hin))) (def hcl (+ (* gcl vcl0) icl0))")
    l.append("(def ep (* rpth (+ (+ (/ Vb Rp) (/ hout rl)) hcl))) (def vk0 (* zk (* gck hk)))")
    func newton(_ p: String, _ vg: String, _ va: String) {
      let t = Tube.self
      l.append("(def \(p)sg (* \(t.C) (+ (/ \(va) \(t.mu)) \(vg))))")
      l.append("(def \(p)lg (/ (log (+ 1 (exp \(p)sg))) \(t.C)))")
      l.append("(def \(p)ik (* \(t.G) (exp (* \(t.gamma) (log (+ \(p)lg 1e-30))))))")
      l.append("(def \(p)dik (* (* \(t.G * t.gamma) (exp (* \(t.gamma - 1) (log (+ \(p)lg 1e-30))))) (/ 1 (+ 1 (exp (- 0 \(p)sg))))))")
      l.append("(def \(p)dika (/ \(p)dik \(t.mu)))")
      l.append("(def \(p)sq (* \(t.Cg) \(vg)))")
      l.append("(def \(p)lq (/ (log (+ 1 (exp \(p)sq))) \(t.Cg)))")
      l.append("(def \(p)ig (+ (* \(t.Gg) (exp (* \(t.xi) (log (+ \(p)lq 1e-30))))) \(t.Ig0)))")
      l.append("(def \(p)dig (/ (* \(t.Gg * t.xi) (exp (* \(t.xi - 1) (log (+ \(p)lq 1e-30))))) (+ 1 (exp (- 0 \(p)sq)))))")
      l.append("(def \(p)f1 (- (- (- (- eg (* rgth \(p)ig)) (* zk \(p)ik)) vk0) \(vg)))")
      l.append("(def \(p)f2 (- (- (- (- ep (* rpth (- \(p)ik \(p)ig))) (* zk \(p)ik)) vk0) \(va)))")
      l.append("(def \(p)a11 (- (- (- 0 (* rgth \(p)dig)) (* zk \(p)dik)) 1))")
      l.append("(def \(p)a12 (- 0 (* zk \(p)dika)))")
      l.append("(def \(p)a21 (- (- 0 (* rpth (- \(p)dik \(p)dig))) (* zk \(p)dik)))")
      l.append("(def \(p)a22 (- (- (- 0 (* rpth \(p)dika)) (* zk \(p)dika)) 1))")
      l.append("(def \(p)det (- (* \(p)a11 \(p)a22) (* \(p)a12 \(p)a21)))")
    }
    var vg = "(detach vgk0)", va = "(detach vak0)"
    for i in 0..<6 {
      let p = "n\(i)"
      newton(p, vg, va)
      l.append("(def \(p)vg (detach (min (- \(vg) (/ (- (* \(p)f1 \(p)a22) (* \(p)f2 \(p)a12)) \(p)det)) (+ (max \(vg) -3) 0.5))))")
      l.append("(def \(p)va (detach (min (max (- \(va) (/ (- (* \(p)a11 \(p)f2) (* \(p)a21 \(p)f1)) \(p)det)) 0) 600)))")
      vg = "\(p)vg"; va = "\(p)va"
    }
    // One corrected step with the Jacobian detached carries the exact
    // implicit-function gradient into every component value.
    newton("nc", vg, va)
    l.append("(def vgk (- \(vg) (/ (- (* ncf1 (detach nca22)) (* ncf2 (detach nca12))) (detach ncdet))))")
    l.append("(def vak (- \(va) (/ (- (* (detach nca11) ncf2) (* (detach nca21) ncf1)) (detach ncdet))))")
    newton("no", "vgk", "vak")
    l.append("(def vk (+ vk0 (* zk noik))) (def vp (+ vak vk)) (def vg (+ vgk vk))")
    l.append("(def icin (+ (/ (+ vg (* noig Rgs)) Rg) noig)) (def ick (- noik (/ vk Rk)))")
    l.append("(def icout (/ (- vp hout) rl)) (def icl (- (* gcl vp) hcl))")
    let updates: [(String, String, Double)] = [
      ("vcin", "(+ hin (/ icin gcin))", rest.vcin), ("icin", "icin", rest.icin), ("vck", "vk", rest.vck),
      ("ick", "ick", rest.ick), ("vcout", "(+ hout (/ icout gcout))", rest.vcout), ("icout", "icout", rest.icout),
      ("vcl", "vp", rest.vcl), ("icl", "icl", rest.icl), ("vgk", "vgk", rest.vgk), ("vak", "vak", rest.vak),
    ]
    for (s, expr, v) in updates { l.append("(write-history h\(s) (- \(expr) \(v)))") }
    l.append("(out (/ (- vp (+ hout (/ icout gcout))) 62.8) 1)")
    return l.joined(separator: "\n")
  }

  /// Renders the reference stage at three drive levels into in/level/out wavs;
  /// returns the settled rest state.
  private func writeCapture(sampleRate sr: Double) throws -> Stage {
    let seconds = 4
    var rest = Stage(Circuit(), sampleRate: sr)
    for _ in 0..<Int(sr) { _ = rest.step(0) }
    // Input: smoothed noise at three drive levels (clean, driven, clipping).
    var state: UInt64 = 7, smooth = 0.0
    var x: [Float] = [], level: [Float] = [], y: [Float] = []
    for drive in [0.5, 2.0, 8.0] {
      var stage = rest
      for _ in 0..<(Int(sr) * seconds) {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        let u = Double(state >> 40) / Double(1 << 24) * 2 - 1
        smooth += 0.3 * (u - smooth)
        x.append(Float(smooth))
        level.append(Float(drive))
        y.append(Float(stage.step(drive * smooth) / 62.8))
      }
    }
    let rate = Int(sr)
    try FloatWav.write(dir.appendingPathComponent("in.wav"), x, sampleRate: rate)
    try FloatWav.write(dir.appendingPathComponent("level.wav"), level, sampleRate: rate)
    try FloatWav.write(dir.appendingPathComponent("out.wav"), y, sampleRate: rate)
    return rest
  }

  private func train(_ source: String, steps: Int) throws -> (initial: Float, best: Float) {
    try source.write(to: dir.appendingPathComponent("triode.lisp"), atomically: true, encoding: .utf8)
    var o = TrainEffectCommand.Options()
    o.patch = dir.appendingPathComponent("triode.lisp").path
    o.input = dir.appendingPathComponent("in.wav").path
    o.cond = dir.appendingPathComponent("level.wav").path
    o.target = dir.appendingPathComponent("out.wav").path
    o.frames = 2048
    o.warm = 1024
    o.batch = 8
    o.steps = steps
    o.lr = 0.02
    o.evalEvery = 100
    o.holdoutEvery = 4
    return try TrainEffectCommand.train(o)
  }

  private func learned(_ name: String) throws -> Double {
    let json = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("l\(name).json"))) as! [String: Any]
    return exp((json["data"] as! [NSNumber])[0].doubleValue)
  }

  /// The same stage as a `(circuit ...)` netlist; `learned` names start values.
  private static func netlist(learned: [String: Double]) -> String {
    let c = Circuit()
    func v(_ name: String, _ value: Double) -> String {
      learned[name].map { "(exp (learn \"l\(name)\" \(log($0))))" } ?? "\(value)"
    }
    return """
      (def y (circuit (* (in 2) (in 1))
        (supply vb \(c.Vb))
        (resistor  Rs   in a   \(c.Rs))
        (capacitor Cin  a  b   \(v("Cin", c.Cin)))
        (resistor  Rg   b  gnd \(c.Rg))
        (resistor  Rgs  b  g   \(c.Rgs))
        (triode    V1   g  p   k)
        (resistor  Rk   k  gnd \(v("Rk", c.Rk)))
        (capacitor Ck   k  gnd \(v("Ck", c.Ck)))
        (resistor  Rp   vb p   \(v("Rp", c.Rp)))
        (capacitor Cl   p  gnd \(v("Cl", c.Cl)))
        (capacitor Cout p  o   \(v("Cout", c.Cout)))
        (resistor  RL   o  gnd \(c.RL))
        :output o))
      (out (/ y 62.8) 1)
      """
  }

  func testTrainEffectRecoversTriodeComponentValues() throws {
    let sr = 48000.0
    let rest = try writeCapture(sampleRate: sr)
    let truth = Circuit()
    let log = try train(Self.patch(learned: ["Rp": truth.Rp * 1.5, "Rk": truth.Rk * 0.6], rest: rest, sampleRate: sr), steps: 200)
    XCTAssertLessThan(log.best, 0.1 * log.initial, "held-out ESR \(log.initial) -> \(log.best)")
    XCTAssertEqual(try learned("Rp") / truth.Rp, 1, accuracy: 0.03)
    XCTAssertEqual(try learned("Rk") / truth.Rk, 1, accuracy: 0.03)
  }

  /// The `(circuit ...)` form: the netlist of the same stage reproduces the
  /// reference at the true values (a general nodal solve, not the hand-reduced
  /// one above) and recovers Rp and Rk the same way.
  func testCircuitFormMatchesAndRecoversTriodeStage() throws {
    _ = try writeCapture(sampleRate: 48000)
    let truth = Circuit()
    let exact = try train(Self.netlist(learned: ["Rp": truth.Rp]), steps: 1)
    XCTAssertLessThan(exact.initial, 1e-5, "netlist at the true values")
    for name in ["lRp"] { try? FileManager.default.removeItem(at: dir.appendingPathComponent("\(name).json")) }
    let log = try train(Self.netlist(learned: ["Rp": truth.Rp * 1.5, "Rk": truth.Rk * 0.6]), steps: 200)
    XCTAssertLessThan(log.best, 0.1 * log.initial, "held-out ESR \(log.initial) -> \(log.best)")
    XCTAssertEqual(try learned("Rp") / truth.Rp, 1, accuracy: 0.03)
    XCTAssertEqual(try learned("Rk") / truth.Rk, 1, accuracy: 0.03)
  }
}
