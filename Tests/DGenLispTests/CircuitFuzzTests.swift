import DGen
import DGenLazy
import Foundation
import XCTest

@testable import DGenLisp

/// The `(circuit ...)` form with transistors: a two-transistor germanium fuzz
/// (Ebers-Moll NPNs, feedback from the second emitter to the first base,
/// collector-base Miller capacitors). The netlist must match an independent
/// Swift port of the reference engine (which solves in junction coordinates)
/// on material that saturates both transistors.
final class CircuitFuzzTests: DGenTestCase {
  private var dir: URL!

  override func setUpWithError() throws {
    try super.setUpWithError()
    DGenConfig.backend = .metal
    LazyGraphContext.reset()
    dir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
      .appendingPathComponent("dgenlisp-fuzz-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    DGenConfig.maxFrameCount = 4096
    if let dir { try? FileManager.default.removeItem(at: dir) }
    try super.tearDownWithError()
  }

  private enum C {
    static let Vcc = 9.0, R1 = 33e3, Rc2 = 8.2e3, Rt = 330.0, Rf = 100e3, Ra = 50.0, Rb = 950.0
    static let Ce = 20e-6, Cin = 2.2e-6, Cout = 10e-9, RL = 500e3, Rs = 10e3, Ccb = 22e-12
    static let Is = 5e-7, Bf1 = 70.0, Bf2 = 110.0, Br = 10.0, Vt = 25.85e-3
  }

  /// Reference: nodal network solved for the four junction voltages, Newton
  /// with logarithmic junction limiting, all trapezoidal (double precision).
  private struct Stage {
    // nodes: b1, c1, c2, e2, w, t (the input arm a is folded into the b1 source)
    let T: Double
    var vcin = 0.0, icin = 0.0, vce = 0.0, ice = 0.0, vcout = 0.0, icout = 0.0
    var vcb1 = 0.0, icb1 = 0.0, vcb2 = 0.0, icb2 = 0.0
    var vn = [0.0, 0.0, 0.0, 0.0]
    init(sampleRate: Double) { T = 1 / sampleRate }

    static func solve(_ mIn: [[Double]], _ bIn: [Double]) -> [Double] {
      var m = mIn, b = bIn
      let n = b.count
      for k in 0..<n {
        var p = k
        for i in k..<n where abs(m[i][k]) > abs(m[p][k]) { p = i }
        m.swapAt(k, p); b.swapAt(k, p)
        for i in (k + 1)..<n {
          let f = m[i][k] / m[k][k]
          for c in k..<n { m[i][c] -= f * m[k][c] }
          b[i] -= f * b[k]
        }
      }
      var x = Array(repeating: 0.0, count: n)
      for k in stride(from: n - 1, through: 0, by: -1) {
        var s = b[k]
        for c in (k + 1)..<n { s -= m[k][c] * x[c] }
        x[k] = s / m[k][k]
      }
      return x
    }

    mutating func step(_ e: Double) -> Double {
      let fs = 1 / T
      let gcin = 2 * C.Cin * fs, gce = 2 * C.Ce * fs, gcout = 2 * C.Cout * fs, gcb = 2 * C.Ccb * fs
      let ga = 1 / (C.Rs + 1 / gcin), gl = 1 / (C.RL + 1 / gcout)
      let hin = vcin + icin / gcin, hout = vcout + icout / gcout
      let jcb1 = gcb * vcb1 + icb1, jcb2 = gcb * vcb2 + icb2, jce = gce * vce + ice
      // G v = src - M f; f = [If1, Ir1, If2, Ir2] (currents leaving nodes per unit f)
      let B1 = 0, C1 = 1, C2 = 2, E2 = 3, W = 4, Tn = 5
      var g = Array(repeating: Array(repeating: 0.0, count: 6), count: 6)
      func stamp(_ a: Int, _ b: Int?, _ c: Double) {
        g[a][a] += c
        if let b { g[b][b] += c; g[a][b] -= c; g[b][a] -= c }
      }
      stamp(B1, nil, ga); stamp(B1, E2, 1 / C.Rf); stamp(B1, C1, gcb); stamp(C1, nil, 1 / C.R1)
      stamp(C1, C2, gcb); stamp(C2, Tn, 1 / C.Rc2); stamp(E2, W, 1 / C.Ra); stamp(W, nil, 1 / C.Rb + gce)
      stamp(Tn, nil, 1 / C.Rt + gl)
      var src = Array(repeating: 0.0, count: 6)
      src[B1] += ga * (e - hin); src[C1] += C.Vcc / C.R1; src[Tn] += C.Vcc / C.Rt + gl * (C.Vcc + hout)
      src[C1] += jcb1; src[B1] -= jcb1; src[C2] += jcb2; src[C1] -= jcb2; src[W] += jce
      let m: [[Double]] = [  // m[node][k]: current leaving node per unit f_k
        [1 / C.Bf1, 1 / C.Br, 0, 0],
        [1, -(1 + 1 / C.Br), 1 / C.Bf2, 1 / C.Br],
        [0, 0, 1, -(1 + 1 / C.Br)],
        [0, 0, -(1 + 1 / C.Bf2), 1],
        [0, 0, 0, 0], [0, 0, 0, 0],
      ]
      let v0 = Self.solve(g, src)
      let vf = (0..<4).map { k in Self.solve(g, (0..<6).map { m[$0][k] }) }
      // junction voltages: vbe1 = b1, vbc1 = b1 - c1, vbe2 = c1 - e2, vbc2 = c1 - c2
      func ports(_ v: [Double]) -> [Double] { [v[B1], v[B1] - v[C1], v[C1] - v[E2], v[C1] - v[C2]] }
      let p = ports(v0)
      let k = (0..<4).map { r in (0..<4).map { c in ports(vf[c])[r] } }
      var u = vn
      let vcrit = C.Vt * log(C.Vt / (2.0.squareRoot() * C.Is))
      func cur(_ x: Double) -> (Double, Double) {
        let z = x / C.Vt, ez = exp(min(z, 40))
        return (C.Is * (ez * (1 + max(z - 40, 0)) - 1), C.Is * ez / C.Vt)
      }
      for _ in 0..<60 {
        let fd = u.map(cur)
        var r = [0.0, 0.0, 0.0, 0.0], j = Array(repeating: Array(repeating: 0.0, count: 4), count: 4)
        for a in 0..<4 {
          r[a] = p[a] - u[a] - (0..<4).reduce(0) { $0 + k[a][$1] * fd[$1].0 }
          for b in 0..<4 { j[a][b] = -k[a][b] * fd[b].1 - (a == b ? 1 : 0) }
        }
        let du = Self.solve(j, r.map { -$0 })
        var moved = 0.0
        for a in 0..<4 {
          var next = u[a] + du[a]
          if du[a] > 2 * C.Vt && next > vcrit {
            let base = max(u[a], 0)
            next = base + C.Vt * log(max(1 + (next - base) / C.Vt, 1e-9))
          }
          moved = max(moved, abs(next - u[a]))
          u[a] = next
        }
        if moved < 1e-12 { break }
      }
      vn = u
      let f = u.map { cur($0).0 }
      let v = (0..<6).map { i in v0[i] - (0..<4).reduce(0) { $0 + vf[$1][i] * f[$1] } }
      let icinN = (e - hin - v[B1]) * ga
      vcin = hin + icinN / gcin; icin = icinN
      let icoutN = (v[Tn] - hout - C.Vcc) * gl
      vcout = hout + icoutN / gcout; icout = icoutN
      let b1c1 = v[C1] - v[B1]; let i1 = gcb * b1c1 - jcb1; vcb1 = b1c1; icb1 = i1
      let c1c2 = v[C2] - v[C1]; let i2 = gcb * c1c2 - jcb2; vcb2 = c1c2; icb2 = i2
      let iceN = gce * v[W] - jce; vce = v[W]; ice = iceN
      return icoutN * C.RL
    }
  }

  func testCircuitFormMatchesGermaniumFuzz() throws {
    let sr = 48000.0, seconds = 1
    var settle = Stage(sampleRate: sr)
    for _ in 0..<Int(sr) { _ = settle.step(0) }  // to the operating point
    var x: [Float] = [], level: [Float] = [], y: [Float] = []
    for drive in [0.004, 0.02, 0.1] {
      var stage = settle
      var phase = 0.0
      for n in 0..<(Int(sr) * seconds) {
        let t = Double(n) / sr, f = 80 * pow(60, t / Double(seconds))  // 80 Hz -> 4.8 kHz
        phase += 2 * Double.pi * f / sr
        let v = sin(phase)
        x.append(Float(v)); level.append(Float(drive))
        y.append(Float(stage.step(drive * v) / 2))
      }
    }
    let rate = Int(sr)
    try FloatWav.write(dir.appendingPathComponent("in.wav"), x, sampleRate: rate)
    try FloatWav.write(dir.appendingPathComponent("level.wav"), level, sampleRate: rate)
    try FloatWav.write(dir.appendingPathComponent("out.wav"), y, sampleRate: rate)
    let patch = """
      (def y (circuit (* (in 2) (in 1))
        (supply vcc \(C.Vcc))
        (resistor  Rs   in  a   \(C.Rs))
        (capacitor Cin  a   b1  \(C.Cin))
        (bjt       Q1   b1  c1  gnd :is \(C.Is) :bf \(C.Bf1) :br \(C.Br))
        (bjt       Q2   c1  c2  e2  :is \(C.Is) :bf \(C.Bf2) :br \(C.Br))
        (resistor  Rf   b1  e2  (exp (learn "lRf" \(log(C.Rf)))))
        (capacitor Ccb1 c1  b1  \(C.Ccb))
        (capacitor Ccb2 c2  c1  \(C.Ccb))
        (resistor  R1   vcc c1  \(C.R1))
        (resistor  Rc2  c2  t   \(C.Rc2))
        (resistor  Rt   vcc t   \(C.Rt))
        (resistor  Ra   e2  w   \(C.Ra))
        (resistor  Rb   w   gnd \(C.Rb))
        (capacitor Ce   w   gnd \(C.Ce))
        (capacitor Cout t   o   \(C.Cout))
        (resistor  RL   o   vcc \(C.RL))
        :output (o vcc)))
      (out (/ y 2) 1)
      """
    try patch.write(to: dir.appendingPathComponent("fuzz.lisp"), atomically: true, encoding: .utf8)
    var o = TrainEffectCommand.Options()
    o.patch = dir.appendingPathComponent("fuzz.lisp").path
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
    XCTAssertLessThan(log.initial, 0.002, "netlist vs reference held-out ESR \(log.initial)")
  }
}
