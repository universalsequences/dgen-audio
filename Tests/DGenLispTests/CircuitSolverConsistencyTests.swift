import DGen
import DGenLazy
import DGenTrainProtocol
import Foundation
import XCTest

@testable import DGenLisp

/// The `(circuit ...)` solver on the GPU (float32, per-lane, fixed Newton
/// iterations) must agree with the same equations stepped on the CPU in double
/// precision with many iterations, on material that drives an op-amp rail to
/// rail at high frequency into a diode clipper: where a hard-railed op-amp
/// 2-cycles in Newton, where antiparallel junctions flip every few samples, and
/// where float32 overflows if any intermediate is unguarded.
final class CircuitSolverConsistencyTests: DGenTestCase {
  private let netlist = """
    (circuit (in 1)
      (capacitor Cin in pp 22e-9)
      (resistor  Rb  pp gnd 1e6)
      (opamp     U   pp m  n1 :sr 0.5e6 :gbw 1e6 :vmax 3.5)
      (resistor  Rf  m  n1 10000)
      (capacitor Cf  m  n1 100e-12 :method euler)
      (resistor  R1  m  n  1000)
      (capacitor C1  n  gnd 4.7e-6)
      (resistor  Rs  n1 out 1000)
      (diode     Dp  out gnd :is 2.52e-9 :nvt 0.045)
      (diode     Dn  gnd out :is 2.52e-9 :nvt 0.045)
      :output out)
    """

  /// Lanes: loud sine at 220 Hz, a step, and loud sines at 8 kHz and 14 kHz.
  private func inputs(frames: Int) -> [[Double]] {
    let t = (0..<frames).map { Double($0) / 48000 }
    return [t.map { 0.7 * sin(2 * .pi * 220 * $0) },
            t.indices.map { $0 < 100 ? 0 : 0.7 },
            t.map { 0.7 * sin(2 * .pi * 8000 * $0) },
            t.map { 0.7 * sin(2 * .pi * 14000 * $0) }]
  }

  /// The netlist stepped in double precision on the CPU.
  private func cpu(_ x: [Double]) throws -> [Double] {
    let ev = LispEvaluator(sourceDirectory: URL(fileURLWithPath: "/"))
    guard case .list(let el) = try parseSource(netlist)[0] else { throw XCTSkip("parse") }
    let net = try ev.parseNetlist(Array(el.dropFirst(2)))
    var numbers: [String: Double] = [:]
    for p in net.parts { for (k, ast) in p.values { numbers["\(p.name).\(k)"] = ev.numericValue(ast)! } }
    let index = Dictionary(uniqueKeysWithValues: net.unknowns.enumerated().map { ($1, $0) })
    let T = 1.0 / 48000
    var capV: [String: Double] = [:], capI: [String: Double] = [:], vo = 0.0, dvo = 0.0
    var u: [Double] = []
    var y: [Double] = []
    for e in x {
      var comp: [String: (g: Double, h: Double)] = [:]
      for c in net.capacitors {
        let euler = net.eulerCapacitors.contains(c.name)
        let g = (euler ? 1 : 2) * numbers["\(c.name).value"]! / T
        comp[c.name] = (g, euler ? g * (capV[c.name] ?? 0) : g * (capV[c.name] ?? 0) + (capI[c.name] ?? 0))
      }
      let eq = CircuitEquations(alg: NumericAlgebra(), net: net, index: index, values: numbers,
                                fixed: ["gnd": 0, "in": e], companions: comp, opampStates: ["U": (vo, dvo)], period: T)
      let nw = try eq.network()
      if u.isEmpty { u = Array(repeating: 0, count: nw.distinct) }
      u = try eq.newton(nw, from: u, iterations: 100, limit: 20)
      let xs = try eq.nodeVoltages(nw, eq.residual(nw, u, jacobian: false).f)
      for c in net.capacitors {
        let v = eq.voltage(c.nodes[0], xs) - eq.voltage(c.nodes[1], xs)
        capI[c.name] = comp[c.name]!.g * v - comp[c.name]!.h
        capV[c.name] = v
      }
      let opPort = nw.map[nw.ports.firstIndex { net.parts[$0.part].kind == .opamp }!]
      let opamp = net.parts.first { $0.kind == .opamp }!
      vo = eq.voltage("n1", xs)
      dvo = try eq.opampSlope(opamp, opPort.sign > 0 ? u[opPort.k] : -u[opPort.k])
      y.append(eq.voltage("out", xs))
    }
    return y
  }

  func testGPUMatchesDoublePrecisionSolveOnRailToRailHighFrequency() throws {
    DGenConfig.backend = .metal
    DGenConfig.sampleRate = 48000
    let frames = 2048, lanes = 4
    DGenConfig.maxFrameCount = frames
    LazyGraphContext.reset()
    let x = inputs(frames: frames)
    var flat = [Float](repeating: 0, count: frames * lanes)
    for b in 0..<lanes { for k in 0..<frames { flat[k * lanes + b] = Float(x[b][k]) } }
    let ph = floor(Signal.phasor(Tensor([DGenConfig.sampleRate / (2 * Float(frames))])).sum() * (2 * Float(frames)) + 0.5)
    let ctx = DatasetContext(
      rows: lanes, frames: frames, sampleRate: DGenConfig.sampleRate, rowMode: .decode,
      learnable: { _, shape, fileData, _ in Tensor(fileData ?? [Float](repeating: 0, count: shape.reduce(1, *))).reshape(shape) },
      latentRows: { _, _ in throw TrainProtocolError("unused") })
    ctx.audioInputs = [0: Tensor(flat).reshape([frames, lanes]).sampleRow(ph)]
    let ev = LispEvaluator(sourceDirectory: URL(fileURLWithPath: NSTemporaryDirectory()))
    ev.dataset = ctx
    try ev.evaluate(nodes: parseSource("(out \(netlist) 1)"))
    let gpu = try XCTUnwrap(ev.tensorOutputs.first?.signal).realize(frames: frames)
    for b in 0..<lanes {
      let ref = try cpu(x[b])
      var worst = 0.0
      for k in 0..<frames { worst = max(worst, abs(Double(gpu[k * lanes + b]) - ref[k])) }
      XCTAssertLessThan(worst, 2e-3, "lane \(b): GPU vs double-precision solve, worst |difference| \(worst) V")
    }
  }
}
