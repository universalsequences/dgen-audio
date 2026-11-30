import DGen
import DGenLazy
import Foundation

// `(circuit INPUT PART... [:input NODE] [:output NODE | (A B)] [:iterations N])`
//
// A netlist compiled to a differentiable per-sample simulation. Parts:
//
//   (resistor  NAME A B OHMS)
//   (capacitor NAME A B FARADS [:method trapezoid|euler])
//   (diode     NAME ANODE CATHODE [:is AMPS] [:nvt VOLTS])
//   (triode    NAME GRID PLATE CATHODE [:mu .. :gamma .. :c .. :g .. :gg .. :cg .. :xi .. :ig0 ..])
//   (bjt       NAME BASE COLLECTOR EMITTER [:type npn|pnp :is :bf :br :vt])  Ebers-Moll
//   (opamp     NAME PLUS MINUS OUT [:sr V/s :gbw Hz :vmax V])  slew-limited macromodel
//   (supply    NODE VOLTS)
//
// Nodes are names; `gnd` is ground and the input node (default `in`) is driven
// by INPUT. Values are expressions, so `(learn ...)` makes a component value a
// trainable parameter. Each sample: capacitors are trapezoidal companions (a
// conductance 2C/T plus a history source); the linear network is solved once
// for the nonlinear devices' port voltages (diode Vak, transistor Vbe/Vbc,
// triode Vgk/Vak, op-amp V+ - V-), u = p - K f(u), where K depends only on
// component values (the DK method); Newton runs on those few ports under
// `detach` from the previous sample's solution, with SPICE's logarithmic
// junction limiting, and one final corrected step with the Jacobian detached
// carries the exact implicit-function gradient into every value. An op-amp
// output is a stiff Norton source following its slew-limited integrator.
// States start at the DC operating point, solved numerically at evaluation
// time from the values' current numbers (literals, arithmetic, learn).

/// Arithmetic the circuit equations are written in: plain numbers for the DC
/// operating point, graph values for the per-sample simulation.
protocol CircuitAlgebra {
  associatedtype V
  func c(_ x: Double) -> V
  func add(_ a: V, _ b: V) throws -> V
  func sub(_ a: V, _ b: V) throws -> V
  func mul(_ a: V, _ b: V) throws -> V
  func div(_ a: V, _ b: V) throws -> V
  func exp(_ a: V) throws -> V
  func log(_ a: V) throws -> V
  func abs(_ a: V) throws -> V
  func min(_ a: V, _ b: Double) throws -> V
  func max(_ a: V, _ b: Double) throws -> V
  func tanh(_ a: V) throws -> V
  /// 1 where a > b, else 0.
  func gt(_ a: V, _ b: V) throws -> V
}

extension CircuitAlgebra {
  func neg(_ a: V) throws -> V { try sub(c(0), a) }
  /// log(1 + e^z) without overflow.
  func softplus(_ z: V) throws -> V {
    try add(max(z, 0), log(add(c(1), exp(neg(abs(z))))))
  }
  /// (1 + tanh(z/2)) / 2: 1/(1 + e^-z) overflows for large negative z in float32,
  /// and its backward pass then computes 0 * inf = NaN.
  func sigmoid(_ z: V) throws -> V { try mul(c(0.5), add(c(1), tanh(mul(c(0.5), z)))) }
  /// b^e for b > 0.
  func pow(_ b: V, _ e: V) throws -> V { try exp(mul(e, log(add(b, c(1e-30))))) }
  func clamp(_ a: V, _ lo: Double, _ hi: Double) throws -> V { try min(max(a, lo), hi) }
}

struct NumericAlgebra: CircuitAlgebra {
  func c(_ x: Double) -> Double { x }
  func add(_ a: Double, _ b: Double) -> Double { a + b }
  func sub(_ a: Double, _ b: Double) -> Double { a - b }
  func mul(_ a: Double, _ b: Double) -> Double { a * b }
  func div(_ a: Double, _ b: Double) -> Double { a / b }
  func exp(_ a: Double) -> Double { Foundation.exp(a) }
  func log(_ a: Double) -> Double { Foundation.log(a) }
  func abs(_ a: Double) -> Double { Swift.abs(a) }
  func min(_ a: Double, _ b: Double) -> Double { Swift.min(a, b) }
  func max(_ a: Double, _ b: Double) -> Double { Swift.max(a, b) }
  func tanh(_ a: Double) -> Double { Foundation.tanh(a) }
  func gt(_ a: Double, _ b: Double) -> Double { a > b ? 1 : 0 }
}

struct GraphAlgebra: CircuitAlgebra {
  let ev: LispEvaluator
  func c(_ x: Double) -> EvalResult { .float(Float(x)) }
  func add(_ a: EvalResult, _ b: EvalResult) throws -> EvalResult {
    if case .float(let x) = a, x == 0 { return b }
    if case .float(let y) = b, y == 0 { return a }
    return try ev.applyBinaryOp(a, b, op: "+")
  }
  func sub(_ a: EvalResult, _ b: EvalResult) throws -> EvalResult {
    if case .float(let y) = b, y == 0 { return a }
    return try ev.applyBinaryOp(a, b, op: "-")
  }
  func mul(_ a: EvalResult, _ b: EvalResult) throws -> EvalResult {
    if case .float(let x) = a {
      if x == 0 { return .float(0) }
      if x == 1 { return b }
    }
    if case .float(let y) = b {
      if y == 0 { return .float(0) }
      if y == 1 { return a }
    }
    return try ev.applyBinaryOp(a, b, op: "*")
  }
  func div(_ a: EvalResult, _ b: EvalResult) throws -> EvalResult {
    if case .float(let x) = a, x == 0 { return .float(0) }
    if case .float(let y) = b, y == 1 { return a }
    return try ev.applyBinaryOp(a, b, op: "/")
  }
  func exp(_ a: EvalResult) throws -> EvalResult { try ev.applyUnaryMath(a, fn: "exp") }
  func log(_ a: EvalResult) throws -> EvalResult { try ev.applyUnaryMath(a, fn: "log") }
  func abs(_ a: EvalResult) throws -> EvalResult { try ev.applyUnaryMath(a, fn: "abs") }
  func min(_ a: EvalResult, _ b: Double) throws -> EvalResult { try ev.applyBinaryOp(a, .float(Float(b)), op: "min") }
  func max(_ a: EvalResult, _ b: Double) throws -> EvalResult { try ev.applyBinaryOp(a, .float(Float(b)), op: "max") }
  func tanh(_ a: EvalResult) throws -> EvalResult { try ev.applyUnaryMath(a, fn: "tanh") }
  func gt(_ a: EvalResult, _ b: EvalResult) throws -> EvalResult { try ev.applyBinaryOp(a, b, op: "gt") }
  func detach(_ a: EvalResult) -> EvalResult {
    switch a {
    case .signal(let x): return .signal(x.detach())
    case .signalTensor(let x): return .signalTensor(x.detach())
    case .tensor(let x): return .tensor(x.detach())
    default: return a
    }
  }
}

/// A parsed netlist.
struct Netlist {
  enum Kind { case resistor, capacitor, diode, triode, opamp, bjt }
  struct Part {
    let kind: Kind
    let name: String
    let nodes: [String]
    let values: [String: ASTNode]
  }
  var parts: [Part] = []
  var supplies: [(node: String, value: ASTNode)] = []
  var inputNode = "in"
  var output: [String] = []
  var iterations = 16
  /// Capacitors integrated by backward Euler (stiff branches the trapezoid rings on).
  var eulerCapacitors: Set<String> = []
  /// Transistors declared :type pnp.
  var pnp: Set<String> = []

  /// Nodes solved for each sample: every node except ground, supplies and the input.
  var unknowns: [String] {
    var seen: [String] = []
    let fixed = Set(["gnd", inputNode] + supplies.map(\.node))
    for p in parts { for n in p.nodes where !fixed.contains(n) && !seen.contains(n) { seen.append(n) } }
    return seen
  }
  var capacitors: [Part] { parts.filter { $0.kind == .capacitor } }

  static let triodeDefaults: [String: Double] = [
    "g": 2.242e-3, "c": 3.40, "mu": 103.2, "gamma": 1.26,
    "gg": 6.177e-4, "cg": 9.901, "xi": 1.314, "ig0": 8.025e-8,
  ]
  static let diodeDefaults: [String: Double] = ["is": 2.52e-9, "nvt": 1.752 * 25.85e-3]
  /// Ebers-Moll transport model (NPN; :type pnp flips every junction).
  static let bjtDefaults: [String: Double] = ["is": 1e-14, "bf": 100, "br": 1, "vt": 25.85e-3]
  /// Slew-limited op-amp macromodel: dVo/dt = SR tanh((V+ - V-) / (SR / 2 pi GBW)), |Vo| <= vmax.
  static let opampDefaults: [String: Double] = ["sr": 0.3e6, "gbw": 1e6, "vmax": 3.5]
}

/// One sample's circuit equations in algebra `A`, in port coordinates.
///
/// Linear network: A v = s - D f, with A, s from resistors, capacitor companions
/// and fixed node voltages, and D the injection of each device port current f
/// into the nodes. Device ports are linear in the node voltages: u = C v + c.
/// So u = p - K f(u), with p = C A^-1 s + c and K = C A^-1 D.
struct CircuitEquations<A: CircuitAlgebra> {
  let alg: A
  let net: Netlist
  let index: [String: Int]
  /// Values by "part.key" (resistance, capacitance, device constants) and "supply.node".
  let values: [String: A.V]
  /// Fixed node voltages (ground, supplies, input).
  let fixed: [String: A.V]
  /// Capacitor companions: conductance and history source per capacitor name (nil for DC).
  let companions: [String: (g: A.V, h: A.V)]?
  /// Op-amp integrator state per op-amp name: previous output and its slope (nil for DC).
  var opampStates: [String: (vo: A.V, dvo: A.V)]? = nil
  /// Sample period, for the op-amp integrators.
  var period = 0.0
  let gmin = 1e-12
  /// Norton conductance of an op-amp output (siemens).
  let gOut = 1e3

  /// A device port: its voltage from node voltages, how its current enters the
  /// nodes, and (for a junction) the diode law constants used for limiting.
  struct Port {
    let part: Int
    let terms: [(node: String, coef: Double)]
    let injection: [(node: String, coef: A.V)]
    let junction: (nvt: A.V, isat: A.V)?
    /// For a port behind a steep tanh (an op-amp's differential input), its
    /// scale Vlin: Newton then runs on th = tanh(u / Vlin), else nil.
    var tanhScale: A.V? = nil
  }

  func v(_ part: Netlist.Part, _ key: String) -> A.V { values["\(part.name).\(key)"]! }

  func ports() throws -> [Port] {
    var out: [Port] = []
    for (i, p) in net.parts.enumerated() {
      switch p.kind {
      case .resistor, .capacitor:
        continue
      case .diode:
        let a = p.nodes[0], k = p.nodes[1]
        out.append(Port(part: i, terms: [(a, 1), (k, -1)], injection: [(a, alg.c(1)), (k, alg.c(-1))],
                        junction: (v(p, "nvt"), v(p, "is"))))
      case .bjt:
        let b = p.nodes[0], c = p.nodes[1], e = p.nodes[2]
        let sg = net.pnp.contains(p.name) ? -1.0 : 1.0
        let bf = v(p, "bf"), br = v(p, "br"), s = alg.c(sg)
        // If (Vbe): leaves c, (1/Bf) leaves b, (1 + 1/Bf) enters e.
        let invBf = try alg.div(alg.c(1), bf), invBr = try alg.div(alg.c(1), br)
        out.append(Port(part: i, terms: [(b, sg), (e, -sg)],
                        injection: [(c, s), (b, try alg.mul(s, invBf)), (e, try alg.neg(alg.mul(s, alg.add(alg.c(1), invBf))))],
                        junction: (v(p, "vt"), v(p, "is"))))
        // Ir (Vbc): (1 + 1/Br) enters c, (1/Br) leaves b, leaves e.
        out.append(Port(part: i, terms: [(b, sg), (c, -sg)],
                        injection: [(c, try alg.neg(alg.mul(s, alg.add(alg.c(1), invBr)))), (b, try alg.mul(s, invBr)), (e, s)],
                        junction: (v(p, "vt"), v(p, "is"))))
      case .triode:
        let g = p.nodes[0], pl = p.nodes[1], k = p.nodes[2]
        // Ik (Vgk, Vak): leaves the plate, enters the cathode. Ig (Vgk): leaves the grid, enters the plate side.
        out.append(Port(part: i, terms: [(g, 1), (k, -1)], injection: [(pl, alg.c(1)), (k, alg.c(-1))], junction: nil))
        out.append(Port(part: i, terms: [(pl, 1), (k, -1)], injection: [(pl, alg.c(-1)), (g, alg.c(1))], junction: nil))
      case .opamp:
        // V+ - V-; its current is the Norton source -gOut target leaving the output node.
        // Its tanh is steep (Vlin = SR / 2 pi GBW): Newton on V+ - V- leaps between
        // saturations and can 2-cycle, so it runs on th = tanh((V+ - V-)/Vlin).
        let vlin = try alg.div(v(p, "sr"), alg.mul(alg.c(2 * Double.pi), v(p, "gbw")))
        out.append(Port(part: i, terms: [(p.nodes[0], 1), (p.nodes[1], -1)], injection: [(p.nodes[2], alg.c(1))], junction: nil,
                        tanhScale: vlin))
      }
    }
    return out
  }

  private func accumulate(_ slot: inout A.V?, _ x: A.V) throws {
    slot = try slot.map { try alg.add($0, x) } ?? x
  }

  /// The linear system: A (sparse, nil = 0) and the source vector s.
  func linear() throws -> (a: [[A.V?]], s: [A.V]) {
    let n = index.count
    var a: [[A.V?]] = Array(repeating: Array(repeating: nil, count: n), count: n)
    var s: [A.V?] = Array(repeating: nil, count: n)
    for i in 0..<n { try accumulate(&a[i][i], alg.c(gmin)) }
    /// Conductance g between p and q, plus a current h injected into p (and out of q).
    func stamp(_ p: String, _ q: String, _ g: A.V, inject h: A.V? = nil) throws {
      for (u, w) in [(p, q), (q, p)] {
        guard let i = index[u] else { continue }
        try accumulate(&a[i][i], g)
        if let j = index[w] { try accumulate(&a[i][j], alg.neg(g)) }
        else { try accumulate(&s[i], alg.mul(g, fixed[w] ?? alg.c(0))) }
      }
      if let h {
        if let i = index[p] { try accumulate(&s[i], h) }
        if let j = index[q] { try accumulate(&s[j], alg.neg(h)) }
      }
    }
    for p in net.parts {
      switch p.kind {
      case .resistor:
        try stamp(p.nodes[0], p.nodes[1], alg.div(alg.c(1), v(p, "value")))
      case .capacitor:
        guard let comp = companions?[p.name] else { continue }  // open at DC
        try stamp(p.nodes[0], p.nodes[1], comp.g, inject: comp.h)
      case .opamp:
        try stamp(p.nodes[2], "gnd", alg.c(gOut))
      case .diode, .triode, .bjt:
        continue
      }
    }
    return (a, s.map { $0 ?? alg.c(0) })
  }

  /// Device currents f(u) for every port and their Jacobian df/du (block diagonal per device).
  func currents(_ ports: [Port], _ u: [A.V], jacobian: Bool) throws -> (f: [A.V], df: [[A.V?]]) {
    let n = ports.count
    var f = Array(repeating: alg.c(0), count: n)
    var df: [[A.V?]] = Array(repeating: Array(repeating: nil, count: n), count: n)
    var k = 0
    while k < n {
      let p = net.parts[ports[k].part]
      switch p.kind {
      case .diode:
        let (e, eu) = try expLinear(alg.div(u[k], v(p, "nvt")))
        f[k] = try alg.mul(v(p, "is"), alg.sub(e, alg.c(1)))
        if jacobian { df[k][k] = try alg.div(alg.mul(v(p, "is"), eu), v(p, "nvt")) }
        k += 1
      case .bjt:
        for j in 0..<2 {
          let (e, eu) = try expLinear(alg.div(u[k + j], v(p, "vt")))
          f[k + j] = try alg.mul(v(p, "is"), alg.sub(e, alg.c(1)))
          if jacobian { df[k + j][k + j] = try alg.div(alg.mul(v(p, "is"), eu), v(p, "vt")) }
        }
        k += 2
      case .triode:
        func t(_ key: String) -> A.V { v(p, key) }
        let vgk = u[k], vak = u[k + 1]
        // Ik = G (softplus(C (Vak/mu + Vgk)) / C)^gamma; Ig = Gg (softplus(Cg Vgk) / Cg)^xi + Ig0
        let z = try alg.mul(t("c"), alg.add(alg.div(vak, t("mu")), vgk))
        let l = try alg.div(alg.softplus(z), t("c"))
        f[k] = try alg.mul(t("g"), alg.pow(l, t("gamma")))
        let zq = try alg.mul(t("cg"), vgk)
        let lq = try alg.div(alg.softplus(zq), t("cg"))
        f[k + 1] = try alg.add(alg.mul(t("gg"), alg.pow(lq, t("xi"))), t("ig0"))
        if jacobian {
          let dG = try alg.mul(alg.mul(alg.mul(t("g"), t("gamma")), alg.pow(l, alg.sub(t("gamma"), alg.c(1)))), alg.sigmoid(z))
          df[k][k] = dG
          df[k][k + 1] = try alg.div(dG, t("mu"))
          df[k + 1][k] = try alg.mul(alg.mul(alg.mul(t("gg"), t("xi")), alg.pow(lq, alg.sub(t("xi"), alg.c(1)))), alg.sigmoid(zq))
        }
        k += 2
      case .opamp:
        let (target, _, dTarget) = try opampTarget(p, u[k])
        let rails = try softRails(target, v(p, "vmax"))
        f[k] = try alg.neg(alg.mul(alg.c(gOut), rails.v))
        if jacobian { df[k][k] = try alg.neg(alg.mul(alg.c(gOut), alg.mul(rails.slope, dTarget))) }
        k += 1
      case .resistor, .capacitor:
        k += 1
      }
    }
    return (f, df)
  }

  /// (exp(u), d exp(u)/du) with the exponential continued linearly past u = 30,
  /// as SPICE does (past 40): a capped exponential goes flat and Newton stalls.
  /// 30 keeps junction conductances inside float32 range on the GPU; converged
  /// solutions sit far below either limit.
  func expLinear(_ u: A.V) throws -> (e: A.V, de: A.V) {
    let eu = try alg.exp(alg.min(u, 30))
    return (try alg.mul(eu, alg.add(alg.c(1), alg.max(alg.sub(u, alg.c(30)), 0))), eu)
  }

  /// clamp(t, -m, m) = (|t + m| - |t - m|) / 2: a hard limit, for Newton steps.
  func clampRails(_ t: A.V, _ m: A.V) throws -> A.V {
    try alg.mul(alg.c(0.5), alg.sub(alg.abs(alg.add(t, m)), alg.abs(alg.sub(t, m))))
  }

  /// An op-amp's rails as a smooth clamp to +-m with corners w = m/100 wide:
  /// t - w softplus((t - m)/w) + w softplus((-t - m)/w), and its slope. A hard
  /// clamp's corner traps Newton in a 2-cycle (the railed side is flat, the
  /// linear side steep, and each linearization lands on the other side).
  func softRails(_ t: A.V, _ m: A.V) throws -> (v: A.V, slope: A.V) {
    let w = try alg.mul(alg.c(0.01), m)
    let hi = try alg.div(alg.sub(t, m), w), lo = try alg.div(alg.sub(alg.neg(t), m), w)
    let v = try alg.add(alg.sub(t, alg.mul(w, alg.softplus(hi))), alg.mul(w, alg.softplus(lo)))
    let slope = try alg.sub(alg.sub(alg.c(1), alg.sigmoid(hi)), alg.sigmoid(lo))
    return (v, slope)
  }

  /// The op-amp's unclamped output target, 1 inside the rails (0 outside), and
  /// d target / d(V+ - V-). Trapezoid: vo = vo_prev + T/2 (SR th + dvo_prev),
  /// th = tanh((V+ - V-) / Vlin), Vlin = SR / (2 pi GBW). At DC (no state) the
  /// output is vmax th: the open-loop gain until the rails.
  func opampTarget(_ p: Netlist.Part, _ vd: A.V) throws -> (target: A.V, inside: A.V, dTarget: A.V) {
    let sr = v(p, "sr"), vmax = v(p, "vmax")
    let vlin = try alg.div(sr, alg.mul(alg.c(2 * Double.pi), v(p, "gbw")))
    let th = try alg.tanh(alg.div(vd, vlin))
    let dth = try alg.div(alg.sub(alg.c(1), alg.mul(th, th)), vlin)
    let target: A.V, dTarget: A.V
    if let st = opampStates?[p.name] {
      let half = alg.c(0.5 * period)
      target = try alg.add(st.vo, alg.mul(half, alg.add(alg.mul(sr, th), st.dvo)))
      dTarget = try alg.mul(half, alg.mul(sr, dth))
    } else {
      target = try alg.mul(vmax, th)
      dTarget = try alg.mul(vmax, dth)
    }
    let inside = try alg.gt(vmax, alg.abs(target))
    return (target, inside, dTarget)
  }

  /// The op-amp output slope after a solved sample: SR th inside the rails, 0 on
  /// a rail (scaled by the smooth rails' slope).
  func opampSlope(_ p: Netlist.Part, _ vd: A.V) throws -> A.V {
    let (target, _, _) = try opampTarget(p, vd)
    let inside = try softRails(target, v(p, "vmax")).slope
    let sr = v(p, "sr")
    let vlin = try alg.div(sr, alg.mul(alg.c(2 * Double.pi), v(p, "gbw")))
    return try alg.mul(inside, alg.mul(sr, alg.tanh(alg.div(vd, vlin))))
  }

  /// Solves M X = B for several right-hand sides by Gaussian elimination without
  /// pivoting (these matrices have dominant diagonals), skipping zero entries.
  /// Multipliers that depend only on component values are the same graph nodes
  /// for every right-hand side, so they are computed once.
  func solve(_ mIn: [[A.V?]], _ bIn: [[A.V]]) throws -> [[A.V]] {
    var m = mIn, b = bIn
    let n = m.count
    for k in 0..<n {
      guard let pivot = m[k][k] else {
        throw LispError.invalidArgument("circuit: a node has no path to the rest of the circuit")
      }
      for i in (k + 1)..<n {
        guard let a = m[i][k] else { continue }
        let f = try alg.div(a, pivot)
        for c in (k + 1)..<n {
          guard let x = m[k][c] else { continue }
          let term = try alg.mul(f, x)
          m[i][c] = try m[i][c].map { try alg.sub($0, term) } ?? alg.neg(term)
        }
        for r in b.indices { b[r][i] = try alg.sub(b[r][i], alg.mul(f, b[r][k])) }
        m[i][k] = nil
      }
    }
    return try b.map { rhs in
      var x = Array(repeating: alg.c(0), count: n)
      for k in stride(from: n - 1, through: 0, by: -1) {
        var acc = rhs[k]
        for c in (k + 1)..<n { if let a = m[k][c] { acc = try alg.sub(acc, alg.mul(a, x[c])) } }
        x[k] = try alg.div(acc, m[k][k]!)
      }
      return x
    }
  }

  /// The linear network solved for the ports: v = V0 - Vf f, u = p - K f.
  ///
  /// Device ports that measure the same voltage up to sign (antiparallel diodes
  /// on one node) share one unknown: as separate unknowns they disagree during
  /// Newton (junction limiting holds one back while the other jumps), and on
  /// fast swings the iteration wanders off. `ports`/`vf`/currents stay per
  /// device port ("raw"); the unknowns u are the distinct ports.
  struct Network {
    let ports: [Port]  // raw device ports
    let map: [(k: Int, sign: Double)]  // raw port -> (distinct port, sign)
    let distinct: Int
    let v0: [A.V]  // node voltages with no device current
    let vf: [[A.V]]  // vf[r][n]: node n per unit current of raw port r
    let p: [A.V]  // distinct port voltages with no device current
    let k: [[A.V]]  // k[distinct][raw]
  }

  func network() throws -> Network {
    let ports = try ports()
    let (a, s) = try linear()
    let n = index.count
    var rhs: [[A.V]] = ports.map { port in
      var col = Array(repeating: alg.c(0), count: n)
      for (node, coef) in port.injection { if let i = index[node] { col[i] = coef } }
      return col
    }
    rhs.append(s)
    let sol = n == 0 ? rhs.map { _ in [A.V]() } : try solve(a, rhs)
    let vf = Array(sol.dropLast()), v0 = sol.last!
    // Distinct ports: terms normalized (merged by node, sorted, first coefficient positive).
    var keys: [[String: Double]] = []
    var map: [(k: Int, sign: Double)] = []
    for port in ports {
      var t: [String: Double] = [:]
      for (node, coef) in port.terms where index[node] != nil || fixed[node] != nil { t[node, default: 0] += coef }
      t = t.filter { $0.value != 0 }
      let first = t.keys.sorted().first.map { t[$0]! } ?? 1
      let sign: Double = first < 0 ? -1 : 1
      let norm = t.mapValues { $0 * sign }
      if let k = keys.firstIndex(of: norm) { map.append((k, sign)) }
      else { keys.append(norm); map.append((keys.count - 1, sign)) }
    }
    func voltage(of terms: [String: Double], _ nodes: [A.V], withFixed: Bool) throws -> A.V {
      var acc = alg.c(0)
      for (node, coef) in terms.sorted(by: { $0.key < $1.key }) {
        if let i = index[node] { acc = try alg.add(acc, alg.mul(alg.c(coef), nodes[i])) }
        else if withFixed, let fv = fixed[node] { acc = try alg.add(acc, alg.mul(alg.c(coef), fv)) }
      }
      return acc
    }
    let p = try keys.map { try voltage(of: $0, v0, withFixed: true) }
    let k = try keys.map { row in try ports.indices.map { c in try voltage(of: row, vf[c], withFixed: false) } }
    return Network(ports: ports, map: map, distinct: keys.count, v0: v0, vf: vf, p: p, k: k)
  }

  /// Raw device port voltages from the distinct unknowns.
  func rawVoltages(_ net: Network, _ u: [A.V]) throws -> [A.V] {
    try net.map.map { m in m.sign > 0 ? u[m.k] : try alg.neg(u[m.k]) }
  }

  /// Residual R(u) = p - K f(u) - u and (optionally) its Jacobian -K f'(u) - I,
  /// with f the raw device currents (also returned).
  func residual(_ net: Network, _ u: [A.V], jacobian: Bool, computeResidual: Bool = true) throws -> (r: [A.V], j: [[A.V?]], f: [A.V]) {
    let (f, df) = try currents(net.ports, rawVoltages(net, u), jacobian: jacobian)
    let n = u.count, raw = net.ports.count
    // df/du (raw x distinct): d f_r / d u_j = sum_r' df[r][r'] sign_r' [k(r') == j]
    var dfu: [[A.V?]] = Array(repeating: Array(repeating: nil, count: n), count: raw)
    if jacobian {
      for r in 0..<raw {
        for r2 in 0..<raw {
          guard let d = df[r][r2] else { continue }
          let m = net.map[r2]
          try accumulate(&dfu[r][m.k], m.sign > 0 ? d : alg.neg(d))
        }
      }
    }
    var res: [A.V] = []
    var j: [[A.V?]] = Array(repeating: Array(repeating: nil, count: n), count: n)
    for row in 0..<n {
      if computeResidual {
        var acc = try alg.sub(net.p[row], u[row])
        for c in 0..<raw { acc = try alg.sub(acc, alg.mul(net.k[row][c], f[c])) }
        res.append(acc)
      }
      if jacobian {
        j[row][row] = alg.c(-1)
        for c in 0..<n {
          var kd: A.V? = nil
          for r in 0..<raw { if let d = dfu[r][c] { try accumulate(&kd, alg.mul(net.k[row][r], d)) } }
          if let kd { j[row][c] = try alg.sub(j[row][c] ?? alg.c(0), kd) }
        }
      }
    }
    return (res, j, f)
  }

  /// Node voltages for raw port currents f: v = V0 - Vf f.
  /// When `only` is given, computes only those unknown node indices so unused
  /// nodes do not materialize dead tensor ops in the graph.
  func nodeVoltages(_ net: Network, _ f: [A.V], only: Set<Int>? = nil) throws -> [Int: A.V] {
    var x: [Int: A.V] = [:]
    for i in 0..<index.count {
      if let only, !only.contains(i) { continue }
      var acc = net.v0[i]
      for k in f.indices { acc = try alg.sub(acc, alg.mul(net.vf[k][i], f[k])) }
      x[i] = acc
    }
    return x
  }

  func voltage(_ node: String, _ x: [Int: A.V]) -> A.V {
    if let i = index[node] { return x[i] ?? alg.c(0) }
    return fixed[node] ?? alg.c(0)
  }

  /// Distinct port voltages with each junction capped at Vcrit + 0.2 V in its
  /// conducting direction (about an ampere through a small-signal junction, far
  /// beyond any circuit here): converged samples never reach it, and an
  /// unconverged one cannot turn into kilovolts through an exponential current.
  func guardJunctions(_ net: Network, _ u: [A.V]) throws -> [A.V] {
    var out = u
    var done = Set<String>()
    for (r, port) in net.ports.enumerated() {
      guard let jn = port.junction else { continue }
      let m = net.map[r]
      if done.contains("\(m.k):\(m.sign)") { continue }
      done.insert("\(m.k):\(m.sign)")
      let vc = try alg.mul(jn.nvt, alg.log(alg.div(jn.nvt, alg.mul(alg.c(2.0.squareRoot()), jn.isat))))
      let cap = try alg.add(vc, alg.c(0.2))
      // in the conducting coordinate w = sign u: w <= cap, i.e. min(w, cap)
      let w = try alg.mul(alg.c(m.sign), out[m.k])
      let capped = try alg.mul(alg.c(0.5), alg.sub(alg.add(w, cap), alg.abs(alg.sub(w, cap))))
      out[m.k] = try alg.mul(alg.c(m.sign), capped)
    }
    return out
  }

  /// Newton on the distinct ports from u. A port with junctions uses SPICE's
  /// logarithmic limiting in each direction a junction conducts (a step of more
  /// than 2 nVt toward conduction that ends beyond Vcrit = nVt ln(nVt / (sqrt(2)
  /// Is)) is compressed to base + nVt ln(1 + (u' - base)/nVt)); other ports move
  /// at most +-limit per step.
  func newton(_ net: Network, from u0: [A.V], iterations: Int, limit: Double,
              detach: (A.V) -> A.V = { $0 }) throws -> [A.V] {
    // per distinct port: (direction, nVt, Vcrit) of the junctions on it
    var junctions: [[(dir: Double, nvt: A.V, vcrit: A.V)]] = Array(repeating: [], count: net.distinct)
    for (r, port) in net.ports.enumerated() {
      guard let jn = port.junction else { continue }
      let m = net.map[r]
      if junctions[m.k].contains(where: { $0.dir == m.sign }) { continue }
      let vc = try alg.mul(jn.nvt, alg.log(alg.div(jn.nvt, alg.mul(alg.c(2.0.squareRoot()), jn.isat))))
      junctions[m.k].append((m.sign, jn.nvt, vc))
    }
    var tanhScale: [A.V?] = Array(repeating: nil, count: net.distinct)
    for (r, port) in net.ports.enumerated() where port.tanhScale != nil { tanhScale[net.map[r].k] = port.tanhScale }
    var u = u0
    for _ in 0..<iterations {
      let (r, j, _) = try residual(net, u, jacobian: true)
      let du = try solve(j, [r.map { try alg.neg($0) }])[0]
      u = try u.indices.map { i in
        if let vl = tanhScale[i] {
          // Newton in th = tanh(u / Vlin): dth = du (1 - th^2) / Vlin (exact Newton in
          // that coordinate), |th| <= 1 - 1e-5, back through atanh.
          let th = try alg.tanh(alg.div(u[i], vl))
          let next = try alg.add(th, alg.div(alg.mul(du[i], alg.sub(alg.c(1), alg.mul(th, th))), vl))
          let y = try alg.clamp(next, -(1 - 1e-5), 1 - 1e-5)
          let atanh = try alg.mul(alg.c(0.5), alg.log(alg.div(alg.add(alg.c(1), y), alg.sub(alg.c(1), y))))
          return detach(try alg.mul(vl, atanh))
        }
        if junctions[i].isEmpty { return detach(try alg.add(u[i], alg.clamp(du[i], -limit, limit))) }
        var next = try alg.add(u[i], du[i])
        for jn in junctions[i] {
          // in the junction's forward coordinate w = dir u
          let d = alg.c(jn.dir)
          let w0 = try alg.mul(d, u[i]), w1 = try alg.mul(d, next)
          let base = try alg.max(w0, 0)
          let arg = try alg.max(alg.add(alg.c(1), alg.div(alg.sub(w1, base), jn.nvt)), 1e-9)
          let compressed = try alg.add(base, alg.mul(jn.nvt, alg.log(arg)))
          let limitIt = try alg.mul(alg.gt(alg.sub(w1, w0), alg.mul(alg.c(2), jn.nvt)), alg.gt(w1, jn.vcrit))
          let w = try alg.add(alg.mul(limitIt, compressed), alg.mul(alg.sub(alg.c(1), limitIt), w1))
          next = try alg.mul(d, w)
        }
        return detach(next)
      }
    }
    return u
  }
}

/// Operating points by circuit source, shared across evaluations (a trainer
/// re-evaluates the patch every step).
enum CircuitOperatingPoints {
  private static let lock = NSLock()
  private static var cache: [String: (x: [Double], u: [Double], cap: [String: Double])] = [:]
  static func get(_ key: String) -> (x: [Double], u: [Double], cap: [String: Double])? {
    lock.lock(); defer { lock.unlock() }
    return cache[key]
  }
  static func set(_ key: String, _ value: (x: [Double], u: [Double], cap: [String: Double])) {
    lock.lock(); defer { lock.unlock() }
    cache[key] = value
  }
}

extension LispEvaluator {
  func evalCircuit(_ args: [ASTNode]) throws -> EvalResult {
    guard let inputAST = args.first else {
      throw LispError.invalidArgument("circuit takes (circuit INPUT PART... :output NODE)")
    }
    let net = try parseNetlist(Array(args.dropFirst()))
    let input = promoteToValue(try evaluateAST(inputAST))

    // Values: graph expressions, and their current numbers for the operating point.
    var graphValues: [String: EvalResult] = [:]
    var numbers: [String: Double]? = [:]
    func value(_ key: String, _ ast: ASTNode) throws {
      graphValues[key] = promoteToValue(try evaluateAST(ast))
      if let v = numericValue(ast) { numbers?[key] = v } else { numbers = nil }
    }
    for p in net.parts {
      for (k, ast) in p.values.sorted(by: { $0.key < $1.key }) { try value("\(p.name).\(k)", ast) }
    }
    for s in net.supplies { try value("supply.\(s.node)", s.value) }

    let unknowns = net.unknowns
    let index = Dictionary(uniqueKeysWithValues: unknowns.enumerated().map { ($1, $0) })
    let caps = net.capacitors
    let opamps = net.parts.filter { $0.kind == .opamp }

    // DC operating point (capacitors open), by source stepping + Newton on the ports.
    // It is the baseline the states are stored relative to, baked into the kernel
    // as constants, so it is computed once per circuit (from the values' first
    // numbers) and reused: recomputing it from a trainer's changing values would
    // change the kernel source, and recompile, every step. A stale baseline only
    // costs a short settling transient at the start of a run.
    let cacheKey = "\(args)"
    var opX = Array(repeating: 0.0, count: unknowns.count)
    var opU: [Double] = []
    var opCap: [String: Double] = [:]
    if let cached = CircuitOperatingPoints.get(cacheKey) {
      (opX, opU, opCap) = (cached.x, cached.u, cached.cap)
    } else if let numbers {
      let alg = NumericAlgebra()
      var fixed0: [String: Double] = ["gnd": 0, net.inputNode: 0]
      var u: [Double] = []
      var nodes: [Int: Double] = [:]
      for step in 1...20 {
        for s in net.supplies { fixed0[s.node] = numbers["supply.\(s.node)"]! * Double(step) / 20 }
        let eq = CircuitEquations(alg: alg, net: net, index: index, values: numbers, fixed: fixed0, companions: nil)
        let nw = try eq.network()
        if u.isEmpty { u = Array(repeating: 0, count: nw.distinct) }
        for _ in 0..<200 {
          let next = try eq.newton(nw, from: u, iterations: 1, limit: 10)
          let moved = zip(next, u).map { Swift.abs($0 - $1) }.max() ?? 0
          u = next
          if moved < 1e-12 { break }
        }
        nodes = try eq.nodeVoltages(nw, eq.residual(nw, u, jacobian: false).f)
      }
      opU = u
      for i in 0..<opX.count { opX[i] = nodes[i] ?? 0 }
      if ProcessInfo.processInfo.environment["DGEN_CIRCUIT_DEBUG"] != nil {
        FileHandle.standardError.write(Data("circuit operating point: \(zip(unknowns, opX).map { "\($0)=\($1)" }.joined(separator: " "))\n".utf8))
      }
      guard opX.allSatisfy(\.isFinite), opU.allSatisfy(\.isFinite) else {
        throw LispError.invalidArgument("circuit: the DC operating point did not converge")
      }
      for cap in caps {
        func v(_ n: String) -> Double { index[n].map { opX[$0] } ?? fixed0[n] ?? 0 }
        opCap[cap.name] = v(cap.nodes[0]) - v(cap.nodes[1])
      }
      CircuitOperatingPoints.set(cacheKey, (opX, opU, opCap))
    }

    // Per-sample state, stored as deviations from the operating point: Newton
    // start per port, (voltage, current) per capacitor, op-amp integrators.
    let lanes = batchLaneCount ?? dataset?.rows
    func makeState() -> (read: EvalResult, write: (EvalResult) throws -> Void) {
      if let lanes {
        let h = TensorHistory(shape: [lanes])
        let r = h.read()
        return (.signalTensor(r), { v in
          switch self.promoteToValue(v) {
          case .signalTensor(let st): _ = h.write(st)
          case .signal(let s): _ = h.write(Tensor([Float](repeating: 1, count: lanes)) * s)
          case .float(let f): _ = h.write(SignalTensor.lift(Tensor([Float](repeating: f, count: lanes))))
          case .tensor(let t): _ = h.write(SignalTensor.lift(t, broadcastTo: [lanes]))
          default: throw LispError.typeError("circuit: state must be numeric")
          }
        })
      }
      let h = Signal.history()
      return (.signal(h.read), { v in _ = h.write(try self.requireSignal(self.promoteToValue(v))) })
    }
    let g = GraphAlgebra(ev: self)
    let capStates = caps.map { cap in
      (v: makeState(), i: net.eulerCapacitors.contains(cap.name) ? nil : makeState())
    }
    let opampStates = opamps.map { _ in (vo: makeState(), dvo: makeState()) }

    let T = 1.0 / Double(DGenConfig.sampleRate)
    var fixed: [String: EvalResult] = ["gnd": .float(0), net.inputNode: input]
    var fixedD: [String: EvalResult] = ["gnd": .float(0), net.inputNode: g.detach(input)]
    for s in net.supplies {
      fixed[s.node] = graphValues["supply.\(s.node)"]!
      fixedD[s.node] = g.detach(graphValues["supply.\(s.node)"]!)
    }
    var companions: [String: (g: EvalResult, h: EvalResult)] = [:]
    var companionsD: [String: (g: EvalResult, h: EvalResult)] = [:]
    for (k, cap) in caps.enumerated() {
      // Trapezoid: i = g v - (g v_prev + i_prev), g = 2C/T. Backward Euler: g = C/T, i = g (v - v_prev).
      let euler = net.eulerCapacitors.contains(cap.name)
      let gc = try g.div(g.mul(g.c(euler ? 1 : 2), graphValues["\(cap.name).value"]!), g.c(T))
      let vPrev = try g.add(capStates[k].v.read, g.c(opCap[cap.name] ?? 0))
      let h = euler ? try g.mul(gc, vPrev) : try g.add(g.mul(gc, vPrev), capStates[k].i!.read)
      companions[cap.name] = (gc, h)
      companionsD[cap.name] = (g.detach(gc), g.detach(h))
    }
    var integrators: [String: (vo: EvalResult, dvo: EvalResult)] = [:]
    var integratorsD: [String: (vo: EvalResult, dvo: EvalResult)] = [:]
    for (k, op) in opamps.enumerated() {
      let rest = index[op.nodes[2]].map { opX[$0] } ?? 0
      let vo = try g.add(opampStates[k].vo.read, g.c(rest)), dvo = opampStates[k].dvo.read
      integrators[op.name] = (vo, dvo)
      integratorsD[op.name] = (g.detach(vo), g.detach(dvo))
    }
    var valuesD: [String: EvalResult] = [:]
    for (k, v) in graphValues.sorted(by: { $0.key < $1.key }) { valuesD[k] = g.detach(v) }
    let eq = CircuitEquations(alg: g, net: net, index: index, values: graphValues, fixed: fixed, companions: companions,
                              opampStates: integrators, period: T)
    let eqD = CircuitEquations(alg: g, net: net, index: index, values: valuesD, fixed: fixedD, companions: companionsD,
                               opampStates: integratorsD, period: T)
    let nw = try eq.network()
    // Detached network shares nw's solved p and K under detach instead of
    // running a second Gaussian elimination on detached inputs (v0/vf are unused
    // by eqD.newton and eqD.residual).
    let nwD = CircuitEquations<GraphAlgebra>.Network(
      ports: try eqD.ports(),
      map: nw.map,
      distinct: nw.distinct,
      v0: [],
      vf: [],
      p: nw.p.map { g.detach($0) },
      k: nw.k.map { row in row.map { g.detach($0) } }
    )
    let portStates = (0..<nw.distinct).map { _ in makeState() }

    // Newton under detach on the ports, from the previous sample's solution, then
    // one corrected step: residual with gradients, Jacobian detached.
    let start = try (0..<nw.distinct).map { i in
      g.detach(try g.add(portStates[i].read, g.c(i < opU.count ? opU[i] : 0)))
    }
    let ud: [EvalResult]
    if nw.distinct > 0 && ProcessInfo.processInfo.environment["DGEN_UNROLLED_NEWTON"] != "1" {
      let lazyGraph = LazyGraphContext.current
      var inputNodes: [NodeID] = []
      func addInput(_ r: EvalResult) throws -> Int {
        let idx = inputNodes.count
        switch promoteToValue(r) {
        case .float(let f): inputNodes.append(lazyGraph.constantNode(f))
        case .signal(let s): inputNodes.append(s.nodeId)
        case .tensor(let t): inputNodes.append(t.nodeId)
        case .signalTensor(let st): inputNodes.append(st.nodeId)
        default: throw LispError.typeError("circuit: newton input must be numeric")
        }
        return idx
      }
      for u in start { _ = try addInput(u) }
      for p in nwD.p { _ = try addInput(p) }
      for row in 0..<nwD.distinct {
        for col in 0..<nwD.ports.count {
          _ = try addInput(nwD.k[row][col])
        }
      }
      var devices: [CircuitNewtonSpec.Device] = []
      var k = 0
      while k < nwD.ports.count {
        let p = net.parts[nwD.ports[k].part]
        switch p.kind {
        case .diode:
          devices.append(
            .diode(
              rawPort: k,
              isIdx: try addInput(eqD.v(p, "is")),
              nvtIdx: try addInput(eqD.v(p, "nvt"))))
          k += 1
        case .bjt:
          devices.append(
            .bjt(
              rawPort: k,
              isIdx: try addInput(eqD.v(p, "is")),
              vtIdx: try addInput(eqD.v(p, "vt"))))
          k += 2
        case .triode:
          devices.append(
            .triode(
              rawPort: k,
              gIdx: try addInput(eqD.v(p, "g")),
              cIdx: try addInput(eqD.v(p, "c")),
              muIdx: try addInput(eqD.v(p, "mu")),
              gammaIdx: try addInput(eqD.v(p, "gamma")),
              ggIdx: try addInput(eqD.v(p, "gg")),
              cgIdx: try addInput(eqD.v(p, "cg")),
              xiIdx: try addInput(eqD.v(p, "xi")),
              ig0Idx: try addInput(eqD.v(p, "ig0"))))
          k += 2
        case .opamp:
          let st = integratorsD[p.name]!
          devices.append(
            .opamp(
              rawPort: k,
              srIdx: try addInput(eqD.v(p, "sr")),
              gbwIdx: try addInput(eqD.v(p, "gbw")),
              vmaxIdx: try addInput(eqD.v(p, "vmax")),
              voIdx: try addInput(st.vo),
              dvoIdx: try addInput(st.dvo)))
          k += 1
        case .resistor, .capacitor:
          k += 1
        }
      }
      var junctions: [CircuitNewtonSpec.JunctionEntry] = []
      var seenJn = Set<String>()
      for (r, port) in nwD.ports.enumerated() {
        guard let jn = port.junction else { continue }
        let m = nwD.map[r]
        let key = "\(m.k):\(m.sign)"
        if seenJn.insert(key).inserted {
          junctions.append(
            .init(
              distinctPort: m.k,
              dir: Float(m.sign),
              nvtIdx: try addInput(jn.nvt),
              isIdx: try addInput(jn.isat)))
        }
      }
      var tanhPorts: [CircuitNewtonSpec.TanhPortEntry] = []
      var seenTanh = Set<Int>()
      for (r, port) in nwD.ports.enumerated() where port.tanhScale != nil {
        let m = nwD.map[r]
        if seenTanh.insert(m.k).inserted {
          let p = net.parts[port.part]
          tanhPorts.append(
            .init(
              distinctPort: m.k,
              srIdx: try addInput(eqD.v(p, "sr")),
              gbwIdx: try addInput(eqD.v(p, "gbw"))))
        }
      }
      let spec = CircuitNewtonSpec(
        distinctPorts: nwD.distinct,
        rawPorts: nwD.ports.count,
        portMap: nwD.map.map { .init(k: $0.k, sign: Float($0.sign)) },
        devices: devices,
        junctions: junctions,
        tanhPorts: tanhPorts,
        iterations: net.iterations,
        limit: 20,
        period: Float(T),
        gOut: Float(eqD.gOut))
      if let lanes {
        ud = lazyGraph.circuitNewtonBatched(spec: spec, inputs: inputNodes, shape: [lanes]).map {
          .signalTensor($0)
        }
      } else {
        ud = lazyGraph.circuitNewtonScalar(spec: spec, inputs: inputNodes).map { .signal($0) }
      }
    } else {
      ud = try eqD.newton(nwD, from: start, iterations: net.iterations, limit: 20, detach: g.detach)
    }
    let us: [EvalResult]
    if nw.distinct == 0 {
      us = []
    } else {
      let (rFull, _, _) = try eq.residual(nw, ud, jacobian: false)
      let (_, jDet, _) = try eqD.residual(nwD, ud, jacobian: true, computeResidual: false)
      let du = try eqD.solve(jDet, [rFull.map { try g.neg($0) }])[0]
      us = try ud.indices.map { i in try g.add(ud[i], du[i]) }
    }
    let (fs, _) = try eq.currents(nw.ports, eq.rawVoltages(nw, eq.guardJunctions(nw, us)), jacobian: false)
    var neededNodes = Set<Int>()
    for cap in caps {
      if let i = index[cap.nodes[0]] { neededNodes.insert(i) }
      if let i = index[cap.nodes[1]] { neededNodes.insert(i) }
    }
    for op in opamps { if let i = index[op.nodes[2]] { neededNodes.insert(i) } }
    for outNode in net.output { if let i = index[outNode] { neededNodes.insert(i) } }
    let xs = try eq.nodeVoltages(nw, fs, only: neededNodes)

    // Advance the states.
    for i in 0..<nw.distinct { try portStates[i].write(g.sub(us[i], g.c(i < opU.count ? opU[i] : 0))) }
    for (k, cap) in caps.enumerated() {
      let v = try g.sub(eq.voltage(cap.nodes[0], xs), eq.voltage(cap.nodes[1], xs))
      try capStates[k].v.write(g.sub(v, g.c(opCap[cap.name] ?? 0)))
      if let iState = capStates[k].i {
        let comp = companions[cap.name]!
        try iState.write(g.sub(g.mul(comp.g, v), comp.h))
      }
    }
    var portOf: [Int: Int] = [:]
    for (i, port) in nw.ports.enumerated() where net.parts[port.part].kind == .opamp { portOf[port.part] = i }
    for (k, op) in opamps.enumerated() {
      let rest = index[op.nodes[2]].map { opX[$0] } ?? 0
      let partIndex = net.parts.firstIndex { $0.name == op.name }!
      try opampStates[k].vo.write(g.sub(eq.voltage(op.nodes[2], xs), g.c(rest)))
      let m = nw.map[portOf[partIndex]!]
      try opampStates[k].dvo.write(eq.opampSlope(op, m.sign > 0 ? us[m.k] : g.neg(us[m.k])))
    }
    switch net.output.count {
    case 1: return eq.voltage(net.output[0], xs)
    case 2: return try g.sub(eq.voltage(net.output[0], xs), eq.voltage(net.output[1], xs))
    default: throw LispError.invalidArgument("circuit needs :output NODE or :output (A B)")
    }
  }

  func parseNetlist(_ items: [ASTNode]) throws -> Netlist {
    var net = Netlist()
    func atom(_ n: ASTNode, _ what: String) throws -> String {
      guard case .atom(let a) = n else { throw LispError.invalidArgument("circuit: \(what) must be a name") }
      return unquote(a)
    }
    var i = 0
    while i < items.count {
      let item = items[i]
      if case .atom(let key) = item, key.hasPrefix(":") {
        guard i + 1 < items.count else { throw LispError.invalidArgument("circuit: \(key) needs a value") }
        let v = items[i + 1]
        switch key {
        case ":input": net.inputNode = try atom(v, ":input")
        case ":output":
          if case .list(let pair) = v { net.output = try pair.map { try atom($0, ":output") } }
          else { net.output = [try atom(v, ":output")] }
        case ":iterations":
          guard case .atom(let s) = v, let n = Int(s), n >= 1 else { throw LispError.invalidArgument("circuit: :iterations must be a positive integer") }
          net.iterations = n
        default: throw LispError.invalidArgument("circuit: unknown option \(key)")
        }
        i += 2
        continue
      }
      guard case .list(let el) = item, case .atom(let head)? = el.first else {
        throw LispError.invalidArgument("circuit: expected a part like (resistor R1 a b 1000)")
      }
      /// Positional names/values, then :key value pairs.
      func split(_ rest: ArraySlice<ASTNode>) throws -> ([ASTNode], [String: ASTNode]) {
        var pos: [ASTNode] = [], kv: [String: ASTNode] = [:]
        var k = rest.startIndex
        while k < rest.endIndex {
          if case .atom(let a) = rest[k], a.hasPrefix(":") {
            guard k + 1 < rest.endIndex else { throw LispError.invalidArgument("circuit: \(a) needs a value") }
            kv[String(a.dropFirst()).lowercased()] = rest[k + 1]
            k += 2
          } else { pos.append(rest[k]); k += 1 }
        }
        return (pos, kv)
      }
      let (pos, kv) = try split(el.dropFirst())
      switch head {
      case "resistor", "capacitor":
        guard pos.count == 4 else { throw LispError.invalidArgument("circuit: (\(head) NAME A B VALUE)") }
        let name = try atom(pos[0], "part name")
        for (k, v) in kv {
          guard head == "capacitor", k == "method", case .atom(let m) = v, ["trapezoid", "euler"].contains(m) else {
            throw LispError.invalidArgument("circuit: \(head) \(name) has no :\(k) (capacitors take :method trapezoid|euler)")
          }
          if m == "euler" { net.eulerCapacitors.insert(name) }
        }
        net.parts.append(.init(kind: head == "resistor" ? .resistor : .capacitor, name: name,
                               nodes: [try atom(pos[1], "node"), try atom(pos[2], "node")], values: ["value": pos[3]]))
      case "diode":
        guard pos.count == 3 else { throw LispError.invalidArgument("circuit: (diode NAME ANODE CATHODE [:is .. :nvt ..])") }
        var vals = Netlist.diodeDefaults.mapValues { ASTNode.atom(String($0)) }
        for (k, v) in kv { guard vals[k] != nil else { throw LispError.invalidArgument("circuit: diode has no :\(k)") }; vals[k] = v }
        net.parts.append(.init(kind: .diode, name: try atom(pos[0], "part name"),
                               nodes: [try atom(pos[1], "node"), try atom(pos[2], "node")], values: vals))
      case "triode":
        guard pos.count == 4 else { throw LispError.invalidArgument("circuit: (triode NAME GRID PLATE CATHODE [:mu ..])") }
        var vals = Netlist.triodeDefaults.mapValues { ASTNode.atom(String($0)) }
        for (k, v) in kv { guard vals[k] != nil else { throw LispError.invalidArgument("circuit: triode has no :\(k)") }; vals[k] = v }
        net.parts.append(.init(kind: .triode, name: try atom(pos[0], "part name"),
                               nodes: try pos[1...3].map { try atom($0, "node") }, values: vals))
      case "opamp":
        guard pos.count == 4 else { throw LispError.invalidArgument("circuit: (opamp NAME PLUS MINUS OUT [:sr .. :gbw .. :vmax ..])") }
        var vals = Netlist.opampDefaults.mapValues { ASTNode.atom(String($0)) }
        for (k, v) in kv { guard vals[k] != nil else { throw LispError.invalidArgument("circuit: opamp has no :\(k)") }; vals[k] = v }
        net.parts.append(.init(kind: .opamp, name: try atom(pos[0], "part name"),
                               nodes: try pos[1...3].map { try atom($0, "node") }, values: vals))
      case "bjt":
        guard pos.count == 4 else { throw LispError.invalidArgument("circuit: (bjt NAME BASE COLLECTOR EMITTER [:type npn|pnp :is .. :bf .. :br .. :vt ..])") }
        let name = try atom(pos[0], "part name")
        var vals = Netlist.bjtDefaults.mapValues { ASTNode.atom(String($0)) }
        for (k, v) in kv {
          if k == "type" {
            guard case .atom(let t) = v, t == "npn" || t == "pnp" else { throw LispError.invalidArgument("circuit: bjt :type is npn or pnp") }
            if t == "pnp" { net.pnp.insert(name) }
            continue
          }
          guard vals[k] != nil else { throw LispError.invalidArgument("circuit: bjt has no :\(k)") }
          vals[k] = v
        }
        net.parts.append(.init(kind: .bjt, name: name, nodes: try pos[1...3].map { try atom($0, "node") }, values: vals))
      case "supply":
        guard pos.count == 2 else { throw LispError.invalidArgument("circuit: (supply NODE VOLTS)") }
        net.supplies.append((try atom(pos[0], "node"), pos[1]))
      default:
        throw LispError.invalidArgument("circuit: unknown part \(head)")
      }
      i += 1
    }
    if net.output.isEmpty { throw LispError.invalidArgument("circuit needs :output NODE or :output (A B)") }
    return net
  }

  /// The current number of a value expression: literals, + - * /, exp/log/sqrt/pow,
  /// and (learn ...) (its file, trainer leaf or INIT). Nil when it is not numeric.
  func numericValue(_ ast: ASTNode) -> Double? {
    switch ast {
    case .atom(let a): return Double(a)
    case .list(let el):
      guard case .atom(let head)? = el.first else { return nil }
      let args = el.dropFirst()
      switch head {
      case "learn":
        guard let nameAST = args.first, (try? evaluateAST(ast)) != nil else { return nil }
        let name: String
        switch nameAST {
        case .atom(let raw): name = unquote(raw)
        case .list(let parts):
          name = parts.compactMap { if case .atom(let r) = $0 { return unquote(r) } else { return nil } }.joined()
        }
        return learnedNumbers[name]
      case "detach": return args.first.flatMap(numericValue)
      case "exp", "log", "sqrt":
        guard args.count == 1, let x = numericValue(args.first!) else { return nil }
        return head == "exp" ? Foundation.exp(x) : head == "log" ? Foundation.log(x) : x.squareRoot()
      case "pow":
        guard args.count == 2, let a = numericValue(args.first!), let b = numericValue(args.last!) else { return nil }
        return Foundation.pow(a, b)
      case "+", "-", "*", "/":
        let xs = args.map(numericValue)
        guard !xs.isEmpty, xs.allSatisfy({ $0 != nil }) else { return nil }
        let v = xs.map { $0! }
        if head == "-" && v.count == 1 { return -v[0] }
        return v.dropFirst().reduce(v[0]) { a, b in
          head == "+" ? a + b : head == "-" ? a - b : head == "*" ? a * b : a / b
        }
      default: return nil
      }
    }
  }
}
