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
//   (opamp     NAME PLUS MINUS OUT [:sr V/s :gbw Hz :vmax V])  slew-limited macromodel
//   (supply    NODE VOLTS)
//
// Nodes are names; `gnd` is ground and the input node (default `in`) is driven
// by INPUT. Values are expressions, so `(learn ...)` makes a component value a
// trainable parameter. Each sample solves the nodal equations: capacitors are
// trapezoidal companions (a conductance 2C/T plus a history source), nonlinear
// devices are linearized by Newton steps run under `detach` from the previous
// sample's solution, and one final corrected step x - J^-1 F(x) with J detached
// carries the exact implicit-function gradient into every value. States start
// at the DC operating point, solved numerically at evaluation time from the
// values' current numbers (literals, arithmetic, learn).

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
}

extension CircuitAlgebra {
  func neg(_ a: V) throws -> V { try sub(c(0), a) }
  /// log(1 + e^z) without overflow.
  func softplus(_ z: V) throws -> V {
    try add(max(z, 0), log(add(c(1), exp(neg(abs(z))))))
  }
  func sigmoid(_ z: V) throws -> V { try div(c(1), add(c(1), exp(neg(z)))) }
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
}

struct GraphAlgebra: CircuitAlgebra {
  let ev: LispEvaluator
  func c(_ x: Double) -> EvalResult { .float(Float(x)) }
  func add(_ a: EvalResult, _ b: EvalResult) throws -> EvalResult { try ev.applyBinaryOp(a, b, op: "+") }
  func sub(_ a: EvalResult, _ b: EvalResult) throws -> EvalResult { try ev.applyBinaryOp(a, b, op: "-") }
  func mul(_ a: EvalResult, _ b: EvalResult) throws -> EvalResult { try ev.applyBinaryOp(a, b, op: "*") }
  func div(_ a: EvalResult, _ b: EvalResult) throws -> EvalResult { try ev.applyBinaryOp(a, b, op: "/") }
  func exp(_ a: EvalResult) throws -> EvalResult { try ev.applyUnaryMath(a, fn: "exp") }
  func log(_ a: EvalResult) throws -> EvalResult { try ev.applyUnaryMath(a, fn: "log") }
  func abs(_ a: EvalResult) throws -> EvalResult { try ev.applyUnaryMath(a, fn: "abs") }
  func min(_ a: EvalResult, _ b: Double) throws -> EvalResult { try ev.applyBinaryOp(a, .float(Float(b)), op: "min") }
  func max(_ a: EvalResult, _ b: Double) throws -> EvalResult { try ev.applyBinaryOp(a, .float(Float(b)), op: "max") }
  func tanh(_ a: EvalResult) throws -> EvalResult { try ev.applyUnaryMath(a, fn: "tanh") }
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
  enum Kind { case resistor, capacitor, diode, triode, opamp }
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
  var iterations = 8
  /// Capacitors integrated by backward Euler (stiff branches the trapezoid rings on).
  var eulerCapacitors: Set<String> = []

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
  /// Slew-limited op-amp macromodel: dVo/dt = SR tanh((V+ - V-) / (SR / 2 pi GBW)), |Vo| <= vmax.
  static let opampDefaults: [String: Double] = ["sr": 0.3e6, "gbw": 1e6, "vmax": 3.5]
}

/// One sample's nodal equations in algebra `A`: F(x) = A x - s + I(x), where
/// A and s hold the linear parts (resistors, capacitor companions, fixed node
/// voltages) and I the currents of the nonlinear devices.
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

  /// Output nodes of op-amps: their equation is the op-amp's, not current balance.
  var opampOutputs: Set<Int> {
    Set(net.parts.filter { $0.kind == .opamp }.compactMap { index[$0.nodes[2]] })
  }

  /// Unknown nodes a nonlinear device touches: the only ones Newton iterates on.
  var deviceNodes: [Int] {
    var out: [Int] = []
    for p in net.parts where p.kind == .diode || p.kind == .triode || p.kind == .opamp {
      for n in p.nodes { if let i = index[n], !out.contains(i) { out.append(i) } }
    }
    return out.sorted()
  }

  func voltage(_ node: String, _ x: [Int: A.V]) -> A.V {
    if let i = index[node] { return x[i] ?? alg.c(0) }
    return fixed[node] ?? alg.c(0)
  }

  private func accumulate(_ slot: inout A.V?, _ v: A.V) throws {
    slot = try slot.map { try alg.add($0, v) } ?? v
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
        else { try accumulate(&s[i], alg.mul(g, voltage(w, [:]))) }
      }
      if let h {
        if let i = index[p] { try accumulate(&s[i], h) }
        if let j = index[q] { try accumulate(&s[j], alg.neg(h)) }
      }
    }
    for p in net.parts {
      switch p.kind {
      case .resistor:
        try stamp(p.nodes[0], p.nodes[1], alg.div(alg.c(1), values["\(p.name).value"]!))
      case .capacitor:
        guard let comp = companions?[p.name] else { continue }  // open at DC
        try stamp(p.nodes[0], p.nodes[1], comp.g, inject: comp.h)
      case .diode, .triode, .opamp:
        continue
      }
    }
    // An op-amp output's row is the op-amp equation (devices()), not current balance.
    for o in opampOutputs {
      a[o] = Array(repeating: nil, count: n)
      s[o] = nil
    }
    return (a, s.map { $0 ?? alg.c(0) })
  }

  /// Device currents leaving each unknown node, and their Jacobian, at x.
  func devices(_ x: [Int: A.V], jacobian: Bool) throws -> (f: [Int: A.V], j: [Int: [Int: A.V]]) {
    var f: [Int: A.V] = [:]
    var j: [Int: [Int: A.V]] = [:]
    func addF(_ node: String, _ v: A.V) throws {
      guard let i = index[node] else { return }
      f[i] = try f[i].map { try alg.add($0, v) } ?? v
    }
    func addJ(_ row: String, _ col: String, _ v: A.V) throws {
      guard jacobian, let r = index[row], let c = index[col] else { return }
      j[r, default: [:]][c] = try j[r]?[c].map { try alg.add($0, v) } ?? v
    }
    for p in net.parts {
      switch p.kind {
      case .resistor, .capacitor:
        continue
      case .opamp:
        let out = p.nodes[2]
        let (target, inside, dTarget) = try opampTarget(p, x)
        // The output follows the integrator, clamped to the rails.
        try addF(out, alg.sub(voltage(out, x), clampRails(target, values["\(p.name).vmax"]!)))
        if jacobian {
          let d = try alg.mul(inside, dTarget)
          try addJ(out, out, alg.c(1))
          try addJ(out, p.nodes[0], alg.neg(d))
          try addJ(out, p.nodes[1], d)
        }
      case .diode:
        let a = p.nodes[0], k = p.nodes[1]
        let isat = values["\(p.name).is"]!, nvt = values["\(p.name).nvt"]!
        // exp continued linearly past u = 40 (as SPICE does): a capped exponential
        // goes flat, and Newton then stalls at an impossible junction voltage.
        let u = try alg.div(alg.sub(voltage(a, x), voltage(k, x)), nvt)
        let eu = try alg.exp(alg.min(u, 40))
        let e = try alg.mul(eu, alg.add(alg.c(1), alg.max(alg.sub(u, alg.c(40)), 0)))
        let i = try alg.mul(isat, alg.sub(e, alg.c(1))), g = try alg.div(alg.mul(isat, eu), nvt)
        try addF(a, i); try addF(k, alg.neg(i))
        try addJ(a, a, g); try addJ(k, k, g); try addJ(a, k, alg.neg(g)); try addJ(k, a, alg.neg(g))
      case .triode:
        let gNode = p.nodes[0], pNode = p.nodes[1], kNode = p.nodes[2]
        func t(_ key: String) -> A.V { values["\(p.name).\(key)"]! }
        let vk = voltage(kNode, x)
        let vgk = try alg.sub(voltage(gNode, x), vk)
        let vak = try alg.sub(voltage(pNode, x), vk)
        // Plate (cathode) current: Ik = G (softplus(C (Vak/mu + Vgk)) / C)^gamma
        let z = try alg.mul(t("c"), alg.add(alg.div(vak, t("mu")), vgk))
        let l = try alg.div(alg.softplus(z), t("c"))
        let ik = try alg.mul(t("g"), alg.pow(l, t("gamma")))
        // Grid current: Ig = Gg (softplus(Cg Vgk) / Cg)^xi + Ig0
        let zq = try alg.mul(t("cg"), vgk)
        let lq = try alg.div(alg.softplus(zq), t("cg"))
        let ig = try alg.add(alg.mul(t("gg"), alg.pow(lq, t("xi"))), t("ig0"))
        try addF(pNode, alg.sub(ik, ig)); try addF(gNode, ig); try addF(kNode, alg.neg(ik))
        if jacobian {
          let dikG = try alg.mul(alg.mul(alg.mul(t("g"), t("gamma")), alg.pow(l, alg.sub(t("gamma"), alg.c(1)))), alg.sigmoid(z))
          let dikA = try alg.div(dikG, t("mu"))
          let digG = try alg.mul(alg.mul(alg.mul(t("gg"), t("xi")), alg.pow(lq, alg.sub(t("xi"), alg.c(1)))), alg.sigmoid(zq))
          // d/d(node voltages): Vgk = Vg - Vk, Vak = Vp - Vk
          let diaG = try alg.sub(dikG, digG), diaA = dikA
          try addJ(pNode, gNode, diaG); try addJ(pNode, pNode, diaA)
          try addJ(pNode, kNode, alg.neg(alg.add(diaG, diaA)))
          try addJ(gNode, gNode, digG); try addJ(gNode, kNode, alg.neg(digG))
          try addJ(kNode, gNode, alg.neg(dikG)); try addJ(kNode, pNode, alg.neg(dikA))
          try addJ(kNode, kNode, alg.add(dikG, dikA))
        }
      }
    }
    return (f, j)
  }

  /// clamp(t, -m, m) = (|t + m| - |t - m|) / 2.
  func clampRails(_ t: A.V, _ m: A.V) throws -> A.V {
    try alg.mul(alg.c(0.5), alg.sub(alg.abs(alg.add(t, m)), alg.abs(alg.sub(t, m))))
  }

  /// The op-amp's unclamped output target, 1 inside the rails (0 outside), and
  /// d target / d(V+ - V-). Trapezoid: vo = vo_prev + T/2 (SR th + dvo_prev),
  /// th = tanh((V+ - V-) / Vlin), Vlin = SR / (2 pi GBW). At DC (no state) the
  /// output is vmax th: the open-loop gain until the rails.
  func opampTarget(_ p: Netlist.Part, _ x: [Int: A.V]) throws -> (target: A.V, inside: A.V, dTarget: A.V) {
    func o(_ key: String) -> A.V { values["\(p.name).\(key)"]! }
    let sr = o("sr"), vmax = o("vmax")
    let vlin = try alg.div(sr, alg.mul(alg.c(2 * Double.pi), o("gbw")))
    let th = try alg.tanh(alg.div(alg.sub(voltage(p.nodes[0], x), voltage(p.nodes[1], x)), vlin))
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
    // 1 when |target| < vmax: (sign(vmax - |t|) + 1) / 2 written with abs.
    let margin = try alg.sub(vmax, alg.abs(target))
    let inside = try alg.div(alg.add(margin, alg.abs(margin)), alg.add(alg.mul(alg.c(2), alg.abs(margin)), alg.c(1e-30)))
    return (target, inside, dTarget)
  }

  /// The op-amp output slope after a solved sample: SR th inside the rails, 0 on a rail.
  func opampSlope(_ p: Netlist.Part, _ x: [Int: A.V]) throws -> A.V {
    let (_, inside, _) = try opampTarget(p, x)
    let sr = values["\(p.name).sr"]!
    let vlin = try alg.div(sr, alg.mul(alg.c(2 * Double.pi), values["\(p.name).gbw"]!))
    let th = try alg.tanh(alg.div(alg.sub(voltage(p.nodes[0], x), voltage(p.nodes[1], x)), vlin))
    return try alg.mul(inside, alg.mul(sr, th))
  }

  /// Solves M X = B for several right-hand sides by Gaussian elimination without
  /// pivoting (these nodal matrices have dominant positive diagonals), skipping
  /// zero entries. Multipliers that depend only on component values are the
  /// same graph nodes for every right-hand side, so they are computed once.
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
          guard let v = m[k][c] else { continue }
          let term = try alg.mul(f, v)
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

  /// The linear nodes eliminated: x_L = p - M x_N, and the reduced device-node
  /// system K x_N - q + I(x_N) = 0. M and K depend only on component values.
  struct Reduced {
    let nodes: [Int]  // device nodes N
    let others: [Int]  // linear nodes L
    let k: [[A.V?]]
    let q: [A.V]
    let p: [A.V]
    let m: [[A.V]]  // m[c][r]: column c (device node) of M, row r (linear node)
  }

  func reduce() throws -> Reduced {
    let (a, s) = try linear()
    let nN = deviceNodes, nL = (0..<index.count).filter { !nN.contains($0) }
    let aLL = nL.map { r in nL.map { c in a[r][c] } }
    // Right-hand sides: the columns of A_LN, then s_L.
    var rhs = nN.map { c in nL.map { r in a[r][c] ?? alg.c(0) } }
    rhs.append(nL.map { s[$0] })
    let sol = nL.isEmpty ? rhs.map { _ in [A.V]() } : try solve(aLL, rhs)
    let mCols = Array(sol.dropLast()), p = sol.last!
    var k: [[A.V?]] = nN.map { r in nN.map { c in a[r][c] } }
    var q: [A.V] = nN.map { s[$0] }
    for (ri, r) in nN.enumerated() {
      for (li, l) in nL.enumerated() {
        guard let anl = a[r][l] else { continue }
        for ci in nN.indices {
          let term = try alg.mul(anl, mCols[ci][li])
          k[ri][ci] = try k[ri][ci].map { try alg.sub($0, term) } ?? alg.neg(term)
        }
        q[ri] = try alg.sub(q[ri], alg.mul(anl, p[li]))
      }
    }
    return Reduced(nodes: nN, others: nL, k: k, q: q, p: p, m: mCols)
  }

  /// Residual and (optionally) Jacobian of the reduced system at device-node voltages xN.
  func reducedResidual(_ red: Reduced, _ xN: [A.V], jacobian: Bool) throws -> (f: [A.V], j: [[A.V?]]) {
    var x: [Int: A.V] = [:]
    for (i, node) in red.nodes.enumerated() { x[node] = xN[i] }
    let dev = try devices(x, jacobian: jacobian)
    var f: [A.V] = []
    var j = red.k
    for (ri, r) in red.nodes.enumerated() {
      var acc = try alg.neg(red.q[ri])
      for (ci, kv) in red.k[ri].enumerated() { if let kv { acc = try alg.add(acc, alg.mul(kv, xN[ci])) } }
      if let d = dev.f[r] { acc = try alg.add(acc, d) }
      f.append(acc)
      if jacobian, let row = dev.j[r] {
        for (ci, c) in red.nodes.enumerated() {
          if let d = row[c] { j[ri][ci] = try j[ri][ci].map { try alg.add($0, d) } ?? d }
        }
      }
    }
    return (f, j)
  }

  /// All unknown voltages from the device-node voltages.
  func expand(_ red: Reduced, _ xN: [A.V]) throws -> [Int: A.V] {
    var x: [Int: A.V] = [:]
    for (i, node) in red.nodes.enumerated() { x[node] = xN[i] }
    for (li, node) in red.others.enumerated() {
      var v = red.p[li]
      for ci in red.nodes.indices { v = try alg.sub(v, alg.mul(red.m[ci][li], xN[ci])) }
      x[node] = v
    }
    return x
  }

  /// Newton on the reduced system from xN: `iterations` steps with each update
  /// clamped to +-limit volts.
  func newton(_ red: Reduced, from xN: [A.V], iterations: Int, limit: Double,
              detach: (A.V) -> A.V = { $0 }) throws -> [A.V] {
    // Diode nodes take soft-limited steps,
    // dx / (1 + |dx| / 0.3 V), like SPICE's junction limiting: a full Newton step
    // into conduction overshoots, and the way back down an exponential is slow.
    var junction = Set<Int>()
    for p in net.parts {
      if p.kind == .diode { p.nodes.compactMap { index[$0] }.forEach { junction.insert($0) } }
    }
    var x = xN
    for _ in 0..<iterations {
      let (f, j) = try reducedResidual(red, x, jacobian: true)
      let dx = try solve(j, [f.map { try alg.neg($0) }])[0]
      x = try x.indices.map { i in
        let step = junction.contains(red.nodes[i])
          ? try alg.div(dx[i], alg.add(alg.c(1), alg.div(alg.abs(dx[i]), alg.c(0.3))))
          : try alg.clamp(dx[i], -limit, limit)
        return detach(try alg.add(x[i], step))
      }
    }
    return x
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
      for (k, ast) in p.values { try value("\(p.name).\(k)", ast) }
    }
    for s in net.supplies { try value("supply.\(s.node)", s.value) }

    let unknowns = net.unknowns
    let index = Dictionary(uniqueKeysWithValues: unknowns.enumerated().map { ($1, $0) })
    let caps = net.capacitors

    // DC operating point (capacitors open), by source stepping + damped Newton.
    var opX = Array(repeating: 0.0, count: unknowns.count)
    var opCap: [String: Double] = [:]
    if let numbers {
      let alg = NumericAlgebra()
      var fixed0: [String: Double] = ["gnd": 0, net.inputNode: 0]
      var xN: [Double] = []
      var full: [Int: Double] = [:]
      for step in 1...20 {
        for s in net.supplies { fixed0[s.node] = numbers["supply.\(s.node)"]! * Double(step) / 20 }
        let eq = CircuitEquations(alg: alg, net: net, index: index, values: numbers, fixed: fixed0, companions: nil)
        let red = try eq.reduce()
        if xN.isEmpty { xN = Array(repeating: 0, count: red.nodes.count) }
        for _ in 0..<200 {
          let next = try eq.newton(red, from: xN, iterations: 1, limit: 10)
          let moved = zip(next, xN).map { Swift.abs($0 - $1) }.max() ?? 0
          xN = next
          if moved < 1e-10 { break }
        }
        full = try eq.expand(red, xN)
      }
      for i in 0..<opX.count { opX[i] = full[i] ?? 0 }
      for cap in caps {
        func v(_ n: String) -> Double { index[n].map { opX[$0] } ?? fixed0[n] ?? 0 }
        opCap[cap.name] = v(cap.nodes[0]) - v(cap.nodes[1])
      }
    }

    // Per-sample state: Newton start per device node, (voltage, current) per capacitor,
    // stored as deviations from the operating point.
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
    // Only device nodes need a Newton starting point; linear nodes follow from them.
    let deviceNodes = CircuitEquations(alg: g, net: net, index: index, values: [:], fixed: [:], companions: nil).deviceNodes
    let nodeStates = Dictionary(uniqueKeysWithValues: deviceNodes.map { ($0, makeState()) })
    let capStates = caps.map { _ in (v: makeState(), i: makeState()) }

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
      let h = euler ? try g.mul(gc, vPrev) : try g.add(g.mul(gc, vPrev), capStates[k].i.read)
      companions[cap.name] = (gc, h)
      companionsD[cap.name] = (g.detach(gc), g.detach(h))
    }
    let valuesD = graphValues.mapValues { g.detach($0) }
    let opamps = net.parts.filter { $0.kind == .opamp }
    let opampStates = opamps.map { _ in (vo: makeState(), dvo: makeState()) }
    var integrators: [String: (vo: EvalResult, dvo: EvalResult)] = [:]
    var integratorsD: [String: (vo: EvalResult, dvo: EvalResult)] = [:]
    for (k, op) in opamps.enumerated() {
      let rest = index[op.nodes[2]].map { opX[$0] } ?? 0
      let vo = try g.add(opampStates[k].vo.read, g.c(rest)), dvo = opampStates[k].dvo.read
      integrators[op.name] = (vo, dvo)
      integratorsD[op.name] = (g.detach(vo), g.detach(dvo))
    }
    let eq = CircuitEquations(alg: g, net: net, index: index, values: graphValues, fixed: fixed, companions: companions,
                              opampStates: integrators, period: T)
    let eqD = CircuitEquations(alg: g, net: net, index: index, values: valuesD, fixed: fixedD, companions: companionsD,
                               opampStates: integratorsD, period: T)

    // Newton under detach on the device nodes, from the previous sample's solution,
    // then one corrected step: residual with gradients, Jacobian detached.
    let red = try eq.reduce(), redD = try eqD.reduce()
    // Start from the previous sample's solution; an op-amp output starts from the
    // integrator's prediction vo + T dvo (its tanh is too steep to start flat).
    var predicted: [Int: EvalResult] = [:]
    for op in opamps {
      if let o = index[op.nodes[2]], let st = integratorsD[op.name] {
        predicted[o] = try g.add(st.vo, g.mul(g.c(T), st.dvo))
      }
    }
    let start = try red.nodes.map { i in
      g.detach(try predicted[i] ?? g.add(nodeStates[i]!.read, g.c(opX[i])))
    }
    let xd = try eqD.newton(redD, from: start, iterations: net.iterations, limit: 20, detach: g.detach)
    let (fFull, _) = try eq.reducedResidual(red, xd, jacobian: false)
    let (_, jDet) = try eqD.reducedResidual(redD, xd, jacobian: true)
    let dx = red.nodes.isEmpty ? [] : try eqD.solve(jDet, [fFull.map { try g.neg($0) }])[0]
    let xsN = try xd.indices.map { i in try g.add(xd[i], dx[i]) }
    let xs = try eq.expand(red, xsN)

    // Advance the states.
    for (i, state) in nodeStates { try state.write(g.sub(xs[i]!, g.c(opX[i]))) }
    for (k, cap) in caps.enumerated() {
      let v = try g.sub(eq.voltage(cap.nodes[0], xs), eq.voltage(cap.nodes[1], xs))
      let comp = companions[cap.name]!
      try capStates[k].v.write(g.sub(v, g.c(opCap[cap.name] ?? 0)))
      try capStates[k].i.write(g.sub(g.mul(comp.g, v), comp.h))
    }
    for (k, op) in opamps.enumerated() {
      let rest = index[op.nodes[2]].map { opX[$0] } ?? 0
      try opampStates[k].vo.write(g.sub(eq.voltage(op.nodes[2], xs), g.c(rest)))
      try opampStates[k].dvo.write(eq.opampSlope(op, xs))
    }
    switch net.output.count {
    case 1: return eq.voltage(net.output[0], xs)
    case 2: return try g.sub(eq.voltage(net.output[0], xs), eq.voltage(net.output[1], xs))
    default: throw LispError.invalidArgument("circuit needs :output NODE or :output (A B)")
    }
  }

  private func parseNetlist(_ items: [ASTNode]) throws -> Netlist {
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
