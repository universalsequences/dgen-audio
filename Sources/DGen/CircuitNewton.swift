import Foundation

/// Specification for an inline converging Newton solver over a circuit's
/// nonlinear device ports (`u = p - K f(u)`).
///
/// The solver runs completely under `detach` (zero gradients flow through it);
/// when gradients are needed, `CircuitForm` follows it with one differentiable
/// corrected Newton step carrying exact implicit-function-theorem gradients.
/// When running inference (`emitCurrents == true`), the solver also outputs the
/// final junction-guarded device currents `f(u)` directly so the caller does not
/// re-evaluate nonlinear device equations outside the solver.
///
/// When `lanes > 1` (`2...4`), the C backend packs all lanes into ARM NEON
/// `float32x4_t` registers and solves them simultaneously with inlined NEON
/// transcendentals (`vexpf`, `vlogf`, `vtanhf`, `vsqrtq_f32`).
public struct CircuitNewtonSpec: Hashable, Sendable {
  public struct PortMapEntry: Hashable, Sendable {
    public let k: Int
    public let sign: Float
    public init(k: Int, sign: Float) {
      self.k = k
      self.sign = sign
    }
  }

  public struct JunctionEntry: Hashable, Sendable {
    public let distinctPort: Int
    public let dir: Float
    public let nvtIdx: Int
    public let isIdx: Int
    public init(distinctPort: Int, dir: Float, nvtIdx: Int, isIdx: Int) {
      self.distinctPort = distinctPort
      self.dir = dir
      self.nvtIdx = nvtIdx
      self.isIdx = isIdx
    }
  }

  public struct TanhPortEntry: Hashable, Sendable {
    public let distinctPort: Int
    public let srIdx: Int
    public let gbwIdx: Int
    public init(distinctPort: Int, srIdx: Int, gbwIdx: Int) {
      self.distinctPort = distinctPort
      self.srIdx = srIdx
      self.gbwIdx = gbwIdx
    }
  }

  public enum Device: Hashable, Sendable {
    case diode(rawPort: Int, isIdx: Int, nvtIdx: Int)
    case bjt(rawPort: Int, isIdx: Int, vtIdx: Int)
    case triode(
      rawPort: Int, gIdx: Int, cIdx: Int, muIdx: Int, gammaIdx: Int,
      ggIdx: Int, cgIdx: Int, xiIdx: Int, ig0Idx: Int)
    case opamp(rawPort: Int, srIdx: Int, gbwIdx: Int, vmaxIdx: Int, voIdx: Int, dvoIdx: Int)
    case ota(rawPort: Int, gmIdx: Int, vtIdx: Int)
    case magCore(rawPort: Int, lIdx: Int, isatIdx: Int, hysIdx: Int, phiBaseIdx: Int, phiRemIdx: Int)
    case jfet(rawPort: Int, betaIdx: Int, vpIdx: Int, lambdaIdx: Int, isIdx: Int, nvtIdx: Int)
  }

  public let distinctPorts: Int
  public let rawPorts: Int
  public let portMap: [PortMapEntry]
  public let devices: [Device]
  public let junctions: [JunctionEntry]
  public let tanhPorts: [TanhPortEntry]
  public let iterations: Int
  public let limit: Float
  public let period: Float
  public let gOut: Float
  public let lanes: Int
  public let emitCurrents: Bool

  /// Number of outputs emitted per lane (`P`, or `P + R` when `emitCurrents` is true).
  public var perLaneOutputs: Int {
    distinctPorts + (emitCurrents ? rawPorts : 0)
  }

  /// Total scalar outputs emitted by this `.circuitNewton` node (`lanes * perLaneOutputs`).
  public var outputCount: Int {
    lanes * perLaneOutputs
  }

  public init(
    distinctPorts: Int,
    rawPorts: Int,
    portMap: [PortMapEntry],
    devices: [Device],
    junctions: [JunctionEntry],
    tanhPorts: [TanhPortEntry],
    iterations: Int,
    limit: Float,
    period: Float,
    gOut: Float,
    lanes: Int = 1,
    emitCurrents: Bool = false
  ) {
    self.distinctPorts = distinctPorts
    self.rawPorts = rawPorts
    self.portMap = portMap
    self.devices = devices
    self.junctions = junctions
    self.tanhPorts = tanhPorts
    self.iterations = iterations
    self.limit = limit
    self.period = period
    self.gOut = gOut
    self.lanes = lanes
    self.emitCurrents = emitCurrents
  }
}

private func isZeroLiteral(_ s: String) -> Bool {
  let t = s.trimmingCharacters(in: .whitespaces)
  return t == "0.0f" || t == "0.0" || t == "-0.0f" || t == "-0.0" || t == "0"
}

/// Code-emission arithmetic unifying scalar C, ARM NEON `float32x4_t` C, and Metal MSL.
private struct NewtonEmitOps {
  let isSimd: Bool
  let isMetal: Bool

  var ty: String { isSimd ? "float32x4_t" : "float" }

  func c(_ lit: String) -> String {
    isSimd ? "vdupq_n_f32(\(lit))" : lit
  }
  func cf(_ v: Float) -> String { c("\(v)f") }

  func add(_ a: String, _ b: String) -> String {
    isSimd ? "vaddq_f32(\(a), \(b))" : "(\(a) + \(b))"
  }
  func sub(_ a: String, _ b: String) -> String {
    isSimd ? "vsubq_f32(\(a), \(b))" : "(\(a) - \(b))"
  }
  func mul(_ a: String, _ b: String) -> String {
    isSimd ? "vmulq_f32(\(a), \(b))" : "(\(a) * \(b))"
  }
  func div(_ a: String, _ b: String) -> String {
    isSimd ? "vdivq_f32(\(a), \(b))" : "(\(a) / \(b))"
  }
  func neg(_ a: String) -> String {
    isSimd ? "vnegq_f32(\(a))" : "(-\(a))"
  }
  func signed(_ sign: Float, _ a: String) -> String {
    sign > 0 ? a : neg(a)
  }
  func exp(_ a: String) -> String {
    isSimd ? "vexpf(\(a))" : (isMetal ? "metal::exp(\(a))" : "expf(\(a))")
  }
  func log(_ a: String) -> String {
    isSimd ? "vlogf(\(a))" : (isMetal ? "metal::log(\(a))" : "logf(\(a))")
  }
  func abs(_ a: String) -> String {
    isSimd ? "vabsq_f32(\(a))" : (isMetal ? "metal::abs(\(a))" : "fabsf(\(a))")
  }
  func sqrt(_ a: String) -> String {
    isSimd ? "vsqrtq_f32(\(a))" : (isMetal ? "metal::sqrt(\(a))" : "sqrtf(\(a))")
  }
  func min(_ a: String, _ b: String) -> String {
    isSimd ? "vminq_f32(\(a), \(b))" : (isMetal ? "metal::min(\(a), \(b))" : "fminf(\(a), \(b))")
  }
  func max(_ a: String, _ b: String) -> String {
    isSimd ? "vmaxq_f32(\(a), \(b))" : (isMetal ? "metal::max(\(a), \(b))" : "fmaxf(\(a), \(b))")
  }
  func clamp(_ a: String, _ lo: String, _ hi: String) -> String {
    min(max(a, lo), hi)
  }
  func tanh(_ a: String) -> String {
    let clamped = clamp(a, c("-15.0f"), c("15.0f"))
    return isSimd ? "vtanhf(\(clamped))" : (isMetal ? "metal::tanh(\(clamped))" : "tanhf(\(clamped))")
  }
  func softplus(_ z: String) -> String {
    add(max(z, c("0.0f")), log(add(c("1.0f"), exp(neg(abs(z))))))
  }
  func sigmoid(_ z: String) -> String {
    mul(c("0.5f"), add(c("1.0f"), tanh(mul(c("0.5f"), z))))
  }
  func selectGeZero(_ x: String, _ pos: String, _ negVal: String) -> String {
    isSimd
      ? "vbslq_f32(vcgeq_f32(\(x), vdupq_n_f32(0.0f)), \(pos), \(negVal))"
      : "(\(x) >= 0.0f ? \(pos) : \(negVal))"
  }
  func sum(_ terms: [String]) -> String {
    precondition(!terms.isEmpty)
    var acc = terms[0]
    for t in terms.dropFirst() { acc = add(acc, t) }
    return acc
  }
}

/// Emits a self-contained, register-only C/MSL block that solves `p - K f(u) - u = 0`
/// into scalar output variables `_cn<uid>_o0 .. _cn<uid>_o{spec.outputCount - 1}` with
/// up to `spec.iterations` Newton steps and early convergence exit.
///
/// Output layout per lane `l` in `0..<L` (stride `perLane = P + (emitCurrents ? R : 0)`):
/// - `l * perLane + 0 ..< P`: converged port voltages `u[0..<P]`
/// - `l * perLane + P ..< P + R` (when `emitCurrents` is true): guarded currents `f[0..<R]`
///
/// Input layout in `ins` (with `L = spec.lanes`):
/// - `0 ..< L*P`: initial guesses `start[lane * P + p]`
/// - `L*P ..< 2*L*P`: open-circuit port voltages `p[lane * P + p]`
/// - `2*L*P ..< 2*L*P + P*R`: shared impedance matrix `K[row * R + col]`
/// - `2*L*P + P*R ..< ...`: device/junction/tanh parameters:
///   - Shared scalar parameters occupy 1 slot at `idx`.
///   - Per-lane state parameters (`opamp.voIdx`, `opamp.dvoIdx`, `magCore.phiBaseIdx`,
///     `magCore.phiRemIdx`) occupy `L` consecutive slots `idx + 0 ..< idx + L`.
public func emitCircuitNewtonCode(
  spec: CircuitNewtonSpec,
  ins: [String],
  uid: Int,
  isMetal: Bool
) -> String {
  let L = spec.lanes
  precondition(L >= 1 && L <= 4, "CircuitNewtonSpec.lanes must be in 1...4")

  if !isMetal && L > 1 {
    return emitCircuitNewtonBlock(
      spec: spec, ins: ins, uid: uid, isSimd: true, isMetal: false, scalarLane: nil)
  }
  if L == 1 {
    return emitCircuitNewtonBlock(
      spec: spec, ins: ins, uid: uid, isSimd: false, isMetal: isMetal, scalarLane: 0)
  }
  // Metal multi-lane: emit L independent scalar solves writing to the same _cn<uid>_o* layout.
  var blocks: [String] = []
  for lane in 0..<L {
    blocks.append(
      emitCircuitNewtonBlock(
        spec: spec, ins: ins, uid: uid, isSimd: false, isMetal: isMetal, scalarLane: lane))
  }
  return blocks.joined(separator: "\n")
}

private func emitCircuitNewtonBlock(
  spec: CircuitNewtonSpec,
  ins: [String],
  uid: Int,
  isSimd: Bool,
  isMetal: Bool,
  scalarLane: Int?
) -> String {
  let op = NewtonEmitOps(isSimd: isSimd, isMetal: isMetal)
  let P = spec.distinctPorts
  let R = spec.rawPorts
  let L = spec.lanes
  let perLane = spec.perLaneOutputs
  let half = 0.5 * spec.period
  let negGOut = -spec.gOut

  func packLanes(_ laneExprs: [String]) -> String {
    if isSimd {
      let e0 = laneExprs[0]
      let e1 = laneExprs.count > 1 ? laneExprs[1] : e0
      let e2 = laneExprs.count > 2 ? laneExprs[2] : e0
      let e3 = laneExprs.count > 3 ? laneExprs[3] : e0
      return "(float32x4_t){\(e0), \(e1), \(e2), \(e3)}"
    } else {
      return laneExprs[scalarLane!]
    }
  }

  func loadShared(_ idx: Int) -> String {
    op.c(ins[idx])
  }

  func loadPerLane(_ baseIdx: Int) -> String {
    if isSimd {
      return packLanes((0..<L).map { ins[baseIdx + $0] })
    } else {
      return ins[baseIdx + scalarLane!]
    }
  }

  func uVar(_ i: Int) -> String { "_u\(i)" }

  // Declare final scalar output variables outside the inner scope.
  var lines: [String] = []
  if isSimd {
    for lane in 0..<L {
      for o in 0..<perLane {
        lines.append("float _cn\(uid)_o\(lane * perLane + o);")
      }
    }
  } else {
    let lane = scalarLane!
    for o in 0..<perLane {
      lines.append("float _cn\(uid)_o\(lane * perLane + o);")
    }
  }
  lines.append("{")

  // Initialize port unknowns and open-circuit voltages.
  for p in 0..<P {
    let initExpr = packLanes((0..<L).map { lane in ins[lane * P + p] })
    lines.append("  \(op.ty) \(uVar(p)) = \(initExpr);")
  }
  for p in 0..<P {
    let pExpr = packLanes((0..<L).map { lane in ins[L * P + lane * P + p] })
    lines.append("  const \(op.ty) _p\(p) = \(pExpr);")
  }

  // Hoist non-zero K entries out of the Newton loop into registers.
  let kBase = 2 * L * P
  var kVar: [[String?]] = Array(repeating: Array(repeating: nil, count: R), count: P)
  for row in 0..<P {
    for col in 0..<R {
      let expr = ins[kBase + row * R + col]
      if !isZeroLiteral(expr) {
        let name = "_k_\(row)_\(col)"
        lines.append("  const \(op.ty) \(name) = \(op.c(expr));")
        kVar[row][col] = name
      }
    }
  }

  // Collect shared vs per-lane device parameter indices.
  var sharedParamIndices = Set<Int>()
  var perLaneParamIndices = Set<Int>()
  for dev in spec.devices {
    switch dev {
    case .diode(_, let isIdx, let nvtIdx):
      sharedParamIndices.insert(isIdx)
      sharedParamIndices.insert(nvtIdx)
    case .bjt(_, let isIdx, let vtIdx):
      sharedParamIndices.insert(isIdx)
      sharedParamIndices.insert(vtIdx)
    case .triode(
      _, let gIdx, let cIdx, let muIdx, let gammaIdx,
      let ggIdx, let cgIdx, let xiIdx, let ig0Idx):
      for idx in [gIdx, cIdx, muIdx, gammaIdx, ggIdx, cgIdx, xiIdx, ig0Idx] {
        sharedParamIndices.insert(idx)
      }
    case .opamp(_, let srIdx, let gbwIdx, let vmaxIdx, let voIdx, let dvoIdx):
      for idx in [srIdx, gbwIdx, vmaxIdx] { sharedParamIndices.insert(idx) }
      perLaneParamIndices.insert(voIdx)
      perLaneParamIndices.insert(dvoIdx)
    case .ota(_, let gmIdx, let vtIdx):
      sharedParamIndices.insert(gmIdx)
      sharedParamIndices.insert(vtIdx)
    case .magCore(_, let lIdx, let isatIdx, let hysIdx, let phiBaseIdx, let phiRemIdx):
      for idx in [lIdx, isatIdx, hysIdx] { sharedParamIndices.insert(idx) }
      perLaneParamIndices.insert(phiBaseIdx)
      perLaneParamIndices.insert(phiRemIdx)
    case .jfet(_, let betaIdx, let vpIdx, let lambdaIdx, let isIdx, let nvtIdx):
      for idx in [betaIdx, vpIdx, lambdaIdx, isIdx, nvtIdx] { sharedParamIndices.insert(idx) }
    }
  }
  for jn in spec.junctions {
    sharedParamIndices.insert(jn.nvtIdx)
    sharedParamIndices.insert(jn.isIdx)
  }
  for tp in spec.tanhPorts {
    sharedParamIndices.insert(tp.srIdx)
    sharedParamIndices.insert(tp.gbwIdx)
  }
  for idx in sharedParamIndices.sorted() {
    lines.append("  const \(op.ty) _dp\(idx) = \(loadShared(idx));")
  }
  for idx in perLaneParamIndices.sorted() {
    lines.append("  const \(op.ty) _dp\(idx) = \(loadPerLane(idx));")
  }

  // Hoist loop-invariant reciprocals and device constants once before Newton.
  for (di, dev) in spec.devices.enumerated() {
    switch dev {
    case .diode(_, let isIdx, let nvtIdx):
      lines.append("  const \(op.ty) _d_invNvt_\(di) = \(op.div(op.c("1.0f"), "_dp\(nvtIdx)"));")
      lines.append("  const \(op.ty) _d_isOverNvt_\(di) = \(op.mul("_dp\(isIdx)", "_d_invNvt_\(di)"));")
    case .bjt(_, let isIdx, let vtIdx):
      lines.append("  const \(op.ty) _d_invVt_\(di) = \(op.div(op.c("1.0f"), "_dp\(vtIdx)"));")
      lines.append("  const \(op.ty) _d_isOverVt_\(di) = \(op.mul("_dp\(isIdx)", "_d_invVt_\(di)"));")
    case .triode(
      _, let gIdx, let cIdx, let muIdx, let gammaIdx,
      let ggIdx, let cgIdx, let xiIdx, _):
      lines.append("  const \(op.ty) _d_invC_\(di) = \(op.div(op.c("1.0f"), "_dp\(cIdx)"));")
      lines.append("  const \(op.ty) _d_invMu_\(di) = \(op.div(op.c("1.0f"), "_dp\(muIdx)"));")
      lines.append("  const \(op.ty) _d_invCg_\(di) = \(op.div(op.c("1.0f"), "_dp\(cgIdx)"));")
      lines.append("  const \(op.ty) _d_gGam_\(di) = \(op.mul("_dp\(gIdx)", "_dp\(gammaIdx)"));")
      lines.append("  const \(op.ty) _d_gamM1_\(di) = \(op.sub("_dp\(gammaIdx)", op.c("1.0f")));")
      lines.append("  const \(op.ty) _d_ggXi_\(di) = \(op.mul("_dp\(ggIdx)", "_dp\(xiIdx)"));")
      lines.append("  const \(op.ty) _d_xiM1_\(di) = \(op.sub("_dp\(xiIdx)", op.c("1.0f")));")
    case .opamp(_, let srIdx, let gbwIdx, let vmaxIdx, let voIdx, let dvoIdx):
      lines.append(
        "  const \(op.ty) _d_invVlin_\(di) = \(op.div(op.mul(op.c("6.283185307179586f"), "_dp\(gbwIdx)"), "_dp\(srIdx)"));"
      )
      lines.append("  const \(op.ty) _d_w_\(di) = \(op.mul(op.c("0.005f"), "_dp\(vmaxIdx)"));")
      lines.append("  const \(op.ty) _d_invW_\(di) = \(op.div(op.c("1.0f"), "_d_w_\(di)"));")
      lines.append("  const \(op.ty) _d_halfSr_\(di) = \(op.mul(op.cf(half), "_dp\(srIdx)"));")
      lines.append("  const \(op.ty) _d_voBase_\(di) = \(op.add("_dp\(voIdx)", op.mul(op.cf(half), "_dp\(dvoIdx)")));")
    case .ota(_, let gmIdx, let vtIdx):
      lines.append("  const \(op.ty) _d_invOtaVt_\(di) = \(op.div(op.c("1.0f"), "_dp\(vtIdx)"));")
      lines.append("  const \(op.ty) _d_otaImax_\(di) = \(op.mul("_dp\(gmIdx)", "_dp\(vtIdx)"));")
    case .magCore(_, let lIdx, let isatIdx, let hysIdx, let phiBaseIdx, let phiRemIdx):
      lines.append("  const \(op.ty) _d_phiSat_\(di) = \(op.mul("_dp\(lIdx)", "_dp\(isatIdx)"));")
      lines.append("  const \(op.ty) _d_invPhiSat_\(di) = \(op.div(op.c("1.0f"), op.add("_d_phiSat_\(di)", op.c("1e-30f"))));")
      lines.append("  const \(op.ty) _d_halfOverL_\(di) = \(op.div(op.cf(half), "_dp\(lIdx)"));")
      lines.append("  const \(op.ty) _d_phiOff_\(di) = \(op.sub("_dp\(phiBaseIdx)", op.mul("_dp\(hysIdx)", "_dp\(phiRemIdx)")));")
    case .jfet(_, _, let vpIdx, _, let isIdx, let nvtIdx):
      lines.append("  const \(op.ty) _d_jks_\(di) = \(op.div(op.c("20.0f"), op.add("_dp\(vpIdx)", op.c("1e-6f"))));")
      lines.append("  const \(op.ty) _d_jinvKs_\(di) = \(op.div(op.c("1.0f"), "_d_jks_\(di)"));")
      lines.append("  const \(op.ty) _d_jinvNvt_\(di) = \(op.div(op.c("1.0f"), "_dp\(nvtIdx)"));")
      lines.append("  const \(op.ty) _d_jisOverNvt_\(di) = \(op.mul("_dp\(isIdx)", "_d_jinvNvt_\(di)"));")
    }
  }

  // Precompute Vcrit and reciprocals for each junction once before the Newton loop.
  for (ji, jn) in spec.junctions.enumerated() {
    lines.append(
      "  const \(op.ty) _vc\(ji) = \(op.mul("_dp\(jn.nvtIdx)", op.log(op.div("_dp\(jn.nvtIdx)", op.mul(op.c("1.4142135623730951f"), "_dp\(jn.isIdx)")))));"
    )
    lines.append("  const \(op.ty) _twoNvt\(ji) = \(op.mul(op.c("2.0f"), "_dp\(jn.nvtIdx)"));")
    lines.append("  const \(op.ty) _invJnNvt\(ji) = \(op.div(op.c("1.0f"), "_dp\(jn.nvtIdx)"));")
  }
  // Precompute Vlin for each op-amp tanh port once before the loop.
  for (ti, tp) in spec.tanhPorts.enumerated() {
    lines.append(
      "  const \(op.ty) _vl\(ti) = \(op.div("_dp\(tp.srIdx)", op.mul(op.c("6.283185307179586f"), "_dp\(tp.gbwIdx)")));"
    )
    lines.append("  const \(op.ty) _invVl\(ti) = \(op.div(op.c("1.0f"), "_vl\(ti)"));")
  }

  // Group junctions and tanhPorts by distinct port for step limiting.
  var jnByPort: [[(idx: Int, entry: CircuitNewtonSpec.JunctionEntry)]] = Array(
    repeating: [], count: P)
  for (ji, jn) in spec.junctions.enumerated() {
    jnByPort[jn.distinctPort].append((ji, jn))
  }
  var tanhByPort: [(idx: Int, entry: CircuitNewtonSpec.TanhPortEntry)?] = Array(
    repeating: nil, count: P)
  for (ti, tp) in spec.tanhPorts.enumerated() {
    tanhByPort[tp.distinctPort] = (ti, tp)
  }

  /// Helper that emits raw device currents (and optionally Jacobian terms) for a given
  /// port-variable accessor `uAt(k)` and variable prefix `pfx`.
  func emitDevices(
    uAt: (Int) -> String,
    pfx: String,
    indent: String,
    withJacobian: Bool,
    dfuTerms: inout [[[String]]]
  ) {
    func urExpr(_ r: Int) -> String {
      let m = spec.portMap[r]
      return op.signed(m.sign, uAt(m.k))
    }

    for (di, dev) in spec.devices.enumerated() {
      switch dev {
      case .diode(let r, let isIdx, _):
        let m = spec.portMap[r]
        lines.append("\(indent)const \(op.ty) \(pfx)dx_\(r) = \(op.mul(urExpr(r), "_d_invNvt_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)deu_\(r) = \(op.exp(op.min("\(pfx)dx_\(r)", op.c("30.0f"))));")
        lines.append(
          "\(indent)const \(op.ty) \(pfx)de_\(r) = \(op.mul("\(pfx)deu_\(r)", op.add(op.c("1.0f"), op.max(op.sub("\(pfx)dx_\(r)", op.c("30.0f")), op.c("0.0f")))));"
        )
        lines.append("\(indent)const \(op.ty) \(pfx)f_\(r) = \(op.mul("_dp\(isIdx)", op.sub("\(pfx)de_\(r)", op.c("1.0f"))));")
        if withJacobian {
          lines.append("\(indent)const \(op.ty) \(pfx)dg_\(r) = \(op.signed(m.sign, op.mul("_d_isOverNvt_\(di)", "\(pfx)deu_\(r)")));")
          dfuTerms[r][m.k].append("\(pfx)dg_\(r)")
        }

      case .bjt(let r0, let isIdx, _):
        for j in 0..<2 {
          let r = r0 + j
          let m = spec.portMap[r]
          lines.append("\(indent)const \(op.ty) \(pfx)dx_\(r) = \(op.mul(urExpr(r), "_d_invVt_\(di)"));")
          lines.append("\(indent)const \(op.ty) \(pfx)deu_\(r) = \(op.exp(op.min("\(pfx)dx_\(r)", op.c("30.0f"))));")
          lines.append(
            "\(indent)const \(op.ty) \(pfx)de_\(r) = \(op.mul("\(pfx)deu_\(r)", op.add(op.c("1.0f"), op.max(op.sub("\(pfx)dx_\(r)", op.c("30.0f")), op.c("0.0f")))));"
          )
          lines.append("\(indent)const \(op.ty) \(pfx)f_\(r) = \(op.mul("_dp\(isIdx)", op.sub("\(pfx)de_\(r)", op.c("1.0f"))));")
          if withJacobian {
            lines.append("\(indent)const \(op.ty) \(pfx)dg_\(r) = \(op.signed(m.sign, op.mul("_d_isOverVt_\(di)", "\(pfx)deu_\(r)")));")
            dfuTerms[r][m.k].append("\(pfx)dg_\(r)")
          }
        }

      case .triode(
        let r0, let gIdx, let cIdx, _, let gammaIdx,
        let ggIdx, let cgIdx, let xiIdx, let ig0Idx):
        let m0 = spec.portMap[r0], m1 = spec.portMap[r0 + 1]
        lines.append("\(indent)const \(op.ty) \(pfx)vgk_\(di) = \(urExpr(r0));")
        lines.append("\(indent)const \(op.ty) \(pfx)vak_\(di) = \(urExpr(r0 + 1));")
        lines.append("\(indent)const \(op.ty) \(pfx)tz_\(di) = \(op.mul("_dp\(cIdx)", op.add(op.mul("\(pfx)vak_\(di)", "_d_invMu_\(di)"), "\(pfx)vgk_\(di)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)te_\(di) = \(op.exp(op.neg(op.abs("\(pfx)tz_\(di)"))));")
        lines.append("\(indent)const \(op.ty) \(pfx)t1e_\(di) = \(op.add(op.c("1.0f"), "\(pfx)te_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)tl_\(di) = \(op.mul(op.add(op.max("\(pfx)tz_\(di)", op.c("0.0f")), op.log("\(pfx)t1e_\(di)")), "_d_invC_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)tlogl_\(di) = \(op.log(op.add("\(pfx)tl_\(di)", op.c("1e-30f"))));")
        lines.append("\(indent)const \(op.ty) \(pfx)f_\(r0) = \(op.mul("_dp\(gIdx)", op.exp(op.mul("_dp\(gammaIdx)", "\(pfx)tlogl_\(di)"))));")
        lines.append("\(indent)const \(op.ty) \(pfx)tzq_\(di) = \(op.mul("_dp\(cgIdx)", "\(pfx)vgk_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)teq_\(di) = \(op.exp(op.neg(op.abs("\(pfx)tzq_\(di)"))));")
        lines.append("\(indent)const \(op.ty) \(pfx)t1eq_\(di) = \(op.add(op.c("1.0f"), "\(pfx)teq_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)tlq_\(di) = \(op.mul(op.add(op.max("\(pfx)tzq_\(di)", op.c("0.0f")), op.log("\(pfx)t1eq_\(di)")), "_d_invCg_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)tloglq_\(di) = \(op.log(op.add("\(pfx)tlq_\(di)", op.c("1e-30f"))));")
        lines.append(
          "\(indent)const \(op.ty) \(pfx)f_\(r0 + 1) = \(op.add(op.mul("_dp\(ggIdx)", op.exp(op.mul("_dp\(xiIdx)", "\(pfx)tloglq_\(di)"))), "_dp\(ig0Idx)"));"
        )
        if withJacobian {
          // Exact overflow-free sigmoid(z) reusing e = exp(-|z|): (z >= 0 ? 1 : e) / (1 + e).
          lines.append("\(indent)const \(op.ty) \(pfx)tsig_\(di) = \(op.div(op.selectGeZero("\(pfx)tz_\(di)", op.c("1.0f"), "\(pfx)te_\(di)"), "\(pfx)t1e_\(di)"));")
          lines.append("\(indent)const \(op.ty) \(pfx)tsigq_\(di) = \(op.div(op.selectGeZero("\(pfx)tzq_\(di)", op.c("1.0f"), "\(pfx)teq_\(di)"), "\(pfx)t1eq_\(di)"));")
          lines.append(
            "\(indent)const \(op.ty) \(pfx)tdG_\(di) = \(op.mul(op.mul("_d_gGam_\(di)", op.exp(op.mul("_d_gamM1_\(di)", "\(pfx)tlogl_\(di)"))), "\(pfx)tsig_\(di)"));"
          )
          lines.append("\(indent)const \(op.ty) \(pfx)tdG0_\(di) = \(op.signed(m0.sign, "\(pfx)tdG_\(di)"));")
          lines.append("\(indent)const \(op.ty) \(pfx)tdG1_\(di) = \(op.signed(m1.sign, op.mul("\(pfx)tdG_\(di)", "_d_invMu_\(di)")));")
          lines.append(
            "\(indent)const \(op.ty) \(pfx)tdIg_\(di) = \(op.signed(m0.sign, op.mul(op.mul("_d_ggXi_\(di)", op.exp(op.mul("_d_xiM1_\(di)", "\(pfx)tloglq_\(di)"))), "\(pfx)tsigq_\(di)")));"
          )
          dfuTerms[r0][m0.k].append("\(pfx)tdG0_\(di)")
          dfuTerms[r0][m1.k].append("\(pfx)tdG1_\(di)")
          dfuTerms[r0 + 1][m0.k].append("\(pfx)tdIg_\(di)")
        }

      case .opamp(let r, _, _, let vmaxIdx, _, _):
        let m = spec.portMap[r]
        lines.append("\(indent)const \(op.ty) \(pfx)oth_\(di) = \(op.tanh(op.mul(urExpr(r), "_d_invVlin_\(di)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)otgt_\(di) = \(op.add("_d_voBase_\(di)", op.mul("_d_halfSr_\(di)", "\(pfx)oth_\(di)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)ohi_\(di) = \(op.mul(op.sub("\(pfx)otgt_\(di)", "_dp\(vmaxIdx)"), "_d_invW_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)olo_\(di) = \(op.mul(op.sub(op.neg("\(pfx)otgt_\(di)"), "_dp\(vmaxIdx)"), "_d_invW_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)oehi_\(di) = \(op.exp(op.neg(op.abs("\(pfx)ohi_\(di)"))));")
        lines.append("\(indent)const \(op.ty) \(pfx)o1hi_\(di) = \(op.add(op.c("1.0f"), "\(pfx)oehi_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)oelo_\(di) = \(op.exp(op.neg(op.abs("\(pfx)olo_\(di)"))));")
        lines.append("\(indent)const \(op.ty) \(pfx)o1lo_\(di) = \(op.add(op.c("1.0f"), "\(pfx)oelo_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)osphi_\(di) = \(op.add(op.max("\(pfx)ohi_\(di)", op.c("0.0f")), op.log("\(pfx)o1hi_\(di)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)osplo_\(di) = \(op.add(op.max("\(pfx)olo_\(di)", op.c("0.0f")), op.log("\(pfx)o1lo_\(di)")));")
        lines.append(
          "\(indent)const \(op.ty) \(pfx)orv_\(di) = \(op.add(op.sub("\(pfx)otgt_\(di)", op.mul("_d_w_\(di)", "\(pfx)osphi_\(di)")), op.mul("_d_w_\(di)", "\(pfx)osplo_\(di)")));"
        )
        lines.append("\(indent)const \(op.ty) \(pfx)f_\(r) = \(op.mul(op.cf(negGOut), "\(pfx)orv_\(di)"));")
        if withJacobian {
          lines.append("\(indent)const \(op.ty) \(pfx)odth_\(di) = \(op.mul(op.sub(op.c("1.0f"), op.mul("\(pfx)oth_\(di)", "\(pfx)oth_\(di)")), "_d_invVlin_\(di)"));")
          lines.append("\(indent)const \(op.ty) \(pfx)odtgt_\(di) = \(op.mul("_d_halfSr_\(di)", "\(pfx)odth_\(di)"));")
          lines.append("\(indent)const \(op.ty) \(pfx)osighi_\(di) = \(op.div(op.selectGeZero("\(pfx)ohi_\(di)", op.c("1.0f"), "\(pfx)oehi_\(di)"), "\(pfx)o1hi_\(di)"));")
          lines.append("\(indent)const \(op.ty) \(pfx)osiglo_\(di) = \(op.div(op.selectGeZero("\(pfx)olo_\(di)", op.c("1.0f"), "\(pfx)oelo_\(di)"), "\(pfx)o1lo_\(di)"));")
          lines.append(
            "\(indent)const \(op.ty) \(pfx)orsl_\(di) = \(op.sub(op.sub(op.c("1.0f"), "\(pfx)osighi_\(di)"), "\(pfx)osiglo_\(di)"));"
          )
          lines.append("\(indent)const \(op.ty) \(pfx)odg_\(di) = \(op.signed(m.sign, op.mul(op.mul(op.cf(negGOut), "\(pfx)orsl_\(di)"), "\(pfx)odtgt_\(di)")));")
          dfuTerms[r][m.k].append("\(pfx)odg_\(di)")
        }

      case .ota(let r, let gmIdx, _):
        let m = spec.portMap[r]
        lines.append("\(indent)const \(op.ty) \(pfx)otath_\(r) = \(op.tanh(op.mul(urExpr(r), "_d_invOtaVt_\(di)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)f_\(r) = \(op.neg(op.mul("_d_otaImax_\(di)", "\(pfx)otath_\(r)")));")
        if withJacobian {
          lines.append(
            "\(indent)const \(op.ty) \(pfx)otag_\(r) = \(op.signed(m.sign, op.neg(op.mul("_dp\(gmIdx)", op.sub(op.c("1.0f"), op.mul("\(pfx)otath_\(r)", "\(pfx)otath_\(r)"))))));"
          )
          dfuTerms[r][m.k].append("\(pfx)otag_\(r)")
        }

      case .magCore(let r, _, let isatIdx, _, _, _):
        let m = spec.portMap[r]
        lines.append("\(indent)const \(op.ty) \(pfx)mz_\(r) = \(op.mul(op.add("_d_phiOff_\(di)", op.mul(op.cf(half), urExpr(r))), "_d_invPhiSat_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)maz_\(r) = \(op.abs("\(pfx)mz_\(r)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)mzc_\(r) = \(op.min("\(pfx)maz_\(r)", op.c("20.0f")));")
        lines.append("\(indent)const \(op.ty) \(pfx)mep_\(r) = \(op.exp("\(pfx)mzc_\(r)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)mem_\(r) = \(op.exp(op.neg("\(pfx)mzc_\(r)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)msh0_\(r) = \(op.mul(op.c("0.5f"), op.sub("\(pfx)mep_\(r)", "\(pfx)mem_\(r)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)mch_\(r) = \(op.mul(op.c("0.5f"), op.add("\(pfx)mep_\(r)", "\(pfx)mem_\(r)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)mshA_\(r) = \(op.add("\(pfx)msh0_\(r)", op.mul("\(pfx)mch_\(r)", op.max(op.sub("\(pfx)maz_\(r)", op.c("20.0f")), op.c("0.0f")))));")
        lines.append("\(indent)const \(op.ty) \(pfx)f_\(r) = \(op.mul("_dp\(isatIdx)", op.selectGeZero("\(pfx)mz_\(r)", "\(pfx)mshA_\(r)", op.neg("\(pfx)mshA_\(r)"))));")
        if withJacobian {
          lines.append("\(indent)const \(op.ty) \(pfx)mg_\(r) = \(op.signed(m.sign, op.mul("_d_halfOverL_\(di)", "\(pfx)mch_\(r)")));")
          dfuTerms[r][m.k].append("\(pfx)mg_\(r)")
        }

      case .jfet(let r0, let betaIdx, let vpIdx, let lambdaIdx, let isIdx, _):
        let m0 = spec.portMap[r0]
        let m1 = spec.portMap[r0 + 1]
        let m2 = spec.portMap[r0 + 2]
        lines.append("\(indent)const \(op.ty) \(pfx)jvgs_\(di) = \(urExpr(r0));")
        lines.append("\(indent)const \(op.ty) \(pfx)jvgd_\(di) = \(urExpr(r0 + 2));")
        lines.append("\(indent)const \(op.ty) \(pfx)jza_\(di) = \(op.mul("_d_jks_\(di)", op.add("\(pfx)jvgs_\(di)", "_dp\(vpIdx)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)jzb_\(di) = \(op.mul("_d_jks_\(di)", op.add("\(pfx)jvgd_\(di)", "_dp\(vpIdx)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)jea_\(di) = \(op.exp(op.neg(op.abs("\(pfx)jza_\(di)"))));")
        lines.append("\(indent)const \(op.ty) \(pfx)j1a_\(di) = \(op.add(op.c("1.0f"), "\(pfx)jea_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)jeb_\(di) = \(op.exp(op.neg(op.abs("\(pfx)jzb_\(di)"))));")
        lines.append("\(indent)const \(op.ty) \(pfx)j1b_\(di) = \(op.add(op.c("1.0f"), "\(pfx)jeb_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)ja_\(di) = \(op.mul(op.add(op.max("\(pfx)jza_\(di)", op.c("0.0f")), op.log("\(pfx)j1a_\(di)")), "_d_jinvKs_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)jb_\(di) = \(op.mul(op.add(op.max("\(pfx)jzb_\(di)", op.c("0.0f")), op.log("\(pfx)j1b_\(di)")), "_d_jinvKs_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)jvds_\(di) = \(op.sub("\(pfx)jvgs_\(di)", "\(pfx)jvgd_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)jr_\(di) = \(op.sqrt(op.add(op.mul("\(pfx)jvds_\(di)", "\(pfx)jvds_\(di)"), op.c("1e-6f"))));")
        lines.append("\(indent)const \(op.ty) \(pfx)jm_\(di) = \(op.add(op.c("1.0f"), op.mul("_dp\(lambdaIdx)", "\(pfx)jr_\(di)")));")
        lines.append("\(indent)const \(op.ty) \(pfx)jc_\(di) = \(op.mul("_dp\(betaIdx)", op.sub(op.mul("\(pfx)ja_\(di)", "\(pfx)ja_\(di)"), op.mul("\(pfx)jb_\(di)", "\(pfx)jb_\(di)"))));")
        lines.append("\(indent)const \(op.ty) \(pfx)f_\(r0) = \(op.mul("\(pfx)jc_\(di)", "\(pfx)jm_\(di)"));")
        if withJacobian {
          lines.append("\(indent)const \(op.ty) \(pfx)jsa_\(di) = \(op.div(op.selectGeZero("\(pfx)jza_\(di)", op.c("1.0f"), "\(pfx)jea_\(di)"), "\(pfx)j1a_\(di)"));")
          lines.append("\(indent)const \(op.ty) \(pfx)jsb_\(di) = \(op.div(op.selectGeZero("\(pfx)jzb_\(di)", op.c("1.0f"), "\(pfx)jeb_\(di)"), "\(pfx)j1b_\(di)"));")
          lines.append("\(indent)const \(op.ty) \(pfx)jdm_\(di) = \(op.mul(op.mul("\(pfx)jc_\(di)", "_dp\(lambdaIdx)"), op.div("\(pfx)jvds_\(di)", "\(pfx)jr_\(di)")));")
          lines.append(
            "\(indent)const \(op.ty) \(pfx)jd0_\(di) = \(op.signed(m0.sign, op.add(op.mul(op.mul(op.mul(op.c("2.0f"), "_dp\(betaIdx)"), op.mul("\(pfx)ja_\(di)", "\(pfx)jsa_\(di)")), "\(pfx)jm_\(di)"), "\(pfx)jdm_\(di)")));"
          )
          lines.append(
            "\(indent)const \(op.ty) \(pfx)jd1_\(di) = \(op.signed(m2.sign, op.sub(op.neg(op.mul(op.mul(op.mul(op.c("2.0f"), "_dp\(betaIdx)"), op.mul("\(pfx)jb_\(di)", "\(pfx)jsb_\(di)")), "\(pfx)jm_\(di)")), "\(pfx)jdm_\(di)")));"
          )
          dfuTerms[r0][m0.k].append("\(pfx)jd0_\(di)")
          dfuTerms[r0][m2.k].append("\(pfx)jd1_\(di)")
        }
        // Gate-Source diode (r0 + 1)
        lines.append("\(indent)const \(op.ty) \(pfx)jgx1_\(di) = \(op.mul(urExpr(r0 + 1), "_d_jinvNvt_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)jgeu1_\(di) = \(op.exp(op.min("\(pfx)jgx1_\(di)", op.c("30.0f"))));")
        lines.append(
          "\(indent)const \(op.ty) \(pfx)jge1_\(di) = \(op.mul("\(pfx)jgeu1_\(di)", op.add(op.c("1.0f"), op.max(op.sub("\(pfx)jgx1_\(di)", op.c("30.0f")), op.c("0.0f")))));"
        )
        lines.append("\(indent)const \(op.ty) \(pfx)f_\(r0 + 1) = \(op.mul("_dp\(isIdx)", op.sub("\(pfx)jge1_\(di)", op.c("1.0f"))));")
        if withJacobian {
          lines.append("\(indent)const \(op.ty) \(pfx)jgg1_\(di) = \(op.signed(m1.sign, op.mul("_d_jisOverNvt_\(di)", "\(pfx)jgeu1_\(di)")));")
          dfuTerms[r0 + 1][m1.k].append("\(pfx)jgg1_\(di)")
        }
        // Gate-Drain diode (r0 + 2)
        lines.append("\(indent)const \(op.ty) \(pfx)jgx2_\(di) = \(op.mul(urExpr(r0 + 2), "_d_jinvNvt_\(di)"));")
        lines.append("\(indent)const \(op.ty) \(pfx)jgeu2_\(di) = \(op.exp(op.min("\(pfx)jgx2_\(di)", op.c("30.0f"))));")
        lines.append(
          "\(indent)const \(op.ty) \(pfx)jge2_\(di) = \(op.mul("\(pfx)jgeu2_\(di)", op.add(op.c("1.0f"), op.max(op.sub("\(pfx)jgx2_\(di)", op.c("30.0f")), op.c("0.0f")))));"
        )
        lines.append("\(indent)const \(op.ty) \(pfx)f_\(r0 + 2) = \(op.mul("_dp\(isIdx)", op.sub("\(pfx)jge2_\(di)", op.c("1.0f"))));")
        if withJacobian {
          lines.append("\(indent)const \(op.ty) \(pfx)jgg2_\(di) = \(op.signed(m2.sign, op.mul("_d_jisOverNvt_\(di)", "\(pfx)jgeu2_\(di)")));")
          dfuTerms[r0 + 2][m2.k].append("\(pfx)jgg2_\(di)")
        }
      }
    }
  }

  if spec.emitCurrents {
    for r in 0..<R {
      lines.append("  \(op.ty) _outF_\(r) = \(op.c("0.0f"));")
    }
    lines.append("  int _haveConvergedF = 0;")
  }
  lines.append("  for (int _iter = 0; _iter < \(spec.iterations); _iter++) {")

  var dfuTerms: [[[String]]] = Array(
    repeating: Array(repeating: [], count: P), count: R)
  emitDevices(uAt: uVar, pfx: "_", indent: "    ", withJacobian: true, dfuTerms: &dfuTerms)

  // Collapse sparse df/du entries (nil if structurally zero).
  var dfuExpr: [[String?]] = Array(repeating: Array(repeating: nil, count: P), count: R)
  for r in 0..<R {
    for c in 0..<P {
      let terms = dfuTerms[r][c]
      if terms.count == 1 {
        dfuExpr[r][c] = terms[0]
      } else if terms.count > 1 {
        let name = "_dfu_\(r)_\(c)"
        lines.append("    const \(op.ty) \(name) = \(op.sum(terms));")
        dfuExpr[r][c] = name
      }
    }
  }

  // Assemble residual, rhs, and sparse Jacobian J[row][col] = -I - K * dfu.
  if isSimd {
    lines.append("    uint32x4_t _notConv = vdupq_n_u32(0u);")
  } else {
    lines.append("    int _conv = 1;")
  }
  var jVar: [[String?]] = Array(repeating: Array(repeating: nil, count: P), count: P)
  for row in 0..<P {
    var resExpr = op.sub("_p\(row)", uVar(row))
    for c in 0..<R {
      if let kv = kVar[row][c] {
        resExpr = op.sub(resExpr, op.mul(kv, "_f_\(c)"))
      }
    }
    lines.append("    const \(op.ty) _res_\(row) = \(resExpr);")
    lines.append("    \(op.ty) _rhs_\(row) = \(op.neg("_res_\(row)"));")
    let resTol = op.mul(op.c("1e-5f"), op.add(op.add(op.c("1.0f"), op.abs("_p\(row)")), op.abs(uVar(row))))
    if isSimd {
      lines.append("    _notConv = vorrq_u32(_notConv, vcgtq_f32(\(op.abs("_res_\(row)")), \(resTol)));")
    } else {
      lines.append("    if (\(op.abs("_res_\(row)")) > \(resTol)) _conv = 0;")
    }

    for col in 0..<P {
      var terms: [String] = []
      for r in 0..<R {
        if let kv = kVar[row][r], let df = dfuExpr[r][col] {
          terms.append(op.mul(kv, df))
        }
      }
      if row == col {
        let name = "_j_\(row)_\(col)"
        let rhs = terms.isEmpty ? op.c("-1.0f") : op.sub(op.c("-1.0f"), op.sum(terms))
        lines.append("    \(op.ty) \(name) = \(rhs);")
        jVar[row][col] = name
      } else if !terms.isEmpty {
        let name = "_j_\(row)_\(col)"
        lines.append("    \(op.ty) \(name) = \(op.neg(op.sum(terms)));")
        jVar[row][col] = name
      }
    }
  }

  // Unrolled sparse Gaussian elimination: J * du = rhs (zero arrays, pure registers).
  if P == 1 {
    lines.append("    const \(op.ty) _du_0 = \(op.div("_rhs_0", jVar[0][0]!));")
  } else {
    var invPivVar: [String?] = Array(repeating: nil, count: P)
    for k in 0..<P {
      let piv = jVar[k][k]!
      let activeRows = ((k + 1)..<P).filter { jVar[$0][k] != nil }
      if !activeRows.isEmpty {
        let invName = "_invPiv_\(k)"
        lines.append("    const \(op.ty) \(invName) = \(op.div(op.c("1.0f"), piv));")
        invPivVar[k] = invName
        for i in activeRows {
          let a = jVar[i][k]!
          let fac = "_fac_\(k)_\(i)"
          lines.append("    const \(op.ty) \(fac) = \(op.mul(a, invName));")
          for c in (k + 1)..<P {
            guard let x = jVar[k][c] else { continue }
            if let cur = jVar[i][c] {
              lines.append("    \(cur) = \(op.sub(cur, op.mul(fac, x)));")
            } else {
              let name = "_j_\(i)_\(c)"
              lines.append("    \(op.ty) \(name) = \(op.neg(op.mul(fac, x)));")
              jVar[i][c] = name
            }
          }
          lines.append("    _rhs_\(i) = \(op.sub("_rhs_\(i)", op.mul(fac, "_rhs_\(k)")));")
          jVar[i][k] = nil
        }
      }
    }
    for k in stride(from: P - 1, through: 0, by: -1) {
      var acc = "_rhs_\(k)"
      for c in (k + 1)..<P {
        if let a = jVar[k][c] {
          acc = op.sub(acc, op.mul(a, "_du_\(c)"))
        }
      }
      if let invName = invPivVar[k] {
        lines.append("    const \(op.ty) _du_\(k) = \(op.mul(acc, invName));")
      } else {
        lines.append("    const \(op.ty) _du_\(k) = \(op.div(acc, jVar[k][k]!));")
      }
    }
  }

  // Step update + limiting + convergence check.
  for i in 0..<P {
    let u = uVar(i)
    lines.append("    {")
    lines.append("      const \(op.ty) _uOld = \(u);")
    if let tp = tanhByPort[i] {
      let vl = "_vl\(tp.idx)"
      let invVl = "_invVl\(tp.idx)"
      lines.append("      const \(op.ty) _th = \(op.tanh(op.mul("_uOld", invVl)));")
      lines.append(
        "      const \(op.ty) _nxt = \(op.add("_th", op.mul(op.mul("_du_\(i)", op.sub(op.c("1.0f"), op.mul("_th", "_th"))), invVl)));"
      )
      lines.append("      const \(op.ty) _y = \(op.clamp("_nxt", op.c("-0.99999f"), op.c("0.99999f")));")
      lines.append(
        "      \(u) = \(op.mul(op.mul(vl, op.c("0.5f")), op.log(op.div(op.add(op.c("1.0f"), "_y"), op.sub(op.c("1.0f"), "_y")))));"
      )
    } else if jnByPort[i].isEmpty {
      lines.append(
        "      \(u) = \(op.add("_uOld", op.clamp("_du_\(i)", op.cf(-spec.limit), op.cf(spec.limit))));"
      )
    } else {
      lines.append("      \(op.ty) _nxt = \(op.add("_uOld", "_du_\(i)"));")
      for (ji, jn) in jnByPort[i] {
        lines.append("      {")
        lines.append("        const \(op.ty) _w0 = \(op.signed(jn.dir, "_uOld"));")
        lines.append("        \(op.ty) _w1 = \(op.signed(jn.dir, "_nxt"));")
        if isSimd {
          lines.append(
            "        const uint32x4_t _lim = vandq_u32(vcgtq_f32(vsubq_f32(_w1, _w0), _twoNvt\(ji)), vcgtq_f32(_w1, _vc\(ji)));"
          )
          lines.append("        if (vmaxvq_u32(_lim) != 0u) {")
          lines.append("          const float32x4_t _base = vmaxq_f32(_w0, vdupq_n_f32(0.0f));")
          lines.append(
            "          const float32x4_t _arg = vmaxq_f32(vaddq_f32(vdupq_n_f32(1.0f), vmulq_f32(vsubq_f32(_w1, _base), _invJnNvt\(ji))), vdupq_n_f32(1e-9f));"
          )
          lines.append("          const float32x4_t _comp = vaddq_f32(_base, vmulq_f32(_dp\(jn.nvtIdx), vlogf(_arg)));")
          lines.append("          _w1 = vbslq_f32(_lim, _comp, _w1);")
          lines.append("        }")
        } else {
          lines.append("        if ((_w1 - _w0) > _twoNvt\(ji) && _w1 > _vc\(ji)) {")
          lines.append("          const float _base = \(op.max("_w0", "0.0f"));")
          lines.append("          const float _arg = \(op.max("1.0f + (_w1 - _base) * _invJnNvt\(ji)", "1e-9f"));")
          lines.append("          _w1 = _base + _dp\(jn.nvtIdx) * \(op.log("_arg"));")
          lines.append("        }")
        }
        lines.append("        _nxt = \(op.signed(jn.dir, "_w1"));")
        lines.append("      }")
      }
      lines.append("      \(u) = _nxt;")
    }
    let stepTol = op.mul(op.c("1e-6f"), op.add(op.c("1.0f"), op.abs(u)))
    if isSimd {
      lines.append("      _notConv = vorrq_u32(_notConv, vcgtq_f32(\(op.abs(op.sub(u, "_uOld"))), \(stepTol)));")
    } else {
      lines.append("      if (\(op.abs(op.sub(u, "_uOld"))) > \(stepTol)) _conv = 0;")
    }
    lines.append("    }")
  }
  let convCond = isSimd ? "vmaxvq_u32(_notConv) == 0u" : "_conv"
  if spec.emitCurrents {
    lines.append("    if (\(convCond)) {")
    for r in 0..<R {
      lines.append("      _outF_\(r) = _f_\(r);")
    }
    lines.append("      _haveConvergedF = 1;")
    lines.append("      break;")
    lines.append("    }")
  } else {
    lines.append("    if (\(convCond)) break;")
  }
  lines.append("  }")

  // Optional final junction-guarded current evaluation for inference mode (`emitCurrents == true`).
  // When the Newton loop broke early on convergence and no junction exceeds its guard cap,
  // `_outF_*` already holds the exact KCL-converged device currents.
  if spec.emitCurrents {
    if !spec.junctions.isEmpty {
      lines.append("  if (_haveConvergedF) {")
      for (ji, jn) in spec.junctions.enumerated() {
        let gw = op.signed(jn.dir, uVar(jn.distinctPort))
        let gcap = op.add("_vc\(ji)", op.c("0.2f"))
        if isSimd {
          lines.append("    if (vmaxvq_u32(vcgtq_f32(\(gw), \(gcap))) != 0u) _haveConvergedF = 0;")
        } else {
          lines.append("    if (\(gw) > \(gcap)) _haveConvergedF = 0;")
        }
      }
      lines.append("  }")
    }
    lines.append("  if (!_haveConvergedF) {")
    for i in 0..<P {
      lines.append("    \(op.ty) _gu\(i) = \(uVar(i));")
      for (ji, jn) in jnByPort[i] {
        lines.append("    {")
        lines.append("      const \(op.ty) _gw = \(op.signed(jn.dir, "_gu\(i)"));")
        lines.append("      const \(op.ty) _gcap = \(op.add("_vc\(ji)", op.c("0.2f")));")
        lines.append("      _gu\(i) = \(op.signed(jn.dir, op.min("_gw", "_gcap")));")
        lines.append("    }")
      }
    }
    var dummyDfu: [[[String]]] = []
    emitDevices(uAt: { "_gu\($0)" }, pfx: "_ff_", indent: "    ", withJacobian: false, dfuTerms: &dummyDfu)
    for r in 0..<R {
      lines.append("    _outF_\(r) = _ff_f_\(r);")
    }
    lines.append("  }")
  }

  // Unpack outputs into scalar `_cn<uid>_o*` variables.
  if isSimd {
    for lane in 0..<L {
      for p in 0..<P {
        lines.append("  _cn\(uid)_o\(lane * perLane + p) = vgetq_lane_f32(\(uVar(p)), \(lane));")
      }
      if spec.emitCurrents {
        for r in 0..<R {
          lines.append("  _cn\(uid)_o\(lane * perLane + P + r) = vgetq_lane_f32(_outF_\(r), \(lane));")
        }
      }
    }
  } else {
    let lane = scalarLane!
    for p in 0..<P {
      lines.append("  _cn\(uid)_o\(lane * perLane + p) = \(uVar(p));")
    }
    if spec.emitCurrents {
      for r in 0..<R {
        lines.append("  _cn\(uid)_o\(lane * perLane + P + r) = _outF_\(r);")
      }
    }
  }

  lines.append("}")
  return lines.joined(separator: "\n")
}
