import Foundation

/// Specification for an inline converging Newton solver over a circuit's
/// nonlinear device ports (`u = p - K f(u)`).
///
/// The solver runs completely under `detach` (zero gradients flow through it);
/// `CircuitForm` follows it with one differentiable corrected Newton step
/// carrying exact implicit-function-theorem gradients.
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
    gOut: Float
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
  }
}

private func isZeroLiteral(_ s: String) -> Bool {
  let t = s.trimmingCharacters(in: .whitespaces)
  return t == "0.0f" || t == "0.0" || t == "-0.0f" || t == "-0.0" || t == "0"
}

/// Emits a self-contained, register-only C/MSL block that solves `p - K f(u) - u = 0`
/// into scalar variables `_cn<uid>_u0 .. _cn<uid>_u{P-1}` with up to `spec.iterations`
/// Newton steps and early convergence exit.
///
/// All inner `P`/`R` loops and the `P×P` linear solve are unrolled at codegen time
/// into scalar registers (avoiding thread-private stack arrays that spill to DRAM on GPU),
/// and structurally zero `K` / `df/du` / `J` entries are omitted.
///
/// Input layout in `ins`:
/// - `0 ..< P`: initial guess `start[0..<P]`
/// - `P ..< 2*P`: open-circuit port voltages `p[0..<P]`
/// - `2*P ..< 2*P + P*R`: impedance matrix `K[row * R + col]`
/// - `2*P + P*R ..< ...`: device parameter values referenced by index
public func emitCircuitNewtonCode(
  spec: CircuitNewtonSpec,
  ins: [String],
  uid: Int,
  isMetal: Bool
) -> String {
  let P = spec.distinctPorts
  let R = spec.rawPorts
  let fnExp = isMetal ? "metal::exp" : "expf"
  let fnLog = isMetal ? "metal::log" : "logf"
  let fnAbs = isMetal ? "metal::abs" : "fabsf"
  let fnMin = isMetal ? "metal::min" : "fminf"
  let fnMax = isMetal ? "metal::max" : "fmaxf"
  func fnTanh(_ x: String) -> String {
    isMetal
      ? "metal::tanh(metal::clamp(\(x), -15.0f, 15.0f))"
      : "tanhf(fminf(fmaxf(\(x), -15.0f), 15.0f))"
  }
  func softplus(_ z: String) -> String {
    "(\(fnMax)(\(z), 0.0f) + \(fnLog)(1.0f + \(fnExp)(-\(fnAbs)(\(z)))))"
  }
  func sigmoid(_ z: String) -> String {
    "(0.5f * (1.0f + \(fnTanh("0.5f * (\(z))"))))"
  }

  func uVar(_ i: Int) -> String { "_cn\(uid)_u\(i)" }

  var lines: [String] = []
  for i in 0..<P {
    lines.append("float \(uVar(i)) = \(ins[i]);")
  }
  lines.append("{")

  // Hoist p and non-zero K entries out of the Newton loop into scalar registers.
  for i in 0..<P {
    lines.append("  const float _p\(i) = \(ins[P + i]);")
  }
  let kBase = 2 * P
  var kVar: [[String?]] = Array(repeating: Array(repeating: nil, count: R), count: P)
  for row in 0..<P {
    for col in 0..<R {
      let expr = ins[kBase + row * R + col]
      if !isZeroLiteral(expr) {
        let name = "_k_\(row)_\(col)"
        lines.append("  const float \(name) = \(expr);")
        kVar[row][col] = name
      }
    }
  }

  // Hoist all referenced device/junction/tanh parameter inputs out of the loop.
  var paramIndices = Set<Int>()
  for dev in spec.devices {
    switch dev {
    case .diode(_, let isIdx, let nvtIdx):
      paramIndices.insert(isIdx)
      paramIndices.insert(nvtIdx)
    case .bjt(_, let isIdx, let vtIdx):
      paramIndices.insert(isIdx)
      paramIndices.insert(vtIdx)
    case .triode(
      _, let gIdx, let cIdx, let muIdx, let gammaIdx,
      let ggIdx, let cgIdx, let xiIdx, let ig0Idx):
      for idx in [gIdx, cIdx, muIdx, gammaIdx, ggIdx, cgIdx, xiIdx, ig0Idx] {
        paramIndices.insert(idx)
      }
    case .opamp(_, let srIdx, let gbwIdx, let vmaxIdx, let voIdx, let dvoIdx):
      for idx in [srIdx, gbwIdx, vmaxIdx, voIdx, dvoIdx] {
        paramIndices.insert(idx)
      }
    }
  }
  for jn in spec.junctions {
    paramIndices.insert(jn.nvtIdx)
    paramIndices.insert(jn.isIdx)
  }
  for tp in spec.tanhPorts {
    paramIndices.insert(tp.srIdx)
    paramIndices.insert(tp.gbwIdx)
  }
  for idx in paramIndices.sorted() {
    lines.append("  const float _dp\(idx) = \(ins[idx]);")
  }

  // Precompute loop-invariant per-device reciprocals/scales.
  let half = Float(0.5 * Double(spec.period))
  let negGOut = Float(-Double(spec.gOut))
  for (di, dev) in spec.devices.enumerated() {
    switch dev {
    case .diode(_, let isIdx, let nvtIdx):
      lines.append("  const float _d_invNvt_\(di) = 1.0f / _dp\(nvtIdx);")
      lines.append("  const float _d_isOverNvt_\(di) = _dp\(isIdx) * _d_invNvt_\(di);")
    case .bjt(_, let isIdx, let vtIdx):
      lines.append("  const float _d_invVt_\(di) = 1.0f / _dp\(vtIdx);")
      lines.append("  const float _d_isOverVt_\(di) = _dp\(isIdx) * _d_invVt_\(di);")
    case .triode(
      _, let gIdx, let cIdx, let muIdx, let gammaIdx,
      let ggIdx, let cgIdx, let xiIdx, _):
      lines.append("  const float _d_invC_\(di) = 1.0f / _dp\(cIdx);")
      lines.append("  const float _d_invMu_\(di) = 1.0f / _dp\(muIdx);")
      lines.append("  const float _d_invCg_\(di) = 1.0f / _dp\(cgIdx);")
      lines.append("  const float _d_gGam_\(di) = _dp\(gIdx) * _dp\(gammaIdx);")
      lines.append("  const float _d_gamM1_\(di) = _dp\(gammaIdx) - 1.0f;")
      lines.append("  const float _d_ggXi_\(di) = _dp\(ggIdx) * _dp\(xiIdx);")
      lines.append("  const float _d_xiM1_\(di) = _dp\(xiIdx) - 1.0f;")
    case .opamp(_, let srIdx, let gbwIdx, let vmaxIdx, let voIdx, let dvoIdx):
      lines.append("  const float _d_vlin_\(di) = _dp\(srIdx) / (6.283185307179586f * _dp\(gbwIdx));")
      lines.append("  const float _d_invVlin_\(di) = 1.0f / _d_vlin_\(di);")
      lines.append("  const float _d_w_\(di) = 0.01f * _dp\(vmaxIdx);")
      lines.append("  const float _d_invW_\(di) = 1.0f / _d_w_\(di);")
      lines.append("  const float _d_halfSr_\(di) = \(half)f * _dp\(srIdx);")
      lines.append("  const float _d_voBase_\(di) = _dp\(voIdx) + \(half)f * _dp\(dvoIdx);")
    }
  }

  // Precompute Vcrit and reciprocals for each junction once before the Newton loop.
  for (ji, jn) in spec.junctions.enumerated() {
    lines.append(
      "  const float _vc\(ji) = _dp\(jn.nvtIdx) * \(fnLog)(_dp\(jn.nvtIdx) / (1.4142135623730951f * _dp\(jn.isIdx)));"
    )
    lines.append("  const float _twoNvt\(ji) = 2.0f * _dp\(jn.nvtIdx);")
    lines.append("  const float _invJnNvt\(ji) = 1.0f / _dp\(jn.nvtIdx);")
  }
  // Precompute Vlin for each op-amp tanh port once before the loop.
  for (ti, tp) in spec.tanhPorts.enumerated() {
    lines.append("  const float _vl\(ti) = _dp\(tp.srIdx) / (6.283185307179586f * _dp\(tp.gbwIdx));")
    lines.append("  const float _invVl\(ti) = 1.0f / _vl\(ti);")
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

  func urExpr(_ r: Int) -> String {
    let m = spec.portMap[r]
    return m.sign > 0 ? uVar(m.k) : "(-\(uVar(m.k)))"
  }

  lines.append("  for (int _iter = 0; _iter < \(spec.iterations); _iter++) {")

  // Evaluate raw device currents _f{r} and sparse df/du terms (raw x distinct).
  var dfuTerms: [[[String]]] = Array(
    repeating: Array(repeating: [], count: P), count: R)

  for (di, dev) in spec.devices.enumerated() {
    switch dev {
    case .diode(let r, let isIdx, _):
      let m = spec.portMap[r]
      let sg = m.sign > 0 ? "" : "-"
      lines.append("    const float _dx_\(r) = \(urExpr(r)) * _d_invNvt_\(di);")
      lines.append("    const float _deu_\(r) = \(fnExp)(\(fnMin)(_dx_\(r), 30.0f));")
      lines.append("    const float _de_\(r) = _deu_\(r) * (1.0f + \(fnMax)(_dx_\(r) - 30.0f, 0.0f));")
      lines.append("    const float _f_\(r) = _dp\(isIdx) * (_de_\(r) - 1.0f);")
      lines.append("    const float _dg_\(r) = \(sg)(_d_isOverNvt_\(di) * _deu_\(r));")
      dfuTerms[r][m.k].append("_dg_\(r)")

    case .bjt(let r0, let isIdx, _):
      for j in 0..<2 {
        let r = r0 + j
        let m = spec.portMap[r]
        let sg = m.sign > 0 ? "" : "-"
        lines.append("    const float _dx_\(r) = \(urExpr(r)) * _d_invVt_\(di);")
        lines.append("    const float _deu_\(r) = \(fnExp)(\(fnMin)(_dx_\(r), 30.0f));")
        lines.append("    const float _de_\(r) = _deu_\(r) * (1.0f + \(fnMax)(_dx_\(r) - 30.0f, 0.0f));")
        lines.append("    const float _f_\(r) = _dp\(isIdx) * (_de_\(r) - 1.0f);")
        lines.append("    const float _dg_\(r) = \(sg)(_d_isOverVt_\(di) * _deu_\(r));")
        dfuTerms[r][m.k].append("_dg_\(r)")
      }

    case .triode(
      let r0, let gIdx, let cIdx, _, let gammaIdx,
      let ggIdx, let cgIdx, let xiIdx, let ig0Idx):
      let m0 = spec.portMap[r0], m1 = spec.portMap[r0 + 1]
      let sg0 = m0.sign > 0 ? "" : "-"
      let sg1 = m1.sign > 0 ? "" : "-"
      lines.append("    const float _vgk_\(di) = \(urExpr(r0));")
      lines.append("    const float _vak_\(di) = \(urExpr(r0 + 1));")
      lines.append("    const float _tz_\(di) = _dp\(cIdx) * (_vak_\(di) * _d_invMu_\(di) + _vgk_\(di));")
      lines.append("    const float _tl_\(di) = \(softplus("_tz_\(di)")) * _d_invC_\(di);")
      lines.append("    const float _tlogl_\(di) = \(fnLog)(_tl_\(di) + 1e-30f);")
      lines.append("    const float _f_\(r0) = _dp\(gIdx) * \(fnExp)(_dp\(gammaIdx) * _tlogl_\(di));")
      lines.append("    const float _tzq_\(di) = _dp\(cgIdx) * _vgk_\(di);")
      lines.append("    const float _tlq_\(di) = \(softplus("_tzq_\(di)")) * _d_invCg_\(di);")
      lines.append("    const float _tloglq_\(di) = \(fnLog)(_tlq_\(di) + 1e-30f);")
      lines.append(
        "    const float _f_\(r0 + 1) = _dp\(ggIdx) * \(fnExp)(_dp\(xiIdx) * _tloglq_\(di)) + _dp\(ig0Idx);"
      )
      lines.append(
        "    const float _tdG_\(di) = _d_gGam_\(di) * \(fnExp)(_d_gamM1_\(di) * _tlogl_\(di)) * \(sigmoid("_tz_\(di)"));"
      )
      lines.append("    const float _tdG0_\(di) = \(sg0)_tdG_\(di);")
      lines.append("    const float _tdG1_\(di) = \(sg1)(_tdG_\(di) * _d_invMu_\(di));")
      lines.append(
        "    const float _tdIg_\(di) = \(sg0)(_d_ggXi_\(di) * \(fnExp)(_d_xiM1_\(di) * _tloglq_\(di)) * \(sigmoid("_tzq_\(di)")));"
      )
      dfuTerms[r0][m0.k].append("_tdG0_\(di)")
      dfuTerms[r0][m1.k].append("_tdG1_\(di)")
      dfuTerms[r0 + 1][m0.k].append("_tdIg_\(di)")

    case .opamp(let r, _, _, let vmaxIdx, _, _):
      let m = spec.portMap[r]
      let sg = m.sign > 0 ? "" : "-"
      lines.append("    const float _oth_\(di) = \(fnTanh("\(urExpr(r)) * _d_invVlin_\(di)"));")
      lines.append("    const float _odth_\(di) = (1.0f - _oth_\(di) * _oth_\(di)) * _d_invVlin_\(di);")
      lines.append("    const float _otgt_\(di) = _d_voBase_\(di) + _d_halfSr_\(di) * _oth_\(di);")
      lines.append("    const float _odtgt_\(di) = _d_halfSr_\(di) * _odth_\(di);")
      lines.append("    const float _ohi_\(di) = (_otgt_\(di) - _dp\(vmaxIdx)) * _d_invW_\(di);")
      lines.append("    const float _olo_\(di) = (-_otgt_\(di) - _dp\(vmaxIdx)) * _d_invW_\(di);")
      lines.append(
        "    const float _orv_\(di) = (_otgt_\(di) - _d_w_\(di) * \(softplus("_ohi_\(di)"))) + _d_w_\(di) * \(softplus("_olo_\(di)"));"
      )
      lines.append(
        "    const float _orsl_\(di) = (1.0f - \(sigmoid("_ohi_\(di)"))) - \(sigmoid("_olo_\(di)"));"
      )
      lines.append("    const float _f_\(r) = \(negGOut)f * _orv_\(di);")
      lines.append("    const float _odg_\(di) = \(sg)(\(negGOut)f * _orsl_\(di) * _odtgt_\(di));")
      dfuTerms[r][m.k].append("_odg_\(di)")
    }
  }

  // Collapse sparse df/du entries to scalar expressions (nil if structurally zero).
  var dfuExpr: [[String?]] = Array(repeating: Array(repeating: nil, count: P), count: R)
  for r in 0..<R {
    for c in 0..<P {
      let terms = dfuTerms[r][c]
      if terms.count == 1 {
        dfuExpr[r][c] = terms[0]
      } else if terms.count > 1 {
        let name = "_dfu_\(r)_\(c)"
        lines.append("    const float \(name) = \(terms.joined(separator: " + "));")
        dfuExpr[r][c] = name
      }
    }
  }

  // Assemble residual, rhs, and sparse scalar Jacobian J[row][col] = -I - K * dfu.
  // int, not bool: the C backend has no <stdbool.h>.
  lines.append("    int _conv = 1;")
  var jVar: [[String?]] = Array(repeating: Array(repeating: nil, count: P), count: P)
  for row in 0..<P {
    var resExpr = "_p\(row) - \(uVar(row))"
    for c in 0..<R {
      if let kv = kVar[row][c] {
        resExpr += " - \(kv) * _f_\(c)"
      }
    }
    lines.append("    const float _res_\(row) = \(resExpr);")
    lines.append("    float _rhs_\(row) = -_res_\(row);")
    lines.append(
      "    if (\(fnAbs)(_res_\(row)) > 1e-5f * (1.0f + \(fnAbs)(_p\(row)) + \(fnAbs)(\(uVar(row))))) _conv = 0;"
    )

    for col in 0..<P {
      var terms: [String] = []
      for r in 0..<R {
        if let kv = kVar[row][r], let df = dfuExpr[r][col] {
          terms.append("\(kv) * \(df)")
        }
      }
      if row == col {
        let name = "_j_\(row)_\(col)"
        let rhs = terms.isEmpty ? "-1.0f" : "-1.0f - (\(terms.joined(separator: " + ")))"
        lines.append("    float \(name) = \(rhs);")
        jVar[row][col] = name
      } else if !terms.isEmpty {
        let name = "_j_\(row)_\(col)"
        lines.append("    float \(name) = -(\(terms.joined(separator: " + ")));")
        jVar[row][col] = name
      }
    }
  }

  // Unrolled sparse Gaussian elimination: J * du = rhs (zero arrays, pure registers).
  if P == 1 {
    lines.append("    const float _du_0 = _rhs_0 / \(jVar[0][0]!);")
  } else {
    var invPivVar: [String?] = Array(repeating: nil, count: P)
    for k in 0..<P {
      let piv = jVar[k][k]!
      let activeRows = ((k + 1)..<P).filter { jVar[$0][k] != nil }
      if !activeRows.isEmpty {
        let invName = "_invPiv_\(k)"
        lines.append("    const float \(invName) = 1.0f / \(piv);")
        invPivVar[k] = invName
        for i in activeRows {
          let a = jVar[i][k]!
          let fac = "_fac_\(k)_\(i)"
          lines.append("    const float \(fac) = \(a) * \(invName);")
          for c in (k + 1)..<P {
            guard let x = jVar[k][c] else { continue }
            if let cur = jVar[i][c] {
              lines.append("    \(cur) -= \(fac) * \(x);")
            } else {
              let name = "_j_\(i)_\(c)"
              lines.append("    float \(name) = -(\(fac) * \(x));")
              jVar[i][c] = name
            }
          }
          lines.append("    _rhs_\(i) -= \(fac) * _rhs_\(k);")
          jVar[i][k] = nil
        }
      }
    }
    for k in stride(from: P - 1, through: 0, by: -1) {
      var acc = "_rhs_\(k)"
      for c in (k + 1)..<P {
        if let a = jVar[k][c] {
          acc += " - \(a) * _du_\(c)"
        }
      }
      if let invName = invPivVar[k] {
        lines.append("    const float _du_\(k) = (\(acc)) * \(invName);")
      } else {
        lines.append("    const float _du_\(k) = (\(acc)) / \(jVar[k][k]!);")
      }
    }
  }

  // Step update + limiting + convergence check.
  for i in 0..<P {
    let u = uVar(i)
    lines.append("    {")
    lines.append("      const float _uOld = \(u);")
    if let tp = tanhByPort[i] {
      let vl = "_vl\(tp.idx)"
      let invVl = "_invVl\(tp.idx)"
      lines.append("      const float _th = \(fnTanh("_uOld * \(invVl)"));")
      lines.append("      const float _nxt = _th + (_du_\(i) * (1.0f - _th * _th)) * \(invVl);")
      lines.append("      const float _y = \(fnMin)(\(fnMax)(_nxt, -0.99999f), 0.99999f);")
      lines.append("      \(u) = \(vl) * 0.5f * \(fnLog)((1.0f + _y) / (1.0f - _y));")
    } else if jnByPort[i].isEmpty {
      lines.append(
        "      \(u) = _uOld + \(fnMin)(\(fnMax)(_du_\(i), \(-spec.limit)f), \(spec.limit)f);"
      )
    } else {
      lines.append("      float _nxt = _uOld + _du_\(i);")
      for (ji, jn) in jnByPort[i] {
        let dStr = jn.dir > 0 ? "" : "-"
        lines.append("      {")
        lines.append("        const float _w0 = \(dStr)_uOld;")
        lines.append("        float _w1 = \(dStr)_nxt;")
        lines.append("        if ((_w1 - _w0) > _twoNvt\(ji) && _w1 > _vc\(ji)) {")
        lines.append("          const float _base = \(fnMax)(_w0, 0.0f);")
        lines.append(
          "          const float _arg = \(fnMax)(1.0f + (_w1 - _base) * _invJnNvt\(ji), 1e-9f);"
        )
        lines.append("          _w1 = _base + _dp\(jn.nvtIdx) * \(fnLog)(_arg);")
        lines.append("        }")
        lines.append("        _nxt = \(dStr)_w1;")
        lines.append("      }")
      }
      lines.append("      \(u) = _nxt;")
    }
    lines.append(
      "      if (\(fnAbs)(\(u) - _uOld) > 1e-6f * (1.0f + \(fnAbs)(\(u)))) _conv = 0;"
    )
    lines.append("    }")
  }
  lines.append("    if (_conv) break;")
  lines.append("  }")
  lines.append("}")
  return lines.joined(separator: "\n")
}
