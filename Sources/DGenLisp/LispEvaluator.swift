// LispEvaluator - AST → DGenLazy Signal/Tensor graph building
//
// Walks AST nodes from LispParser and calls DGenLazy APIs to build
// the computation graph. Supports arithmetic, math, signal generators,
// stateful ops, effects, I/O, tensors, macros, and history feedback.

import DGen
import DGenLazy
import Foundation

// Resolve Tensor ambiguity: DGenLazy.Tensor is the one we use everywhere
typealias Tensor = DGenLazy.Tensor

// MARK: - Types

enum EvalResult {
  case signal(Signal)
  case tensor(Tensor)
  case signalTensor(SignalTensor)
  case tuple([EvalResult])
  case float(Float)
  case none
}

/// What a top-level binding holds, as reported to hosts (`bindingShapes`).
struct BindingShape: Codable, Equatable {
  enum Kind: String, Codable {
    /// A per-sample scalar signal.
    case signal
    /// A compile-time number.
    case constant
    /// A constant (per-patch) tensor.
    case tensor
    /// A per-sample tensor: a multichannel signal.
    case signalTensor = "signal-tensor"
    /// A tensor history declared with `@shape`.
    case tensorHistory = "tensor-history"
    /// Several values (destructured or not); see `elements`.
    case tuple
    /// A form with no value (e.g. a write).
    case none
  }
  let kind: Kind
  /// The tensor shape; `[]` for scalars and constants.
  let shape: [Int]
  /// A tuple's element shapes.
  let elements: [BindingShape]?

  init(kind: Kind, shape: [Int], elements: [BindingShape]? = nil) {
    self.kind = kind
    self.shape = shape
    self.elements = elements
  }

  init(_ value: EvalResult) {
    switch value {
    case .signal: self.init(kind: .signal, shape: [])
    case .float: self.init(kind: .constant, shape: [])
    case .tensor(let t): self.init(kind: .tensor, shape: t.shape)
    case .signalTensor(let st): self.init(kind: .signalTensor, shape: st.shape)
    case .tuple(let values):
      self.init(kind: .tuple, shape: [], elements: values.map(BindingShape.init))
    case .none: self.init(kind: .none, shape: [])
    }
  }
}

/// The top-level form whose evaluation threw.
struct FailedForm: Codable, Equatable {
  /// Its position among the top-level forms, from 0.
  let index: Int
  /// Its operator: `def`, `write-history`, `out`, `param`, …
  let op: String
  /// What it names: a `def`'s binding (the first of a destructuring def), a
  /// history's name, a param's name; nil when it names nothing.
  let name: String?
  /// The error, as printed after `Error: `.
  let message: String

  init(node: ASTNode, index: Int, error: Error) {
    self.index = index
    var op = ""
    var name: String? = nil
    if case .list(let elements) = node, case .atom(let head)? = elements.first {
      op = head
      if elements.count > 1 {
        switch elements[1] {
        case .atom(let atom) where !atom.hasPrefix("@"): name = atom
        case .list(let targets):
          if op == "def", case .atom(let first)? = targets.first { name = first }
        default: break
        }
      }
    }
    self.op = op
    self.name = name
    self.message = (error as? LispError)?.message ?? "\(error)"
  }

  /// `(def biquad-2)`, `(write-history h)`, or the bare op.
  var label: String {
    name.map { "(\(op) \($0))" } ?? "(\(op))"
  }
}

/// The `<name>.shapes.json` a compile writes whether or not it succeeds.
struct BindingShapesReport: Codable {
  let bindingShapes: [String: BindingShape]
  /// The top-level form whose evaluation failed, if evaluation failed.
  let failedForm: FailedForm?
}

struct ParamInfo {
  let name: String
  let canonicalName: String
  let cellId: CellID?
  let defaultValue: Float
  let min: Float?
  let max: Float?
  let unit: String?
  let hidden: Bool
  let group: String?
  let env: String?
  let role: UIEnvelopeRole?
  let generatedKind: String?
  let generatedFor: String?
  let modulationMode: ModulationMode?
  let modulationDepthMin: Float?
  let modulationDepthMax: Float?
  let modulationActiveParamName: String?
  let modulationResolvedSymbolName: String?
  let generatedModulatorSlot: Int?
  let options: ParamOptions?
  let extraAttributes: [String: String]
}

struct OutputInfo {
  let channel: Int
  let signal: Signal
  let name: String?
  let modulatorSlot: Int?
  /// Optional host routing role declared via `@role <role>` on `@modulator`
  /// outputs (`trigger`, `gate`, `velocity`, `duration`, `note`, `mod`).
  var modulatorRole: String? = nil
  /// `@amp true`: the voice's amp-activity flag (nonzero while the voice is
  /// audible), so a host can retire a released voice once it reads 0.
  let amp: Bool
  /// True for the hidden output a `probe` form lowers to; its channel is
  /// assigned by the compiler after evaluation (see `ProbeInfo`).
  var probe: Bool = false
}

/// One evaluation of a `(probe <signal-or-tensor> …)` form: a host-visible view
/// of a scalar signal (lowered to a hidden output channel placed after every
/// user-declared output) or a tensor signal (written into a persistent memory
/// cell read by the host after each block).
struct ProbeInfo {
  let signal: Signal?
  /// `@id`, or `probe-<ordinal>` in evaluation order when omitted.
  let id: String
  /// 0, 1, 2… among probes sharing this `id`, in evaluation order.
  let occurrence: Int
  /// `@view` hint passed through to the manifest uninterpreted.
  let view: String
  let name: String?
  /// 0-indexed output channel for scalar probes; assigned once the whole source
  /// is evaluated. Nil for tensor probes.
  var channel: Int? = nil
  /// Logical memory cell ID for tensor probes; nil for scalar probes.
  let cellId: Int?
  /// Tensor shape for tensor probes; nil for scalar probes.
  let shape: [Int]?
}

struct TensorOutputInfo {
  let channel: Int
  let signal: SignalTensor
  let name: String?
  let modulatorSlot: Int?
  var modulatorRole: String? = nil
}

struct InputInfo {
  let channel: Int
  let name: String?
  let modulatorSlot: Int?
}

struct TensorInfo {
  var name: String
  let shape: [Int]
  let kind: String
  let mutable: Bool
  let sourceFile: String?
  let sourceSampleRate: Float?
  let data: [Float]?
}

struct MacroDefinition {
  let params: [String]
  let body: [ASTNode]
}

// MARK: - Evaluator

class LispEvaluator {
  var definitions: [String: EvalResult] = [:]
  var historyBindings: [String: (read: Signal, write: (Signal) -> Signal)] = [:]
  var tensorHistoryBindings: [String: TensorHistory] = [:]
  var macros: [String: MacroDefinition] = [:]
  var params: [ParamInfo] = []
  private var paramNamespace = ParamNamespace()
  private var evaluatedParamIdentities: Set<ParamIdentity> = []
  private var paramValues: [String: EvalResult] = [:]
  var outputs: [OutputInfo] = []
  var tensorOutputs: [TensorOutputInfo] = []
  /// Probes in evaluation order. Their channels are assigned and their hidden
  /// outputs appended to `outputs` at the end of `evaluate(nodes:)`.
  var probes: [ProbeInfo] = []
  /// `--no-probes`: `probe` is a plain identity with no channel or manifest entry.
  var probesEnabled: Bool = true
  /// When true (offline batch forward/autograd evaluation), skip host-facing
  /// `@amp` and `@modulator` outputs just as dataset training does.
  var skipHostOnlyOutputs: Bool = false
  var inputs: [InputInfo] = []
  /// Modulator slots claimed by `(ext N)`: the host feeds slot N from its ext
  /// input N instead of a configurable modulation source.
  var extSlots: Set<Int> = []
  var tensors: [TensorInfo] = []
  var macroExpansionCounter: Int = 0

  // MARK: Dataset training (DatasetForms.swift)

  /// Attached by `train-dataset`; nil in compiles, where every dataset form is identity-like.
  var dataset: DatasetContext?
  /// `(learn ...)` values by name: every use of a name is the same graph value.
  var learnedScalars: [String: EvalResult] = [:]
  /// Current numeric value of each `(learn ...)` name (file, trainer leaf or INIT).
  var learnedNumbers: [String: Double] = [:]
  var rowLayouts: [String: RowLayout] = [:]
  var learnableTensors: [LearnableTensorInfo] = []
  var latentTables: [LatentTableInfo] = []
  var paramRows: [ParamRowInfo] = []
  var rowDataInfo: [RowDataInfo] = []
  /// Shapes of `latent-out` values, in evaluation order.
  var latentOutShapes: [[Int]] = []

  // MARK: Binding shapes (for hosts that draw the patch)
  //
  // A patch editor emits one top-level `def` per node, so the shape of each
  // top-level binding tells it what flows out of that node: a scalar, or a
  // tensor of some shape (drawn as a multichannel cable). Recorded as the
  // evaluator binds, so a failed evaluation still reports everything bound
  // before the error, plus the binding that was being evaluated when it
  // failed. Macro-local defs (renamed `_mN_…`) are not reported.

  /// Top-level binding name → what it holds.
  private(set) var bindingShapes: [String: BindingShape] = [:]
  /// The top-level form whose evaluation threw, if any: which node a patch
  /// editor should mark with the error.
  private(set) var failedForm: FailedForm?
  /// > 0 while expanding a macro body.
  private var macroDepth = 0
  let sourceDirectory: URL
  let reusesRegisteredParameters: Bool
  /// When present, scalar patch parameters and state are lifted into this
  /// lane dimension. Values are natural-unit parameter tensors supplied by
  /// the multistart harness; patch source remains unchanged.
  let batchLaneCount: Int?
  let batchParameterValues: [String: EvalResult]

  init(
    sourceDirectory: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath),
    reusesRegisteredParameters: Bool = false,
    batchLaneCount: Int? = nil,
    batchParameterValues: [String: EvalResult] = [:]
  ) {
    self.sourceDirectory = sourceDirectory
    self.reusesRegisteredParameters = reusesRegisteredParameters
    self.batchLaneCount = batchLaneCount
    self.batchParameterValues = batchParameterValues
  }

  // MARK: - Top-level evaluation

  func evaluate(source: String) throws {
    let nodes = try parseSource(source)
    try evaluate(nodes: nodes)
  }

  func evaluate(nodes: [ASTNode]) throws {
    if reusesRegisteredParameters {
      // Every non-parameter value belongs to the computation graph generation
      // in which it was built. Never let those stale node IDs leak into a
      // re-evaluation after backward() has cleared that generation.
      definitions.removeAll()
      historyBindings.removeAll()
      tensorHistoryBindings.removeAll()
      macros.removeAll()
      params.removeAll()
      paramNamespace.removeAll()
      evaluatedParamIdentities.removeAll()
      paramValues.removeAll()
      outputs.removeAll()
      tensorOutputs.removeAll()
      probes.removeAll()
      inputs.removeAll()
      extSlots.removeAll()
      tensors.removeAll()
      macroExpansionCounter = 0
      rowLayouts.removeAll()
      learnableTensors.removeAll()
      latentTables.removeAll()
      paramRows.removeAll()
    }
    bindingShapes.removeAll()
    failedForm = nil
    try predeclareTopLevelParams(in: nodes)
    // DGEN_DEBUG_FORM_NODES=<path>: the first node id each top-level form
    // created, for attributing generated code to source forms.
    let formLog = ProcessInfo.processInfo.environment["DGEN_DEBUG_FORM_NODES"]
    var formLines: [String] = []
    defer {
      if let formLog { try? formLines.joined(separator: "\n").write(toFile: formLog, atomically: true, encoding: .utf8) }
    }
    for (index, node) in nodes.enumerated() {
      if formLog != nil {
        var label = "form\(index)"
        if case .list(let elements) = node, elements.count >= 2 {
          label = "\(elements[0])".prefix(20) + " " + "\(elements[1])".prefix(60)
        }
        formLines.append("\(LazyGraphContext.current.nodeWatermark)\t\(label.replacingOccurrences(of: "\n", with: " "))")
      }
      do {
        let _ = try evaluateAST(node)
      } catch {
        // Name the failing top-level form so a host can mark its node: a
        // patch editor emits one form per node (`(def name …)`, or
        // `(write-history name …)`, `(out … )` …).
        failedForm = FailedForm(node: node, index: index, error: error)
        throw error
      }
    }
    assignProbeChannels()
    try validateParamUIMetadata(params)
  }

  /// Places every probe on its own channel after the highest user-declared
  /// output channel (audio, `@modulator`, `@amp`, tensor outputs) and lowers
  /// it to an ordinary scalar output, which keeps it a graph root. Runs after
  /// the whole source is evaluated so an `out` later in the source can't
  /// collide with a probe. Idempotent across repeated `evaluate` calls.
  private func assignProbeChannels() {
    outputs.removeAll(where: \.probe)
    guard !probes.isEmpty else { return }
    let highestUserChannel = max(
      outputs.map(\.channel).max() ?? -1,
      tensorOutputs.map(\.channel).max() ?? -1
    )
    var nextChannel = highestUserChannel + 1
    for index in probes.indices {
      guard let signal = probes[index].signal else {
        probes[index].channel = nil
        continue
      }
      let channel = nextChannel
      nextChannel += 1
      probes[index].channel = channel
      outputs.append(
        OutputInfo(
          channel: channel, signal: signal,
          name: probes[index].name ?? probes[index].id, modulatorSlot: nil, amp: false,
          probe: true))
    }
  }

  private func predeclareTopLevelParams(in nodes: [ASTNode]) throws {
    for node in nodes {
      guard case .list(let elements) = node,
        elements.count >= 2,
        case .atom(let op) = elements[0],
        op.lowercased() == "param",
        case .atom(let shortName) = elements[1]
      else { continue }

      var group: String?
      var index = 2
      while index < elements.count {
        guard case .atom(let attribute) = elements[index] else {
          index += 1
          continue
        }
        if attribute == "@group", index + 1 < elements.count,
          case .atom(let value) = elements[index + 1]
        {
          group = try parseUIMetadataSymbol(value, attribute: "@group", paramName: shortName)
        }
        index += attribute.hasPrefix("@") ? 2 : 1
      }
      _ = try paramNamespace.declare(shortName: shortName, group: group)
    }
  }

  // MARK: - AST Evaluation

  func evaluateAST(_ node: ASTNode) throws -> EvalResult {
    switch node {
    case .atom(let value):
      return try evaluateAtom(value)

    case .list(let elements):
      guard !elements.isEmpty else {
        throw LispError.parseError("Empty list")
      }

      guard case .atom(let opName) = elements[0] else {
        throw LispError.parseError("First element must be an operator name")
      }

      switch opName.lowercased() {
      case "def":
        return try evaluateDef(elements)
      case "defmacro":
        return try evaluateDefmacro(elements)
      case "make-history":
        return try evaluateMakeHistory(elements)
      case "read-history":
        return try evaluateReadHistory(elements)
      case "write-history":
        return try evaluateWriteHistory(elements)
      case "make-tensor-history":
        return try evaluateMakeTensorHistory(elements)
      case "read-tensor-history":
        return try evaluateReadTensorHistory(elements)
      case "write-tensor-history":
        return try evaluateWriteTensorHistory(elements)
      default:
        if let macro = macros[opName] {
          return try evaluateMacroCall(
            macro: macro, macroName: opName,
            args: Array(elements.dropFirst()))
        }
        return try evaluateOperator(opName, args: Array(elements.dropFirst()))
      }
    }
  }

  // MARK: - Atom evaluation

  private func evaluateAtom(_ value: String) throws -> EvalResult {
    if (value.lowercased() == "samplerate" || value.lowercased() == "sample-rate"), let dataset {
      // Training renders at one known rate: a constant keeps sample-rate-scaled per-hit values static.
      return .float(dataset.sampleRate)
    }
    if value.lowercased() == "samplerate" || value.lowercased() == "sample-rate" {
      return .signal(Signal.hostSampleRate())
    }

    if let result = definitions[value] {
      return result
    }

    if let identity = try paramNamespace.resolve(value) {
      guard let result = paramValues[identity.canonicalName] else {
        throw LispError.validationError(
          "parameter '\(identity.canonicalName)' is referenced before its declaration")
      }
      return result
    }

    if let number = Float(value) {
      return .float(number)
    }

    // Named constants
    switch value.lowercased() {
    case "pi": return .float(.pi)
    case "twopi", "tau": return .float(.pi * 2)
    case "e": return .float(Float(M_E))
    case "true": return .float(1.0)
    case "false": return .float(0.0)
    default:
      throw LispError.unknownSymbol(value)
    }
  }

  // MARK: - Special forms

  private func evaluateDef(_ elements: [ASTNode]) throws -> EvalResult {
    guard elements.count >= 3 else {
      throw LispError.parseError("def requires name and value: (def name expr)")
    }

    // Evaluate all body expressions, use last as value
    var result: EvalResult = .none
    for i in 2..<elements.count {
      result = try evaluateAST(elements[i])
    }

    if case .list(let targets) = elements[1] {
      guard elements.count == 3 else {
        throw LispError.parseError("destructuring def requires exactly one value expression")
      }
      let names = try targets.map { node -> String in
        guard case .atom(let name) = node else {
          throw LispError.parseError("def destructuring targets must be atoms")
        }
        return name
      }
      guard case .tuple(let values) = result else {
        throw LispError.typeError("destructuring def requires a tuple-producing expression")
      }
      guard values.count == names.count else {
        throw LispError.typeError(
          "destructuring def expected \(names.count) values, got \(values.count)")
      }
      for (name, value) in zip(names, values) {
        definitions[name] = value
        recordBindingShape(name, value)
      }
      return .none
    }

    guard case .atom(let name) = elements[1] else {
      throw LispError.parseError("def: name must be an atom or a destructuring list")
    }

    recordBindingShape(name, result)
    if case .tensor = result, let idx = tensors.indices.last, tensors[idx].name.isEmpty {
      tensors[idx].name = name
    }
    definitions[name] = result
    return .none
  }

  private func evaluateDefmacro(_ elements: [ASTNode]) throws -> EvalResult {
    guard elements.count >= 4 else {
      throw LispError.parseError(
        "defmacro requires at least 3 arguments: (defmacro name (params...) body...)")
    }
    guard case .atom(let macroName) = elements[1] else {
      throw LispError.parseError("defmacro: macro name must be an atom")
    }
    guard case .list(let paramNodes) = elements[2] else {
      throw LispError.parseError(
        "defmacro: second argument must be a parameter list (param1 param2 ...)")
    }

    var paramNames: [String] = []
    for paramNode in paramNodes {
      guard case .atom(let paramName) = paramNode else {
        throw LispError.parseError("defmacro: all parameters must be atoms")
      }
      paramNames.append(paramName)
    }

    let body = Array(elements.dropFirst(3))
    guard !body.isEmpty else {
      throw LispError.parseError("defmacro: body cannot be empty")
    }

    macros[macroName] = MacroDefinition(params: paramNames, body: body)
    return .none
  }

  /// Parses trailing `@attr value` pairs starting at `startIndex` (after the name).
  private func parseTrailingAttributes(
    _ elements: [ASTNode], startIndex: Int, form: String
  ) throws -> [(name: String, value: String)] {
    var attrs: [(name: String, value: String)] = []
    var i = startIndex
    while i < elements.count {
      guard case .atom(let key) = elements[i], key.hasPrefix("@") else {
        throw LispError.parseError("\(form) expects attributes after the name")
      }
      if i + 1 < elements.count, case .atom(let attrValue) = elements[i + 1] {
        attrs.append((key, attrValue))
        i += 2
      } else {
        attrs.append((key, ""))
        i += 1
      }
    }
    return attrs
  }

  /// Creates a tensor history binding (optionally hop-gated) from parsed attributes.
  private func makeTensorHistoryBinding(
    name: String, attrs: [(name: String, value: String)], form: String
  ) throws {
    guard let shapeStr = attrValue(attrs, "@shape") else {
      throw LispError.invalidArgument("\(form) requires @shape [d1,d2,...]")
    }
    // `rows` in a shape is the dataset row count (DatasetForms): 1 in a compile, B in training,
    // so per-row recursive state ([rows 1]) is written once for both.
    let rows = dataset?.rows ?? 1
    let shape = shapeStr.trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
      .split(whereSeparator: { $0 == "," || $0.isWhitespace })
      .compactMap { $0 == "rows" ? rows : Int($0) }
    let hop = attrValue(attrs, "@hop").flatMap { Int($0) }
    let data = attrValue(attrs, "@data").map { parseFloatList($0) }
    tensorHistoryBindings[name] = TensorHistory(shape: shape, hop: hop, data: data)
  }

  /// `(make-history name)` creates a scalar signal feedback cell.
  /// `(make-history name @shape [...] [@hop N] [@data [...]])` creates a tensor
  /// history (the `@shape` form); with `@hop` the feedback advances once per hop
  /// (fs/hop) for STFT-style spectral state. Both attributes are optional; absent
  /// `@shape` yields the scalar form. `read-history`/`write-history` work on either.
  private func recordBindingShape(_ name: String, _ value: EvalResult) {
    guard macroDepth == 0 else { return }
    bindingShapes[name] = BindingShape(value)
  }

  private func evaluateMakeHistory(_ elements: [ASTNode]) throws -> EvalResult {
    guard elements.count >= 2, case .atom(let name) = elements[1] else {
      throw LispError.parseError("make-history requires a name: (make-history name)")
    }
    let attrs = try parseTrailingAttributes(elements, startIndex: 2, form: "make-history")
    if attrValue(attrs, "@shape") != nil {
      if let lanes = batchLaneCount {
        throw LispError.typeError(
          "make-history '\(name)': batched lane mode (lanes=\(lanes)) does not yet lift tensor-shaped histories (@shape \(attrValue(attrs, "@shape") ?? ""))")
      }
      try makeTensorHistoryBinding(name: name, attrs: attrs, form: "make-history")
      if macroDepth == 0, let history = tensorHistoryBindings[name] {
        bindingShapes[name] = BindingShape(kind: .tensorHistory, shape: history.shape)
      }
      return .none
    }
    // Batched evaluation and dataset trainers (train-effect) run one lane per
    // row, so a scalar history keeps one state per lane.
    if let lanes = batchLaneCount ?? dataset?.rows {
      tensorHistoryBindings[name] = TensorHistory(shape: [lanes])
      return .none
    }
    let history = Signal.history()
    historyBindings[name] = history
    return .none
  }

  private func evaluateReadHistory(_ elements: [ASTNode]) throws -> EvalResult {
    guard elements.count >= 2, case .atom(let name) = elements[1] else {
      throw LispError.parseError("read-history requires a name")
    }
    if let history = tensorHistoryBindings[name] {
      return .signalTensor(history.read())
    }
    guard let binding = historyBindings[name] else {
      throw LispError.historyNotFound(name)
    }
    return .signal(binding.read)
  }

  private func evaluateWriteHistory(_ elements: [ASTNode]) throws -> EvalResult {
    guard elements.count >= 3, case .atom(let name) = elements[1] else {
      throw LispError.parseError("write-history requires name and value")
    }
    if let history = tensorHistoryBindings[name] {
      return try writeTensorHistoryValue(history, valueNode: elements[2])
    }
    guard let binding = historyBindings[name] else {
      throw LispError.historyNotFound(name)
    }
    let value = try requireSignal(evaluateAST(elements[2]))
    // Optional 3rd arg is a reset signal: when high, the cell stores 0 so the
    // next read returns 0 (used to clear feedback on a trigger).
    if elements.count >= 4 {
      let reset = try requireSignal(evaluateAST(elements[3]))
      return .signal(Signal.historyWriteReset(read: binding.read, value: value, reset: reset))
    }
    let result = binding.write(value)
    return .signal(result)
  }

  private func evaluateMakeTensorHistory(_ elements: [ASTNode]) throws -> EvalResult {
    guard elements.count >= 2, case .atom(let name) = elements[1] else {
      throw LispError.parseError("make-tensor-history requires a name")
    }
    if let lanes = batchLaneCount {
      throw LispError.typeError(
        "make-tensor-history '\(name)': batched lane mode (lanes=\(lanes)) does not yet lift tensor-shaped histories")
    }
    let attrs = try parseTrailingAttributes(elements, startIndex: 2, form: "make-tensor-history")
    try makeTensorHistoryBinding(name: name, attrs: attrs, form: "make-tensor-history")
    return .none
  }

  private func evaluateReadTensorHistory(_ elements: [ASTNode]) throws -> EvalResult {
    guard elements.count >= 2, case .atom(let name) = elements[1] else {
      throw LispError.parseError("read-tensor-history requires a name")
    }
    guard let history = tensorHistoryBindings[name] else {
      throw LispError.historyNotFound(name)
    }
    return .signalTensor(history.read())
  }

  private func writeTensorHistoryValue(
    _ history: TensorHistory, valueNode: ASTNode
  ) throws -> EvalResult {
    var value = promoteToValue(try evaluateAST(valueNode))
    // A scalar written into a per-lane history is the same value in every lane.
    let count = history.shape.reduce(1, *)
    switch value {
    case .signal(let s): value = .signalTensor(Tensor([Float](repeating: 1, count: count)).reshape(history.shape) * s)
    case .float(let f): value = .tensor(Tensor([Float](repeating: f, count: count)).reshape(history.shape))
    default: break
    }
    // The history write copies `value` element by element into the history's
    // storage, iterating over the VALUE's shape. A value with a different
    // element count overruns (or under-fills) the history cell, e.g. a [8 8]
    // produced by broadcasting [8 1] with [8] written into an [8 1] history.
    // Accept any value with the same element count (row-major layout is
    // identical, so [8] into [8 1] is a plain reshape) and reject the rest.
    if let valueShape = tensorShape(of: value),
      valueShape.reduce(1, *) != history.shape.reduce(1, *)
    {
      throw LispError.typeError(
        "write-history: value shape \(valueShape) (\(valueShape.reduce(1, *)) elements) does not fit "
          + "the history's declared @shape \(history.shape) (\(history.shape.reduce(1, *)) elements). "
          + "Note that elementwise ops broadcast NumPy-style, so [N 1] combined with [N] yields [N N]; "
          + "reshape one operand so the shapes agree")
    }
    switch value {
    case .tensor(let t):
      return .tensor(history.write(t))
    case .signalTensor(let st):
      return .signalTensor(history.write(st))
    default:
      throw LispError.typeError("write-tensor-history: value must be tensor or signalTensor")
    }
  }

  private func evaluateWriteTensorHistory(_ elements: [ASTNode]) throws -> EvalResult {
    guard elements.count >= 3, case .atom(let name) = elements[1] else {
      throw LispError.parseError("write-tensor-history requires name and value")
    }
    guard let history = tensorHistoryBindings[name] else {
      throw LispError.historyNotFound(name)
    }
    return try writeTensorHistoryValue(history, valueNode: elements[2])
  }

  // MARK: - Macro expansion

  private func evaluateMacroCall(
    macro: MacroDefinition, macroName: String, args: [ASTNode]
  ) throws -> EvalResult {
    guard args.count == macro.params.count else {
      throw LispError.parseError(
        "Macro '\(macroName)' expects \(macro.params.count) arguments, got \(args.count)")
    }

    let scopePrefix = "_m\(macroExpansionCounter)_"
    macroExpansionCounter += 1

    let localDefNames = findDefNamesInBody(macro.body)

    var substitutions: [String: ASTNode] = [:]
    for (param, arg) in zip(macro.params, args) {
      substitutions[param] = arg
    }
    for defName in localDefNames {
      substitutions[defName] = .atom(scopePrefix + defName)
    }

    macroDepth += 1
    defer { macroDepth -= 1 }
    var lastResult: EvalResult = .none
    for bodyExpr in macro.body {
      var expandedExpr = substituteInAST(bodyExpr, substitutions: substitutions)
      expandedExpr = scopeDefName(expandedExpr, prefix: scopePrefix, localNames: localDefNames)
      lastResult = try evaluateAST(expandedExpr)
    }

    return lastResult
  }

  private func findDefNamesInBody(_ body: [ASTNode]) -> Set<String> {
    var names: Set<String> = []
    for expr in body {
      findDefNamesInAST(expr, into: &names)
    }
    return names
  }

  private func findDefNamesInAST(_ node: ASTNode, into names: inout Set<String>) {
    switch node {
    case .atom:
      break
    case .list(let elements):
      guard elements.count >= 2,
        case .atom(let op) = elements[0]
      else {
        for element in elements { findDefNamesInAST(element, into: &names) }
        return
      }
      let opLower = op.lowercased()
      if opLower == "def" || opLower == "make-history" || opLower == "make-tensor-history" {
        collectBindingNames(elements[1], into: &names)
      }
      for element in elements { findDefNamesInAST(element, into: &names) }
    }
  }

  private func scopeDefName(_ node: ASTNode, prefix: String, localNames: Set<String>) -> ASTNode {
    switch node {
    case .atom:
      return node
    case .list(let elements):
      if elements.count >= 2,
        case .atom(let op) = elements[0],
        bindingTargetContainsLocal(elements[1], localNames: localNames)
      {
        let opLower = op.lowercased()
        if opLower == "def" || opLower == "make-history" || opLower == "make-tensor-history" {
          var newElements = elements
          newElements[1] = scopeBindingTarget(
            newElements[1], prefix: prefix, localNames: localNames)
          for i in 2..<newElements.count {
            newElements[i] = scopeDefName(newElements[i], prefix: prefix, localNames: localNames)
          }
          return .list(newElements)
        }
      }
      return .list(elements.map { scopeDefName($0, prefix: prefix, localNames: localNames) })
    }
  }

  private func collectBindingNames(_ node: ASTNode, into names: inout Set<String>) {
    switch node {
    case .atom(let name):
      names.insert(name)
    case .list(let elements):
      for element in elements {
        collectBindingNames(element, into: &names)
      }
    }
  }

  private func bindingTargetContainsLocal(_ node: ASTNode, localNames: Set<String>) -> Bool {
    switch node {
    case .atom(let name):
      return localNames.contains(name)
    case .list(let elements):
      return elements.contains { bindingTargetContainsLocal($0, localNames: localNames) }
    }
  }

  private func scopeBindingTarget(_ node: ASTNode, prefix: String, localNames: Set<String>)
    -> ASTNode
  {
    switch node {
    case .atom(let name):
      return localNames.contains(name) ? .atom(prefix + name) : node
    case .list(let elements):
      return .list(elements.map { scopeBindingTarget($0, prefix: prefix, localNames: localNames) })
    }
  }

  private func substituteInAST(_ node: ASTNode, substitutions: [String: ASTNode]) -> ASTNode {
    switch node {
    case .atom(let value):
      if let replacement = substitutions[value] {
        return replacement
      }
      return node
    case .list(let elements):
      return .list(elements.map { substituteInAST($0, substitutions: substitutions) })
    }
  }

  // MARK: - Operator dispatch

  private func evaluateOperator(_ opName: String, args: [ASTNode]) throws -> EvalResult {
    // Extract @attribute pairs
    var attributePairs: [(name: String, value: String)] = []
    var regularArgs: [ASTNode] = []

    var i = 0
    while i < args.count {
      if case .atom(let value) = args[i], value.hasPrefix("@") {
        let attrName = value
        if i + 1 < args.count, case .atom(let attrValue) = args[i + 1] {
          attributePairs.append((name: attrName, value: attrValue))
          i += 2
          continue
        } else {
          attributePairs.append((name: attrName, value: ""))
          i += 1
          continue
        }
      }
      regularArgs.append(args[i])
      i += 1
    }

    let op = opName.lowercased()

    switch op {
    // Arithmetic (binary)
    case "+":
      return try evalBinaryArith(regularArgs, op: op)
    case "-":
      if regularArgs.count == 1 {
        return try evalUnaryNegate(regularArgs[0])
      }
      return try evalBinaryArith(regularArgs, op: op)
    case "*":
      return try evalBinaryArith(regularArgs, op: op)
    case "/":
      return try evalBinaryArith(regularArgs, op: op)
    case "%":
      return try evalMod(regularArgs)

    // Unary math
    case "sin", "cos", "tan", "atan", "tanh", "exp", "log", "log10", "sqrt", "abs", "sign",
      "floor", "ceil", "round", "relu", "sigmoid", "silu":
      return try evalUnaryMath(regularArgs, fn: op)

    // Binary math
    case "pow":
      return try evalPow(regularArgs)
    case "atan2":
      return try evalAtan2(regularArgs)
    case "min":
      return try evalBinaryArith(regularArgs, op: op)
    case "max":
      return try evalBinaryArith(regularArgs, op: op)
    case "mse":
      return try evalMse(regularArgs)

    // Comparison
    case "gt", ">": return try evalComparison(regularArgs, op: "gt")
    case "lt", "<": return try evalComparison(regularArgs, op: "lt")
    case "gte", ">=": return try evalComparison(regularArgs, op: "gte")
    case "lte", "<=": return try evalComparison(regularArgs, op: "lte")
    case "eq", "==": return try evalComparison(regularArgs, op: "eq")

    // Logic: nonzero is true; results are 1.0/0.0 like the comparisons
    case "and": return try evalComparison(regularArgs, op: "and")
    case "or": return try evalComparison(regularArgs, op: "or")
    case "xor": return try evalComparison(regularArgs, op: "xor")
    case "not": return try evalNot(regularArgs)

    // Signal generators
    case "phasor":
      return try evalPhasor(regularArgs)
    case "stateful-phasor":
      return try evalStatefulPhasor(regularArgs)
    case "noise":
      return try evalNoise(regularArgs, attributes: attributePairs)
    case "click":
      return .signal(Signal.click())
    case "ramp2trig":
      guard regularArgs.count == 1 else {
        throw LispError.invalidArgument("ramp2trig requires 1 argument (ramp signal)")
      }
      let ramp = try requireSignal(evaluateAST(regularArgs[0]))
      return .signal(ramp.rampToTrig())

    // Stateful
    case "accum":
      return try evalAccum(regularArgs)
    case "latch":
      if let lowered = try oneShotLatch(op, regularArgs) { return lowered }
      return try evalLatch(regularArgs)
    case "event-hold":
      if let lowered = try oneShotLatch(op, regularArgs) { return lowered }
      return try evalEventHold(regularArgs)
    case "event-latch":
      if let lowered = try oneShotLatch(op, regularArgs) { return lowered }
      return try evalEventLatch(regularArgs)
    case "hop-hold", "hophold":
      return try evalHopHold(regularArgs)
    case "mix":
      return try evalMix(regularArgs)

    // Effects
    case "biquad":
      return try evalBiquad(regularArgs, attributes: attributePairs)
    case "svf-freq":
      return try evalSVFFrequencySampled(regularArgs, attributes: attributePairs)
    case "compressor":
      return try evalCompressor(regularArgs, rawArgs: args, attributes: attributePairs)
    case "delay":
      return try evalDelay(regularArgs, attributes: attributePairs)

    // I/O
    case "param":
      return try evalParam(regularArgs, attributes: attributePairs)
    case "in":
      return try evalInput(regularArgs, attributes: attributePairs)
    case "lstm":
      return try evalLSTM(regularArgs, attributes: attributePairs)
    case "fir":
      return try evalFIR(regularArgs, attributes: attributePairs)
    case "learn":
      return try evalLearn(regularArgs, attributes: attributePairs)
    case "circuit":
      return try evalCircuit(regularArgs)
    case "detach":
      // Stop-gradient: identity forward, no gradient (implicit-solve / IFT steps).
      guard regularArgs.count == 1 else { throw LispError.invalidArgument("detach takes one argument") }
      switch try evaluateAST(regularArgs[0]) {
      case .signal(let x): return .signal(x.detach())
      case .signalTensor(let x): return .signalTensor(x.detach())
      case .tensor(let x): return .tensor(x.detach())
      case let other: return other
      }
    case "ext":
      return try evalExt(regularArgs)
    case "out":
      return try evalOutput(regularArgs, attributes: attributePairs)
    case "probe":
      return try evalProbe(regularArgs, attributes: attributePairs)

    // Tensor creation
    case "tensor":
      if parseBoolAttr(attributePairs, "@learnable") {
        return try evalLearnableTensor(regularArgs, attributes: attributePairs)
      }
      return try evalTensor(regularArgs, attributes: attributePairs)

    // Dataset training (DatasetForms.swift)
    case "latent-table":
      return try evalLatentTable(regularArgs, attributes: attributePairs)
    case "row-layout":
      return try evalRowLayout(regularArgs)
    case "seg":
      return try evalSeg(regularArgs)
    case "param-row":
      return try evalParamRow(regularArgs, attributes: attributePairs)
    case "row-out":
      return try evalRowOut(regularArgs)
    case "hit-time":
      return try evalHitTime(regularArgs, attributes: attributePairs)
    case "declick":
      return try evalDeclick(regularArgs)
    case "training-value":
      return try evalTrainingValue(regularArgs)
    case "row-data":
      return try evalRowData(regularArgs, attributes: attributePairs)
    case "latent-out":
      return try evalLatentOut(regularArgs)
    // DEPRECATED hidden alias of `tensor` (undocumented; kept for old sources only).
    case "wavetable":
      return try evalWavetable(regularArgs, attributes: attributePairs, mutable: false)
    case "zeros":
      return try evalTensorCreate(regularArgs, fill: .zeros)
    case "ones":
      return try evalTensorCreate(regularArgs, fill: .ones)
    case "full":
      return try evalTensorCreate(regularArgs, fill: .full)
    case "randn":
      return try evalTensorCreate(regularArgs, fill: .randn)
    case "iota":
      return try evalIota(regularArgs)
    case "tensor-param":
      return try evalTensorParam(regularArgs, attributes: attributePairs)
    // DEPRECATED hidden alias of `tensor-param` (undocumented; kept for old sources only).
    case "wavetable-param":
      return try evalWavetable(regularArgs, attributes: attributePairs, mutable: true)
    case "audio-tensor":
      return try evalAudioTensor(regularArgs, attributes: attributePairs, kind: "audio")
    case "ir":
      return try evalAudioTensor(regularArgs, attributes: attributePairs, kind: "ir")

    // Tensor ops
    case "matmul":
      return try evalMatmul(regularArgs)
    case "peek":
      return try evalPeek(regularArgs)
    case "poke":
      return try evalPoke(regularArgs)
    case "seq":
      return .signal(try Signal.seq(regularArgs.map { try requireSignal(coerceToSignal(evaluateAST($0))) }))
    case "peek-row", "peekrow":
      return try evalPeekRow(regularArgs)
    case "gather":
      return try evalGather(regularArgs)
    case "sample":
      return try evalSample(regularArgs)
    case "to-signal", "tosignal":
      return try evalToSignal(regularArgs, attributes: attributePairs)

    // Tensor shape ops
    case "reshape":
      return try evalReshape(regularArgs, attributes: attributePairs)
    case "transpose":
      return try evalTranspose(regularArgs, attributes: attributePairs)
    case "shrink":
      return try evalShrink(regularArgs, attributes: attributePairs)
    case "pad":
      return try evalPad(regularArgs, attributes: attributePairs)
    case "expand":
      return try evalExpand(regularArgs, attributes: attributePairs)
    case "repeat":
      return try evalRepeat(regularArgs, attributes: attributePairs)
    case "conv2d":
      return try evalConv2d(regularArgs, attributes: attributePairs)
    case "conv1d":
      return try evalConv1d(regularArgs)
    case "windows":
      return try evalWindows(regularArgs, attributes: attributePairs)
    case "windows1d":
      return try evalWindows1D(regularArgs, attributes: attributePairs)

    // Reductions
    case "sum":
      return try evalSum(regularArgs, attributes: attributePairs)
    case "mean":
      return try evalMean(regularArgs, attributes: attributePairs)
    case "max-axis", "maxaxis":
      return try evalMaxAxis(regularArgs, attributes: attributePairs)
    case "sum-axis", "sumaxis":
      return try evalSumAxis(regularArgs, attributes: attributePairs)
    case "mean-axis", "meanaxis":
      return try evalMeanAxis(regularArgs, attributes: attributePairs)
    case "cumsum", "cumulative-sum":
      return try evalCumsum(regularArgs, attributes: attributePairs)
    case "softmax":
      return try evalSoftmax(regularArgs, attributes: attributePairs)

    // Transformer & KV-cache ops (TransformerForms.swift)
    case "rms-norm", "rmsnorm":
      return try evalRMSNorm(regularArgs, attributes: attributePairs)
    case "rope":
      return try evalRoPE(regularArgs, attributes: attributePairs)
    case "kv-cache-update":
      return try evalKVCacheUpdate(regularArgs, attributes: attributePairs)
    case "sdpa":
      return try evalSDPA(args)

    // FFT
    case "fft":
      return try evalFFT(regularArgs, attributes: attributePairs)
    case "ifft":
      return try evalIFFT(regularArgs, attributes: attributePairs)
    case "polar-fft", "polarfft":
      return try evalPolarFFT(regularArgs)
    case "rect-fft", "rectfft":
      return try evalRectFFT(regularArgs)
    case "complex-mul", "complexmul":
      return try evalComplexMul(regularArgs)
    case "complex-conj", "complexconj":
      return try evalComplexConj(regularArgs)
    case "hann":
      return try evalHann(regularArgs, attributes: attributePairs)
    case "window":
      return try evalWindow(regularArgs, attributes: attributePairs)
    case "spectrum-delay", "spectrumdelay":
      return try evalSpectrumDelay(regularArgs, attributes: attributePairs)
    case "spectrum-delay-mod", "spectrumdelaymod":
      return try evalSpectrumDelayMod(regularArgs, attributes: attributePairs)
    case "phase-vocoder", "phasevocoder":
      return try evalPhaseVocoder(regularArgs, attributes: attributePairs)
    case "partition-ir", "partitionir":
      return try evalPartitionIR(regularArgs, attributes: attributePairs)
    case "partitioned-spectral-mac", "partitionedspectralmac":
      return try evalPartitionedSpectralMAC(regularArgs, attributes: attributePairs)
    case "partitioned-convolve", "partitionedconvolve":
      return try evalPartitionedConvolve(regularArgs, attributes: attributePairs)

    // Windowing
    case "buffer":
      return try evalBuffer(regularArgs)
    case "overlap-add", "overlapadd":
      return try evalOverlapAdd(regularArgs)

    // Utility
    case "tuple":
      return try evalTuple(regularArgs)
    case "scale":
      return try evalScale(regularArgs)
    case "triangle":
      return try evalTriangle(regularArgs)
    case "wrap":
      return try evalWrap(regularArgs)
    case "clip":
      return try evalClip(regularArgs)
    case "block-gate":
      return try evalBlockGate(regularArgs)
    case "sample-gate":
      return try evalBlockGate(regularArgs, perFrame: true)
    case "scalar-loop":
      // (scalar-loop): run the patch as one sample-by-sample loop.
      guard regularArgs.isEmpty else {
        throw LispError.invalidArgument("scalar-loop takes no arguments")
      }
      LazyGraphContext.current.singleSampleLoop = true
      return .none
    case "do":
      // (do e1 ... en): evaluate in order, return the last value. Lets a
      // gate's body hold definitions and state updates.
      var last: EvalResult = .none
      for arg in regularArgs { last = try evaluateAST(arg) }
      return last
    case "gswitch":
      return try evalGswitch(regularArgs)
    case "selector":
      return try evalSelector(regularArgs)
    case "__modulated-param":
      return try evalModulatedParam(regularArgs, attributes: attributePairs)

    default:
      throw LispError.unknownOperator(opName)
    }
  }

  // MARK: - Arithmetic

  private func evalBlockGate(_ args: [ASTNode], perFrame: Bool = false) throws -> EvalResult {
    let name = perFrame ? "sample-gate" : "block-gate"
    guard args.count == 2 else {
      throw LispError.invalidArgument("\(name) requires condition and scalar/tuple body")
    }
    let condValue = try promoteToValue(evaluateAST(args[0]))
    if batchLaneCount != nil || tensorShape(of: condValue) != nil {
      // In batched lane mode, lanes can diverge on the gate condition, so a
      // whole-block skip is invalid; predicate each output lane via gswitch.
      let body = try evaluateAST(args[1])
      func maskLane(_ value: EvalResult) throws -> EvalResult {
        if case .tuple(let values) = value { return .tuple(try values.map(maskLane)) }
        let shape = broadcastShapeOf([condValue, value])
        guard !shape.isEmpty else {
          return .signal(DGenLazy.gswitch(
            try asSignal(condValue, op: name),
            try asSignal(value, op: name),
            Signal.constant(0)))
        }
        return .signalTensor(DGenLazy.gswitch(
          try asSignalTensor(condValue, shape: shape, op: name),
          try asSignalTensor(value, shape: shape, op: name),
          SignalTensor.lift(Signal.constant(0), shape: shape)))
      }
      return try maskLane(body)
    }
    let condition = try asSignal(condValue, op: name)
    let lazy = LazyGraphContext.current
    let watermark = lazy.nodeWatermark
    let body = try evaluateAST(args[1])
    // State written while evaluating the body belongs to a per-frame gate.
    let owned = perFrame ? lazy.stateCellsWritten(since: watermark) : []
    func wrap(_ value: EvalResult) throws -> EvalResult {
      if case .tuple(let values) = value { return .tuple(try values.map(wrap)) }
      let signal = try asSignal(value, op: name)
      let result = perFrame
        ? DGenLazy.sampleGate(condition, signal, ownedCells: owned)
        : DGenLazy.blockGate(condition, signal)
      return .signal(result)
    }
    return try wrap(body)
  }

  private func evalTuple(_ args: [ASTNode]) throws -> EvalResult {
    guard !args.isEmpty else {
      throw LispError.invalidArgument("tuple requires at least 1 argument")
    }
    return .tuple(try args.map { try evaluateAST($0) })
  }

  private func evalBinaryArith(_ args: [ASTNode], op: String) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("\(op) requires 2 arguments, got \(args.count)")
    }
    let lhs = try evaluateAST(args[0])
    let rhs = try evaluateAST(args[1])
    return try applyBinaryOp(lhs, rhs, op: op)
  }

  /// Numeric domains, ordered from narrowest to widest. Every binary numeric op
  /// lifts both operands into the join of their domains and then applies a
  /// single implementation, so mixed-type combinations (tensor × param signal,
  /// signalTensor × float, …) all work uniformly instead of needing one switch
  /// case per (lhs, rhs) pair.
  private enum NumericDomain: Int {
    case float = 0
    case signal = 1
    case tensor = 2
    case signalTensor = 3
  }

  private func numericDomain(of value: EvalResult) -> NumericDomain? {
    switch value {
    case .float: return .float
    case .signal: return .signal
    case .tensor: return .tensor
    case .signalTensor: return .signalTensor
    default: return nil
    }
  }

  /// Join of two domains. `signal` mixed with `tensor` is frame-varying, so it
  /// widens to `signalTensor` rather than to either input domain.
  private func joinDomains(_ a: NumericDomain, _ b: NumericDomain) -> NumericDomain {
    if (a == .signal && b == .tensor) || (a == .tensor && b == .signal) {
      return .signalTensor
    }
    return a.rawValue >= b.rawValue ? a : b
  }

  private func numericDomain(
    _ lhs: EvalResult, _ rhs: EvalResult, op: String
  ) throws -> NumericDomain {
    guard let l = numericDomain(of: lhs), let r = numericDomain(of: rhs) else {
      throw LispError.typeError(
        "\(op): operands must be float, signal, tensor, or signalTensor "
          + "(got \(describeKind(lhs)) and \(describeKind(rhs)))")
    }
    return joinDomains(l, r)
  }

  private func describeKind(_ value: EvalResult) -> String {
    switch value {
    case .float: return "float"
    case .signal: return "signal"
    case .tensor: return "tensor"
    case .signalTensor: return "signalTensor"
    case .tuple: return "tuple"
    case .none: return "nothing"
    }
  }

  /// Per-frame element count of the widest tensor-shaped operand, used to give
  /// lifted scalars a shape. Scalars stay scalar-shaped in the graph and
  /// broadcast; the declared shape only drives Swift-side bookkeeping.
  private func broadcastShapeOf(_ values: [EvalResult]) -> [Int] {
    var shape: [Int] = []
    for value in values {
      switch value {
      case .tensor(let t): if t.shape.count > shape.count { shape = t.shape }
      case .signalTensor(let st): if st.shape.count > shape.count { shape = st.shape }
      default: continue
      }
    }
    return shape
  }

  /// Shape of a tensor-domain value, or nil for scalars/other kinds.
  func tensorShape(of value: EvalResult) -> [Int]? {
    switch value {
    case .tensor(let t): return t.shape
    case .signalTensor(let st): return st.shape
    default: return nil
    }
  }

  /// Validates an `@axis` for an axis reduction before calling into DGenLazy,
  /// whose out-of-range / rank-1 cases are `fatalError`s (silent traps in a
  /// release CLI). `allowsRank1` is false for ops that cannot yet reduce a 1-D
  /// tensor to a scalar (max-axis, mean-axis).
  private func checkAxis(_ op: String, axis: Int, shape: [Int], allowsRank1: Bool = true) throws {
    let ndim = shape.count
    guard axis >= -ndim && axis < ndim else {
      throw LispError.invalidArgument(
        "\(op): @axis \(axis) is out of range for a \(ndim)-D tensor of shape \(shape)")
    }
    if !allowsRank1 && ndim < 2 {
      throw LispError.invalidArgument(
        "\(op): reducing a 1-D tensor (shape \(shape)) to a scalar is not supported by this op; use a full reduction such as (sum t) instead")
    }
  }

  private func asSignal(_ value: EvalResult, op: String) throws -> Signal {
    switch value {
    case .signal(let s): return s
    case .float(let f): return Signal.constant(f)
    default: throw LispError.typeError("\(op): expected a scalar, got \(describeKind(value))")
    }
  }

  private func asTensor(_ value: EvalResult, op: String) throws -> Tensor {
    switch value {
    case .tensor(let t): return t
    case .float(let f): return Tensor([f])
    default:
      throw LispError.typeError("\(op): expected a constant tensor, got \(describeKind(value))")
    }
  }

  /// Lift any numeric value into the frame-varying tensor domain.
  private func asSignalTensor(
    _ value: EvalResult, shape: [Int], op: String
  ) throws -> SignalTensor {
    switch value {
    case .signalTensor(let st): return st
    case .tensor(let t) where t.size == 1 && t.shape != shape && !shape.isEmpty:
      // A one-element tensor (a scalar learnable, `(sum t)`) broadcasts over
      // the other operand, e.g. every lane of a per-lane training signal.
      return SignalTensor.lift(t, broadcastTo: shape)
    case .tensor(let t): return SignalTensor.lift(t)
    case .signal(let s): return SignalTensor.lift(s, shape: shape)
    case .float(let f): return SignalTensor.lift(Signal.constant(f), shape: shape)
    default:
      throw LispError.typeError("\(op): cannot use \(describeKind(value)) as a tensor operand")
    }
  }

  func applyBinaryOp(_ lhs: EvalResult, _ rhs: EvalResult, op: String) throws -> EvalResult
  {
    let l = promoteToValue(lhs)
    let r = promoteToValue(rhs)

    switch try numericDomain(l, r, op: op) {
    case .float:
      let a = try requireFloat(l)
      let b = try requireFloat(r)
      switch op {
      case "+": return .float(a + b)
      case "-": return .float(a - b)
      case "*": return .float(a * b)
      case "/": return .float(a / b)
      case "%": return .float(a.truncatingRemainder(dividingBy: b))
      case "pow": return .float(Foundation.pow(a, b))
      case "atan2": return .float(Foundation.atan2(a, b))
      case "min": return .float(Swift.min(a, b))
      case "max": return .float(Swift.max(a, b))
      case "gt": return .float(a > b ? 1 : 0)
      case "lt": return .float(a < b ? 1 : 0)
      case "gte": return .float(a >= b ? 1 : 0)
      case "lte": return .float(a <= b ? 1 : 0)
      case "eq": return .float(a == b ? 1 : 0)
      case "and": return .float(a != 0 && b != 0 ? 1 : 0)
      case "or": return .float(a != 0 || b != 0 ? 1 : 0)
      case "xor": return .float((a != 0) != (b != 0) ? 1 : 0)
      default: throw LispError.unknownOperator(op)
      }

    case .signal:
      let a = try asSignal(l, op: op)
      let b = try asSignal(r, op: op)
      switch op {
      case "+": return .signal(a + b)
      case "-": return .signal(a - b)
      case "*": return .signal(a * b)
      case "/": return .signal(a / b)
      case "%": return .signal(DGenLazy.mod(a, b))
      case "pow": return .signal(DGenLazy.pow(a, b))
      case "atan2": return .signal(DGenLazy.atan2(a, b))
      case "min": return .signal(DGenLazy.min(a, b))
      case "max": return .signal(DGenLazy.max(a, b))
      case "gt": return .signal(a > b)
      case "lt": return .signal(a < b)
      case "gte": return .signal(a >= b)
      case "lte": return .signal(a <= b)
      case "eq": return .signal(a.eq(b))
      case "and": return .signal(logicalAnd(a, b))
      case "or": return .signal(logicalOr(a, b))
      case "xor": return .signal(logicalXor(a, b))
      default: throw LispError.unknownOperator(op)
      }

    case .tensor:
      // A float operand stays a scalar constant here (rather than becoming a
      // 1-element tensor) so no extra tensor buffer lands in the manifest.
      switch (l, r) {
      case (.tensor(let a), .float(let b)):
        switch op {
        case "+": return .tensor(a + b)
        case "-": return .tensor(a - b)
        case "*": return .tensor(a * b)
        case "/": return .tensor(a / b)
        case "pow": return .tensor(DGenLazy.pow(a, b))
        case "min": return .tensor(DGenLazy.min(a, Double(b)))
        case "max": return .tensor(DGenLazy.max(a, Double(b)))
        case "gt": return .tensor(a > Double(b))
        case "lt": return .tensor(a < Double(b))
        case "gte": return .tensor(a >= Double(b))
        case "lte": return .tensor(a <= Double(b))
        case "eq": return .tensor(a.eq(b))
        case "and": return .tensor(logicalAnd(a, b))
        case "or": return .tensor(logicalOr(a, b))
        case "xor": return .tensor(logicalXor(a, b))
        default: break
        }
      case (.float(let a), .tensor(let b)):
        switch op {
        case "+": return .tensor(b + a)
        case "*": return .tensor(b * a)
        case "-": return .tensor(a - b)
        case "/": return .tensor(a / b)
        case "pow": return .tensor(DGenLazy.pow(a, b))
        case "min": return .tensor(DGenLazy.min(b, Double(a)))
        case "max": return .tensor(DGenLazy.max(b, Double(a)))
        case "gt": return .tensor(Double(a) > b)
        case "lt": return .tensor(Double(a) < b)
        case "gte": return .tensor(Double(a) >= b)
        case "lte": return .tensor(Double(a) <= b)
        case "eq": return .tensor(b.eq(a))
        case "and": return .tensor(logicalAnd(b, a))
        case "or": return .tensor(logicalOr(b, a))
        case "xor": return .tensor(logicalXor(b, a))
        default: break
        }
      default:
        break
      }

      let a = try asTensor(l, op: op)
      let b = try asTensor(r, op: op)
      switch op {
      case "+": return .tensor(a + b)
      case "-": return .tensor(a - b)
      case "*": return .tensor(a * b)
      case "/": return .tensor(a / b)
      case "pow": return .tensor(DGenLazy.pow(a, b))
      case "atan2": return .tensor(DGenLazy.atan2(a, b))
      case "min": return .tensor(DGenLazy.min(a, b))
      case "max": return .tensor(DGenLazy.max(a, b))
      case "gt": return .tensor(a > b)
      case "lt": return .tensor(a < b)
      case "gte": return .tensor(a >= b)
      case "lte": return .tensor(a <= b)
      case "eq": return .tensor(a.eq(b))
      case "and": return .tensor(logicalAnd(a, b))
      case "or": return .tensor(logicalOr(a, b))
      case "xor": return .tensor(logicalXor(a, b))
      case "%":
        // `.mod` has no constant-folding Tensor overload; evaluate it in the
        // frame-varying domain, which lowers to the same elementwise UOp.
        return .signalTensor(DGenLazy.mod(SignalTensor.lift(a), SignalTensor.lift(b)))
      default: throw LispError.unknownOperator(op)
      }

    case .signalTensor:
      let shape = broadcastShapeOf([l, r])
      let a = try asSignalTensor(l, shape: shape, op: op)
      let b = try asSignalTensor(r, shape: shape, op: op)
      switch op {
      case "+": return .signalTensor(a + b)
      case "-": return .signalTensor(a - b)
      case "*": return .signalTensor(a * b)
      case "/": return .signalTensor(a / b)
      case "%": return .signalTensor(DGenLazy.mod(a, b))
      case "pow": return .signalTensor(DGenLazy.pow(a, b))
      case "atan2": return .signalTensor(DGenLazy.atan2(a, b))
      case "min": return .signalTensor(DGenLazy.min(a, b))
      case "max": return .signalTensor(DGenLazy.max(a, b))
      case "gt": return .signalTensor(a > b)
      case "lt": return .signalTensor(a < b)
      case "gte": return .signalTensor(a >= b)
      case "lte": return .signalTensor(a <= b)
      case "eq": return .signalTensor(a.eq(b))
      case "and": return .signalTensor(logicalAnd(a, b))
      case "or": return .signalTensor(logicalOr(a, b))
      case "xor": return .signalTensor(logicalXor(a, b))
      default: throw LispError.unknownOperator(op)
      }
    }
  }

  private func evalUnaryNegate(_ arg: ASTNode) throws -> EvalResult {
    let val = try evaluateAST(arg)
    switch promoteToValue(val) {
    case .float(let f): return .float(-f)
    case .signal(let s): return .signal(-s)
    case .tensor(let t): return .tensor(-t)
    case .signalTensor(let st): return .signalTensor(-st)
    default: throw LispError.typeError("Cannot negate this type")
    }
  }

  // MARK: - Unary math

  private func evalUnaryMath(_ args: [ASTNode], fn: String) throws -> EvalResult {
    guard args.count == 1 else {
      throw LispError.invalidArgument("\(fn) requires 1 argument")
    }
    let val = try evaluateAST(args[0])
    return try applyUnaryMath(promoteToValue(val), fn: fn)
  }

  func applyUnaryMath(_ val: EvalResult, fn: String) throws -> EvalResult {
    switch val {
    case .float(let f):
      switch fn {
      case "sin": return .float(Foundation.sin(f))
      case "cos": return .float(Foundation.cos(f))
      case "tan": return .float(Foundation.tan(f))
      case "atan": return .float(Foundation.atan(f))
      case "tanh": return .float(Foundation.tanh(f))
      case "exp": return .float(Foundation.exp(f))
      case "log": return .float(Foundation.log(f))
      case "log10": return .float(Foundation.log10(f))
      case "sqrt": return .float(Foundation.sqrt(f))
      case "abs": return .float(Swift.abs(f))
      case "sign": return .float(f > 0 ? 1 : (f < 0 ? -1 : 0))
      case "floor": return .float(Foundation.floor(f))
      case "ceil": return .float(Foundation.ceil(f))
      case "round": return .float(Foundation.round(f))
      case "relu": return .float(Swift.max(f, 0))
      case "sigmoid": return .float(1.0 / (1.0 + Foundation.exp(-f)))
      case "silu": return .float(f / (1.0 + Foundation.exp(-f)))
      default: throw LispError.unknownOperator(fn)
      }

    case .signal(let s):
      switch fn {
      case "sin": return .signal(DGenLazy.sin(s))
      case "cos": return .signal(DGenLazy.cos(s))
      case "tan": return .signal(DGenLazy.tan(s))
      case "atan": return .signal(DGenLazy.atan(s))
      case "tanh": return .signal(DGenLazy.tanh(s))
      case "exp": return .signal(DGenLazy.exp(s))
      case "log": return .signal(DGenLazy.log(s))
      case "log10": return .signal(DGenLazy.log10(s))
      case "sqrt": return .signal(DGenLazy.sqrt(s))
      case "abs": return .signal(DGenLazy.abs(s))
      case "sign": return .signal(DGenLazy.sign(s))
      case "floor": return .signal(DGenLazy.floor(s))
      case "ceil": return .signal(DGenLazy.ceil(s))
      case "round": return .signal(DGenLazy.round(s))
      case "relu": return .signal(DGenLazy.relu(s))
      case "sigmoid": return .signal(DGenLazy.sigmoid(s))
      case "silu": return .signal(DGenLazy.silu(s))
      default: throw LispError.unknownOperator(fn)
      }

    case .tensor(let t):
      switch fn {
      case "sin": return .tensor(DGenLazy.sin(t))
      case "cos": return .tensor(DGenLazy.cos(t))
      case "tan": return .tensor(DGenLazy.tan(t))
      case "atan": return .tensor(DGenLazy.atan(t))
      case "tanh": return .tensor(DGenLazy.tanh(t))
      case "exp": return .tensor(DGenLazy.exp(t))
      case "log": return .tensor(DGenLazy.log(t))
      case "log10": return .tensor(DGenLazy.log10(t))
      case "sqrt": return .tensor(DGenLazy.sqrt(t))
      case "abs": return .tensor(DGenLazy.abs(t))
      case "sign": return .tensor(DGenLazy.sign(t))
      case "floor": return .tensor(DGenLazy.floor(t))
      case "ceil": return .tensor(DGenLazy.ceil(t))
      case "round": return .tensor(DGenLazy.round(t))
      case "relu": return .tensor(DGenLazy.relu(t))
      case "sigmoid": return .tensor(DGenLazy.sigmoid(t))
      case "silu": return .tensor(DGenLazy.silu(t))
      default: throw LispError.unknownOperator(fn)
      }

    case .signalTensor(let st):
      switch fn {
      case "sin": return .signalTensor(DGenLazy.sin(st))
      case "cos": return .signalTensor(DGenLazy.cos(st))
      case "atan": return .signalTensor(DGenLazy.atan(st))
      case "exp": return .signalTensor(DGenLazy.exp(st))
      case "log": return .signalTensor(DGenLazy.log(st))
      case "log10": return .signalTensor(DGenLazy.log10(st))
      case "sqrt": return .signalTensor(DGenLazy.sqrt(st))
      case "abs": return .signalTensor(DGenLazy.abs(st))
      case "sign": return .signalTensor(DGenLazy.sign(st))
      case "tanh": return .signalTensor(DGenLazy.tanh(st))
      case "relu": return .signalTensor(DGenLazy.relu(st))
      case "floor": return .signalTensor(DGenLazy.floor(st))
      case "ceil": return .signalTensor(DGenLazy.ceil(st))
      case "round": return .signalTensor(DGenLazy.round(st))
      case "tan": return .signalTensor(DGenLazy.tan(st))
      case "sigmoid": return .signalTensor(DGenLazy.sigmoid(st))
      case "silu": return .signalTensor(DGenLazy.silu(st))
      default: throw LispError.typeError("\(fn) not available for SignalTensor")
      }

    default:
      throw LispError.typeError("Cannot apply \(fn) to this type")
    }
  }

  // MARK: - Binary math

  private func evalPow(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("pow requires 2 arguments")
    }
    return try applyBinaryOp(
      promoteToValue(evaluateAST(args[0])), promoteToValue(evaluateAST(args[1])), op: "pow")
  }

  private func evalMod(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("% requires 2 arguments")
    }
    return try applyBinaryOp(
      promoteToValue(evaluateAST(args[0])), promoteToValue(evaluateAST(args[1])), op: "%")
  }

  private func evalAtan2(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("atan2 requires 2 arguments (y, x)")
    }
    return try applyBinaryOp(
      promoteToValue(evaluateAST(args[0])), promoteToValue(evaluateAST(args[1])), op: "atan2")
  }

  // MARK: - Comparison

  private func evalComparison(_ args: [ASTNode], op: String) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("\(op) requires 2 arguments")
    }
    return try applyBinaryOp(
      promoteToValue(evaluateAST(args[0])), promoteToValue(evaluateAST(args[1])), op: op)
  }


  private func evalNot(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 1 else {
      throw LispError.invalidArgument("not requires 1 argument")
    }
    return try applyBinaryOp(promoteToValue(evaluateAST(args[0])), .float(0), op: "eq")
  }

  // MARK: - Signal generators

  private func evalPhasor(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("phasor requires at least 1 argument (freq)")
    }
    let freqResult = try evaluateAST(args[0])
    let reset: Signal? = args.count >= 2 ? try requireSignal(evaluateAST(args[1])) : nil

    switch promoteToValue(freqResult) {
    case .signal(let freq):
      if let lanes = batchLaneCount {
        return .signalTensor(
          Signal.statefulPhasor(Tensor([Float](repeating: 1, count: lanes)) * freq, reset: reset))
      }
      return .signal(Signal.phasor(freq, reset: reset))
    case .float(let freq):
      if let lanes = batchLaneCount {
        return .signalTensor(
          Signal.statefulPhasor(Tensor([Float](repeating: freq, count: lanes)), reset: reset))
      }
      return .signal(Signal.phasor(freq, reset: reset))
    case .tensor(let freqs):
      // Tensor frequencies lower to the stateful per-lane phasor
      // (BATCH_VOICE_LOWERING_SPEC). SignalTensor.phasor's deterministicPhasor
      // is block-restart-relative and only valid for single-call offline
      // renders (training), so real-time `phasor` must not emit it.
      return .signalTensor(Signal.statefulPhasor(freqs, reset: reset))
    case .signalTensor(let freqs):
      return .signalTensor(Signal.statefulPhasor(freqs, reset: reset))
    default:
      throw LispError.typeError("phasor: freq must be signal, float, tensor, or signalTensor")
    }
  }

  private func evalNoise(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.isEmpty else {
      throw LispError.invalidArgument(
        "noise takes attributes only: (noise), (noise @size N), (noise @size N @hop H)")
    }
    let size = Int(attrValue(attributes, "@size") ?? "1") ?? 1
    let hop =
      attrValue(attributes, "@hop").flatMap { Int($0) }
      ?? attrValue(attributes, "@hopSize").flatMap { Int($0) }
    if size <= 1 {
      return .signal(Signal.noise())
    }
    return .signalTensor(DGenLazy.tensorNoise(size: size, hop: hop))
  }

  // MARK: - Stateful

  private func evalAccum(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("accum requires at least 1 argument (increment)")
    }
    let inc = try requireSignal(evaluateAST(args[0]))
    let reset: Signal? = args.count >= 2 ? try asSignalOrNil(evaluateAST(args[1])) : nil
    let minVal: Signal? = args.count >= 3 ? try asSignalOrNil(evaluateAST(args[2])) : nil
    let maxVal: Signal? = args.count >= 4 ? try asSignalOrNil(evaluateAST(args[3])) : nil
    return .signal(Signal.accum(inc, reset: reset, min: minVal, max: maxVal))
  }

  private func evalLatch(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("latch requires 2 arguments (value, trigger)")
    }
    let value = try promoteToValue(evaluateAST(args[0]))
    let triggerVal = try promoteToValue(evaluateAST(args[1]))
    if tensorShape(of: triggerVal) != nil {
      let shape = broadcastShapeOf([value, triggerVal])
      let trigST = try asSignalTensor(triggerVal, shape: shape, op: "latch")
      let valST = try asSignalTensor(value, shape: shape, op: "latch")
      let zeroST = SignalTensor.lift(Signal.constant(0), shape: shape)
      let hist = TensorHistory(shape: shape)
      let held = DGenLazy.gswitch(trigST > zeroST, valST, hist.read())
      _ = hist.write(held)
      return .signalTensor(held)
    }
    let trigger = try requireSignal(triggerVal)
    switch value {
    case .float(let f):
      return .signal(Signal.latch(Signal.constant(f), when: trigger))
    case .signal(let signal):
      return .signal(Signal.latch(signal, when: trigger))
    case .signalTensor(let tensor):
      return .signalTensor(SignalTensor.latch(tensor, when: trigger))
    case .tensor(let tensor):
      let promoted = tensor + (trigger * 0)
      return .signalTensor(SignalTensor.latch(promoted, when: trigger))
    default:
      throw LispError.typeError("latch: value must be signal, tensor, or signalTensor")
    }
  }

  private func evalEventLatch(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("event-latch requires 2 arguments (value, trigger)")
    }
    let value = try requireSignal(evaluateAST(args[0]))
    let trigger = try requireSignal(evaluateAST(args[1]))
    return .signal(value.eventLatch(when: trigger))
  }

  private func evalEventHold(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("event-hold requires 2 arguments (value, trigger)")
    }
    let value = try evaluateAST(args[0])
    let trigger = try requireSignal(evaluateAST(args[1]))
    switch value {
    case .signal(let s): return .signal(s.eventHold(when: trigger))
    case .tensor(let t): return .signalTensor(t.eventHold(when: trigger))
    case .signalTensor(let t): return .signalTensor(t.eventHold(when: trigger))
    default: throw LispError.typeError("event-hold: value must be signal, tensor, or signalTensor")
    }
  }

  private func evalHopHold(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("hop-hold requires 2 arguments (value, hop)")
    }
    let value = try evaluateAST(args[0])
    let hop = Int(try requireFloat(evaluateAST(args[1])))
    switch value {
    case .signal(let s): return .signal(s.hopHold(hop: hop))
    case .tensor(let t): return .signalTensor(t.hopHold(hop: hop))
    case .signalTensor(let st): return .signalTensor(st.hopHold(hop: hop))
    default: throw LispError.typeError("hop-hold: value must be signal, tensor, or signalTensor")
    }
  }

  private func evalMix(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 3 else {
      throw LispError.invalidArgument("mix requires 3 arguments (a, b, t)")
    }
    let aResult = try promoteToValue(evaluateAST(args[0]))
    let bResult = try promoteToValue(evaluateAST(args[1]))
    let tResult = try promoteToValue(evaluateAST(args[2]))

    // Keep the dedicated scalar lowering (it emits the `.mix` UOp directly).
    if case .signal(let a) = aResult, case .signal(let b) = bResult {
      switch tResult {
      case .signal(let t): return .signal(Signal.mix(a, b, t))
      case .float(let t): return .signal(Signal.mix(a, b, t))
      default: break
      }
    }

    // Otherwise mix elementwise: a + (b - a) * t, through the domain-generic ops.
    let delta = try applyBinaryOp(bResult, aResult, op: "-")
    return try applyBinaryOp(aResult, try applyBinaryOp(delta, tResult, op: "*"), op: "+")
  }

  // MARK: - Effects

  private func evalBiquad(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("biquad requires at least 1 argument (signal)")
    }
    let input = try promoteToValue(evaluateAST(args[0]))
    let cutoff = try promoteToValue(args.count >= 2
      ? evaluateAST(args[1])
      : .float(Float(attrValue(attributes, "@cutoff") ?? "1000") ?? 1000))
    let resonance = try promoteToValue(args.count >= 3
      ? evaluateAST(args[2])
      : .float(Float(attrValue(attributes, "@q") ?? "0.707") ?? 0.707))
    let gain = try promoteToValue(args.count >= 4
      ? evaluateAST(args[3])
      : .float(Float(attrValue(attributes, "@gain") ?? "0") ?? 0))
    let mode = try promoteToValue(args.count >= 5
      ? evaluateAST(args[4])
      : .float(Float(attrValue(attributes, "@mode") ?? "0") ?? 0))

    let controls = [input, cutoff, resonance, gain, mode]
    let shape = broadcastShapeOf(controls)
    if !shape.isEmpty {
      // The tensor biquad keeps one filter state per element, so every
      // tensor-shaped operand must already have exactly the filter's shape
      // (scalars are lifted). DGenLazy enforces this with a `precondition`,
      // which traps the CLI with no message in release builds; check here so
      // user source gets a compile error naming the operand and both shapes.
      // Implicit NumPy broadcasting (e.g. [8 1] with [8] -> [8 8]) is not
      // applied: it would silently multiply the number of filter states.
      let names = ["input", "cutoff", "resonance", "gain", "mode"]
      for (name, value) in zip(names, controls) {
        guard let operandShape = tensorShape(of: value), operandShape != shape else { continue }
        let broadcastNote = broadcastShapes(shape, operandShape).map {
          " (NumPy-style broadcasting would give \($0), which biquad does not do implicitly)"
        } ?? ""
        throw LispError.typeError(
          "biquad: \(name) shape \(operandShape) does not match the filter shape \(shape); "
            + "every tensor operand of a tensor biquad must have the same shape\(broadcastNote). "
            + "Use reshape/expand to make the shapes agree, or pass a scalar to share one value")
      }
      // A scalar input is the one operand that cannot stay a lifted view: the
      // filter keeps per-element x[n-1]/x[n-2] history of its input, and a
      // tensor history write of a scalar-shaped node trapped the compiler
      // (Emit+State historyWrite force-unwraps `nodeToTensor`). Materialize it
      // as a real [shape] tensor, so `(biquad scalar <freqs>)` runs one filter
      // per frequency over the shared input.
      var filterInput = try asSignalTensor(input, shape: shape, op: "biquad")
      if tensorShape(of: input) == nil {
        filterInput = filterInput + SignalTensor.lift(Tensor.zeros(shape))
      }
      return .signalTensor(try filterInput.biquad(
        cutoff: asSignalTensor(cutoff, shape: shape, op: "biquad cutoff"),
        resonance: asSignalTensor(resonance, shape: shape, op: "biquad resonance"),
        gain: asSignalTensor(gain, shape: shape, op: "biquad gain"),
        mode: asSignalTensor(mode, shape: shape, op: "biquad mode")))
    }

    return .signal(try asSignal(input, op: "biquad").biquad(
      cutoff: asSignal(cutoff, op: "biquad cutoff"),
      resonance: asSignal(resonance, op: "biquad resonance"),
      gain: asSignal(gain, op: "biquad gain"),
      mode: asSignal(mode, op: "biquad mode")))
  }

  private func evalSVFFrequencySampled(
    _ args: [ASTNode], attributes: [(name: String, value: String)]
  ) throws -> EvalResult {
    guard args.count == 4 else {
      throw LispError.invalidArgument("svf-freq requires input, cutoff, q, and mode")
    }
    let input = try requireSignal(evaluateAST(args[0]))
    let cutoff = try requireSignal(evaluateAST(args[1]))
    let q = try requireSignal(evaluateAST(args[2]))
    let mode = try requireSignal(evaluateAST(args[3]))
    let window = Int(attrValue(attributes, "@window") ?? "1024") ?? 0
    let hop = Int(attrValue(attributes, "@hop") ?? "256") ?? 0
    guard window >= 2, window.nonzeroBitCount == 1 else {
      throw LispError.invalidArgument("svf-freq: @window must be a power of two >= 2")
    }
    guard hop > 0, hop <= window, window % hop == 0 else {
      throw LispError.invalidArgument("svf-freq: @hop must be positive and divide @window")
    }
    return .signal(
      svfFrequencySampled(
        input, cutoff: cutoff, q: q, mode: mode,
        window: window, hop: hop, sampleRate: DGenConfig.sampleRate))
  }

  private func evalDelay(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 2 else {
      throw LispError.invalidArgument("delay requires 2 arguments (signal, time)")
    }
    // Optional `@max-delay N` bounds the circular buffer (per lane for tensor
    // input). Defaults: 88000 for scalars (the historical size),
    // `SignalTensor.defaultMaxDelay` (48000, ~1s at 48kHz) per lane for
    // tensors — N lanes cost `N * maxDelay` floats.
    var maxDelayAttr: Int? = nil
    if let raw = attrValue(attributes, "@max-delay") {
      guard let parsed = Float(raw), parsed >= 2, parsed == parsed.rounded() else {
        throw LispError.invalidArgument(
          "delay: @max-delay must be a whole number of samples >= 2, got '\(raw)'")
      }
      maxDelayAttr = Int(parsed)
    }

    let inputResult = try promoteToValue(evaluateAST(args[0]))
    let timeResult = try promoteToValue(evaluateAST(args[1]))

    switch inputResult {
    case .signal, .float:
      let sig = try requireSignal(inputResult)
      let maxDelay = maxDelayAttr ?? 88000
      switch timeResult {
      case .signal(let t): return .signal(sig.delay(t, maxDelay: maxDelay))
      case .float(let t): return .signal(sig.delay(t, maxDelay: maxDelay))
      case .tensor, .signalTensor:
        throw LispError.typeError(
          "delay: a tensor delay time needs a tensor input signal so each lane has its own delay line; the input here is a scalar signal")
      default:
        throw LispError.typeError(
          "delay: time must be signal, float, or tensor, got \(describeKind(timeResult))")
      }

    case .tensor, .signalTensor:
      // Per-lane delay lines; the shape comes from the input tensor.
      let shape: [Int]
      switch inputResult {
      case .signalTensor(let st): shape = st.shape
      case .tensor(let t): shape = t.shape
      default: shape = []
      }
      let input = try asSignalTensor(inputResult, shape: shape, op: "delay")
      let maxDelay = maxDelayAttr ?? SignalTensor.defaultMaxDelay
      switch timeResult {
      case .signal(let t):
        return .signalTensor(input.delay(t, maxDelay: maxDelay))
      case .float(let t):
        return .signalTensor(input.delay(t, maxDelay: maxDelay))
      case .tensor(let t):
        guard t.shape == shape else {
          throw LispError.typeError(
            "delay: per-lane delay times must match the input shape (times are \(t.shape), input is \(shape))")
        }
        return .signalTensor(input.delay(t, maxDelay: maxDelay))
      case .signalTensor(let t):
        guard t.shape == shape else {
          throw LispError.typeError(
            "delay: per-lane delay times must match the input shape (times are \(t.shape), input is \(shape))")
        }
        return .signalTensor(input.delay(t, maxDelay: maxDelay))
      default:
        throw LispError.typeError(
          "delay: time must be signal, float, or tensor, got \(describeKind(timeResult))")
      }

    default:
      throw LispError.typeError(
        "delay: input must be a signal or tensor, got \(describeKind(inputResult))")
    }
  }

  // MARK: - I/O

  /// Resolves a param's `@options` attribute into a manifest label source plus
  /// the option count that derives the param's integer-stepped domain.
  ///
  /// Inline `["a" "b"]` labels are baked here; a bare symbol names a
  /// file-backed tensor binding whose asset metadata supplies the labels, so
  /// the audio and the labels can never come from different files.
  private func resolveParamOptions(
    _ attributes: [(name: String, value: String)], paramName: String
  ) throws -> (options: ParamOptions, count: Int)? {
    guard let raw = attrValue(attributes, "@options") else { return nil }
    let trimmed = raw.trimmingCharacters(in: .whitespaces)
    guard !trimmed.isEmpty, !trimmed.hasPrefix("@") else {
      throw LispError.validationError(
        "param '\(paramName)' has @options without labels or a tensor name")
    }

    if trimmed.hasPrefix("[") {
      let labels = try parseInlineParamOptionLabels(trimmed, paramName: paramName)
      return (.labels(labels), labels.count)
    }

    let symbol = unquote(trimmed)
    let info = tensors.last(where: { $0.name == symbol })
    if info == nil, definitions[symbol] == nil {
      throw LispError.validationError(
        "param '\(paramName)' has @options \(symbol), which does not name a tensor binding")
    }
    guard let file = info?.sourceFile else {
      throw LispError.validationError(
        "param '\(paramName)' has @options \(symbol), but that tensor has no file contents; @options needs a tensor with @file or @default-file")
    }
    let shape = info?.shape ?? []
    let key = attrValue(attributes, "@options-key").map(normalizeParamOptionsKey)
      ?? defaultParamOptionsKey
    let count = try loadParamOptionCount(file: file, key: key, shape: shape)
    return (.asset(tensor: symbol, file: file, key: key), count)
  }

  /// Counts the labels an asset-backed `@options` param resolves to, following
  /// the same policy the host uses: the requested key, else `wave_names`, else
  /// numbered entries derived from `waves_per_set`.
  private func loadParamOptionCount(file: String, key: String, shape: [Int]) throws -> Int {
    let url = URL(fileURLWithPath: file, relativeTo: sourceDirectory).standardizedFileURL
    guard let rawData = try? Data(contentsOf: url),
      let object = (try? JSONSerialization.jsonObject(with: rawData)) as? [String: Any]
    else {
      throw LispError.invalidArgument(
        "failed to read @options metadata from tensor file '\(file)' relative to \(sourceDirectory.path)")
    }
    if let labels = object[key] as? [Any], !labels.isEmpty { return labels.count }
    if let labels = object["wave_names"] as? [Any], !labels.isEmpty { return labels.count }
    let laneCount = shape.count > 1 ? shape.dropFirst().reduce(1, *) : shape.reduce(1, *)
    let perSet = (object["waves_per_set"] as? NSNumber)?.intValue ?? 1
    return Swift.max(laneCount / Swift.max(perSet, 1), 1)
  }

  private func evalParam(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    // First regular arg is the name
    guard args.count >= 1, case .atom(let name) = args[0] else {
      throw LispError.invalidArgument("param requires a name: (param name @default 440)")
    }

    let defaultVal = Float(attrValue(attributes, "@default") ?? "0") ?? 0
    var minVal = Float(attrValue(attributes, "@min") ?? "")
    var maxVal = Float(attrValue(attributes, "@max") ?? "")
    let resolvedOptions = try resolveParamOptions(attributes, paramName: name)
    if let resolvedOptions {
      if minVal != nil || maxVal != nil {
        FileHandle.standardError.write(
          Data(
            "warning: param '\(name)' has @options; authored @min/@max are ignored (domain is derived as 0..\(resolvedOptions.count - 1))\n"
              .utf8))
      }
      // Derived integer-stepped domain: option params never author a range.
      minVal = 0
      maxVal = Float(Swift.max(resolvedOptions.count - 1, 0))
    }
    let paramOptions = resolvedOptions?.options
    let extraAttributes = inertParamAttributes(attributes)
    let unit = attrValue(attributes, "@unit")
    let hidden = parseBoolAttr(attributes, "@hidden")
    let group = try parseUIMetadataSymbol(attrValue(attributes, "@group"), attribute: "@group", paramName: name)
    let env = try parseUIMetadataSymbol(attrValue(attributes, "@env"), attribute: "@env", paramName: name)
    let role = try parseUIEnvelopeRole(attrValue(attributes, "@role"), paramName: name)
    let generatedKind = attrValue(attributes, "@generated")
    let generatedFor = attrValue(attributes, "@generated-for")
    let modulationMode = attrValue(attributes, "@mod-mode").flatMap {
      ModulationMode(rawValue: $0.lowercased())
    }
    let modulationDepthMin = Float(attrValue(attributes, "@mod-depth-min") ?? "")
    let modulationDepthMax = Float(attrValue(attributes, "@mod-depth-max") ?? "")
    let modulationActiveParamName = attrValue(attributes, "@mod-active-param")
    let modulationResolvedSymbolName = attrValue(attributes, "@mod-resolved-symbol")
    let generatedModulatorSlot = Int(attrValue(attributes, "@modulator-slot") ?? "")
    let identity: ParamIdentity
    if let declared = paramNamespace.identity(shortName: name, group: group) {
      identity = declared
    } else {
      identity = try paramNamespace.declare(shortName: name, group: group)
    }
    guard evaluatedParamIdentities.insert(identity).inserted else {
      throw LispError.validationError(
        "duplicate param '\(identity.canonicalName)': parameter identity must be unique by (group, name)")
    }

    if let lanes = batchLaneCount {
      guard let value = batchParameterValues[identity.canonicalName] else {
        throw LispError.invalidArgument(
          "batch param '\(identity.canonicalName)' requires a supplied [\(lanes)] tensor")
      }
      let shape: [Int]
      switch value {
      case .tensor(let tensor): shape = tensor.shape
      case .signalTensor(let tensor): shape = tensor.shape
      default: shape = []
      }
      guard shape == [lanes] else {
        throw LispError.invalidArgument(
          "batch param '\(identity.canonicalName)' requires shape [\(lanes)], got \(shape)")
      }
      let info = ParamInfo(
        name: name, canonicalName: identity.canonicalName, cellId: nil,
        defaultValue: defaultVal, min: minVal, max: maxVal,
        unit: unit, hidden: hidden, group: group, env: env, role: role,
        generatedKind: generatedKind, generatedFor: generatedFor,
        modulationMode: modulationMode, modulationDepthMin: modulationDepthMin,
        modulationDepthMax: modulationDepthMax,
        modulationActiveParamName: modulationActiveParamName,
        modulationResolvedSymbolName: modulationResolvedSymbolName,
        generatedModulatorSlot: generatedModulatorSlot,
        options: paramOptions,
        extraAttributes: extraAttributes)
      params.append(info)
      paramValues[identity.canonicalName] = value
      return value
    }

    // Dataset training fixes every scalar param at its default: a constant, so knob-scaled
    // per-hit values stay static (latchable) and no Signal.param outlives the evaluation.
    if dataset != nil {
      let value = EvalResult.float(defaultVal)
      params.append(ParamInfo(
        name: name, canonicalName: identity.canonicalName, cellId: nil,
        defaultValue: defaultVal, min: minVal, max: maxVal,
        unit: unit, hidden: hidden, group: group, env: env, role: role,
        generatedKind: generatedKind, generatedFor: generatedFor,
        modulationMode: modulationMode, modulationDepthMin: modulationDepthMin,
        modulationDepthMax: modulationDepthMax,
        modulationActiveParamName: modulationActiveParamName,
        modulationResolvedSymbolName: modulationResolvedSymbolName,
        generatedModulatorSlot: generatedModulatorSlot,
        options: paramOptions,
        extraAttributes: extraAttributes))
      paramValues[identity.canonicalName] = value
      return value
    }

    let graph = LazyGraphContext.current
    let signal: Signal
    if reusesRegisteredParameters,
      let registered = graph.registeredSignalParameter(named: identity.canonicalName)
    {
      registered.refresh()
      signal = registered
    } else {
      signal = Signal.param(defaultVal, min: minVal, max: maxVal)
      if reusesRegisteredParameters {
        graph.registerParameter(signal, named: identity.canonicalName)
      }
    }

    let info = ParamInfo(
      name: name,
      canonicalName: identity.canonicalName,
      cellId: signal.memoryCellId,
      defaultValue: defaultVal,
      min: minVal,
      max: maxVal,
      unit: unit,
      hidden: hidden,
      group: group,
      env: env,
      role: role,
      generatedKind: generatedKind,
      generatedFor: generatedFor,
      modulationMode: modulationMode,
      modulationDepthMin: modulationDepthMin,
      modulationDepthMax: modulationDepthMax,
      modulationActiveParamName: modulationActiveParamName,
      modulationResolvedSymbolName: modulationResolvedSymbolName,
      generatedModulatorSlot: generatedModulatorSlot,
      options: paramOptions,
      extraAttributes: extraAttributes
    )
    params.append(info)
    paramValues[identity.canonicalName] = .signal(signal)

    return .signal(signal)
  }

  private func evalInput(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    // First arg is channel number (1-indexed in lisp)
    let channelLisp: Int
    if args.count >= 1 {
      let val = try requireFloat(evaluateAST(args[0]))
      channelLisp = Int(val)
    } else {
      channelLisp = 1
    }
    let channel = channelLisp - 1  // Convert to 0-indexed

    let name = attrValue(attributes, "@name")
    let modulatorSlot = Int(attrValue(attributes, "@modulator") ?? "")
    inputs.append(InputInfo(channel: channel, name: name, modulatorSlot: modulatorSlot))

    if let lanes = dataset?.audioInputs[channel] { return .signalTensor(lanes) }
    return .signal(Signal.input(channel))
  }

  /// `(ext N)`: the host's raw ext input N, read through the `@modulator N`
  /// input the patch already declares. Using it claims slot N, so the host
  /// pins that slot's source to ext N instead of a configurable one.
  private func evalExt(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 1 else {
      throw LispError.invalidArgument("ext takes one slot number: (ext 1)")
    }
    let value = try requireFloat(evaluateAST(args[0]))
    let slot = Int(value)
    guard Float(slot) == value, slot >= 1 else {
      throw LispError.invalidArgument("ext slot must be a positive integer, got \(value)")
    }
    guard let input = inputs.first(where: { $0.modulatorSlot == slot }) else {
      throw LispError.invalidArgument(
        "(ext \(slot)) needs its modulator input declared first: (in <channel> @modulator \(slot))")
    }
    extSlots.insert(slot)
    return .signal(Signal.input(input.channel))
  }

  private func evalOutput(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("out requires at least 1 argument (signal)")
    }
    let value = try evaluateAST(args[0])

    // Second arg is channel number (1-indexed)
    let channelLisp: Int
    if args.count >= 2 {
      let val = try requireFloat(evaluateAST(args[1]))
      channelLisp = Int(val)
    } else {
      channelLisp = 1
    }
    let channel = channelLisp - 1

    let name = attrValue(attributes, "@name")
    let modulatorSlot = try parseOptionalPositiveIntAttribute(attributes, "@modulator")
    let modulatorRole: String?
    if let rawRole = attrValue(attributes, "@role") {
      guard modulatorSlot != nil else {
        throw LispError.invalidArgument("@role requires @modulator on out")
      }
      let normalized = rawRole.lowercased()
      let validRoles: Set<String> = ["trigger", "gate", "velocity", "duration", "note", "mod"]
      guard validRoles.contains(normalized) else {
        throw LispError.invalidArgument(
          "invalid @role '\(rawRole)' on out; expected one of: trigger, gate, velocity, duration, note, mod"
        )
      }
      modulatorRole = normalized
    } else {
      modulatorRole = nil
    }
    // Dataset training and offline batched evaluation read audio outputs only;
    // host-facing amp/modulator outputs of the instrument are skipped.
    if (dataset != nil || skipHostOnlyOutputs)
      && (modulatorSlot != nil || parseBoolAttr(attributes, "@amp"))
    {
      return .none
    }
    if let modulatorSlot,
      outputs.contains(where: { $0.modulatorSlot == modulatorSlot })
        || tensorOutputs.contains(where: { $0.modulatorSlot == modulatorSlot })
    {
      throw LispError.invalidArgument("duplicate output @modulator slot \(modulatorSlot)")
    }
    let amp = parseBoolAttr(attributes, "@amp")
    if amp {
      if modulatorSlot != nil {
        throw LispError.invalidArgument("an output cannot be both @amp and @modulator")
      }
      if outputs.contains(where: { $0.amp }) {
        throw LispError.invalidArgument("only one output may be marked @amp")
      }
      switch value {
      case .signalTensor, .tensor:
        throw LispError.invalidArgument("@amp requires a scalar output signal")
      default:
        if batchLaneCount != nil {
          throw LispError.invalidArgument("@amp is not supported on batched outputs")
        }
      }
    }
    switch value {
    case .signalTensor(let signal):
      tensorOutputs.append(
        TensorOutputInfo(
          channel: channel, signal: signal, name: name, modulatorSlot: modulatorSlot,
          modulatorRole: modulatorRole))
    case .tensor(let tensor):
      tensorOutputs.append(
        TensorOutputInfo(
          channel: channel, signal: SignalTensor.lift(tensor), name: name,
          modulatorSlot: modulatorSlot, modulatorRole: modulatorRole))
    default:
      let signal = try requireSignal(value)
      if let lanes = batchLaneCount {
        let lifted = Tensor([Float](repeating: 1, count: lanes)) * signal
        tensorOutputs.append(
          TensorOutputInfo(
            channel: channel, signal: lifted, name: name, modulatorSlot: modulatorSlot,
            modulatorRole: modulatorRole))
      } else {
        outputs.append(
          OutputInfo(
            channel: channel, signal: signal, name: name, modulatorSlot: modulatorSlot,
            modulatorRole: modulatorRole, amp: amp))
      }
    }

    return .none
  }

  /// `(probe <signal-or-tensor> [@id <string>] [@view <string>] [@name <string>] [@hop <int>])`:
  /// returns the argument unchanged and records a probe (see `ProbeInfo`).
  /// Scalar signals lower to a hidden output channel; tensors write into a
  /// persistent memory cell so the host can snapshot the vector per block with
  /// zero extra audio channels.
  private func evalProbe(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("probe requires exactly 1 argument (signal or tensor)")
    }
    let value = try evaluateAST(args[0])
    guard probesEnabled else { return value }
    if batchLaneCount != nil {
      throw LispError.invalidArgument("probe is not supported on batched signals")
    }

    let id = attrValue(attributes, "@id").map(unquote) ?? "probe-\(probes.count)"
    if id.isEmpty {
      throw LispError.invalidArgument("probe @id cannot be empty")
    }
    let occurrence = probes.filter { $0.id == id }.count
    let name = attrValue(attributes, "@name").map(unquote)
    let explicitHop = attrValue(attributes, "@hop").flatMap { Int($0) }

    switch value {
    case .signalTensor(let st):
      let hop = explicitHop ?? st.hopRate
      let history = TensorHistory(shape: st.shape, hop: hop)
      history.write(st)
      probes.append(
        ProbeInfo(
          signal: nil,
          id: id,
          occurrence: occurrence,
          view: attrValue(attributes, "@view").map(unquote) ?? "bars",
          name: name,
          channel: nil,
          cellId: history.cellId,
          shape: st.shape))
    case .tensor(let t):
      let history = TensorHistory(shape: t.shape, hop: explicitHop)
      history.write(t)
      probes.append(
        ProbeInfo(
          signal: nil,
          id: id,
          occurrence: occurrence,
          view: attrValue(attributes, "@view").map(unquote) ?? "bars",
          name: name,
          channel: nil,
          cellId: history.cellId,
          shape: t.shape))
    default:
      let signal = try requireSignal(value)
      probes.append(
        ProbeInfo(
          signal: signal,
          id: id,
          occurrence: occurrence,
          view: attrValue(attributes, "@view").map(unquote) ?? "number",
          name: name,
          channel: nil,
          cellId: nil,
          shape: nil))
    }
    return value
  }

  // MARK: - Tensor ops

  private func evalTensor(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    if let dataStr = attrValue(attributes, "@data") {
      let shape = try parseShapeFromArgsOrAttributes(args, attributes: attributes, op: "tensor")
      let data = parseFloatList(dataStr)
      guard data.count == shape.reduce(1, *) else {
        throw LispError.invalidArgument(
          "tensor @data has \(data.count) values, expected \(shape.reduce(1, *))")
      }
      let t = makeTensor(shape: shape, data: data, mutable: false)
      // A literal of the program: subgraphs built from it can be cached across runs. Rank > 2
      // literals come back from makeTensor as parameters (requiresGrad), so they are not constant.
      if !t.requiresGrad { t.markConstantData() }
      return .tensor(t)
    }
    if attrValue(attributes, "@file") != nil || attrValue(attributes, "@shape") != nil {
      return try evalWavetable(args, attributes: attributes, mutable: false)
    }
    // DEPRECATED silent legacy path: positional `(tensor rows cols)`. Undocumented;
    // kept working for old sources. New code uses `(tensor @shape [rows cols])`.
    guard args.count >= 2 else {
      throw LispError.invalidArgument("tensor requires at least 2 arguments (rows, cols)")
    }
    let rows = Int(try requireFloat(evaluateAST(args[0])))
    let cols = Int(try requireFloat(evaluateAST(args[1])))
    return .tensor(Tensor.zeros([rows, cols]))
  }

  private func evalAudioTensor(
    _ args: [ASTNode],
    attributes: [(name: String, value: String)],
    kind: String
  ) throws -> EvalResult {
    guard args.isEmpty else {
      throw LispError.invalidArgument("\(kind) takes attributes only")
    }
    guard let fileAttr = attrValue(attributes, "@file") else {
      throw LispError.invalidArgument("\(kind) requires @file")
    }
    let file = unquote(fileAttr)
    let url = URL(fileURLWithPath: file, relativeTo: sourceDirectory).standardizedFileURL
    let requestedChannel = attrValue(attributes, "@channel").flatMap { Int($0) }
    let mono =
      requestedChannel == nil
      ? (attrValue(attributes, "@mono").map { parseBoolString($0, defaultValue: true) } ?? true)
      : false
    let loaded: (samples: [Float], sampleRate: Float)
    do {
      loaded = try AudioFile.load(url: url, mono: mono)
    } catch {
      throw LispError.invalidArgument(
        "failed to load audio tensor '\(file)' relative to \(sourceDirectory.path): \(error)")
    }

    let originalSamples: [Float]
    if let requestedChannel {
      let channelCount = try wavChannelCount(url: url)
      guard requestedChannel >= 0 && requestedChannel < channelCount else {
        throw LispError.invalidArgument(
          "audio-tensor @channel \(requestedChannel) out of range for \(channelCount) channels")
      }
      originalSamples = stride(from: requestedChannel, to: loaded.samples.count, by: channelCount)
        .map {
          loaded.samples[$0]
        }
    } else {
      originalSamples = loaded.samples
    }
    let startFrame =
      attrValue(attributes, "@start").flatMap(Double.init)
      .map { max(0, Int($0 * Double(loaded.sampleRate))) } ?? 0
    let endFrame =
      attrValue(attributes, "@end").flatMap(Double.init)
      .map { max(0, Int($0 * Double(loaded.sampleRate))) } ?? originalSamples.count
    let clampedStart = min(startFrame, originalSamples.count)
    let clampedEnd = min(max(endFrame, clampedStart), originalSamples.count)
    var samples = Array(originalSamples[clampedStart..<clampedEnd])
    if attrValue(attributes, "@normalize")?.lowercased() == "peak" {
      let peak = samples.map { Swift.abs($0) }.max() ?? 0
      if peak > 0 {
        samples = samples.map { $0 / peak }
      }
    }
    let tensor = Tensor(samples)
    tensors.append(
      TensorInfo(
        name: attrValue(attributes, "@name").map(unquote) ?? "",
        shape: [samples.count],
        kind: kind,
        mutable: false,
        sourceFile: file,
        sourceSampleRate: loaded.sampleRate,
        data: samples
      ))
    return .tensor(tensor)
  }

  private func evalMatmul(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("matmul requires 2 arguments")
    }
    let lhs = try evaluateAST(args[0])
    let rhs = try evaluateAST(args[1])

    func shape(_ value: EvalResult) throws -> [Int] {
      switch value {
      case .tensor(let t): return t.shape
      case .signalTensor(let st): return st.shape
      default:
        throw LispError.typeError(
          "matmul: operands must be tensors or signalTensors, got \(describeKind(value))")
      }
    }
    let aShape = try shape(lhs)
    let bShape = try shape(rhs)
    guard aShape.count >= 2, bShape.count >= 2, aShape.count == bShape.count else {
      throw LispError.typeError(
        "matmul requires matching >=2D operands, got \(aShape.count)D and \(bShape.count)D")
    }
    let rank = aShape.count
    guard Array(aShape.dropLast(2)) == Array(bShape.dropLast(2)) else {
      throw LispError.typeError(
        "matmul batch dimension mismatch: \(aShape) @ \(bShape)")
    }
    guard aShape[rank - 1] == bShape[rank - 2] else {
      throw LispError.typeError(
        "matmul dimension mismatch: \(aShape) @ \(bShape)")
    }

    // A frame-varying operand keeps the whole product frame-varying. Graph-level
    // matmul lowers to views + broadcast multiply + axis sum, which are all
    // shape-generic, so no separate codegen is needed for the signalTensor case.
    switch (lhs, rhs) {
    case (.tensor(let a), .tensor(let b)):
      return .tensor(a.matmul(b))
    case (.signalTensor(let a), .signalTensor(let b)):
      return .signalTensor(try a.matmul(b))
    case (.signalTensor(let a), .tensor(let b)):
      return .signalTensor(try a.matmul(b))
    case (.tensor(let a), .signalTensor(let b)):
      return .signalTensor(try a.matmul(b))
    default:
      throw LispError.typeError("matmul: unsupported operand combination")
    }
  }

  private func evalPoke(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 3 || args.count == 4 else {
      throw LispError.invalidArgument("poke requires (tensor index value) or (tensor index channel value)")
    }
    guard case .tensor(let tensor) = try evaluateAST(args[0]) else {
      throw LispError.typeError("poke: first argument must be a stored tensor")
    }
    let index = try requireSignal(coerceToSignal(evaluateAST(args[1])))
    let channel = args.count == 4
      ? try requireSignal(coerceToSignal(evaluateAST(args[2]))) : Signal.constant(0)
    let value = try requireSignal(coerceToSignal(evaluateAST(args[args.count - 1])))
    return .signal(try tensor.poke(value, at: index, channel: channel))
  }

  private func evalPeek(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count >= 2 else {
      throw LispError.invalidArgument("peek requires at least 2 arguments (tensor, index)")
    }
    let tensorResult = try evaluateAST(args[0])
    let indexResult = try evaluateAST(args[1])

    let tensor: Tensor
    switch tensorResult {
    case .tensor(let t): tensor = t
    default: throw LispError.typeError("peek: first argument must be a tensor")
    }

    let index = try requireSignal(coerceToSignal(indexResult))

    if args.count >= 3 {
      let channel = try requireSignal(coerceToSignal(evaluateAST(args[2])))
      return .signal(tensor.peek(index, channel: channel))
    } else {
      return .signal(tensor.peek(index))
    }
  }

  private func evalReshape(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("reshape requires at least 1 argument (tensor)")
    }
    let val = try evaluateAST(args[0])

    // Parse shape from @shape attribute like [2,3]
    guard let shapeStr = attrValue(attributes, "@shape") else {
      throw LispError.invalidArgument("reshape requires @shape attribute")
    }
    var shape = parseShape(shapeStr)
    // One -1 entry is inferred from the element count (batch-agnostic patches: [-1 64 90]).
    if let inShape = tensorShape(of: val) {
      let total = inShape.reduce(1, *)
      let holes = shape.indices.filter { shape[$0] == -1 }
      guard holes.count <= 1, shape.allSatisfy({ $0 > 0 || $0 == -1 }) else {
        throw LispError.invalidArgument("reshape: @shape \(shape) may contain at most one -1 and no other non-positive sizes")
      }
      if let h = holes.first {
        let known = shape.filter { $0 != -1 }.reduce(1, *)
        guard known > 0, total % known == 0 else {
          throw LispError.invalidArgument("reshape: cannot infer -1 in \(shape) from \(inShape)")
        }
        shape[h] = total / known
      }
      guard shape.reduce(1, *) == total else {
        throw LispError.invalidArgument("reshape: \(inShape) (\(total) elements) cannot become \(shape)")
      }
    }

    switch val {
    case .tensor(let t): return .tensor(t.reshape(shape))
    case .signalTensor(let st): return .signalTensor(st.reshape(shape))
    default: throw LispError.typeError("reshape: argument must be a tensor or signalTensor")
    }
  }

  // MARK: - MSE

  private func evalMse(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("mse requires 2 arguments (prediction, target)")
    }
    let a = try evaluateAST(args[0])
    let b = try evaluateAST(args[1])
    switch (a, b) {
    case (.tensor(let t1), .tensor(let t2)):
      return .tensor(DGenLazy.mse(t1, t2))
    case (.signal(let s1), .signal(let s2)):
      return .signal(DGenLazy.mse(s1, s2))
    default:
      throw LispError.typeError("mse: both arguments must be same type (signal or tensor)")
    }
  }

  // MARK: - Stateful phasor

  private func evalStatefulPhasor(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("stateful-phasor requires at least 1 argument (freq)")
    }
    let freqResult = try evaluateAST(args[0])
    let reset: Signal? = args.count >= 2 ? try requireSignal(evaluateAST(args[1])) : nil

    switch promoteToValue(freqResult) {
    case .signal(let freq):
      return .signal(Signal.statefulPhasor(freq, reset: reset))
    case .float(let freq):
      return .signal(Signal.statefulPhasor(Signal.constant(freq), reset: reset))
    case .tensor(let freqs):
      return .signalTensor(Signal.statefulPhasor(freqs, reset: reset))
    case .signalTensor(let freqs):
      return .signalTensor(Signal.statefulPhasor(freqs, reset: reset))
    default:
      throw LispError.typeError(
        "stateful-phasor: freq must be signal, float, tensor, or signalTensor")
    }
  }

  // MARK: - Compressor

  private func evalCompressor(
    _ args: [ASTNode], rawArgs: [ASTNode] = [], attributes: [(name: String, value: String)]
  ) throws -> EvalResult {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("compressor requires at least 1 argument (signal)")
    }
    let sigResult = try evaluateAST(args[0])

    // Accept signals or floats for all parameters
    let ratio: Signal =
      args.count >= 2
      ? try requireSignal(evaluateAST(args[1]))
      : Signal.constant(Float(attrValue(attributes, "@ratio") ?? "4") ?? 4)
    let threshold: Signal =
      args.count >= 3
      ? try requireSignal(evaluateAST(args[2]))
      : Signal.constant(Float(attrValue(attributes, "@threshold") ?? "-20") ?? -20)
    let knee: Signal =
      args.count >= 4
      ? try requireSignal(evaluateAST(args[3]))
      : Signal.constant(Float(attrValue(attributes, "@knee") ?? "6") ?? 6)
    let attack: Signal =
      args.count >= 5
      ? try requireSignal(evaluateAST(args[4]))
      : Signal.constant(Float(attrValue(attributes, "@attack") ?? "0.01") ?? 0.01)
    let release: Signal =
      args.count >= 6
      ? try requireSignal(evaluateAST(args[5]))
      : Signal.constant(Float(attrValue(attributes, "@release") ?? "0.1") ?? 0.1)

    // Sidechain detection:
    // 8-arg form: (compressor sig ratio threshold knee attack release isSidechain sidechain)
    // 7-arg form: (compressor sig ratio threshold knee attack release sidechain)
    // attribute:  @sidechain varname  or  @sidechain (expr)
    if args.count >= 8 {
      let isSideChain = try requireSignal(evaluateAST(args[6]))
      let sidechain = try requireSignal(evaluateAST(args[7]))
      switch sigResult {
      case .signal(let sig):
        return .signal(
          sig.compressor(
            ratio: ratio, threshold: threshold, knee: knee, attack: attack, release: release,
            isSideChain: isSideChain, sidechain: sidechain))
      case .signalTensor(let st):
        return .signalTensor(
          st.compressor(
            ratio: ratio, threshold: threshold, knee: knee, attack: attack, release: release,
            isSideChain: isSideChain, sidechain: sidechain))
      default:
        throw LispError.typeError("compressor: first argument must be signal or signalTensor")
      }
    }

    let sidechain: Signal?
    if args.count >= 7 {
      sidechain = try requireSignal(evaluateAST(args[6]))
    } else if let sidechainName = attrValue(attributes, "@sidechain"), !sidechainName.isEmpty {
      sidechain = try requireSignal(evaluateAST(.atom(sidechainName)))
    } else if attrValue(attributes, "@sidechain") != nil {
      // @sidechain followed by a non-atom expression — scan raw args
      var found: Signal? = nil
      for (idx, arg) in rawArgs.enumerated() {
        if case .atom(let v) = arg, v == "@sidechain", idx + 1 < rawArgs.count {
          found = try requireSignal(evaluateAST(rawArgs[idx + 1]))
          break
        }
      }
      sidechain = found
    } else {
      sidechain = nil
    }

    switch sigResult {
    case .signal(let sig):
      return .signal(
        sig.compressor(
          ratio: ratio, threshold: threshold, knee: knee, attack: attack, release: release,
          sidechain: sidechain))
    case .signalTensor(let st):
      return .signalTensor(
        st.compressor(
          ratio: ratio, threshold: threshold, knee: knee, attack: attack, release: release,
          sidechain: sidechain))
    default:
      throw LispError.typeError("compressor: first argument must be signal or signalTensor")
    }
  }

  // MARK: - Tensor creation

  private enum TensorFill { case zeros, ones, full, randn }

  private func evalTensorCreate(_ args: [ASTNode], fill: TensorFill) throws -> EvalResult {
    guard args.count >= 1 else {
      throw LispError.invalidArgument(
        "\(fill) requires at least 1 argument (shape as [d1,d2,...] or individual dims)")
    }

    let shape: [Int]
    // If first arg is a bracket-notation shape like [2,3]
    if case .atom(let str) = args[0], str.hasPrefix("[") {
      shape = parseShape(str)
    } else {
      // Individual dimension args
      shape = try args.prefix(fill == .full ? args.count - 1 : args.count).map {
        Int(try requireFloat(evaluateAST($0)))
      }
    }

    switch fill {
    case .zeros:
      return .tensor(Tensor.zeros(shape))
    case .ones:
      return .tensor(Tensor.ones(shape))
    case .full:
      let value = try requireFloat(evaluateAST(args.last!))
      return .tensor(Tensor.full(shape, value: value))
    case .randn:
      return .tensor(Tensor.randn(shape))
    }
  }

  /// `(iota count)` -> `[0, 1, ... count-1]`, `(iota count start step)` -> a ramp.
  /// Sugar for the index ramp needed to enumerate positions (FFT bins, table
  /// samples) so a per-element read position can be computed arithmetically.
  private func evalIota(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 1 || args.count == 3 else {
      throw LispError.invalidArgument(
        "iota requires (iota count) or (iota count start step)")
    }
    let count = Int(try requireFloat(evaluateAST(args[0])))
    guard count > 0 else {
      throw LispError.invalidArgument("iota count must be > 0 (got \(count))")
    }
    var start: Float = 0
    var step: Float = 1
    if args.count == 3 {
      start = try requireFloat(evaluateAST(args[1]))
      step = try requireFloat(evaluateAST(args[2]))
    }
    return .tensor(Tensor((0..<count).map { start + Float($0) * step }))
  }

  private func evalTensorParam(_ args: [ASTNode], attributes: [(name: String, value: String)])
    throws -> EvalResult
  {
    if attrValue(attributes, "@file") != nil || attrValue(attributes, "@shape") != nil
      || attrValue(attributes, "@default-file") != nil
    {
      return try evalWavetable(args, attributes: attributes, mutable: true)
    }
    guard args.count >= 1 else {
      throw LispError.invalidArgument("tensor-param requires shape argument")
    }
    let shape = try parseShapeArgs(args)
    return .tensor(Tensor.param(shape))
  }

  func evalWavetable(
    _ args: [ASTNode], attributes: [(name: String, value: String)], mutable: Bool
  ) throws -> EvalResult {
    let shape = try parseShapeFromArgsOrAttributes(
      args, attributes: attributes, op: mutable ? "wavetable-param" : "wavetable")
    let fileAttr = attrValue(attributes, "@file") ?? attrValue(attributes, "@default-file")
    let sourceFile = fileAttr.map(unquote)
    let data: [Float]
    if let sourceFile {
      data = try loadTensorData(file: sourceFile, expectedShape: shape)
    } else if let inline = attrValue(attributes, "@data").map(parseFloatList) {
      // Honor inline @data so the legacy `wavetable` spelling is a faithful
      // alias of `tensor` (it used to silently zero-fill), and so
      // `tensor-param`/`wavetable-param` can seed defaults inline.
      guard inline.count == shape.reduce(1, *) else {
        throw LispError.invalidArgument(
          "@data has \(inline.count) values, expected \(shape.reduce(1, *))")
      }
      data = inline
    } else {
      data = [Float](repeating: 0, count: shape.reduce(1, *))
    }

    let tensor = makeTensor(shape: shape, data: data, mutable: mutable)
    tensors.append(
      TensorInfo(
        name: attrValue(attributes, "@name").map(unquote) ?? "",
        shape: shape,
        kind: "wavetable",
        mutable: mutable,
        sourceFile: sourceFile,
        sourceSampleRate: nil,
        data: data
      ))
    return .tensor(tensor)
  }

  // MARK: - Tensor sampling

  private func evalPeekRow(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("peek-row requires 2 arguments (tensor, rowIndex)")
    }
    let val = try evaluateAST(args[0])
    let index = try requireSignal(evaluateAST(args[1]))
    switch val {
    case .tensor(let t): return .signalTensor(t.peekRow(index))
    case .signalTensor(let st): return .signalTensor(st.peekRow(index))
    default: throw LispError.typeError("peek-row: first argument must be tensor or signalTensor")
    }
  }

  private func evalGather(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("gather requires 2 arguments (source, indices)")
    }
    let source = try evaluateAST(args[0])
    let indexResult = try evaluateAST(args[1])
    switch (source, indexResult) {
    // Static index tensor.
    case (.tensor(let t), .tensor(let idx)): return .tensor(t.gather(idx))
    case (.signalTensor(let st), .tensor(let idx)): return .signalTensor(st.gather(idx))
    // Dynamic, per-frame index (SignalTensor) -> frame-aware gather.
    case (.signalTensor(let st), .signalTensor(let idx)):
      return .signalTensor(DGenLazy.gather(st, idx))
    case (.tensor(let t), .signalTensor(let idx)):
      return .signalTensor(DGenLazy.gather(t, idx))
    default: throw LispError.typeError("gather: source must be tensor/signalTensor, index must be tensor/signalTensor")
    }
  }

  /// `(sample tensor phase [channel])` — gen-style scalar read at a *normalized* phase.
  ///
  /// `phase` is a signal in 0..1 (values outside the range wrap). The read is exactly
  /// equivalent to `(peek tensor (* (wrap phase 0 1) N) channel)` where N is the
  /// tensor's compile-time `shape[0]`; it lowers through the same `.peek` machinery.
  ///
  /// `channel` is optional and defaults to 0 (peek auto-promotes 1D tensors to [N, 1]),
  /// but the 2D convention is [samples, channels/waves] so it is normally supplied.
  ///
  /// Note: this is NOT the whole-row read — that is the Swift-only `sampleRow`.
  private func evalSample(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 || args.count == 3 else {
      throw LispError.invalidArgument(
        "sample requires 2 or 3 arguments (tensor, phase [, channel])")
    }
    let val = try evaluateAST(args[0])

    let numRows: Int
    switch val {
    case .tensor(let t):
      guard let d0 = t.shape.first, d0 > 0 else {
        throw LispError.typeError("sample: tensor must have a non-empty first dimension")
      }
      numRows = d0
    case .signalTensor(let st):
      guard let d0 = st.shape.first, d0 > 0 else {
        throw LispError.typeError("sample: tensor must have a non-empty first dimension")
      }
      numRows = d0
    default:
      throw LispError.typeError("sample: first argument must be a tensor or signalTensor")
    }

    let phase = try requireSignal(coerceToSignal(evaluateAST(args[1])))
    let channel: Signal =
      args.count == 3
      ? try requireSignal(coerceToSignal(evaluateAST(args[2])))
      : Signal.constant(0)

    // wrap(phase, 0, 1) -- mirrors evalWrap's mod(sig - min, range) + min.
    let minVal = Signal.constant(0)
    let maxVal = Signal.constant(1)
    let range = maxVal - minVal
    let wrapped = DGenLazy.mod(phase - minVal, range) + minVal
    let index = wrapped * Signal.constant(Float(numRows))

    switch val {
    case .tensor(let t): return .signal(t.peek(index, channel: channel))
    case .signalTensor(let st): return .signal(st.peek(index, channel: channel))
    default: throw LispError.typeError("sample: first argument must be a tensor or signalTensor")
    }
  }

  private func evalToSignal(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("to-signal requires 1 argument (tensor)")
    }
    let t = try requireTensor(evaluateAST(args[0]))
    let maxFrames: Int? = attrValue(attributes, "@max-frames").flatMap { Int($0) }
    return .signal(t.toSignal(maxFrames: maxFrames))
  }

  // MARK: - Tensor shape ops

  private func evalTranspose(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("transpose requires at least 1 argument")
    }
    let val = try evaluateAST(args[0])
    let axes: [Int]? = attrValue(attributes, "@axes").map { parseIntList($0) }
    switch val {
    case .tensor(let t): return .tensor(t.transpose(axes))
    case .signalTensor(let st): return .signalTensor(st.transpose(axes))
    default: throw LispError.typeError("transpose: argument must be tensor or signalTensor")
    }
  }

  private func evalShrink(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("shrink requires at least 1 argument")
    }
    let val = try evaluateAST(args[0])
    guard let rangesStr = attrValue(attributes, "@ranges") else {
      throw LispError.invalidArgument("shrink requires @ranges attribute, e.g. @ranges [0:2,1:3]")
    }
    let ranges = parseRanges(rangesStr)
    switch val {
    case .tensor(let t): return .tensor(t.shrink(ranges))
    case .signalTensor(let st): return .signalTensor(st.shrink(ranges))
    default: throw LispError.typeError("shrink: argument must be tensor or signalTensor")
    }
  }

  private func evalPad(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("pad requires at least 1 argument")
    }
    let val = try evaluateAST(args[0])
    guard let padStr = attrValue(attributes, "@padding") else {
      throw LispError.invalidArgument("pad requires @padding attribute, e.g. @padding [1:1,0:0]")
    }
    let padding = parsePadding(padStr)
    switch val {
    case .tensor(let t): return .tensor(t.pad(padding))
    case .signalTensor(let st): return .signalTensor(st.pad(padding))
    default: throw LispError.typeError("pad: argument must be tensor or signalTensor")
    }
  }

  private func evalExpand(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("expand requires at least 1 argument")
    }
    let val = try evaluateAST(args[0])
    guard let shapeStr = attrValue(attributes, "@shape") else {
      throw LispError.invalidArgument("expand requires @shape attribute")
    }
    let targetShape = parseShape(shapeStr)
    switch val {
    case .tensor(let t): return .tensor(t.expand(targetShape))
    case .signalTensor(let st): return .signalTensor(st.expand(targetShape))
    default: throw LispError.typeError("expand: argument must be tensor or signalTensor")
    }
  }

  private func evalRepeat(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("repeat requires at least 1 argument")
    }
    let val = try evaluateAST(args[0])
    guard let repeatsStr = attrValue(attributes, "@repeats") else {
      throw LispError.invalidArgument("repeat requires @repeats attribute, e.g. @repeats [2,3]")
    }
    let repeats = parseIntList(repeatsStr)
    switch val {
    case .tensor(let t): return .tensor(t.repeat(repeats))
    case .signalTensor(let st): return .signalTensor(st.repeat(repeats))
    default: throw LispError.typeError("repeat: argument must be tensor or signalTensor")
    }
  }

  private func evalConv2d(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 2 else {
      throw LispError.invalidArgument("conv2d requires 2 arguments (input, kernel)")
    }
    let val = try evaluateAST(args[0])
    let kernel = try requireTensor(evaluateAST(args[1]))
    // Default is "valid" (asStrided window path, shrinks output). `@padding same`
    // emits the zero-padded fused graph op so output shape == input shape.
    let same = (attrValue(attributes, "@padding")?.lowercased() == "same")
    // DGenLazy `fatalError`s on non-2-D operands; reject them as a compile error.
    if let inShape = tensorShape(of: val) {
      guard inShape.count == 2, kernel.shape.count == 2 else {
        throw LispError.typeError(
          "conv2d: needs a 2-D input and a 2-D kernel, got input \(inShape) and kernel \(kernel.shape)")
      }
      if !same && (kernel.shape[0] > inShape[0] || kernel.shape[1] > inShape[1]) {
        throw LispError.typeError(
          "conv2d: kernel \(kernel.shape) is larger than input \(inShape) (valid padding); use @padding same")
      }
    }
    switch val {
    case .tensor(let t):
      return .tensor(same ? t.conv2dSame(kernel) : t.conv2d(kernel))
    case .signalTensor(let st):
      return .signalTensor(same ? st.conv2dSame(kernel) : st.conv2d(kernel))
    default: throw LispError.typeError("conv2d: first argument must be tensor or signalTensor")
    }
  }

  private func evalConv1d(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("conv1d requires 2 arguments (input, kernel)")
    }
    let val = try evaluateAST(args[0])
    let kernel = try requireTensor(evaluateAST(args[1]))
    // DGenLazy `fatalError`s on non-1-D operands; reject them as a compile error.
    if let inShape = tensorShape(of: val), inShape.count != 1 || kernel.shape.count != 1 {
      throw LispError.typeError(
        "conv1d: needs a 1-D input and a 1-D kernel, got input \(inShape) and kernel \(kernel.shape)")
    }
    switch val {
    case .tensor(let t): return .tensor(t.conv1d(kernel))
    case .signalTensor(let st): return .signalTensor(st.conv1d(kernel))
    default: throw LispError.typeError("conv1d: first argument must be tensor or signalTensor")
    }
  }

  private func evalWindows(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("windows requires 1 argument")
    }
    guard let shapeStr = attrValue(attributes, "@shape") else {
      throw LispError.invalidArgument("windows requires @shape [kH kW]")
    }
    let shape = parseShape(shapeStr)
    let val = try evaluateAST(args[0])
    // DGenLazy `fatalError`s unless input is >= 2-D and the window is 2-D.
    if let inShape = tensorShape(of: val), inShape.count < 2 || shape.count != 2 {
      throw LispError.typeError(
        "windows: needs an input of rank >= 2 and @shape [kH kW], got input \(inShape) and @shape \(shape)")
    }
    switch val {
    case .tensor(let t): return .tensor(t.windows(shape))
    case .signalTensor(let st): return .signalTensor(st.windows(shape))
    default: throw LispError.typeError("windows: argument must be tensor or signalTensor")
    }
  }

  /// `(windows1d X @size k [@stride s])`: strided sliding windows over the last axis,
  /// [..., n] → [..., (n − k)/s + 1, k] (a zero-copy im2col view, differentiable). Stride
  /// defaults to 1.
  private func evalWindows1D(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("windows1d requires 1 argument: (windows1d X @size k [@stride s])")
    }
    guard let k = attrValue(attributes, "@size").flatMap(Int.init), k > 0 else {
      throw LispError.invalidArgument("windows1d requires @size k (k > 0)")
    }
    let s = attrValue(attributes, "@stride").flatMap(Int.init) ?? 1
    guard s > 0 else { throw LispError.invalidArgument("windows1d: @stride must be > 0") }
    let val = try evaluateAST(args[0])
    guard let inShape = tensorShape(of: val), let n = inShape.last else {
      throw LispError.typeError("windows1d: argument must be tensor or signalTensor")
    }
    guard n >= k else {
      throw LispError.invalidArgument("windows1d: @size \(k) is larger than the last axis (\(n))")
    }
    switch val {
    case .tensor(let t): return .tensor(t.pool(kernel: [k], stride: [s]))
    case .signalTensor(let st): return .signalTensor(st.pool(kernel: [k], stride: [s]))
    default: throw LispError.typeError("windows1d: argument must be tensor or signalTensor")
    }
  }

  // MARK: - Reductions

  private func evalSum(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("sum requires 1 argument")
    }
    let val = try evaluateAST(args[0])
    if let axisStr = attrValue(attributes, "@axis"), let axis = Int(axisStr) {
      switch val {
      case .tensor(let t): return .tensor(t.sum(axis: axis))
      case .signalTensor(let st): return .signalTensor(st.sum(axis: axis))
      default: throw LispError.typeError("sum: argument must be tensor or signalTensor")
      }
    }
    switch val {
    case .tensor(let t): return .tensor(t.sum())
    case .signalTensor(let st): return .signal(st.sum())
    default: throw LispError.typeError("sum: argument must be tensor or signalTensor")
    }
  }

  private func evalMean(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("mean requires 1 argument")
    }
    let val = try evaluateAST(args[0])
    if let axisStr = attrValue(attributes, "@axis"), let axis = Int(axisStr) {
      switch val {
      case .tensor(let t): return .tensor(t.mean(axis: axis))
      case .signalTensor(let st): return .signalTensor(st.mean(axis: axis))
      default: throw LispError.typeError("mean: argument must be tensor or signalTensor")
      }
    }
    switch val {
    case .tensor(let t): return .tensor(t.mean())
    case .signalTensor(let st): return .signal(st.mean())
    default: throw LispError.typeError("mean: argument must be tensor or signalTensor")
    }
  }

  private func evalMaxAxis(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("max-axis requires 1 argument")
    }
    let val = try evaluateAST(args[0])
    let axis = Int(attrValue(attributes, "@axis") ?? "0") ?? 0
    if let shape = tensorShape(of: val) {
      try checkAxis("max-axis", axis: axis, shape: shape, allowsRank1: false)
    }
    let keep = parseBoolAttr(attributes, "@keepdims")
    func kept(_ shape: [Int]) -> [Int] {
      var s = shape
      let a = axis < 0 ? axis + s.count + 1 : axis
      s.insert(1, at: min(max(a, 0), s.count))
      return s
    }
    switch val {
    case .tensor(let t):
      let r = t.max(axis: axis)
      return .tensor(keep ? r.reshape(kept(r.shape)) : r)
    case .signalTensor(let st):
      let r = st.max(axis: axis)
      return .signalTensor(keep ? r.reshape(kept(r.shape)) : r)
    default: throw LispError.typeError("max-axis: argument must be tensor or signalTensor")
    }
  }

  private func evalSumAxis(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("sum-axis requires 1 argument")
    }
    let val = try evaluateAST(args[0])
    let axis = Int(attrValue(attributes, "@axis") ?? "0") ?? 0
    if let shape = tensorShape(of: val) {
      try checkAxis("sum-axis", axis: axis, shape: shape)
    }
    // `@keepdims true` keeps the reduced axis as size 1 ([B,K] -> [B,1]), so a row-batched
    // reduction still broadcasts against other [B,1] row values.
    let keep = parseBoolAttr(attributes, "@keepdims")
    func kept(_ shape: [Int]) -> [Int] {
      var s = shape
      let a = axis < 0 ? axis + s.count + 1 : axis
      s.insert(1, at: min(max(a, 0), s.count))
      return s
    }
    switch val {
    case .tensor(let t):
      let r = t.sum(axis: axis)
      return .tensor(keep ? r.reshape(kept(r.shape)) : r)
    case .signalTensor(let st):
      let r = st.sum(axis: axis)
      return .signalTensor(keep ? r.reshape(kept(r.shape)) : r)
    default: throw LispError.typeError("sum-axis: argument must be tensor or signalTensor")
    }
  }

  private func evalCumsum(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("cumsum requires 1 argument")
    }
    let val = try evaluateAST(args[0])
    // Default to the last axis (the natural frequency-bin axis for spectral use).
    let axis = Int(attrValue(attributes, "@axis") ?? "-1") ?? -1
    switch val {
    case .tensor(let t): return .tensor(t.cumsum(axis: axis))
    case .signalTensor(let st): return .signalTensor(st.cumsum(axis: axis))
    default: throw LispError.typeError("cumsum: argument must be tensor or signalTensor")
    }
  }

  private func evalMeanAxis(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("mean-axis requires 1 argument")
    }
    let val = try evaluateAST(args[0])
    let axis = Int(attrValue(attributes, "@axis") ?? "0") ?? 0
    if let shape = tensorShape(of: val) {
      try checkAxis("mean-axis", axis: axis, shape: shape, allowsRank1: false)
    }
    let keep = parseBoolAttr(attributes, "@keepdims")
    func kept(_ shape: [Int]) -> [Int] {
      var s = shape
      let a = axis < 0 ? axis + s.count + 1 : axis
      s.insert(1, at: min(max(a, 0), s.count))
      return s
    }
    switch val {
    case .tensor(let t):
      let r = t.mean(axis: axis)
      return .tensor(keep ? r.reshape(kept(r.shape)) : r)
    case .signalTensor(let st):
      let r = st.mean(axis: axis)
      return .signalTensor(keep ? r.reshape(kept(r.shape)) : r)
    default: throw LispError.typeError("mean-axis: argument must be tensor or signalTensor")
    }
  }

  private func evalSoftmax(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("softmax requires 1 argument")
    }
    let val = try evaluateAST(args[0])
    let axis = Int(attrValue(attributes, "@axis") ?? "-1") ?? -1
    if let shape = tensorShape(of: val) {
      try checkAxis("softmax", axis: axis, shape: shape, allowsRank1: false)
    }
    switch val {
    case .tensor(let t):
      return .tensor(t.softmax(axis: axis))
    case .signalTensor(let st):
      return .signalTensor(st.softmax(axis: axis))
    default:
      throw LispError.typeError("softmax: argument must be tensor or signalTensor")
    }
  }

  // MARK: - FFT

  private func evalFFT(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count >= 1 else {
      throw LispError.invalidArgument("fft requires at least 1 argument (input)")
    }
    let val = try evaluateAST(args[0])
    let backend = attrValue(attributes, "@backend")?.lowercased() ?? "tensor"
    switch val {
    case .tensor(let t):
      let n = try fftSize(args: args, attributes: attributes, defaultValue: t.shape.last!)
      let (re, im) = backend == "accelerated" ? acceleratedFFT(t, N: n) : tensorFFT(t, N: n)
      definitions["__fft_re"] = .tensor(re)
      definitions["__fft_im"] = .tensor(im)
      return .tuple([.tensor(re), .tensor(im)])
    case .signalTensor(let st):
      let n = try fftSize(args: args, attributes: attributes, defaultValue: st.shape.last!)
      let (re, im) = backend == "accelerated" ? acceleratedFFT(st, N: n) : signalTensorFFT(st, N: n)
      definitions["__fft_re"] = .signalTensor(re)
      definitions["__fft_im"] = .signalTensor(im)
      return .tuple([.signalTensor(re), .signalTensor(im)])
    default:
      throw LispError.typeError("fft: argument must be tensor or signalTensor")
    }
  }

  private func evalIFFT(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    guard args.count >= 2 else {
      throw LispError.invalidArgument("ifft requires at least 2 arguments (re, im)")
    }
    let reResult = try evaluateAST(args[0])
    let imResult = try evaluateAST(args[1])
    let backend = attrValue(attributes, "@backend")?.lowercased() ?? "tensor"
    switch (reResult, imResult) {
    case (.tensor(let re), .tensor(let im)):
      let n = try fftSize(
        args: Array(args.dropFirst()), attributes: attributes, defaultValue: re.shape.last!)
      return .tensor(
        backend == "accelerated" ? acceleratedIFFT(re, im, N: n) : tensorIFFT(re, im, N: n))
    case (.signalTensor(let re), .signalTensor(let im)):
      let n = try fftSize(
        args: Array(args.dropFirst()), attributes: attributes, defaultValue: re.shape.last!)
      return .signalTensor(
        backend == "accelerated" ? acceleratedIFFT(re, im, N: n) : signalTensorIFFT(re, im, N: n))
    default:
      throw LispError.typeError("ifft: both arguments must be same type (tensor or signalTensor)")
    }
  }

  private func fftSize(
    args: [ASTNode], attributes: [(name: String, value: String)], defaultValue: Int
  ) throws -> Int {
    if let attr = attrValue(attributes, "@N") ?? attrValue(attributes, "@n"), let n = Int(attr) {
      return n
    }
    if args.count >= 2 {
      return Int(try requireFloat(evaluateAST(args[1])))
    }
    return defaultValue
  }

  private func evalPolarFFT(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else { throw LispError.invalidArgument("polar-fft requires re and im") }
    switch (try evaluateAST(args[0]), try evaluateAST(args[1])) {
    case (.tensor(let re), .tensor(let im)):
      let out = polarFFT(re, im)
      return .tuple([.tensor(out.mag), .tensor(out.phase)])
    case (.signalTensor(let re), .signalTensor(let im)):
      let out = polarFFT(re, im)
      return .tuple([.signalTensor(out.mag), .signalTensor(out.phase)])
    default:
      throw LispError.typeError("polar-fft inputs must both be tensor or signalTensor")
    }
  }

  private func evalRectFFT(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("rect-fft requires mag and phase")
    }
    switch (try evaluateAST(args[0]), try evaluateAST(args[1])) {
    case (.tensor(let mag), .tensor(let phase)):
      let out = rectFFT(mag, phase)
      return .tuple([.tensor(out.re), .tensor(out.im)])
    case (.signalTensor(let mag), .signalTensor(let phase)):
      let out = rectFFT(mag, phase)
      return .tuple([.signalTensor(out.re), .signalTensor(out.im)])
    default:
      throw LispError.typeError("rect-fft inputs must both be tensor or signalTensor")
    }
  }

  private func evalComplexMul(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 4 else {
      throw LispError.invalidArgument("complex-mul requires ar ai br bi")
    }
    let values = try args.map { try evaluateAST($0) }
    switch (values[0], values[1], values[2], values[3]) {
    case (.tensor(let ar), .tensor(let ai), .tensor(let br), .tensor(let bi)):
      let out = complexMul(ar, ai, br, bi)
      return .tuple([.tensor(out.re), .tensor(out.im)])
    case (.signalTensor(let ar), .signalTensor(let ai), .tensor(let br), .tensor(let bi)):
      let out = complexMul(ar, ai, br, bi)
      return .tuple([.signalTensor(out.re), .signalTensor(out.im)])
    case (
      .signalTensor(let ar), .signalTensor(let ai), .signalTensor(let br), .signalTensor(let bi)
    ):
      let out = complexMul(ar, ai, br, bi)
      return .tuple([.signalTensor(out.re), .signalTensor(out.im)])
    default:
      throw LispError.typeError(
        "complex-mul inputs must be all tensor, signalTensor/signalTensor/tensor/tensor, or all signalTensor"
      )
    }
  }

  private func evalComplexConj(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else { throw LispError.invalidArgument("complex-conj requires re im") }
    switch (try evaluateAST(args[0]), try evaluateAST(args[1])) {
    case (.tensor(let re), .tensor(let im)):
      let out = complexConj(re, im)
      return .tuple([.tensor(out.re), .tensor(out.im)])
    case (.signalTensor(let re), .signalTensor(let im)):
      let out = complexConj(re, im)
      return .tuple([.signalTensor(out.re), .signalTensor(out.im)])
    default:
      throw LispError.typeError("complex-conj inputs must both be tensor or signalTensor")
    }
  }

  private func evalHann(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    let n: Int
    if let attr = attrValue(attributes, "@N") ?? attrValue(attributes, "@n") {
      n = Int(attr) ?? 1024
    } else if args.count == 1 {
      n = Int(try requireFloat(evaluateAST(args[0])))
    } else {
      throw LispError.invalidArgument("hann requires N")
    }
    guard n > 0 else {  // DGenLazy.hann preconditions on this
      throw LispError.invalidArgument("hann: N must be positive, got \(n)")
    }
    return .tensor(DGenLazy.hann(n))
  }

  private func evalWindow(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws
    -> EvalResult
  {
    let type = (attrValue(attributes, "@type") ?? "hann").lowercased()
    guard type == "hann" else {
      throw LispError.invalidArgument("window currently only supports @type hann")
    }
    return try evalHann(args, attributes: attributes)
  }

  private func evalSpectrumDelay(_ args: [ASTNode], attributes: [(name: String, value: String)])
    throws -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("spectrum-delay requires spectrum input")
    }
    guard case .signalTensor(let st) = try evaluateAST(args[0]) else {
      throw LispError.typeError("spectrum-delay input must be signalTensor")
    }
    let n =
      Int(attrValue(attributes, "@N") ?? attrValue(attributes, "@n") ?? "\(st.shape.last!)") ?? st
      .shape.last!
    let hops = Int(attrValue(attributes, "@hops") ?? "1") ?? 1
    let hop = Int(attrValue(attributes, "@hop") ?? attrValue(attributes, "@hopSize") ?? "1") ?? 1
    return .signalTensor(st.spectrumDelay(N: n, hops: hops, hop: hop))
  }

  private func evalSpectrumDelayMod(_ args: [ASTNode], attributes: [(name: String, value: String)])
    throws -> EvalResult
  {
    guard args.count == 2 else {
      throw LispError.invalidArgument("spectrum-delay-mod requires spectrum and delay")
    }
    guard case .signalTensor(let st) = try evaluateAST(args[0]) else {
      throw LispError.typeError("spectrum-delay-mod input must be signalTensor")
    }
    let delay = try requireSignal(coerceToSignal(evaluateAST(args[1])))
    let n =
      Int(attrValue(attributes, "@N") ?? attrValue(attributes, "@n") ?? "\(st.shape.last!)") ?? st
      .shape.last!
    let maxHops =
      Int(attrValue(attributes, "@max-hops") ?? attrValue(attributes, "@maxHops") ?? "1") ?? 1
    let hop = Int(attrValue(attributes, "@hop") ?? attrValue(attributes, "@hopSize") ?? "1") ?? 1
    return .signalTensor(st.spectrumDelayMod(delay: delay, N: n, maxHops: maxHops, hop: hop))
  }

  private func evalPhaseVocoder(_ args: [ASTNode], attributes: [(name: String, value: String)])
    throws -> EvalResult
  {
    guard args.count == 3 else {
      throw LispError.invalidArgument("phase-vocoder requires re im ratio")
    }
    guard case .signalTensor(let re) = try evaluateAST(args[0]),
      case .signalTensor(let im) = try evaluateAST(args[1])
    else {
      throw LispError.typeError("phase-vocoder re/im must be signalTensor")
    }
    let ratio = try requireSignal(coerceToSignal(evaluateAST(args[2])))
    let n =
      Int(attrValue(attributes, "@N") ?? attrValue(attributes, "@n") ?? "\(re.shape.last!)") ?? re
      .shape.last!
    let hop = Int(attrValue(attributes, "@hop") ?? attrValue(attributes, "@hopSize") ?? "1") ?? 1
    let out = DGenLazy.phaseVocoder(re, im, ratio: ratio, N: n, hop: hop)
    return .tuple([.signalTensor(out.re), .signalTensor(out.im)])
  }

  private func evalPartitionIR(_ args: [ASTNode], attributes: [(name: String, value: String)])
    throws -> EvalResult
  {
    guard args.count == 1 else {
      throw LispError.invalidArgument("partition-ir requires an IR tensor")
    }
    let ir = try requireTensor(evaluateAST(args[0]))
    let n = Int(attrValue(attributes, "@N") ?? attrValue(attributes, "@n") ?? "1024") ?? 1024
    let hop =
      Int(attrValue(attributes, "@hop") ?? attrValue(attributes, "@hopSize") ?? "\(n / 2)") ?? n / 2
    let out = DGenLazy.partitionIR(ir, N: n, hop: hop)
    return .tuple([.tensor(out.re), .tensor(out.im)])
  }

  private func evalPartitionedSpectralMAC(
    _ args: [ASTNode], attributes: [(name: String, value: String)]
  ) throws -> EvalResult {
    guard args.count == 4 else {
      throw LispError.invalidArgument("partitioned-spectral-mac requires xre xim irre irim")
    }
    guard case .signalTensor(let xre) = try evaluateAST(args[0]),
      case .signalTensor(let xim) = try evaluateAST(args[1])
    else {
      throw LispError.typeError("partitioned-spectral-mac live inputs must be signalTensor")
    }
    let irre = try requireTensor(evaluateAST(args[2]))
    let irim = try requireTensor(evaluateAST(args[3]))
    let n =
      Int(attrValue(attributes, "@N") ?? attrValue(attributes, "@n") ?? "\(xre.shape.last!)") ?? xre
      .shape.last!
    let out = DGenLazy.partitionedSpectralMAC(xre, xim, irre, irim, N: n)
    return .tuple([.signalTensor(out.re), .signalTensor(out.im)])
  }

  private func evalPartitionedConvolve(
    _ args: [ASTNode], attributes: [(name: String, value: String)]
  ) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("partitioned-convolve requires input and ir")
    }
    let input = try requireSignal(evaluateAST(args[0]))
    let ir = try requireTensor(evaluateAST(args[1]))
    let n = Int(attrValue(attributes, "@N") ?? attrValue(attributes, "@n") ?? "1024") ?? 1024
    let hop =
      Int(attrValue(attributes, "@hop") ?? attrValue(attributes, "@hopSize") ?? "\(n / 2)") ?? n / 2
    let gain = Float(attrValue(attributes, "@gain") ?? "1") ?? 1
    return .signal(DGenLazy.partitionedConvolve(input, ir, N: n, hop: hop, gain: gain))
  }

  // MARK: - Overlap-add

  private func evalOverlapAdd(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("overlap-add requires 2 arguments (signalTensor, hop)")
    }
    let val = try evaluateAST(args[0])
    let hop = Int(try requireFloat(evaluateAST(args[1])))
    switch val {
    case .signalTensor(let st):
      return .signal(st.overlapAdd(hop: hop))
    default:
      throw LispError.typeError("overlap-add: first argument must be signalTensor")
    }
  }

  // MARK: - Utility functions

  private func evalScale(_ args: [ASTNode]) throws -> EvalResult {
    // (scale sig inMin inMax outMin outMax)
    guard args.count == 5 else {
      throw LispError.invalidArgument("scale requires 5 arguments (sig inMin inMax outMin outMax)")
    }
    // Built from the domain-generic binary ops, so it works for signals,
    // tensors, and frame-varying tensors alike.
    let x = try promoteToValue(evaluateAST(args[0]))
    let inMin = try promoteToValue(evaluateAST(args[1]))
    let inMax = try promoteToValue(evaluateAST(args[2]))
    let outMin = try promoteToValue(evaluateAST(args[3]))
    let outMax = try promoteToValue(evaluateAST(args[4]))

    // scale(x, a, b, c, d) = c + (x - a) / (b - a) * (d - c)
    let normalized = try applyBinaryOp(
      try applyBinaryOp(x, inMin, op: "-"),
      try applyBinaryOp(inMax, inMin, op: "-"),
      op: "/")
    let spanned = try applyBinaryOp(
      normalized, try applyBinaryOp(outMax, outMin, op: "-"), op: "*")
    return try applyBinaryOp(outMin, spanned, op: "+")
  }

  private func evalTriangle(_ args: [ASTNode]) throws -> EvalResult {
    // (triangle phase) or (triangle phase duty) - convert phasor (0..1) to triangle wave (0..1..0)
    guard args.count >= 1 else {
      throw LispError.invalidArgument("triangle requires at least 1 argument (phase)")
    }
    let phaseResult = try promoteToValue(evaluateAST(args[0]))
    let dutyResult: EvalResult? = args.count >= 2 ? try promoteToValue(evaluateAST(args[1])) : nil

    switch phaseResult {
    case .signal, .float:
      let phase = try requireSignal(phaseResult)
      let duty: Signal? = try dutyResult.map { try requireSignal($0) }
      return .signal(phase.triangle(duty: duty))
    case .tensor(let t):
      // A constant phase tensor still yields a constant triangle, but the
      // composite is built with the frame-varying ops, so keep the result in
      // the signalTensor domain (same math either way).
      return try triangleOverSignalTensor(SignalTensor.lift(t), duty: dutyResult)
    case .signalTensor(let st):
      return try triangleOverSignalTensor(st, duty: dutyResult)
    default:
      throw LispError.typeError(
        "triangle: phase must be a signal, float, tensor, or signalTensor, "
          + "got \(describeKind(phaseResult))")
    }
  }

  private func triangleOverSignalTensor(
    _ phase: SignalTensor, duty: EvalResult?
  ) throws -> EvalResult {
    guard let duty else { return .signalTensor(phase.triangle()) }
    switch duty {
    case .signal(let s): return .signalTensor(phase.triangle(duty: s))
    case .float(let f): return .signalTensor(phase.triangle(duty: Signal.constant(f)))
    case .tensor(let t): return .signalTensor(phase.triangle(duty: SignalTensor.lift(t)))
    case .signalTensor(let st): return .signalTensor(phase.triangle(duty: st))
    default:
      throw LispError.typeError("triangle: duty must be numeric, got \(describeKind(duty))")
    }
  }

  private func evalWrap(_ args: [ASTNode]) throws -> EvalResult {
    // (wrap sig min max) - wrap value to range
    guard args.count >= 1 else {
      throw LispError.invalidArgument("wrap requires at least 1 argument")
    }
    let first = try evaluateAST(args[0])
    let minVal: Signal =
      args.count >= 2 ? try requireSignal(evaluateAST(args[1])) : Signal.constant(0)
    let maxVal: Signal =
      args.count >= 3 ? try requireSignal(evaluateAST(args[2])) : Signal.constant(1)
    let range = maxVal - minVal

    // Per-frame wrap for a SignalTensor index/value: mod(x - min, range) + min,
    // forced positive (mod is truncated) by adding one extra range before mod.
    if case .signalTensor(let st) = first {
      let shifted = st - minVal + range
      let wrapped = DGenLazy.mod(shifted, range)
      return .signalTensor(wrapped + minVal)
    }

    let sig = try requireSignal(first)
    // wrap: mod(sig - min, range) + min
    let shifted = sig - minVal
    let wrapped = DGenLazy.mod(shifted, range)
    return .signal(wrapped + minVal)
  }

  private func evalClip(_ args: [ASTNode]) throws -> EvalResult {
    // (clip sig min max)
    guard args.count == 3 else {
      throw LispError.invalidArgument("clip requires 3 arguments (sig, min, max)")
    }
    let value = try promoteToValue(evaluateAST(args[0]))
    let minResult = try promoteToValue(evaluateAST(args[1]))
    let maxResult = try promoteToValue(evaluateAST(args[2]))

    // clip(x, lo, hi) = max(min(x, hi), lo) — expressed through the
    // domain-generic ops so tensor / signalTensor inputs work too.
    let clamped = try applyBinaryOp(
      try applyBinaryOp(value, maxResult, op: "min"), minResult, op: "max")
    return clamped
  }

  private func evalGswitch(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count == 3 else {
      throw LispError.invalidArgument("gswitch requires 3 arguments (cond, a, b)")
    }
    let cond = try promoteToValue(evaluateAST(args[0]))
    let a = try promoteToValue(evaluateAST(args[1]))
    let b = try promoteToValue(evaluateAST(args[2]))

    guard let dc = numericDomain(of: cond), let da = numericDomain(of: a),
      let db = numericDomain(of: b)
    else {
      throw LispError.typeError("gswitch: every operand must be numeric")
    }
    switch joinDomains(joinDomains(dc, da), db) {
    case .float:
      return try requireFloat(cond) > 0 ? a : b
    case .signal:
      return .signal(
        DGenLazy.gswitch(
          try asSignal(cond, op: "gswitch"),
          try asSignal(a, op: "gswitch"),
          try asSignal(b, op: "gswitch")))
    case .tensor:
      return .tensor(
        DGenLazy.gswitch(
          try asTensor(cond, op: "gswitch"),
          try asTensor(a, op: "gswitch"),
          try asTensor(b, op: "gswitch")))
    case .signalTensor:
      let shape = broadcastShapeOf([cond, a, b])
      return .signalTensor(
        DGenLazy.gswitch(
          try asSignalTensor(cond, shape: shape, op: "gswitch"),
          try asSignalTensor(a, shape: shape, op: "gswitch"),
          try asSignalTensor(b, shape: shape, op: "gswitch")))
    }
  }

  private func evalSelector(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count >= 2 else {
      throw LispError.invalidArgument("selector requires at least 2 arguments (mode, options...)")
    }

    let mode = try promoteToValue(evaluateAST(args[0]))
    let options = try args.dropFirst().map { try promoteToValue(evaluateAST($0)) }
    let values = [mode] + options
    let domains = values.compactMap { numericDomain(of: $0) }
    guard domains.count == values.count else {
      throw LispError.typeError("selector: every operand must be numeric")
    }
    let domain = domains.dropFirst().reduce(domains[0], joinDomains)
    if domain == .signalTensor {
      let shape = broadcastShapeOf(values)
      return .signalTensor(
        DGenLazy.selector(
          try asSignalTensor(mode, shape: shape, op: "selector"),
          try options.map { try asSignalTensor($0, shape: shape, op: "selector") }))
    }
    let scalarMode = try requireSignal(coerceToSignal(mode))
    let scalarOptions = try options.map { try requireSignal(coerceToSignal($0)) }
    return .signal(DGenLazy.selector(scalarMode, scalarOptions))
  }

  private func evalModulatedParam(
    _ args: [ASTNode],
    attributes: [(name: String, value: String)]
  ) throws -> EvalResult {
    guard args.count >= 2, args.count % 2 == 0 else {
      throw LispError.invalidArgument(
        "__modulated-param requires base, active, and modulator/depth pairs")
    }
    guard let modeRaw = attrValue(attributes, "@mode"),
          let mode = ModulatedParamMode(rawValue: modeRaw.lowercased()),
          let minValue = Float(attrValue(attributes, "@min") ?? ""),
          let maxValue = Float(attrValue(attributes, "@max") ?? "")
    else {
      throw LispError.invalidArgument(
        "__modulated-param requires @mode, @min, and @max attributes")
    }

    let base = try requireSignal(coerceToSignal(evaluateAST(args[0])))
    let active = try requireSignal(coerceToSignal(evaluateAST(args[1])))
    var lanes: [(modulator: Signal, depth: Signal)] = []
    var index = 2
    while index < args.count {
      let modulator = try requireSignal(coerceToSignal(evaluateAST(args[index])))
      let depth = try requireSignal(coerceToSignal(evaluateAST(args[index + 1])))
      lanes.append((modulator, depth))
      index += 2
    }

    return .signal(DGenLazy.modulatedParam(
      base,
      active: active,
      lanes: lanes,
      mode: mode,
      min: minValue,
      max: maxValue))
  }

  private func evalBuffer(_ args: [ASTNode]) throws -> EvalResult {
    guard args.count >= 2 else {
      throw LispError.invalidArgument("buffer requires 2 arguments (signal, size)")
    }
    let source = try evaluateAST(args[0])
    let size = Int(try requireFloat(evaluateAST(args[1])))
    let hop: Int? = args.count >= 3 ? Int(try requireFloat(evaluateAST(args[2]))) : nil
    // Per-lane signals (train-effect lanes): one window per lane, [B, size].
    if case .signalTensor(let lanes) = source, lanes.shape.count == 1 {
      guard hop == nil else { throw LispError.invalidArgument("per-lane buffer does not support a hop") }
      return .signalTensor(lanes.buffer(size: size))
    }
    let sig = try requireSignal(source)
    return .signalTensor(sig.buffer(size: size, hop: hop))
  }

  // MARK: - Type helpers

  /// Promote float to signal/tensor-ready value, keeping typed results as-is
  func promoteToValue(_ result: EvalResult) -> EvalResult {
    return result
  }

  /// Coerce any EvalResult to a Signal
  func coerceToSignal(_ result: EvalResult) throws -> EvalResult {
    switch result {
    case .signal: return result
    case .float(let f): return .signal(Signal.constant(f))
    case .tensor, .signalTensor, .tuple, .none:
      throw LispError.typeError("Expected signal, got other type")
    }
  }

  func requireSignal(_ result: EvalResult) throws -> Signal {
    switch result {
    case .signal(let s): return s
    case .float(let f): return Signal.constant(f)
    default: throw LispError.typeError("Expected signal, got other type")
    }
  }

  private func requireTensor(_ result: EvalResult) throws -> Tensor {
    switch result {
    case .tensor(let t): return t
    default: throw LispError.typeError("Expected tensor, got other type")
    }
  }

  func requireFloat(_ result: EvalResult) throws -> Float {
    switch result {
    case .float(let f): return f
    case .signal(let s):
      if let d = s.data { return d }
      throw LispError.typeError("Expected constant float, got dynamic signal")
    default: throw LispError.typeError("Expected float, got other type")
    }
  }

  private func requireSignalOrFloat(_ result: EvalResult) throws -> Signal {
    switch result {
    case .signal(let s): return s
    case .float(let f): return Signal.constant(f)
    default: throw LispError.typeError("Expected signal or float")
    }
  }

  private func asSignalOrNil(_ result: EvalResult) throws -> Signal? {
    switch result {
    case .signal(let s): return s
    case .float(let f): return Signal.constant(f)
    case .none: return nil
    default: throw LispError.typeError("Expected signal, float, or none")
    }
  }

  // MARK: - Attribute helpers

  func attrValue(_ attrs: [(name: String, value: String)], _ key: String) -> String? {
    attrs.first(where: { $0.name == key })?.value
  }

  private func parseOptionalPositiveIntAttribute(
    _ attrs: [(name: String, value: String)],
    _ key: String
  ) throws -> Int? {
    guard let rawValue = attrValue(attrs, key) else { return nil }
    guard let value = Int(rawValue), value > 0 else {
      throw LispError.invalidArgument("\(key) requires a positive integer")
    }
    return value
  }

  func parseBoolAttr(_ attrs: [(name: String, value: String)], _ key: String) -> Bool {
    guard let value = attrValue(attrs, key)?.lowercased() else { return false }
    return value == "true" || value == "1"
  }

  func parseBoolString(_ value: String, defaultValue: Bool) -> Bool {
    switch value.lowercased() {
    case "true", "1", "yes", "on": return true
    case "false", "0", "no", "off": return false
    default: return defaultValue
    }
  }

  func unquote(_ value: String) -> String {
    if value.count >= 2, value.first == "\"", value.last == "\"" {
      return String(value.dropFirst().dropLast())
    }
    return value
  }

  func parseShape(_ str: String) -> [Int] {
    // Parse "[2,3]", "[2 3]", "2,3", or "2 3"
    let cleaned = str.trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
    return
      cleaned
      .split(whereSeparator: { $0 == "," || $0.isWhitespace })
      .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
  }

  private func parseIntList(_ str: String) -> [Int] {
    let cleaned = str.trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
    return
      cleaned
      .split(whereSeparator: { $0 == "," || $0.isWhitespace })
      .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
  }

  func parseFloatList(_ str: String) -> [Float] {
    let cleaned = str.trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
    return
      cleaned
      .split(whereSeparator: { $0 == "," || $0.isWhitespace })
      .compactMap { Float($0.trimmingCharacters(in: .whitespaces)) }
  }

  private func parseShapeArgs(_ args: [ASTNode]) throws -> [Int] {
    if args.count == 1, case .atom(let str) = args[0], str.hasPrefix("[") {
      return parseShape(str)
    }
    return try args.map { Int(try requireFloat(evaluateAST($0))) }
  }

  func parseShapeFromArgsOrAttributes(
    _ args: [ASTNode],
    attributes: [(name: String, value: String)],
    op: String
  ) throws -> [Int] {
    let shape: [Int]
    if let shapeStr = attrValue(attributes, "@shape") {
      shape = parseShape(shapeStr)
    } else {
      guard !args.isEmpty else {
        throw LispError.invalidArgument("\(op) requires @shape [d1,d2,...] or shape arguments")
      }
      shape = try parseShapeArgs(args)
    }
    guard !shape.isEmpty, shape.allSatisfy({ $0 > 0 }) else {
      throw LispError.invalidArgument("\(op) shape must contain positive dimensions")
    }
    return shape
  }

  func makeTensor(shape: [Int], data: [Float], mutable: Bool) -> Tensor {
    if mutable {
      return Tensor.param(shape, data: data)
    }
    if shape.count == 1 {
      return Tensor(data)
    }
    if shape.count == 2 {
      let rows = shape[0]
      let cols = shape[1]
      let nested = (0..<rows).map { row in
        Array(data[(row * cols)..<((row + 1) * cols)])
      }
      return Tensor(nested)
    }
    return Tensor.param(shape, data: data)
  }

  func loadTensorData(file: String, expectedShape: [Int]) throws -> [Float] {
    let url = URL(fileURLWithPath: file, relativeTo: sourceDirectory).standardizedFileURL
    let rawData: Data
    do {
      rawData = try Data(contentsOf: url)
    } catch {
      throw LispError.invalidArgument(
        "failed to read tensor file '\(file)' relative to \(sourceDirectory.path): \(error)")
    }

    let json: Any
    do {
      json = try JSONSerialization.jsonObject(with: rawData)
    } catch {
      throw LispError.invalidArgument("failed to parse tensor file '\(file)' as JSON: \(error)")
    }

    let loaded: (shape: [Int]?, data: [Float])
    if let object = json as? [String: Any] {
      let shape = (object["shape"] as? [Any])?.compactMap { item -> Int? in
        if let int = item as? Int { return int }
        if let number = item as? NSNumber { return number.intValue }
        return nil
      }
      guard let dataValue = object["data"] else {
        throw LispError.invalidArgument("tensor file '\(file)' object must contain a data array")
      }
      loaded = (shape, try flattenJsonFloats(dataValue, file: file))
    } else {
      loaded = (nil, try flattenJsonFloats(json, file: file))
    }

    if let fileShape = loaded.shape, fileShape != expectedShape {
      throw LispError.invalidArgument(
        "tensor file '\(file)' shape \(fileShape) does not match expected shape \(expectedShape)")
    }

    let expectedCount = expectedShape.reduce(1, *)
    guard loaded.data.count == expectedCount else {
      throw LispError.invalidArgument(
        "tensor file '\(file)' has \(loaded.data.count) values, expected \(expectedCount) for shape \(expectedShape)"
      )
    }
    return loaded.data
  }

  private func wavChannelCount(url: URL) throws -> Int {
    let data = try Data(contentsOf: url)
    guard data.count >= 44 else {
      throw LispError.invalidArgument("audio file '\(url.path)' is too small to be a WAV")
    }
    var offset = 12
    while offset + 8 <= data.count {
      let chunkId = String(data: data[offset..<offset + 4], encoding: .ascii) ?? ""
      let chunkSize = Int(readUInt32LE(data, at: offset + 4))
      let chunkStart = offset + 8
      if chunkId == "fmt " {
        guard chunkSize >= 4 else {
          throw LispError.invalidArgument("audio file '\(url.path)' has an invalid fmt chunk")
        }
        return Int(readUInt16LE(data, at: chunkStart + 2))
      }
      offset = chunkStart + chunkSize + (chunkSize % 2 == 0 ? 0 : 1)
    }
    throw LispError.invalidArgument("audio file '\(url.path)' has no fmt chunk")
  }

  private func readUInt16LE(_ data: Data, at offset: Int) -> UInt16 {
    data.withUnsafeBytes { raw in
      raw.load(fromByteOffset: offset, as: UInt16.self).littleEndian
    }
  }

  private func readUInt32LE(_ data: Data, at offset: Int) -> UInt32 {
    data.withUnsafeBytes { raw in
      raw.load(fromByteOffset: offset, as: UInt32.self).littleEndian
    }
  }

  private func flattenJsonFloats(_ value: Any, file: String) throws -> [Float] {
    if let array = value as? [Any] {
      return try array.flatMap { try flattenJsonFloats($0, file: file) }
    }
    if let number = value as? NSNumber {
      return [number.floatValue]
    }
    throw LispError.invalidArgument("tensor file '\(file)' contains a non-numeric value")
  }

  /// Parse "[0:2,1:3]" into [(Int,Int)?] ranges for shrink
  private func parseRanges(_ str: String) -> [(Int, Int)?] {
    let cleaned = str.trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
    return cleaned.split(separator: ",").map { part in
      let trimmed = part.trimmingCharacters(in: .whitespaces)
      if trimmed == ":" || trimmed == "nil" { return nil }
      let parts = trimmed.split(separator: ":")
      guard parts.count == 2,
        let start = Int(parts[0].trimmingCharacters(in: .whitespaces)),
        let end = Int(parts[1].trimmingCharacters(in: .whitespaces))
      else {
        return nil
      }
      return (start, end)
    }
  }

  /// Parse "[1:1,0:0]" into [(Int,Int)] padding pairs
  private func parsePadding(_ str: String) -> [(Int, Int)] {
    let cleaned = str.trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
    return
      cleaned
      .replacingOccurrences(of: ",", with: " ")
      .split(whereSeparator: { $0.isWhitespace })
      .compactMap { part in
        let parts = part.split(separator: ":")
        guard parts.count == 2,
          let before = Int(parts[0].trimmingCharacters(in: .whitespaces)),
          let after = Int(parts[1].trimmingCharacters(in: .whitespaces))
        else {
          return nil
        }
        return (before, after)
      }
  }
}
