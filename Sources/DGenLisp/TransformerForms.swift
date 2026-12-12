import DGen
import DGenLazy
import Foundation

// MARK: - Transformer & KV-Cache Lisp forms
//
// Exposes first-class Transformer building blocks to DGenLisp:
// - `(rms-norm x weight [@eps 1e-5])`
// - `(rope x pos [@base 10000] [@scale 1.0])`
// - `(kv-cache-update cache new-row step write-en reset [@sinks 0])`
// - `(sdpa q k v [@bias B] [@temp T] [@scale S] [@return-weights false])`

extension LispEvaluator {
  func evalRMSNorm(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("rms-norm requires 2 arguments: (rms-norm x weight [@eps 1e-5])")
    }
    let xVal = try evaluateAST(args[0])
    let wVal = try evaluateAST(args[1])
    guard case .tensor(let weight) = wVal else {
      throw LispError.typeError("rms-norm: weight must be a tensor")
    }
    let eps = attrValue(attributes, "@eps").flatMap { Float($0) } ?? 1e-5

    switch xVal {
    case .tensor(let t):
      return .tensor(try DGenLazy.rmsNorm(t, weight: weight, eps: eps))
    case .signalTensor(let st):
      return .signalTensor(try DGenLazy.rmsNorm(st, weight: weight, eps: eps))
    default:
      throw LispError.typeError("rms-norm: x must be a tensor or signalTensor")
    }
  }

  func evalRoPE(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("rope requires 2 arguments: (rope x pos [@base 10000] [@scale 1.0])")
    }
    let xVal = try evaluateAST(args[0])
    let posVal = try evaluateAST(args[1])
    let base = attrValue(attributes, "@base").flatMap { Float($0) } ?? 10000.0
    let scale = attrValue(attributes, "@scale").flatMap { Float($0) } ?? 1.0

    switch (xVal, posVal) {
    case (.tensor(let t), .float(let p)):
      return .tensor(try DGenLazy.rope(t, pos: p, base: base, scale: scale))
    case (.tensor(let t), .signal(let p)):
      return .signalTensor(try DGenLazy.rope(SignalTensor.lift(t), pos: p, base: base, scale: scale))
    case (.signalTensor(let st), .float(let p)):
      return .signalTensor(try DGenLazy.rope(st, pos: Signal.constant(p), base: base, scale: scale))
    case (.signalTensor(let st), .signal(let p)):
      return .signalTensor(try DGenLazy.rope(st, pos: p, base: base, scale: scale))
    default:
      throw LispError.typeError("rope: x must be tensor/signalTensor and pos must be float/signal")
    }
  }

  func evalKVCacheUpdate(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws -> EvalResult {
    guard args.count == 5 else {
      throw LispError.invalidArgument(
        "kv-cache-update requires 5 arguments: (kv-cache-update cache new-row step write-en reset [@sinks 0])")
    }
    let cacheVal = try evaluateAST(args[0])
    let rowVal = try evaluateAST(args[1])
    let step = try requireSignal(coerceToSignal(evaluateAST(args[2])))
    let writeEnable = try requireSignal(coerceToSignal(evaluateAST(args[3])))
    let reset = try requireSignal(coerceToSignal(evaluateAST(args[4])))
    let sinks = attrValue(attributes, "@sinks").flatMap { Int($0) } ?? 0

    let cache: SignalTensor
    switch cacheVal {
    case .signalTensor(let st): cache = st
    case .tensor(let t): cache = SignalTensor.lift(t)
    default:
      throw LispError.typeError("kv-cache-update: cache must be a signalTensor or tensor")
    }

    let newRow: SignalTensor
    switch rowVal {
    case .signalTensor(let st): newRow = st
    case .tensor(let t): newRow = SignalTensor.lift(t)
    default:
      throw LispError.typeError("kv-cache-update: new-row must be a signalTensor or tensor")
    }

    return .signalTensor(
      try DGenLazy.kvCacheUpdate(
        cache: cache,
        newRow: newRow,
        step: step,
        writeEnable: writeEnable,
        reset: reset,
        sinks: sinks))
  }

  func evalSDPA(_ rawArgs: [ASTNode]) throws -> EvalResult {
    func toSignalTensor(_ v: EvalResult, name: String) throws -> SignalTensor {
      switch v {
      case .signalTensor(let st): return st
      case .tensor(let t): return SignalTensor.lift(t)
      default: throw LispError.typeError("sdpa: \(name) must be a tensor or signalTensor")
      }
    }

    var positional: [ASTNode] = []
    var biasNode: ASTNode? = nil
    var tempNode: ASTNode? = nil
    var scaleVal: Float? = nil
    var returnWeights = false

    var i = 0
    while i < rawArgs.count {
      if case .atom(let attr) = rawArgs[i], attr.hasPrefix("@") {
        let key = attr.lowercased()
        guard i + 1 < rawArgs.count else {
          throw LispError.invalidArgument("sdpa: attribute \(attr) requires a value")
        }
        let valNode = rawArgs[i + 1]
        switch key {
        case "@bias":
          biasNode = valNode
        case "@temp", "@temperature":
          tempNode = valNode
        case "@scale":
          scaleVal = try requireFloat(evaluateAST(valNode))
        case "@return-weights":
          if case .atom(let s) = valNode {
            returnWeights = (s.lowercased() == "true" || s == "1")
          } else {
            returnWeights = (try requireFloat(evaluateAST(valNode))) != 0
          }
        default:
          throw LispError.invalidArgument("sdpa: unknown attribute \(attr)")
        }
        i += 2
        continue
      }
      positional.append(rawArgs[i])
      i += 1
    }

    guard positional.count == 3 else {
      throw LispError.invalidArgument(
        "sdpa requires 3 positional arguments: (sdpa q k v [@bias B] [@temp T] [@scale S] [@return-weights false])")
    }

    let q = try toSignalTensor(evaluateAST(positional[0]), name: "q")
    let k = try toSignalTensor(evaluateAST(positional[1]), name: "k")
    let v = try toSignalTensor(evaluateAST(positional[2]), name: "v")

    var bias: SignalTensor? = nil
    if let biasNode {
      bias = try toSignalTensor(evaluateAST(biasNode), name: "@bias")
    }

    var temp: Signal? = nil
    if let tempNode {
      temp = try requireSignal(coerceToSignal(evaluateAST(tempNode)))
    }

    let res = try DGenLazy.sdpa(q: q, k: k, v: v, bias: bias, temperature: temp, scale: scaleVal)
    if returnWeights {
      return .tuple([.signalTensor(res.output), .signalTensor(res.weights)])
    }
    return .signalTensor(res.output)
  }
}
