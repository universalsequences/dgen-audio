import DGen
import DGenLazy
import Foundation

/// `(fir x N @name "ir" [@lr SCALE])`: an N-tap FIR whose taps are a learnable tensor
/// `<name>.taps` stored in `<name>.taps.json` (or `@file PREFIX`) in WINDOW
/// order: oldest sample first, so the newest-sample tap is last (the impulse
/// response reversed). Under a trainer the taps are a parameter leaf
/// (initialized from the file, else an identity impulse, i.e. pass-through);
/// compiling loads them as constant data. Per-lane input gives per-lane
/// output; a plain signal gives a signal.
extension LispEvaluator {
  func evalFIR(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws -> EvalResult {
    guard args.count == 2 else { throw LispError.invalidArgument("fir takes (fir signal TAPS @name NAME)") }
    let x = try evaluateAST(args[0])
    let taps = Int(try requireFloat(evaluateAST(args[1])))
    guard taps >= 1 && taps <= 65536 else { throw LispError.invalidArgument("fir taps must be 1...65536") }
    let name = attrValue(attributes, "@name").map(unquote) ?? "fir"
    let file = (attrValue(attributes, "@file").map(unquote) ?? name) + ".taps.json"
    let lrScale = try learningRateScale(attributes, form: "fir")
    let weights = try learnableWeight(
      "\(name).taps", file: file, shape: [1, taps], form: "fir", lrScale: lrScale
    ) {
      var identity = [Float](repeating: 0, count: taps)
      identity[taps - 1] = 1
      return identity
    }
    switch x {
    case .signalTensor(let lanes) where lanes.shape.count == 1:
      let window = lanes.buffer(size: taps)
      return .signalTensor((window * SignalTensor.lift(weights.expand([lanes.shape[0], taps]))).sum(axis: 1))
    case .signal(let s):
      return .signal((s.buffer(size: taps) * weights).sum())
    case .float(let f):
      // A constant input's window is constant: the output is f * sum(taps).
      return .signal((Signal.constant(f) * weights).sum())
    default:
      throw LispError.typeError("fir input must be a signal")
    }
  }
}
