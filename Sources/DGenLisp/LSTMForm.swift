import DGen
import DGenLazy
import Foundation

/// `(lstm H x @name "core" @layers 1 @seed 1 [@lr SCALE])`: a NAM-style LSTM (stacked
/// layers + linear head) over a mono signal.
///
/// Its weights are learnable tensors named `<name>.l<k>.wx|wh|b` and
/// `<name>.head.w|b`, stored as JSON tensor files `<name>.<part>.json` beside
/// the patch (override the prefix with `@file "dir/prefix"`).
/// - Training (`dgenlisp train-effect`): the trainer supplies parameter leaves,
///   initialized from the files when present, else from the standard LSTM init.
/// - Compiling: the files are loaded as constant data, so a trained capture
///   compiles into a realtime effect.
extension LispEvaluator {
  func evalLSTM(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("lstm takes (lstm HIDDEN signal @name NAME)")
    }
    let hidden = Int(try requireFloat(evaluateAST(args[0])))
    guard hidden > 0 && hidden <= 256 else { throw LispError.invalidArgument("lstm hidden size must be 1...256") }
    let x = try evaluateAST(args[1])
    let name = attrValue(attributes, "@name").map(unquote) ?? "lstm"
    let prefix = attrValue(attributes, "@file").map(unquote) ?? name
    guard let layerCount = Int(attrValue(attributes, "@layers") ?? "1"), layerCount >= 1 else {
      throw LispError.invalidArgument("lstm @layers must be an integer >= 1")
    }
    let seed = UInt64(attrValue(attributes, "@seed") ?? "1") ?? 1
    var initialCache: [String: [Float]]? = nil
    func initial(_ part: String) -> [Float]? {
      if initialCache == nil {
        initialCache = LSTMModel.initialParams(hidden: hidden, layers: layerCount, inputSize: 1, seed: seed)
      }
      return initialCache?[part]
    }

    let lrScale = try learningRateScale(attributes, form: "lstm")
    func weight(_ part: String, _ shape: [Int]) throws -> Tensor {
      try learnableWeight(
        "\(name).\(part)", file: "\(prefix).\(part).json", shape: shape, form: "lstm",
        lrScale: lrScale
      ) { initial(part) }
    }

    var layers: [LSTMModel.Layer] = []
    for l in 0..<layerCount {
      let inp = l == 0 ? 1 : hidden
      layers.append(LSTMModel.Layer(
        wx: try weight("l\(l).wx", [inp, 4 * hidden]),
        wh: try weight("l\(l).wh", [hidden, 4 * hidden]),
        b: try weight("l\(l).b", [1, 4 * hidden])))
    }
    let model = LSTMModel(
      hidden: hidden, layers: layers, headW: try weight("head.w", [hidden, 1]),
      headB: try weight("head.b", [1, 1]))

    switch x {
    case .signalTensor(let lanes):
      guard lanes.shape.count == 1 else { throw LispError.invalidArgument("lstm input lanes must be [B]") }
      return .signalTensor(model(lanes))
    case .signal(let s):
      // Realtime/compile path: one lane.
      return .signal(model(s * Tensor([1.0])).sum())
    case .float(let f):
      return .signal(model(Signal.constant(f) * Tensor([1.0])).sum())
    default:
      throw LispError.typeError("lstm input must be a signal")
    }
  }
}
