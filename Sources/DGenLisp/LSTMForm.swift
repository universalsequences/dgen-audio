import DGen
import DGenLazy
import Foundation

/// `(lstm H x @name "core" @layers 1 @seed 1)`: a NAM-style LSTM (stacked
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
    let layerCount = Int(attrValue(attributes, "@layers") ?? "1") ?? 1
    let seed = UInt64(attrValue(attributes, "@seed") ?? "1") ?? 1
    let initial = LSTMModel.initialParams(hidden: hidden, layers: layerCount, inputSize: 1, seed: seed)

    func weight(_ part: String, _ shape: [Int]) throws -> Tensor {
      let full = "\(name).\(part)"
      let file = "\(prefix).\(part).json"
      let url = URL(fileURLWithPath: file, relativeTo: sourceDirectory).standardizedFileURL
      let fileData = FileManager.default.fileExists(atPath: url.path)
        ? try loadTensorData(file: file, expectedShape: shape) : nil
      if !learnableTensors.contains(where: { $0.name == full }) {
        learnableTensors.append(LearnableTensorInfo(name: full, shape: shape, file: file, initKind: "file"))
      }
      if let dataset {
        let leaf = try dataset.learnable(full, shape, fileData ?? initial[part], "file")
        guard leaf.shape == shape else {
          throw LispError.invalidArgument("lstm \(full): trainer supplied \(leaf.shape), expected \(shape)")
        }
        return leaf
      }
      guard let fileData else {
        throw LispError.invalidArgument(
          "lstm \(name): weight file \(file) not found (train it first with dgenlisp train-effect)")
      }
      return Tensor(fileData).reshape(shape)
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
