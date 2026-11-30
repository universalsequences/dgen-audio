import DGen
import DGenLazy
import Foundation

/// `(learn "name" INIT [@file PATH] [@lr SCALE] [@min LO] [@max HI])`: one
/// learnable scalar (a component value, a gain, a filter coefficient) stored as
/// a one-element tensor in `<name>.json` (or `@file`). Under a trainer it is a
/// parameter leaf initialized from the file, else from INIT; compiling loads it
/// as a constant. `@min`/`@max` clamp the value where it is used (no gradient
/// past a bound). The result broadcasts over per-lane training signals.
extension LispEvaluator {
  func evalLearn(_ args: [ASTNode], attributes: [(name: String, value: String)]) throws -> EvalResult {
    guard args.count == 2 else {
      throw LispError.invalidArgument("learn takes (learn \"name\" INIT [@lr S] [@min LO] [@max HI])")
    }
    // The name is a string/symbol, or a list of parts that are concatenated so a
    // macro can derive names from an argument: (learn (prefix ".cutoff") 0.1).
    let name: String
    switch args[0] {
    case .atom(let raw): name = unquote(raw)
    case .list(let parts):
      name = try parts.map { part -> String in
        guard case .atom(let raw) = part else {
          throw LispError.invalidArgument("learn: name parts must be strings or symbols")
        }
        return unquote(raw)
      }.joined()
    default: throw LispError.invalidArgument("learn: the name must be a string, symbol, or list of parts")
    }
    let memoKey = name + attributes.map { "\($0.name)=\($0.value)" }.joined(separator: ",")
    if let value = learnedScalars[memoKey] { return value }
    let initial = try requireFloat(evaluateAST(args[1]))
    let file = attrValue(attributes, "@file").map(unquote) ?? "\(name).json"
    let lrScale = try learningRateScale(attributes, form: "learn")
    // Under a population trainer, one value per start, supplied one per row.
    let weight = try learnableWeight(
      name, file: file, shape: [1], form: "learn", lrScale: lrScale, perStart: true
    ) { [initial] }
    var value = weight.shape == [1] ? weight.sum() : weight
    // A circuit's DC operating point is computed from these numbers once; under
    // a population it is start 0's (a start far from it settles during warm-up).
    var number = Double(weight.getData()?.first ?? initial)
    if let raw = attrValue(attributes, "@min") {
      guard let lo = Double(raw) else { throw LispError.invalidArgument("learn \(name): @min must be a number") }
      value = DGenLazy.max(value, lo)
      number = Swift.max(number, lo)
    }
    if let raw = attrValue(attributes, "@max") {
      guard let hi = Double(raw) else { throw LispError.invalidArgument("learn \(name): @max must be a number") }
      value = DGenLazy.min(value, hi)
      number = Swift.min(number, hi)
    }
    // The current numeric value, for forms that need numbers at evaluation
    // time (a circuit's DC operating point).
    learnedNumbers[name] = number
    // Compiling (no trainer), the value is a constant number: forms that want a
    // scalar, such as a circuit's component values, take it as is.
    let result: EvalResult = dataset == nil ? .float(Float(number)) : .tensor(value)
    learnedScalars[memoKey] = result
    return result
  }
}
