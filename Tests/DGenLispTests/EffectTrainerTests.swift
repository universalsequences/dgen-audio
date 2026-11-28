import DGen
import DGenLazy
import DGenTrainProtocol
import Foundation
import XCTest

@testable import DGenLisp

/// The `(lstm ...)` form and `dgenlisp train-effect`: weights are learnable
/// leaves under a trainer, constant file data when compiling, and a short
/// training run on a synthetic capture improves held-out ESR and writes the
/// weight files the compile path reads.
final class EffectTrainerTests: XCTestCase {
  private var dir: URL!

  override func setUpWithError() throws {
    try super.setUpWithError()
    DGenConfig.backend = .metal
    DGenConfig.sampleRate = 8000
    DGenConfig.maxFrameCount = 512
    LazyGraphContext.reset()
    dir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
      .appendingPathComponent("dgenlisp-effect-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    DGenConfig.maxFrameCount = 4096
    if let dir { try? FileManager.default.removeItem(at: dir) }
    try super.tearDownWithError()
  }

  private let patch = "(out (lstm 4 (in 1) @name \"core\") 1)"

  /// Deterministic uniform noise (tests can't reach DGenLazy's internal RNG).
  private struct LCG {
    var state: UInt64
    mutating func uniform(_ lo: Float, _ hi: Float) -> Float {
      state = state &* 6364136223846793005 &+ 1442695040888963407
      return lo + (hi - lo) * Float(state >> 40) / Float(1 << 24)
    }
  }

  func testCompileWithoutWeightFilesExplainsHowToTrain() throws {
    let ev = LispEvaluator(sourceDirectory: dir)
    XCTAssertThrowsError(try ev.evaluate(nodes: parseSource(patch))) { error in
      XCTAssertTrue("\(error)".contains("train-effect"), "\(error)")
    }
  }

  /// With weight files present, the form computes exactly the LSTMModel
  /// those weights describe (per-lane inputs supplied as a trainer would).
  func testLSTMFormMatchesLSTMModelWithSameWeights() throws {
    let weights = LSTMModel.initialParams(hidden: 4, layers: 1, seed: 9)
    let shapes: [String: [Int]] = [
      "l0.wx": [1, 16], "l0.wh": [4, 16], "l0.b": [1, 16], "head.w": [4, 1], "head.b": [1, 1],
    ]
    for (part, shape) in shapes {
      let json: [String: Any] = ["shape": shape, "data": weights[part]!]
      try JSONSerialization.data(withJSONObject: json).write(to: dir.appendingPathComponent("core.\(part).json"))
    }
    let frames = 64, lanes = 2
    var rng = LCG(state: 3)
    let input = (0..<(frames * lanes)).map { _ in rng.uniform(-0.7, 0.7) }
    func lanesSignal() -> SignalTensor {
      let ph = floor(Signal.phasor(Tensor([DGenConfig.sampleRate / (2 * Float(frames))])).sum() * (2 * Float(frames)) + 0.5)
      return Tensor(input).reshape([frames, lanes]).sampleRow(ph)
    }

    LazyGraphContext.reset()
    let ctx = DatasetContext(
      rows: lanes, frames: frames, sampleRate: DGenConfig.sampleRate, rowMode: .decode,
      learnable: { _, shape, fileData, _ in Tensor(fileData!).reshape(shape) },
      latentRows: { _, _ in throw TrainProtocolError("unused") })
    ctx.audioInputs = [0: lanesSignal()]
    let ev = LispEvaluator(sourceDirectory: dir)
    ev.dataset = ctx
    try ev.evaluate(nodes: parseSource(patch))
    let fromPatch = try XCTUnwrap(ev.tensorOutputs.first?.signal).realize(frames: frames)

    LazyGraphContext.reset()
    let reference = LSTMModel(hidden: 4, layers: 1, seed: 9)
    let expected = try reference(lanesSignal()).realize(frames: frames)
    XCTAssertEqual(fromPatch.count, expected.count)
    let err = zip(fromPatch, expected).map { abs($0 - $1) }.max() ?? 1
    XCTAssertLessThan(err, 1e-5)
  }

  /// A short run on a synthetic saturating capture lowers held-out ESR and
  /// writes the five weight files.
  func testTrainEffectLearnsSyntheticCapture() throws {
    let sr = 8000, n = sr * 30
    var rng = LCG(state: 11)
    var x = [Float](repeating: 0, count: n)
    var level: Float = 0.3
    for i in 0..<n {
      if i % 2000 == 0 { level = rng.uniform(0.05, 0.9) }
      x[i] = rng.uniform(-1, 1) * level
    }
    // Target: one-pole smoothing into a soft clipper (memory + nonlinearity).
    var y = [Float](repeating: 0, count: n)
    var s: Float = 0
    for i in 0..<n {
      s += 0.3 * (x[i] - s)
      y[i] = Foundation.tanh(2.5 * s) * 0.6
    }
    try MiniWav.write(url: dir.appendingPathComponent("in.wav"), samples: x, sampleRate: sr)
    try MiniWav.write(url: dir.appendingPathComponent("out.wav"), samples: y, sampleRate: sr)
    try patch.write(to: dir.appendingPathComponent("fx.lisp"), atomically: true, encoding: .utf8)

    var o = TrainEffectCommand.Options()
    o.patch = dir.appendingPathComponent("fx.lisp").path
    o.input = dir.appendingPathComponent("in.wav").path
    o.target = dir.appendingPathComponent("out.wav").path
    o.frames = 512
    o.warm = 64
    o.batch = 8
    o.steps = 150
    o.lr = 0.01
    o.evalEvery = 50
    let log = try TrainEffectCommand.train(o)
    XCTAssertLessThan(log.best, log.initial * 0.5, "held-out ESR \(log.initial) -> \(log.best)")
    for part in ["l0.wx", "l0.wh", "l0.b", "head.w", "head.b"] {
      XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("core.\(part).json").path), part)
    }
  }
}
