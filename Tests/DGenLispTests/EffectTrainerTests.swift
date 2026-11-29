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
final class EffectTrainerTests: DGenTestCase {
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

  /// (fir x N) on per-lane input matches a CPU FIR (per-lane ring buffer),
  /// and the scalar compile path evaluates from the taps file.
  func testFIRFormMatchesCPUConvolution() throws {
    let taps: [Float] = [0.05, -0.2, 0.4, 0.9]  // window order: newest last
    try JSONSerialization.data(withJSONObject: ["shape": [1, 4], "data": taps])
      .write(to: dir.appendingPathComponent("ir.taps.json"))
    let frames = 64, lanes = 3
    var rng = LCG(state: 5)
    let input = (0..<(frames * lanes)).map { _ in rng.uniform(-1, 1) }  // frame-major
    LazyGraphContext.reset()
    let ctx = DatasetContext(
      rows: lanes, frames: frames, sampleRate: DGenConfig.sampleRate, rowMode: .decode,
      learnable: { _, shape, fileData, _ in Tensor(fileData!).reshape(shape) },
      latentRows: { _, _ in throw TrainProtocolError("unused") })
    let ph = floor(Signal.phasor(Tensor([DGenConfig.sampleRate / (2 * Float(frames))])).sum() * (2 * Float(frames)) + 0.5)
    ctx.audioInputs = [0: Tensor(input).reshape([frames, lanes]).sampleRow(ph)]
    let ev = LispEvaluator(sourceDirectory: dir)
    ev.dataset = ctx
    try ev.evaluate(nodes: parseSource("(out (fir (in 1) 4 @name \"ir\") 1)"))
    let y = try XCTUnwrap(ev.tensorOutputs.first?.signal).realize(frames: frames)
    var worst: Float = 0
    for f in 0..<frames {
      for l in 0..<lanes {
        var expected: Float = 0
        for k in 0..<4 where f - k >= 0 { expected += taps[3 - k] * input[(f - k) * lanes + l] }
        worst = max(worst, abs(y[f * lanes + l] - expected))
      }
    }
    XCTAssertLessThan(worst, 1e-5)

    LazyGraphContext.reset()
    let compile = LispEvaluator(sourceDirectory: dir)
    XCTAssertNoThrow(try compile.evaluate(nodes: parseSource("(out (fir (in 1) 4 @name \"ir\") 1)")))
  }

  /// train-effect recovers a known FIR from noise.
  func testTrainEffectRecoversFIR() throws {
    let sr = 8000, n = sr * 30
    let truth: [Float] = [0.1, -0.3, 0.2, 0.0, 0.5, -0.1, 0.25, 0.8]  // window order
    var rng = LCG(state: 21)
    let x = (0..<n).map { _ in rng.uniform(-0.3, 0.3) }  // keep y inside the wav range (no clipping)
    var y = [Float](repeating: 0, count: n)
    for i in 0..<n { for k in 0..<8 where i - k >= 0 { y[i] += truth[7 - k] * x[i - k] } }
    try MiniWav.write(url: dir.appendingPathComponent("in.wav"), samples: x, sampleRate: sr)
    try MiniWav.write(url: dir.appendingPathComponent("out.wav"), samples: y, sampleRate: sr)
    try "(out (fir (in 1) 8 @name \"ir\") 1)".write(to: dir.appendingPathComponent("fx.lisp"), atomically: true, encoding: .utf8)
    var o = TrainEffectCommand.Options()
    o.patch = dir.appendingPathComponent("fx.lisp").path
    o.input = dir.appendingPathComponent("in.wav").path
    o.target = dir.appendingPathComponent("out.wav").path
    o.frames = 512
    o.warm = 16
    o.batch = 8
    o.steps = 300
    o.lr = 0.02
    o.evalEvery = 100
    let log = try TrainEffectCommand.train(o)
    XCTAssertLessThan(log.best, 1e-3, "held-out ESR \(log.initial) -> \(log.best)")
    let saved = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("ir.taps.json"))) as! [String: Any]
    let learned = (saved["data"] as! [NSNumber]).map(\.floatValue)
    for (a, b) in zip(learned, truth) { XCTAssertEqual(a, b, accuracy: 0.03) }
  }

  /// --init-gain sets a learnable log output gain to the least-squares gain before
  /// training (a capture whose output level is unknown by orders of magnitude).
  func testInitGainSetsLeastSquaresOutputGain() throws {
    let sr = 8000, n = sr * 10
    var rng = LCG(state: 9)
    let x = (0..<n).map { _ in rng.uniform(-0.5, 0.5) }
    let y = x.map { -0.037 * tanh(3 * $0) }  // also the opposite polarity
    try MiniWav.write(url: dir.appendingPathComponent("in.wav"), samples: x, sampleRate: sr)
    try MiniWav.write(url: dir.appendingPathComponent("out.wav"), samples: y, sampleRate: sr)
    try "(out (* (exp (learn \"g\" 0)) (tanh (* 3 (in 1)))) 1)"
      .write(to: dir.appendingPathComponent("fx.lisp"), atomically: true, encoding: .utf8)
    var o = TrainEffectCommand.Options()
    o.patch = dir.appendingPathComponent("fx.lisp").path
    o.input = dir.appendingPathComponent("in.wav").path
    o.target = dir.appendingPathComponent("out.wav").path
    o.frames = 512
    o.warm = 16
    o.batch = 8
    o.steps = 1
    o.lr = 1e-9
    o.evalEvery = 1
    o.initGain = "g"
    _ = try TrainEffectCommand.train(o)
    let json = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("g.json"))) as! [String: Any]
    let g = (json["data"] as! [NSNumber])[0].floatValue
    XCTAssertEqual(exp(g), 0.037, accuracy: 0.002)  // magnitude; the sign is reported, not learned
  }

  /// train-effect recovers the component values of a small stateful circuit:
  /// a one-pole high-pass (per-lane `make-history`), a drive set by a
  /// conditioning input (`--cond` read as `(in 2)`), and a biased tanh, all
  /// declared with `(learn ...)` (one named through a macro's name parts).
  func testTrainEffectRecoversCircuitParameters() throws {
    let sr = 8000, n = sr * 30
    let (gTrue, kTrue, bTrue, oTrue): (Float, Float, Float, Float) = (0.05, 2.0, 0.3, 0.5)
    var rng = LCG(state: 5)
    let x = (0..<n).map { _ in rng.uniform(-0.5, 0.5) }
    let knob = (0..<n).map { i in Float(i / (sr * 5) % 3) * 0.5 }  // 0, 0.5, 1 in 5 s blocks
    var y = [Float](repeating: 0, count: n)
    var s: Float = 0
    for i in 0..<n {
      let v = (x[i] - s) * gTrue, lp = v + s
      s = lp + v
      y[i] = oTrue * (tanh(kTrue * (1 + knob[i]) * (x[i] - lp) + bTrue) - tanh(bTrue))
    }
    try MiniWav.write(url: dir.appendingPathComponent("in.wav"), samples: x, sampleRate: sr)
    try MiniWav.write(url: dir.appendingPathComponent("knob.wav"), samples: knob, sampleRate: sr)
    try MiniWav.write(url: dir.appendingPathComponent("out.wav"), samples: y, sampleRate: sr)
    let patch = """
      (defmacro onepole-hp (x nm g0)
        (make-history s)
        (def v (* (- x (read-history s)) (exp (learn (nm ".lg") g0))))
        (def lp (+ v (read-history s)))
        (write-history s (+ lp v))
        (- x lp))
      (def b (learn "b" 0))
      (def hp (onepole-hp (in 1) "hp" -1.5))
      (out (* (learn "o" 1) (- (tanh (+ (* (* (learn "k" 1) (+ 1 (in 2))) hp) b)) (tanh b))) 1)
      """
    try patch.write(to: dir.appendingPathComponent("fx.lisp"), atomically: true, encoding: .utf8)
    var o = TrainEffectCommand.Options()
    o.patch = dir.appendingPathComponent("fx.lisp").path
    o.input = dir.appendingPathComponent("in.wav").path
    o.cond = dir.appendingPathComponent("knob.wav").path
    o.target = dir.appendingPathComponent("out.wav").path
    o.frames = 512
    o.warm = 64
    o.batch = 8
    o.steps = 1500
    o.lr = 0.05
    o.evalEvery = 250
    let log = try TrainEffectCommand.train(o)
    XCTAssertLessThan(log.best, 1e-4, "held-out ESR \(log.initial) -> \(log.best)")
    func learned(_ name: String) throws -> Float {
      let json = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("\(name).json"))) as! [String: Any]
      return (json["data"] as! [NSNumber])[0].floatValue
    }
    XCTAssertEqual(exp(try learned("hp.lg")), gTrue, accuracy: 0.002)
    XCTAssertEqual(try learned("k"), kTrue, accuracy: 0.02)
    XCTAssertEqual(try learned("b"), bTrue, accuracy: 0.01)
    XCTAssertEqual(try learned("o"), oTrue, accuracy: 0.01)
  }

  /// --population trains independent starts side by side: each start's saved
  /// values match a run of that start alone (with its sign in the patch, where a
  /// population keeps it in polarity.json), on the same fixed snippets.
  func testPopulationTrainsEachStartAsItsOwnRun() throws {
    let sr = 8000, n = sr * 10
    var rng = LCG(state: 11)
    let x = (0..<n).map { _ in rng.uniform(-0.5, 0.5) }
    var y = [Float](repeating: 0, count: n)
    var s: Float = 0
    for i in 0..<n {  // an inverting one-pole high-pass
      let v = (x[i] - s) * 0.05, lp = v + s
      s = lp + v
      y[i] = -0.4 * (x[i] - lp)
    }
    try MiniWav.write(url: dir.appendingPathComponent("in.wav"), samples: x, sampleRate: sr)
    try MiniWav.write(url: dir.appendingPathComponent("out.wav"), samples: y, sampleRate: sr)
    setenv("DGEN_GRADCHECK", "1", 1)  // the same snippets every step, in every run
    defer { unsetenv("DGEN_GRADCHECK") }

    func run(_ name: String, sign: String, lg: [Float]) throws -> (lg: [Float], o: [Float], dir: URL) {
      let runDir = dir.appendingPathComponent(name, isDirectory: true)
      try FileManager.default.createDirectory(at: runDir, withIntermediateDirectories: true)
      try """
        (make-history s)
        (def v (* (- (in 1) (read-history s)) (exp (learn "lg" -1.5))))
        (def lp (+ v (read-history s)))
        (write-history s (+ lp v))
        (out (* \(sign) (* (exp (learn "o" 0)) (- (in 1) lp))) 1)
        """.write(to: runDir.appendingPathComponent("fx.lisp"), atomically: true, encoding: .utf8)
      try writeTensorJSON([lg.count], lg, to: runDir.appendingPathComponent("lg.json"))
      var o = TrainEffectCommand.Options()
      o.patch = runDir.appendingPathComponent("fx.lisp").path
      o.input = dir.appendingPathComponent("in.wav").path
      o.target = dir.appendingPathComponent("out.wav").path
      o.frames = 512
      o.warm = 64
      o.batch = 4
      o.steps = 20
      o.lr = 0.05
      o.evalEvery = 5
      o.initGain = "o"
      o.population = lg.count
      _ = try TrainEffectCommand.train(o)
      func saved(_ file: String) throws -> [Float] {
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: runDir.appendingPathComponent(file))) as! [String: Any]
        return (json["data"] as! [NSNumber]).map(\.floatValue)
      }
      return (try saved("lg.json"), try saved("o.json"), runDir)
    }

    let starts: [Float] = [-1.5, -3.0, -0.5]
    let population = try run("population", sign: "1", lg: starts)
    let polarity = try JSONSerialization.jsonObject(
      with: Data(contentsOf: population.dir.appendingPathComponent("polarity.json"))) as! [NSNumber]
    XCTAssertEqual(polarity.map(\.intValue), [-1, -1, -1])
    XCTAssertNotEqual(population.lg[0], population.lg[1], "the starts must stay distinct")
    XCTAssertGreaterThan(zip(population.lg, starts).map { abs($0 - $1) }.max() ?? 0, 0.01, "the starts must train")
    for (k, lg) in starts.enumerated() {
      let alone = try run("start\(k)", sign: "-1", lg: [lg])
      XCTAssertEqual(population.lg[k], alone.lg[0], accuracy: 1e-4, "start \(k) lg")
      XCTAssertEqual(population.o[k], alone.o[0], accuracy: 1e-4, "start \(k) output gain")
    }
  }

  /// WeightFiles cache must still enforce shape mismatches when a patch changes
  /// size while pointing at an existing file, and invalidate on rewrite.
  func testWeightFileCacheChecksShapeAndInvalidation() throws {
    let url = dir.appendingPathComponent("ir.taps.json")
    try JSONSerialization.data(withJSONObject: ["shape": [1, 4], "data": [0.1, 0.2, 0.3, 0.4]])
      .write(to: url)
    LazyGraphContext.reset()
    let ev1 = LispEvaluator(sourceDirectory: dir)
    XCTAssertNoThrow(try ev1.evaluate(nodes: parseSource("(out (fir (in 1) 4 @name \"ir\") 1)")))

    // Same file, now referenced with a different tap count -> must throw, not return cached data.
    LazyGraphContext.reset()
    let ev2 = LispEvaluator(sourceDirectory: dir)
    XCTAssertThrowsError(try ev2.evaluate(nodes: parseSource("(out (fir (in 1) 6 @name \"ir\") 1)")))

    // Rewriting with the same byte length/second + invalidate must return fresh weights.
    try JSONSerialization.data(withJSONObject: ["shape": [1, 4], "data": [0.9, 0.8, 0.7, 0.6]])
      .write(to: url)
    WeightFiles.invalidate(url)
    let loaded = try WeightFiles.load(url, expectedShape: [1, 4]) { [0.9, 0.8, 0.7, 0.6] }
    XCTAssertEqual(loaded ?? [], [0.9, 0.8, 0.7, 0.6])
  }
}
