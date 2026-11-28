import DGen
import DGenLazy
import DGenTrainProtocol
import Foundation

/// `dgenlisp train-effect`: fit an effect patch's learnable tensors (e.g. the
/// weights of an `(lstm ...)` form) so that patch(input.wav) matches
/// target.wav sample by sample: NAM-style black-box capture.
///
/// Training runs B lanes of random snippets in parallel, fed to `(in 1)` as a
/// per-lane signal. Loss is ESR (squared error / target energy) after a warm-up
/// mask. Every 5th one-second block is held out for validation. With
/// `--stream K` each lane walks K consecutive snippets with recurrent state
/// carried (truncated BPTT), so the model learns memory longer than a snippet.
/// The best weights (by held-out ESR) are written to each learnable tensor's
/// `@file` beside the patch, where `dgenlisp compile` picks them up.
enum TrainEffectCommand {
  struct Options {
    var patch = ""
    var input = ""
    var target = ""
    var frames = 4096
    var warm = 1024
    var batch = 16
    var steps = 2000
    var lr: Float = 0.003
    var stream = 1
    var evalEvery = 100
    var holdoutEvery = 5
  }

  static let usage = """
    usage: dgenlisp train-effect --patch fx.lisp --input in.wav --target out.wav
             [--frames 4096] [--warm 1024] [--batch 16] [--steps 2000] [--lr 0.003]
             [--stream K] [--eval-every 100] [--holdout-every 5]
    """

  static func run(arguments: [String]) -> Never {
    var o = Options()
    var i = 0
    func next() -> String {
      i += 1
      guard i < arguments.count else { fail("missing value for \(arguments[i - 1])") }
      return arguments[i]
    }
    while i < arguments.count {
      switch arguments[i] {
      case "--patch": o.patch = next()
      case "--input": o.input = next()
      case "--target": o.target = next()
      case "--frames": o.frames = Int(next()) ?? o.frames
      case "--warm": o.warm = Int(next()) ?? o.warm
      case "--batch": o.batch = Int(next()) ?? o.batch
      case "--steps": o.steps = Int(next()) ?? o.steps
      case "--lr": o.lr = Float(next()) ?? o.lr
      case "--stream": o.stream = max(1, Int(next()) ?? 1)
      case "--eval-every": o.evalEvery = max(1, Int(next()) ?? o.evalEvery)
      case "--holdout-every": o.holdoutEvery = max(2, Int(next()) ?? o.holdoutEvery)
      case "-h", "--help": print(usage); exit(0)
      default: fail("unknown option \(arguments[i])\n\(usage)")
      }
      i += 1
    }
    guard !o.patch.isEmpty, !o.input.isEmpty, !o.target.isEmpty else { fail(usage) }
    do {
      try train(o)
      exit(0)
    } catch {
      fail("\(error)")
    }
  }

  static func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("train-effect: \(message)\n".utf8))
    exit(1)
  }

  @discardableResult
  static func train(_ o: Options) throws -> (initial: Float, best: Float) {
    setvbuf(stdout, nil, _IOLBF, 0)
    let (x, srIn) = try AudioFile.load(url: URL(fileURLWithPath: o.input))
    let (t, srT) = try AudioFile.load(url: URL(fileURLWithPath: o.target))
    guard srIn == srT else { throw TrainProtocolError("input is \(srIn) Hz but target is \(srT) Hz") }
    let n = min(x.count, t.count)
    let sr = srIn
    let patchURL = URL(fileURLWithPath: o.patch)
    let patchDir = patchURL.deletingLastPathComponent()
    let nodes = try parseSource(String(contentsOf: patchURL, encoding: .utf8))
    let T = o.frames, B = o.batch, warm = min(o.warm, T / 2)

    DGenConfig.sampleRate = sr
    DGenConfig.maxFrameCount = T
    LazyGraphContext.reset()
    let graph = LazyGraphContext.current
    graph.carryRecurrentState = o.stream > 1

    // Held-out split: every holdoutEvery-th one-second block.
    let block = Int(sr)
    func held(_ s: Int) -> Bool { (s / block) % o.holdoutEvery == 2 }
    func starts(heldOut: Bool) -> [Int] {
      var out: [Int] = []
      var s = 0
      while s + T < n {
        if held(s) == heldOut && held(s + T - 1) == heldOut {
          var e: Float = 0
          for k in stride(from: s, to: s + T, by: 8) { e += t[k] * t[k] }
          if e / Float(T / 8) > 1e-7 { out.append(s) }
        }
        s += T / 2
      }
      return out
    }
    let trainStarts = starts(heldOut: false), valStarts = starts(heldOut: true)
    guard !trainStarts.isEmpty, valStarts.count >= B else {
      throw TrainProtocolError("not enough audio: \(trainStarts.count) train / \(valStarts.count) held-out snippets of \(T) frames")
    }
    print("train-effect: \(n) samples @ \(Int(sr)) Hz, \(trainStarts.count) train / \(valStarts.count) held-out snippets, batch \(B) x \(T)")

    let store = LeafStore()
    var learnables: [LearnableTensorInfo] = []

    func playhead() -> Signal {
      floor(Signal.phasor(Tensor([sr / (2 * Float(T))])).sum() * (2 * Float(T)) + 0.5)
    }
    func table(_ src: [Float], _ st: [Int]) -> Tensor {
      var d = [Float](repeating: 0, count: T * st.count)
      for (b, s) in st.enumerated() { for k in 0..<T where s + k < n { d[k * st.count + b] = src[s + k] } }
      return Tensor(d).reshape([T, st.count])
    }
    /// ESR loss for lanes starting at `st`. `masked` skips warm-up frames and,
    /// for training, held-out samples (streams may run through them).
    func loss(_ st: [Int], carried: Bool, training: Bool) throws -> Signal {
      var w = [Float](repeating: 0, count: T * st.count)
      var energy: Float = 0
      for (b, s) in st.enumerated() {
        for k in (carried ? 0 : warm)..<T where s + k < n {
          if training && held(s + k) { continue }
          w[k * st.count + b] = 1
          energy += t[s + k] * t[s + k]
        }
      }
      let scale = 1 / max(energy, 1e-9).squareRoot()
      let ph = playhead()
      let ctx = DatasetContext(
        rows: st.count, frames: T, sampleRate: sr, rowMode: .decode,
        learnable: { name, shape, fileData, _ in
          store.leaf(name, shape) {
            fileData ?? (0..<shape.reduce(1, *)).map { _ in Float.random(in: -0.1...0.1) }
          }
        },
        latentRows: { name, _ in throw TrainProtocolError("latent-table \(name) is not supported by train-effect") })
      ctx.audioInputs = [0: table(x, st).sampleRow(ph)]
      let ev = LispEvaluator(sourceDirectory: patchDir)
      ev.dataset = ctx
      try ev.evaluate(nodes: nodes)
      if learnables.isEmpty { learnables = ev.learnableTensors }
      guard let y = (ev.tensorOutputs.first { $0.channel == 0 } ?? ev.tensorOutputs.first)?.signal,
        y.shape == [st.count]
      else { throw TrainProtocolError("the patch must output one per-lane signal: (out y 1) where y follows (in 1)") }
      let mask = Tensor(w.map { $0 * scale }).reshape([T, st.count]).sampleRow(ph)
      let d = (y - table(t, st).sampleRow(ph)) * mask
      return (d * d).sum()
    }

    func validate() throws -> Float {
      graph.resetRecurrentState()
      let wasCarrying = graph.carryRecurrentState
      graph.carryRecurrentState = false
      defer { graph.carryRecurrentState = wasCarrying }
      var total: Float = 0, batches = 0
      var k = 0
      while k + B <= valStarts.count {
        graph.clearComputationGraph()
        total += try loss(Array(valStarts[k..<(k + B)]), carried: false, training: false)
          .realize(frames: T).reduce(0, +)
        batches += 1
        k += B
      }
      graph.resetRecurrentState()
      return total / Float(max(batches, 1))
    }

    func save() throws {
      for info in learnables {
        guard let file = info.file else { continue }
        let url = URL(fileURLWithPath: file, relativeTo: patchDir).standardizedFileURL
        let json: [String: Any] = ["shape": info.shape, "data": store.data(info.name)]
        try JSONSerialization.data(withJSONObject: json).write(to: url)
      }
    }

    var rng = SystemRandomNumberGenerator()
    var optimizer: Adam? = nil
    var best = Float.infinity
    var streamPos: [Int] = []
    let t0 = Date()
    let initial = try validate()
    print(String(format: "initial held-out ESR %.4f", initial))
    for step in 0..<o.steps {
      let inStream = step % o.stream
      if inStream == 0 {
        let limit = max(0, n - o.stream * T)
        streamPos = (0..<B).map { _ in min(trainStarts.randomElement(using: &rng)!, limit) }
        graph.resetRecurrentState()
      }
      graph.clearComputationGraph()
      let l = try loss(streamPos, carried: inStream > 0, training: true).backward(frames: T).reduce(0, +)
      if optimizer == nil { optimizer = Adam(params: store.order.compactMap { store.leaves[$0] }, lr: o.lr) }
      optimizer!.lr = o.lr * Float(pow(0.1, Double(step) / Double(max(o.steps, 1))))
      optimizer!.step()
      optimizer!.zeroGrad()
      streamPos = streamPos.map { $0 + T }
      if step % o.evalEvery == o.evalEvery - 1 || step == o.steps - 1 {
        let v = try validate()
        if v < best {
          best = v
          try save()
        }
        print(String(format: "step %d train %.4f held-out %.4f best %.4f  %.1fs", step + 1, l, v, best, Date().timeIntervalSince(t0)))
      }
    }
    print("saved best weights (held-out ESR \(String(format: "%.4f", best))) to \(learnables.compactMap(\.file).joined(separator: ", "))")
    return (initial, best)
  }
}
