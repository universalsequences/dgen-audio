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
    /// Optional conditioning signal (a knob setting per sample), read as `(in 2)`.
    var cond = ""
    /// A learnable log output gain, (* (exp (learn NAME ..)) y), set in closed form
    /// (least squares) before training.
    var initGain = ""
    var frames = 4096
    var warm = 1024
    var batch = 16
    var steps = 2000
    var lr: Float = 0.003
    var stream = 1
    var evalEvery = 100
    var holdoutEvery = 5
    /// Length of the held-out/training blocks in seconds (longer for devices with
    /// seconds of memory, so held-out snippets can be long).
    var holdoutBlock: Float = 1
    /// Validate on at most this many batches (evenly spaced over the held-out
    /// snippets); 0 = all. Cheap screening runs need only a rough score.
    var evalBatches = 0
  }

  static let usage = """
    usage: dgenlisp train-effect --patch fx.lisp --input in.wav --target out.wav
             [--cond knob.wav] [--init-gain NAME] [--frames 4096] [--warm 1024] [--batch 16] [--steps 2000] [--lr 0.003]
             [--stream K] [--eval-every 100] [--holdout-every 5] [--holdout-block 1] [--eval-batches N]
    """

  static func run(arguments: [String]) -> Never {
    var o = Options()
    var i = 0
    func next() -> String {
      i += 1
      guard i < arguments.count else { fail("missing value for \(arguments[i - 1])") }
      return arguments[i]
    }
    func int(_ min: Int = 1) -> Int {
      let flag = arguments[i], v = next()
      guard let n = Int(v), n >= min else { fail("\(flag) needs an integer >= \(min), got \(v)") }
      return n
    }
    while i < arguments.count {
      switch arguments[i] {
      case "--patch": o.patch = next()
      case "--input": o.input = next()
      case "--target": o.target = next()
      case "--cond": o.cond = next()
      case "--init-gain": o.initGain = next()
      case "--frames": o.frames = int(64)
      case "--warm": o.warm = int(0)
      case "--batch": o.batch = int(1)
      case "--steps": o.steps = int(0)  // 0 only evaluates the starting weights
      case "--lr":
        let v = next()
        guard let lr = Float(v), lr > 0 else { fail("--lr needs a positive number, got \(v)") }
        o.lr = lr
      case "--stream": o.stream = int(1)
      case "--eval-every": o.evalEvery = int(1)
      case "--holdout-every": o.holdoutEvery = int(2)
      case "--eval-batches": o.evalBatches = int(0)
      case "--holdout-block":
        let v = next()
        guard let b = Float(v), b > 0 else { fail("--holdout-block needs a positive number of seconds, got \(v)") }
        o.holdoutBlock = b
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
    var c: [Float]? = nil
    if !o.cond.isEmpty {
      let (cs, srC) = try AudioFile.load(url: URL(fileURLWithPath: o.cond))
      guard srC == srIn else { throw TrainProtocolError("cond is \(srC) Hz but input is \(srIn) Hz") }
      c = cs
    }
    let n = min(x.count, t.count, c?.count ?? Int.max)
    let sr = srIn
    let patchURL = URL(fileURLWithPath: o.patch)
    let patchDir = patchURL.deletingLastPathComponent()
    let nodes = try parseSource(String(contentsOf: patchURL, encoding: .utf8))
    let T = o.frames, B = o.batch, warm = min(o.warm, T / 2)

    DGenConfig.sampleRate = sr
    DGenConfig.maxFrameCount = T
    LazyGraphContext.reset()
    let graph = LazyGraphContext.current
    let savedCarry = graph.carryRecurrentState
    graph.carryRecurrentState = o.stream > 1
    defer { graph.carryRecurrentState = savedCarry }

    // Held-out split: every holdoutEvery-th one-second block.
    let block = Int(sr * o.holdoutBlock)
    let heldIndex = min(2, o.holdoutEvery - 1)
    func held(_ s: Int) -> Bool { (s / block) % o.holdoutEvery == heldIndex }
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
    var initRNG = SplitMix64(seed: 1)
    /// Same @init semantics as dataset training: zeros, small (N(0, 0.01)), else glorot.
    func initialValues(_ shape: [Int], _ kind: String) -> [Float] {
      let n = shape.reduce(1, *)
      switch kind {
      case "zeros": return [Float](repeating: 0, count: n)
      case "small": return (0..<n).map { _ in initRNG.gaussian() * 0.01 }
      default:
        let fanIn = shape.count > 1 ? shape.dropLast().reduce(1, *) : 1
        let a = (6 / Float(fanIn + (shape.last ?? 1))).squareRoot()
        return (0..<n).map { _ in (initRNG.uniform() * 2 - 1) * a }
      }
    }
    var learnables: [LearnableTensorInfo] = []

    func playhead() -> Signal {
      floor(Signal.phasor(Tensor([sr / (2 * Float(T))])).sum() * (2 * Float(T)) + 0.5)
    }
    func table(_ src: [Float], _ st: [Int]) -> Tensor {
      var d = [Float](repeating: 0, count: T * st.count)
      for (b, s) in st.enumerated() { for k in 0..<T where s + k < n { d[k * st.count + b] = src[s + k] } }
      return Tensor(d).reshape([T, st.count])
    }
    /// The patch's output for lanes starting at `st`.
    func model(_ st: [Int], _ ph: Signal) throws -> SignalTensor {
      let ctx = DatasetContext(
        rows: st.count, frames: T, sampleRate: sr, rowMode: .decode,
        learnable: { name, shape, fileData, initKind in
          store.leaf(name, shape) { fileData ?? initialValues(shape, initKind) }
        },
        latentRows: { name, _ in throw TrainProtocolError("latent-table \(name) is not supported by train-effect") })
      ctx.audioInputs = [0: table(x, st).sampleRow(ph)]
      if let c { ctx.audioInputs[1] = table(c, st).sampleRow(ph) }
      let ev = LispEvaluator(sourceDirectory: patchDir)
      ev.dataset = ctx
      try ev.evaluate(nodes: nodes)
      if learnables.isEmpty { learnables = ev.learnableTensors }
      guard let y = (ev.tensorOutputs.first { $0.channel == 0 } ?? ev.tensorOutputs.first)?.signal,
        y.shape == [st.count]
      else { throw TrainProtocolError("the patch must output one per-lane signal: (out y 1) where y follows (in 1)") }
      return y
    }

    /// ESR loss for lanes starting at `st`. `masked` skips warm-up frames and,
    /// for training, held-out samples (streams may run through them).
    func loss(_ st: [Int], carried: Bool, training: Bool) throws -> (loss: Signal, energy: Float) {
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
      let y = try model(st, ph)
      let mask = Tensor(w.map { $0 * scale }).reshape([T, st.count]).sampleRow(ph)
      let d = (y - table(t, st).sampleRow(ph)) * mask
      return ((d * d).sum(), energy)
    }

    /// Least-squares output gain <y, t> / <y, y> over training lanes (after warm-up).
    func gainEstimate() throws -> Float {
      graph.resetRecurrentState()
      defer { graph.resetRecurrentState() }
      graph.clearComputationGraph()
      let st = Array(trainStarts.prefix(B))
      let y = try model(st, playhead()).realize(frames: T)
      var yt: Double = 0, yy: Double = 0
      for (b, s) in st.enumerated() {
        for k in warm..<T where s + k < n && k * st.count + b < y.count {
          let v = Double(y[k * st.count + b])
          guard v.isFinite else { continue }
          yt += v * Double(t[s + k]); yy += v * v
        }
      }
      return yy > 0 ? Float(yt / yy) : 1
    }

    func validate() throws -> Float {
      graph.resetRecurrentState()
      let wasCarrying = graph.carryRecurrentState
      graph.carryRecurrentState = false
      defer { graph.carryRecurrentState = wasCarrying }
      // Pooled ESR: total squared error / total target energy over all
      // held-out snippets (a mean of per-batch ratios would let quiet
      // batches dominate).
      var error: Float = 0, energy: Float = 0
      let batches = valStarts.count / B
      let used = o.evalBatches > 0 ? min(o.evalBatches, batches) : batches
      for i in 0..<used {
        let k = (i * batches / max(used, 1)) * B
        graph.clearComputationGraph()
        let (batchLoss, batchEnergy) = try loss(Array(valStarts[k..<(k + B)]), carried: false, training: false)
        error += try batchLoss.realize(frames: T).reduce(0, +) * batchEnergy
        energy += batchEnergy
      }
      graph.resetRecurrentState()
      return error / max(energy, 1e-12)
    }

    func save() throws {
      for info in learnables {
        guard let file = info.file else { continue }
        let dest = URL(fileURLWithPath: file, relativeTo: patchDir).standardizedFileURL
        try writeTensorJSON(info.shape, store.data(info.name), to: dest)
        WeightFiles.invalidate(dest)
      }
    }

    var rng = SystemRandomNumberGenerator()
    // One Adam per `@lr` scale (e.g. a slow FIR beside a fast LSTM).
    var optimizers: [(scale: Float, adam: Adam)] = []
    var best = Float.infinity
    var skipped = 0
    var streamPos: [Int] = []
    var inStream = 0  // position within the current stream (0 starts a new one)
    let t0 = Date()
    if !o.initGain.isEmpty {
      let g = try gainEstimate()
      guard let leaf = store.leaves[o.initGain], let current = leaf.getData()?.first else {
        throw TrainProtocolError("--init-gain \(o.initGain): no such learnable")
      }
      if g.isFinite, g != 0 {
        leaf.updateDataLazily([current + log(abs(g))])
        print(String(format: "initial output gain x%.4g%@", abs(g), g < 0 ? " (the target has the opposite polarity)" : ""))
      }
    }
    let initial = try validate()
    for info in learnables where info.file == nil {
      FileHandle.standardError.write(Data("train-effect: warning: learnable \(info.name) has no @file; its trained values will not be saved\n".utf8))
    }
    print(String(format: "initial held-out ESR %.4f", initial))
    // The starting weights compete too: a run that only gets worse (a too-high
    // learning rate, an unstable filter) keeps what it started from.
    if initial.isFinite {
      best = initial
      try save()
    }
    let profile = ProcessInfo.processInfo.environment["DGEN_PROFILE"] != nil
    let dumpKernels = ProcessInfo.processInfo.environment["DGEN_DUMP_KERNELS"].flatMap { $0.isEmpty ? nil : $0 }
    // DGEN_GRADCHECK=1: every step trains on the same evenly spaced snippets and
    // prints its loss and gradients (summed per learnable), for comparison with
    // finite differences.
    let gradCheck = ProcessInfo.processInfo.environment["DGEN_GRADCHECK"] != nil
    for step in 0..<o.steps {
      if inStream == 0 {
        let limit = max(0, n - o.stream * T)
        streamPos = gradCheck
          ? (0..<B).map { min(trainStarts[$0 * trainStarts.count / B], limit) }
          : (0..<B).map { _ in min(trainStarts.randomElement(using: &rng)!, limit) }
        graph.resetRecurrentState()
      }
      let stepStart = CFAbsoluteTimeGetCurrent()
      graph.clearComputationGraph()
      if step == 0, let dumpKernels { DGenConfig.kernelOutputPath = dumpKernels }
      let (lossNode, _) = try loss(streamPos, carried: inStream > 0, training: true)
      let buildMs = (CFAbsoluteTimeGetCurrent() - stepStart) * 1000
      let l = try lossNode.backward(frames: T).reduce(0, +)
      if step == 0, dumpKernels != nil { DGenConfig.kernelOutputPath = nil }
      let stepMs = (CFAbsoluteTimeGetCurrent() - stepStart) * 1000
      if profile && (step < 5 || step == o.steps - 1) {
        let lt = graph.lastExecutionTiming
        print(String(format: "[profile] step %d: total=%.1fms build=%.1fms compile=%.1fms runtime=%.1fms gpu=%.1fms cache=%@/%@",
                     step + 1, stepMs, buildMs, lt.compilationMS, lt.runtimeCreationMS, lt.executionMS,
                     lt.fullCompilationCacheHit ? "hit" : "miss", lt.runtimeCacheHit ? "hit" : "miss"))
        if step == 1 { graph.profileGPU(frames: T) }
      }
      if optimizers.isEmpty {
        let scales = Dictionary(learnables.map { ($0.name, $0.lrScale) }, uniquingKeysWith: { a, _ in a })
        let groups = Dictionary(grouping: store.order) { scales[$0] ?? 1 }
        optimizers = groups.keys.sorted().map { scale in
          (scale, Adam(params: groups[scale]!.compactMap { store.leaves[$0] }, lr: o.lr * scale))
        }
      }
      let decay = Float(pow(0.1, Double(step) / Double(max(o.steps, 1))))
      // A non-finite loss or gradient (a model driven far outside its working
      // range, e.g. a circuit candidate at a wrong input level) must not poison
      // the weights: skip that step's update.
      if gradCheck {
        let grads = store.order.map { name in
          // A tensor learnable reports the sum of its gradient.
          String(format: "%@ %.6e", name, store.leaves[name]?.grad?.getData()?.reduce(0, +) ?? .nan)
        }
        print(String(format: "[gradcheck] step %d loss %.8e  ", step + 1, l) + grads.joined(separator: "  "))
      }
      let gradientsFinite = store.leaves.values.allSatisfy { $0.grad?.getData()?.allSatisfy(\.isFinite) ?? true }
      let finite = l.isFinite && gradientsFinite
      if !finite { skipped += 1 }
      for (scale, adam) in optimizers {
        adam.lr = o.lr * scale * decay
        if finite { adam.step() }
        adam.zeroGrad()
      }
      streamPos = streamPos.map { $0 + T }
      inStream = (inStream + 1) % o.stream
      if step % o.evalEvery == o.evalEvery - 1 || step == o.steps - 1 {
        let v = try validate()
        inStream = 0  // validation reset the carried state: start fresh streams
        if v < best {
          best = v
          try save()
        }
        print(String(format: "step %d train %.4f held-out %.4f best %.4f  %.1fs", step + 1, l, v, best, Date().timeIntervalSince(t0)))
      }
    }
    if skipped > 0 {
      print("warning: skipped \(skipped) step(s) whose loss or gradients were not finite")
    }
    if best.isFinite {
      print("saved best weights (held-out ESR \(String(format: "%.4f", best))) to \(learnables.compactMap(\.file).joined(separator: ", "))")
    } else {
      print("warning: held-out ESR never became finite; weights were not saved")
    }
    return (initial, best)
  }
}
