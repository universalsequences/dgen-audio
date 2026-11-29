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
    /// Train S independent copies of the patch's `(learn ...)` scalars side by
    /// side, each on its own B lanes of the same snippets (one compiled graph
    /// for many starts of a search). Scores, gains, polarities and saved
    /// weights are per start: each weight file holds S values.
    var population = 1
  }

  static let usage = """
    usage: dgenlisp train-effect --patch fx.lisp --input in.wav --target out.wav
             [--cond knob.wav] [--init-gain NAME] [--frames 4096] [--warm 1024] [--batch 16] [--steps 2000] [--lr 0.003]
             [--stream K] [--eval-every 100] [--holdout-every 5] [--holdout-block 1] [--eval-batches N]
             [--population S]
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
      case "--population": o.population = int(1)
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
    let P = o.population  // starts; lane s * B + b is start s on snippet b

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
    // A population's lanes are P blocks of B snippets: it needs B of each kind.
    guard !trainStarts.isEmpty, valStarts.count >= B, P == 1 || trainStarts.count >= B else {
      throw TrainProtocolError("not enough audio: \(trainStarts.count) train / \(valStarts.count) held-out snippets of \(T) frames")
    }
    print("train-effect: \(n) samples @ \(Int(sr)) Hz, \(trainStarts.count) train / \(valStarts.count) held-out snippets, batch \(B) x \(T)\(P > 1 ? " x \(P) starts" : "")")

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
    /// [T, lanes] table of `src` for snippets starting at `st`, each frame's
    /// row repeated once per start (lane s * B + b is start s on snippet b).
    func table(_ src: [Float], _ st: [Int]) -> Tensor {
      tiled((0..<T).flatMap { k in st.map { s in s + k < n ? src[s + k] : 0 } }, width: st.count)
    }
    func tiled(_ rows: [Float], width: Int) -> Tensor {
      guard P > 1 else { return Tensor(rows).reshape([T, width]) }
      var d: [Float] = []
      d.reserveCapacity(rows.count * P)
      for k in 0..<T { for _ in 0..<P { d.append(contentsOf: rows[(k * width)..<((k + 1) * width)]) } }
      return Tensor(d).reshape([T, width * P])
    }
    // A population's output polarity per start, set by --init-gain and kept in
    // polarity.json beside the patch (one patch serves every start, so the
    // sign cannot live in it).
    let polarityURL = patchDir.appendingPathComponent("polarity.json")
    var polarity = [Float](repeating: 1, count: P)
    if P > 1, let saved = try? loadPolarity(polarityURL), saved.count == P { polarity = saved }
    // A population's leaves hold each start's value once per lane (lane
    // s * B + b): these convert between per-start and per-lane.
    func perLane(_ v: [Float]) -> [Float] { v.flatMap { Array(repeating: $0, count: B) } }
    func perStart(_ v: [Float]) -> [Float] { P > 1 && v.count == P * B ? (0..<P).map { v[$0 * B] } : v }

    /// The patch's output for lanes starting at `st` (repeated for each start).
    func model(_ st: [Int], _ ph: Signal) throws -> SignalTensor {
      let lanes = P * st.count
      let ctx = DatasetContext(
        rows: lanes, frames: T, sampleRate: sr, rowMode: .decode,
        learnable: { name, shape, fileData, initKind in
          store.leaf(name, shape) { fileData ?? initialValues(shape, initKind) }
        },
        latentRows: { name, _ in throw TrainProtocolError("latent-table \(name) is not supported by train-effect") })
      ctx.population = P
      ctx.populationLearnable = { name, values in store.leaf(name, [lanes]) { perLane(values) } }
      ctx.audioInputs = [0: table(x, st).sampleRow(ph)]
      if let c { ctx.audioInputs[1] = table(c, st).sampleRow(ph) }
      let ev = LispEvaluator(sourceDirectory: patchDir)
      ev.dataset = ctx
      try ev.evaluate(nodes: nodes)
      if learnables.isEmpty {
        learnables = ev.learnableTensors
        if P > 1, let shared = learnables.first(where: { !$0.perStart }) {
          throw TrainProtocolError("--population: \(shared.name) is not a (learn ...) scalar; only those can differ per start")
        }
      }
      guard let y = (ev.tensorOutputs.first { $0.channel == 0 } ?? ev.tensorOutputs.first)?.signal,
        y.shape == [lanes]
      else { throw TrainProtocolError("the patch must output one per-lane signal: (out y 1) where y follows (in 1)") }
      if P > 1 && polarity.contains(-1) {
        return y * Tensor(perLane(polarity))
      }
      return y
    }

    /// ESR loss for lanes starting at `st`. `masked` skips warm-up frames and,
    /// for training, held-out samples (streams may run through them). With a
    /// population, also each start's share ([P] per frame); every start sees
    /// the same snippets, so `energy` is one start's.
    func loss(_ st: [Int], carried: Bool, training: Bool) throws
      -> (loss: Signal, perStart: SignalTensor?, energy: Float)
    {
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
      let mask: SignalTensor = tiled(w.map { $0 * scale }, width: st.count).sampleRow(ph)
      let target: SignalTensor = table(t, st).sampleRow(ph)
      let d: SignalTensor = (y - target) * mask
      let sq: SignalTensor = d * d
      // Training needs only the total; validation scores each start.
      guard P > 1 && !training else { return (sq.sum(), nil, energy) }
      let perStart: SignalTensor = sq.reshape([P, st.count]).sum(axis: 1)
      return (perStart.sum(), perStart, energy)
    }

    /// Least-squares output gain <y, t> / <y, y> over training lanes (after
    /// warm-up), per start.
    func gainEstimate() throws -> [Float] {
      graph.resetRecurrentState()
      defer { graph.resetRecurrentState() }
      graph.clearComputationGraph()
      let st = Array(trainStarts.prefix(B))
      let y = try model(st, playhead()).realize(frames: T)
      let lanes = P * st.count
      return (0..<P).map { start in
        var yt: Double = 0, yy: Double = 0
        for (b, s) in st.enumerated() {
          let lane = start * st.count + b
          for k in warm..<T where s + k < n && k * lanes + lane < y.count {
            let v = Double(y[k * lanes + lane])
            guard v.isFinite else { continue }
            yt += v * Double(t[s + k]); yy += v * v
          }
        }
        return yy > 0 ? Float(yt / yy) : 1
      }
    }

    /// Held-out ESR per start (one value without a population).
    func validate() throws -> [Float] {
      graph.resetRecurrentState()
      let wasCarrying = graph.carryRecurrentState
      graph.carryRecurrentState = false
      defer { graph.carryRecurrentState = wasCarrying }
      // Pooled ESR: total squared error / total target energy over all
      // held-out snippets (a mean of per-batch ratios would let quiet
      // batches dominate).
      var error = [Float](repeating: 0, count: P), energy: Float = 0
      let batches = valStarts.count / B
      let used = o.evalBatches > 0 ? min(o.evalBatches, batches) : batches
      for i in 0..<used {
        let k = (i * batches / max(used, 1)) * B
        graph.clearComputationGraph()
        let (batchLoss, perStart, batchEnergy) = try loss(
          Array(valStarts[k..<(k + B)]), carried: false, training: false)
        if let perStart {
          let frames = try perStart.realize(frames: T)
          for (j, v) in frames.enumerated() { error[j % P] += v * batchEnergy }
        } else {
          error[0] += try batchLoss.realize(frames: T).reduce(0, +) * batchEnergy
        }
        energy += batchEnergy
      }
      graph.resetRecurrentState()
      return error.map { $0 / max(energy, 1e-12) }
    }

    /// Writes the current weights of `starts` (all of them by default) over the
    /// saved ones: each start keeps its own best.
    var saved: [String: [Float]] = [:]
    func save(_ starts: [Int]? = nil) throws {
      for info in learnables {
        guard let file = info.file else { continue }
        let current = perStart(store.data(info.name))
        var data = saved[info.name] ?? current
        if P == 1 { data = current } else { for s in starts ?? Array(0..<P) { data[s] = current[s] } }
        saved[info.name] = data
        let dest = URL(fileURLWithPath: file, relativeTo: patchDir).standardizedFileURL
        try writeTensorJSON(info.shape, data, to: dest)
        WeightFiles.invalidate(dest)
      }
    }

    var rng = SystemRandomNumberGenerator()
    // One Adam per `@lr` scale (e.g. a slow FIR beside a fast LSTM).
    var optimizers: [(scale: Float, adam: Adam)] = []
    var bests = [Float](repeating: .infinity, count: P)
    var frozen = Set<Int>()  // starts whose gradients went non-finite
    var skipped = 0
    var streamPos: [Int] = []
    var inStream = 0  // position within the current stream (0 starts a new one)
    let t0 = Date()
    if !o.initGain.isEmpty {
      let gains = try gainEstimate()
      guard let leaf = store.leaves[o.initGain], let data = leaf.getData() else {
        throw TrainProtocolError("--init-gain \(o.initGain): no such learnable")
      }
      var current = perStart(data)
      guard current.count == P else { throw TrainProtocolError("--init-gain \(o.initGain) is not a (learn ...) scalar") }
      for (s, g) in gains.enumerated() where g.isFinite && g != 0 {
        current[s] += log(abs(g))
        if g < 0 { polarity[s] = -polarity[s] }
      }
      leaf.updateDataLazily(P > 1 ? perLane(current) : current)
      if P > 1 {
        try writePolarity(polarity, to: polarityURL)
        print("population polarity: " + polarity.map { $0 < 0 ? "-1" : "1" }.joined(separator: " "))
      } else if let g = gains.first, g.isFinite, g != 0 {
        print(String(format: "initial output gain x%.4g%@", abs(g), g < 0 ? " (the target has the opposite polarity)" : ""))
      }
    }
    func report(_ label: String, _ v: [Float]) {
      if P > 1 { print("population \(label): " + v.map { String(format: "%.4f", $0) }.joined(separator: " ")) }
    }
    let initials = try validate()
    func finiteMin(_ v: [Float]) -> Float { v.filter(\.isFinite).min() ?? .nan }
    let initial = finiteMin(initials)
    // Each start's saved weights start as its starting values: a start that
    // never improves keeps them.
    for info in learnables { saved[info.name] = perStart(store.data(info.name)) }
    bests = initials.map { $0.isFinite ? $0 : .infinity }
    for info in learnables where info.file == nil {
      FileHandle.standardError.write(Data("train-effect: warning: learnable \(info.name) has no @file; its trained values will not be saved\n".utf8))
    }
    print(String(format: "initial held-out ESR %.4f", initial))
    // The starting weights compete too: a run that only gets worse (a too-high
    // learning rate, an unstable filter) keeps what it started from.
    report("initial", initials)
    if initial.isFinite { try save() }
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
      let (lossNode, _, _) = try loss(streamPos, carried: inStream > 0, training: true)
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
      let finite: Bool
      var restore: [(Tensor, [Float])] = []
      if P > 1 {
        // Tie each start's lanes: every lane gets the start's summed gradient,
        // so Adam moves all copies of a value together. A start driven out of
        // its working range must not stop the others: freeze it (its Adam
        // moments are no longer finite) and train the rest.
        for leaf in store.leaves.values {
          guard let g = leaf.grad?.getData(), g.count == P * B else { continue }
          let sums = (0..<P).map { s in g[(s * B)..<((s + 1) * B)].reduce(0, +) }
          for s in 0..<P where !sums[s].isFinite { frozen.insert(s) }
          leaf.grad = Tensor(perLane(sums))
        }
        finite = frozen.count < P
        if !frozen.isEmpty {
          restore = store.leaves.values.compactMap { leaf in leaf.getData().map { (leaf, $0) } }
        }
      } else {
        let gradientsFinite = store.leaves.values.allSatisfy { $0.grad?.getData()?.allSatisfy(\.isFinite) ?? true }
        finite = l.isFinite && gradientsFinite
      }
      if !finite { skipped += 1 }
      for (scale, adam) in optimizers {
        adam.lr = o.lr * scale * decay
        if finite { adam.step() }
        adam.zeroGrad()
      }
      for (leaf, before) in restore {
        guard var after = leaf.getData() else { continue }
        for s in frozen { for j in (s * B)..<((s + 1) * B) { after[j] = before[j] } }
        leaf.updateDataLazily(after)
      }
      streamPos = streamPos.map { $0 + T }
      inStream = (inStream + 1) % o.stream
      if step % o.evalEvery == o.evalEvery - 1 || step == o.steps - 1 {
        let vs = try validate()
        inStream = 0  // validation reset the carried state: start fresh streams
        let improved = (0..<P).filter { vs[$0] < bests[$0] }
        for s in improved { bests[s] = vs[s] }
        if !improved.isEmpty { try save(improved) }
        report("held-out", vs)
        print(String(format: "step %d train %.4f held-out %.4f best %.4f  %.1fs",
                     step + 1, l, finiteMin(vs), bests.min() ?? .infinity, Date().timeIntervalSince(t0)))
      }
    }
    report("best", bests)
    if !frozen.isEmpty { print("population frozen (non-finite gradients): " + frozen.sorted().map(String.init).joined(separator: " ")) }
    if skipped > 0 {
      print("warning: skipped \(skipped) step(s) whose loss or gradients were not finite")
    }
    let best = bests.min() ?? .infinity
    if best.isFinite {
      print("saved best weights (held-out ESR \(String(format: "%.4f", best))) to \(learnables.compactMap(\.file).joined(separator: ", "))")
    } else {
      print("warning: held-out ESR never became finite; weights were not saved")
    }
    return (initial, best)
  }
}


/// A population's per-start output polarity (±1), as a JSON array.
func loadPolarity(_ url: URL) throws -> [Float] {
  let raw = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
  guard let values = raw as? [NSNumber] else { throw TrainProtocolError("\(url.path): expected an array of ±1") }
  return values.map { $0.floatValue < 0 ? -1 : 1 }
}

func writePolarity(_ polarity: [Float], to url: URL) throws {
  try JSONSerialization.data(withJSONObject: polarity.map { Int($0) }).write(to: url, options: .atomic)
}
