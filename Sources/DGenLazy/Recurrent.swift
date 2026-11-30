import DGen

// MARK: - Recurrent building blocks (audio-rate RNNs trained with BPTT)

// sigmoid(SignalTensor) and SignalTensor.matmul live in Promotion.swift.

/// Neural Amp Modeler-style LSTM: stacked LSTM layers over a mono input stream,
/// then a linear head. One independent recurrence per batch lane.
///
/// Gate order matches NAM (i, f, g, o): `c' = f*c + i*g`, `h' = o*tanh(c')`.
/// Weights are `Tensor` params so any `Optimizer` trains them.
public final class LSTMModel {
  public struct Layer {
    public let wx: Tensor  // [in, 4H]
    public let wh: Tensor  // [H, 4H]
    public let b: Tensor  // [1, 4H]
    public init(wx: Tensor, wh: Tensor, b: Tensor) {
      self.wx = wx
      self.wh = wh
      self.b = b
    }
  }
  public let hidden: Int
  public let layers: [Layer]
  public let headW: Tensor  // [H, 1]
  public let headB: Tensor  // [1, 1]

  public var parameters: [Tensor] {
    layers.flatMap { [$0.wx, $0.wh, $0.b] } + [headW, headB]
  }

  /// Parameter names, shared with `FusedLSTM` and checkpoints.
  public static func paramName(layer: Int, _ part: String) -> String { "l\(layer).\(part)" }

  /// Uniform(-1/sqrt(H), 1/sqrt(H)) init like torch.nn.LSTM, forget bias +1,
  /// keyed like `snapshot()`. The single source of initial weights for both
  /// the graph model and `FusedLSTM`, so the two start identical per seed.
  public static func initialParams(hidden: Int, layers: Int, inputSize: Int = 1, seed: UInt64)
    -> [String: [Float]]
  {
    var rng = WeightInitRNG(seed)
    let s = 1 / Float(hidden).squareRoot()
    func u(_ n: Int) -> [Float] { (0..<n).map { _ in rng.uniform(-s, s) } }
    var p: [String: [Float]] = [:]
    for l in 0..<layers {
      let inp = l == 0 ? inputSize : hidden
      var bias = u(4 * hidden)
      for j in hidden..<(2 * hidden) { bias[j] += 1 }
      p[paramName(layer: l, "b")] = bias
      p[paramName(layer: l, "wx")] = u(inp * 4 * hidden)
      p[paramName(layer: l, "wh")] = u(hidden * 4 * hidden)
    }
    p["head.w"] = u(hidden)
    p["head.b"] = [0]
    return p
  }

  /// A model over weights supplied by the caller (e.g. a patch's learnable
  /// tensors, or constant tensors loaded from trained weight files).
  public init(hidden: Int, layers: [Layer], headW: Tensor, headB: Tensor) {
    self.hidden = hidden
    self.layers = layers
    self.headW = headW
    self.headB = headB
  }

  public init(hidden: Int, layers numLayers: Int = 1, inputSize: Int = 1, seed: UInt64 = 1) {
    self.hidden = hidden
    let p = LSTMModel.initialParams(hidden: hidden, layers: numLayers, inputSize: inputSize, seed: seed)
    layers = (0..<numLayers).map { l in
      let inp = l == 0 ? inputSize : hidden
      return Layer(
        wx: Tensor.param([inp, 4 * hidden], data: p[LSTMModel.paramName(layer: l, "wx")]),
        wh: Tensor.param([hidden, 4 * hidden], data: p[LSTMModel.paramName(layer: l, "wh")]),
        b: Tensor.param([1, 4 * hidden], data: p[LSTMModel.paramName(layer: l, "b")]))
    }
    headW = Tensor.param([hidden, 1], data: p["head.w"])
    headB = Tensor.param([1, 1], data: p["head.b"])
  }

  /// Load weights from a flat name->values map (as produced by `snapshot`).
  public func load(_ values: [String: [Float]]) {
    for (name, t) in namedParameters { if let v = values[name] { t.updateDataLazily(v) } }
  }

  public var namedParameters: [(String, Tensor)] {
    var out: [(String, Tensor)] = []
    for (i, l) in layers.enumerated() {
      out += [
        (LSTMModel.paramName(layer: i, "wx"), l.wx), (LSTMModel.paramName(layer: i, "wh"), l.wh),
        (LSTMModel.paramName(layer: i, "b"), l.b),
      ]
    }
    return out + [("head.w", headW), ("head.b", headB)]
  }

  public func snapshot() -> [String: [Float]] {
    Dictionary(uniqueKeysWithValues: namedParameters.map { ($0.0, $0.1.getData() ?? []) })
  }

  /// Run the model over `x` ([B] lanes, one sample per frame). Returns [B].
  public func callAsFunction(_ x: SignalTensor) -> SignalTensor {
    precondition(x.shape.count == 1, "LSTMModel input must be [B]")
    let bsz = x.shape[0], h = hidden
    var inp = x.reshape([bsz, 1])
    for l in layers {
      let hState = TensorHistory(shape: [bsz, h], requiresGrad: true)
      let cState = TensorHistory(shape: [bsz, h], requiresGrad: true)
      let hPrev = hState.read(), cPrev = cState.read()
      let bias = SignalTensor.lift(l.b.expand([bsz, 4 * h]))
      let z = (try! inp.matmul(l.wx)) + (try! hPrev.matmul(l.wh)) + bias
      let i = sigmoid(z.shrink([nil, (0, h)]))
      let f = sigmoid(z.shrink([nil, (h, 2 * h)]))
      let g = DGenLazy.tanh(z.shrink([nil, (2 * h, 3 * h)]))
      let o = sigmoid(z.shrink([nil, (3 * h, 4 * h)]))
      let c = cState.write(f * cPrev + i * g)
      inp = hState.write(o * DGenLazy.tanh(c))
    }
    let y = (try! inp.matmul(headW)) + SignalTensor.lift(headB.expand([bsz, 1]))
    return y.reshape([bsz])
  }
}

/// SplitMix64 for reproducible weight init (module-internal so it never
/// shadows DGenLisp's own SplitMix64).
struct WeightInitRNG {
  var state: UInt64
  init(_ seed: UInt64) { state = seed }
  mutating func next() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
  mutating func uniform(_ lo: Float, _ hi: Float) -> Float {
    lo + (hi - lo) * Float(next() >> 40) / Float(1 << 24)
  }
}

extension SignalTensor {
  /// Per-lane sliding window: for a [B] signal, a [B, size] tensor whose row b
  /// holds lane b's last `size` samples (oldest first, current last), i.e.
  /// `Signal.buffer(size:)` per lane. An FIR is `(window * taps).sum(axis: 1)`
  /// with time-reversed taps.
  public func buffer(size: Int) -> SignalTensor {
    precondition(shape.count == 1, "per-lane buffer needs a [B] signal, got \(shape)")
    let nodeId = graph.graph.bufferView(self.nodeId, size: size, lanes: shape[0])
    return SignalTensor(nodeId: nodeId, graph: graph, shape: [shape[0], size], requiresGrad: self.requiresGrad)
  }
}
