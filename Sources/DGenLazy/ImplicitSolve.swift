import DGen

// MARK: - Stop-gradient and implicit solves

extension Signal {
  /// Identity forward; no gradient flows back through this value.
  public func detach() -> Signal {
    Signal(nodeId: graph.node(.detach, [nodeId]), graph: graph, requiresGrad: false)
  }
}

extension SignalTensor {
  /// Identity forward; no gradient flows back through this value.
  public func detach() -> SignalTensor {
    SignalTensor(nodeId: graph.node(.detach, [nodeId]), graph: graph, shape: shape, requiresGrad: false)
  }
}

extension Tensor {
  /// Identity forward; no gradient flows back through this value.
  public func detach() -> Tensor {
    Tensor(nodeId: graph.node(.detach, [nodeId]), graph: graph, shape: shape, requiresGrad: false)
  }
}

/// Solves f(y) = 0 per sample by Newton's method and returns y with exact
/// implicit-function-theorem gradients: dy/dθ = −(∂f/∂θ) / (∂f/∂y).
///
/// This is the building block for differentiable white-box circuit models,
/// where nonlinear elements (diodes, tubes) make each sample an implicit
/// equation. The Newton iterations run with gradients detached, so backprop
/// never unrolls them; one final step `y − f(y) / detach(f'(y))` from the
/// converged (detached) point leaves the value unchanged and carries exactly
/// the implicit gradient into every parameter `f` depends on, including
/// recurrent state read through histories.
///
/// - Parameters:
///   - initial: starting guess (for example the previous sample's solution).
///   - iterations: Newton steps; a handful suffices from a good guess.
///   - f: the residual, built from `y` and any parameters/state.
///   - dfdy: its derivative with respect to `y`.
public func implicitSolve(
  initial: Signal, iterations: Int = 4, f: (Signal) -> Signal, dfdy: (Signal) -> Signal
) -> Signal {
  var y = initial.detach()
  for _ in 0..<iterations {
    y = (y - f(y) / dfdy(y)).detach()
  }
  return y - f(y) / dfdy(y).detach()
}

/// Per-lane `implicitSolve` (each element solves its own scalar equation).
public func implicitSolve(
  initial: SignalTensor, iterations: Int = 4, f: (SignalTensor) -> SignalTensor,
  dfdy: (SignalTensor) -> SignalTensor
) -> SignalTensor {
  var y = initial.detach()
  for _ in 0..<iterations {
    y = (y - f(y) / dfdy(y)).detach()
  }
  return y - f(y) / dfdy(y).detach()
}

extension LazyGraph {
  /// Creates a constant node in this graph and returns its NodeID.
  public func constantNode(_ value: Float) -> NodeID {
    node(.constant(value), [])
  }

  /// Creates an inline converging circuit Newton solver (detached) returning one
  /// `SignalTensor` per distinct port (batched mode).
  public func circuitNewtonBatched(
    spec: CircuitNewtonSpec, inputs: [NodeID], shape: Shape
  ) -> [SignalTensor] {
    let newtonId = node(.circuitNewton(spec), inputs)
    var out: [SignalTensor] = [SignalTensor(nodeId: newtonId, graph: self, shape: shape)]
    for p in 1..<spec.outputCount {
      let portId = node(.circuitNewtonPort(p), [newtonId])
      out.append(SignalTensor(nodeId: portId, graph: self, shape: shape))
    }
    return out
  }

  /// Creates an inline converging circuit Newton solver (detached) returning one
  /// scalar `Signal` per output (mono or multi-lane SIMD tuple mode).
  public func circuitNewtonScalar(
    spec: CircuitNewtonSpec, inputs: [NodeID]
  ) -> [Signal] {
    let newtonId = node(.circuitNewton(spec), inputs)
    var out: [Signal] = [Signal(nodeId: newtonId, graph: self)]
    for p in 1..<spec.outputCount {
      let portId = node(.circuitNewtonPort(p), [newtonId])
      out.append(Signal(nodeId: portId, graph: self))
    }
    return out
  }
}
