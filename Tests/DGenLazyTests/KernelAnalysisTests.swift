import XCTest
@testable import DGenLazy
@testable import DGen

final class KernelAnalysisTests: DGenTestCase {

  override func setUp() {
    super.setUp()
    DGenConfig.sampleRate = 44100.0
    LazyGraphContext.reset()
  }

  override func tearDown() {
    DGenConfig.sampleRate = 44100.0
    super.tearDown()
  }

  // MARK: - Tensor Analysis

  func testAnalyzeSimpleTensor() throws {
    let a = Tensor([1, 2, 3, 4])
    let b = Tensor([5, 6, 7, 8])
    let c = (a + b).sum()
    let analysis = try c.analyze()

    XCTAssertGreaterThan(analysis.kernelCount, 0)
    XCTAssertGreaterThan(analysis.work, 0)
    XCTAssertGreaterThan(analysis.memoryBytes, 0)
    XCTAssertFalse(analysis.includesBackward)
    print("Simple tensor - Kernels: \(analysis.kernelCount), Work: \(analysis.work), Span: \(analysis.span), Memory: \(analysis.memoryBytes) bytes")
  }

  func testAnalyzeBackward() throws {
    // Forward-only analysis
    let w1 = Tensor([1, 2, 3, 4], requiresGrad: true)
    let fwdLoss = (w1 * 2.0).sum()
    let fwdAnalysis = try fwdLoss.analyze(backward: false)
    XCTAssertFalse(fwdAnalysis.includesBackward)
    XCTAssertGreaterThan(fwdAnalysis.kernelCount, 0)

    // Backward analysis (need fresh graph)
    LazyGraphContext.reset()
    let w2 = Tensor([1, 2, 3, 4], requiresGrad: true)
    let bwdLoss = (w2 * 2.0).sum()
    let bwdAnalysis = try bwdLoss.analyze(backward: true)
    XCTAssertTrue(bwdAnalysis.includesBackward)
    XCTAssertGreaterThan(bwdAnalysis.kernelCount, 0)

    // Backward should have at least as many kernels or more work
    XCTAssertGreaterThanOrEqual(bwdAnalysis.work, fwdAnalysis.work)

    print("Forward - Kernels: \(fwdAnalysis.kernelCount), Work: \(fwdAnalysis.work)")
    print("Backward - Kernels: \(bwdAnalysis.kernelCount), Work: \(bwdAnalysis.work)")
  }

  func testSharedMulConsumedByTwoSumAxisBackward() throws {
    LazyGraphContext.reset()

    let x = Tensor.param([2, 3], data: [0.2, -0.4, 0.7, 1.1, -0.3, 0.5])
    let y = Tensor([[1.5, -2.0, 0.25], [-0.75, 0.5, 3.0]])

    let z = x * y
    let colSums = z.sum(axis: 0)
    let rowSums = z.sum(axis: 1)
    let loss = colSums.sum() + rowSums.sum()

    _ = try loss.backward(frameCount: 1)

    guard let grad = x.grad?.getData() else {
      XCTFail("Expected gradient data for x")
      return
    }
    let yData = y.getData() ?? []
    XCTAssertEqual(grad.count, yData.count)

    // loss = sum(z) + sum(z) => dloss/dx = 2 * y
    for i in 0..<min(grad.count, yData.count) {
      XCTAssertEqual(grad[i], 2.0 * yData[i], accuracy: 1e-4, "Mismatch at index \(i)")
    }
  }

  // MARK: - Signal Analysis

  func testAnalyzeSignal() throws {
    DGenConfig.sampleRate = 1000.0
    let freq = Signal.param(100.0)
    let phase = Signal.phasor(freq)
    let wave = sin(phase * 2 * .pi)
    let analysis = try wave.analyze(frames: 64)

    XCTAssertGreaterThan(analysis.kernelCount, 0)
    XCTAssertGreaterThan(analysis.work, 0)
    XCTAssertGreaterThan(analysis.span, 0)
    XCTAssertFalse(analysis.includesBackward)
    print("Signal - Kernels: \(analysis.kernelCount), Work: \(analysis.work), Span: \(analysis.span)")
  }

  func testDumpTensorPhasorKernel() throws {
    DGenConfig.sampleRate = 1000.0
    let previousKernelPath = DGenConfig.kernelOutputPath
    let kernelPath = "/tmp/tensor_phasor_simple.metal"
    DGenConfig.kernelOutputPath = kernelPath
    defer {
      DGenConfig.kernelOutputPath = previousKernelPath
    }

    LazyGraphContext.reset()

    let freqs = Tensor([100.0, 200.0, 300.0, 400.0])
    let phases = Signal.statefulPhasor(freqs)
    let signal = sin(phases * 2.0 * Float.pi).sum()

    _ = try signal.realize(frames: 64)

    let kernelSource = try String(contentsOfFile: kernelPath, encoding: .utf8)
    XCTAssertTrue(kernelSource.contains("kernel void"))
    // Stateful tensor phasor should dispatch one thread per tensor element
    // and loop sequentially over frames inside that thread.
    XCTAssertTrue(kernelSource.contains("// KERNEL 0\n// FrameOrder: sequential"))
    XCTAssertTrue(kernelSource.contains("if (id >= 0 && id < (uint)(4))"))
    XCTAssertTrue(kernelSource.contains("for (uint i = 0; i < frameCount; i += 1)"))
    print("Wrote tensor-phasor kernel dump to \(kernelPath)")
  }

  func testDumpSignalTensorPhasorKernel() throws {
    DGenConfig.sampleRate = 1000.0
    let previousKernelPath = DGenConfig.kernelOutputPath
    let kernelPath = "/tmp/signal_tensor_phasor_simple.metal"
    DGenConfig.kernelOutputPath = kernelPath
    defer {
      DGenConfig.kernelOutputPath = previousKernelPath
    }

    LazyGraphContext.reset()

    let baseFreq = Signal.accum(
      Signal.constant(1.0),
      reset: 0.0,
      min: 100.0,
      max: 200.0
    )
    let harmonicIndices = Tensor([1.0, 2.0, 3.0, 4.0])
    let freqs = harmonicIndices * baseFreq
    let phases = Signal.statefulPhasor(freqs)
    let signal = sin(phases * 2.0 * Float.pi).sum()

    _ = try signal.realize(frames: 64)

    let kernelSource = try String(contentsOfFile: kernelPath, encoding: .utf8)
    XCTAssertTrue(kernelSource.contains("kernel void"))
    XCTAssertTrue(kernelSource.contains("// KERNEL 0\n// FrameOrder: sequential"))
    XCTAssertTrue(kernelSource.contains("if (id >= 0 && id < (uint)(4))"))
    XCTAssertTrue(kernelSource.contains("for (uint i = 0; i < frameCount; i += 1)"))
    print("Wrote signal-tensor phasor kernel dump to \(kernelPath)")
  }

  func testForwardTimeVaryingCutoffBiquadKernelAvoidsSerializingControlFrames() throws {
    DGenConfig.sampleRate = 24_000.0
    DGenConfig.maxFrameCount = 16_384
    let previousKernelPath = DGenConfig.kernelOutputPath
    let kernelPath = "/tmp/time_varying_cutoff_biquad_noise.metal"
    DGenConfig.kernelOutputPath = kernelPath
    defer {
      DGenConfig.kernelOutputPath = previousKernelPath
      DGenConfig.maxFrameCount = 4096
    }

    LazyGraphContext.reset()

    let frames = 16_384
    let controlFrames = 64
    let cutoffData = (0..<controlFrames).map { i in
      250.0 + (Float(i) / Float(max(1, controlFrames - 1))) * 8_000.0
    }
    let cutoffFrames = Tensor(cutoffData)

    let playhead = Signal.phasor(DGenConfig.sampleRate / Float(frames)) * Float(controlFrames - 1)
    let cutoff = cutoffFrames.peek(playhead)

    let filteredNoise = Signal.noise().biquad(
      cutoff: cutoff,
      resonance: Signal.constant(0.707),
      gain: Signal.constant(1.0),
      mode: Signal.constant(0.0)
    )

    // Force a compiled realization so kernel dumping runs.
    _ = try filteredNoise.realize(frames: frames)

    let kernelSource = try String(contentsOfFile: kernelPath, encoding: .utf8)
    XCTAssertTrue(kernelSource.contains("kernel void"))

    // Known bad shape: a sequential kernel with only one active thread serializing
    // frameCount * 64 work, where 64 is the control-frame dimension.
    let hasPathologicalSerialization =
      kernelSource.contains("DispatchMode: perFrameScaled(64)")
      && kernelSource.contains("if (id >= 0 && id < (uint)(1))")
      && kernelSource.contains("for (uint i = 0; i < t")
      && kernelSource.contains("frameCount + _frameIndex")

    XCTAssertFalse(
      hasPathologicalSerialization,
      "Forward-only time-varying cutoff biquad should not serialize frameCount * 64 work in one thread. See \(kernelPath)."
    )
  }

  func testBackwardTimeVaryingCutoffBiquadKernelAvoidsSerializingControlFrames() throws {
    DGenConfig.sampleRate = 24_000.0
    DGenConfig.maxFrameCount = 16_384
    let previousKernelPath = DGenConfig.kernelOutputPath
    let kernelPath = "/tmp/time_varying_cutoff_biquad_noise_backward.metal"
    DGenConfig.kernelOutputPath = kernelPath
    defer {
      DGenConfig.kernelOutputPath = previousKernelPath
      DGenConfig.maxFrameCount = 4096
    }

    LazyGraphContext.reset()

    let frames = 16_384
    let controlFrames = 64
    let cutoffData = (0..<controlFrames).map { i in
      250.0 + (Float(i) / Float(max(1, controlFrames - 1))) * 8_000.0
    }
    let cutoffFrames = Tensor(cutoffData)
    let cutoffScale = Signal.param(1.0)

    let playhead = Signal.phasor(DGenConfig.sampleRate / Float(frames)) * Float(controlFrames - 1)
    let cutoff = cutoffFrames.peek(playhead) * cutoffScale

    let filteredNoise = Signal.noise().biquad(
      cutoff: cutoff,
      resonance: Signal.constant(0.707),
      gain: Signal.constant(1.0),
      mode: Signal.constant(0.0)
    )
    let loss = mse(filteredNoise, Signal.constant(0.0))

    _ = try loss.backward(frames: frames)

    let kernelSource = try String(contentsOfFile: kernelPath, encoding: .utf8)
    XCTAssertTrue(kernelSource.contains("kernel void"))

    let hasPathologicalSerialization =
      kernelSource.contains("DispatchMode: perFrameScaled(64)")
      && kernelSource.contains("if (id >= 0 && id < (uint)(1))")
      && kernelSource.contains("for (uint i = 0; i < t")
      && kernelSource.contains("frameCount + _frameIndex")

    XCTAssertFalse(
      hasPathologicalSerialization,
      "Backward time-varying cutoff biquad should avoid serializing frameCount * 64 work in one thread. See \(kernelPath)."
    )
  }

  func testBackwardMixedHarmonicAndTimeVaryingBiquadNoiseKernelAvoidsSerializingControlFrames() throws {
    DGenConfig.sampleRate = 24_000.0
    DGenConfig.maxFrameCount = 16_384
    let previousKernelPath = DGenConfig.kernelOutputPath
    let kernelPath = "/tmp/mixed_harmonic_biquad_noise_backward.metal"
    DGenConfig.kernelOutputPath = kernelPath
    defer {
      DGenConfig.kernelOutputPath = previousKernelPath
      DGenConfig.maxFrameCount = 4096
    }

    LazyGraphContext.reset()

    let frames = 16_384
    let controlFrames = 64
    let harmonics = 32

    let playhead = Signal.phasor(DGenConfig.sampleRate / Float(frames)) * Float(controlFrames - 1)
    let harmonicIndices = Tensor((0..<harmonics).map { Float($0 + 1) })

    let harmonicAmpFrames = Tensor(
      (0..<controlFrames).flatMap { frame in
        let frameNorm = Float(frame) / Float(max(1, controlFrames - 1))
        return (0..<harmonics).map { h in
          let harmonicNorm = Float(h) / Float(max(1, harmonics - 1))
          return 0.1 + 0.9 * max(0.0, 1.0 - abs(frameNorm - harmonicNorm))
        }
      }
    ).reshape([controlFrames, harmonics])

    let gainFrames = Tensor((0..<controlFrames).map { frame in
      let x = Float(frame) / Float(max(1, controlFrames - 1))
      return 0.2 + 0.6 * x
    })

    let cutoffFrames = Tensor((0..<controlFrames).map { i in
      250.0 + (Float(i) / Float(max(1, controlFrames - 1))) * 8_000.0
    })

    let baseF0 = Signal.constant(220.0)
    let harmonicFreqs = harmonicIndices * baseF0
    let harmonicPhases = Signal.statefulPhasor(harmonicFreqs)
    let harmonicSines = sin(harmonicPhases * 2.0 * Float.pi)
    let harmonicAmps = harmonicAmpFrames.peekRow(playhead)
    let harmonicGain = gainFrames.peek(playhead)
    let harmonicOut = (harmonicSines * harmonicAmps).sum() * harmonicGain

    let cutoffScale = Signal.param(1.0)
    let cutoff = cutoffFrames.peek(playhead) * cutoffScale
    let noiseGain = gainFrames.peek(playhead) * 0.1
    let noiseOut = Signal.noise().biquad(
      cutoff: cutoff,
      resonance: Signal.constant(0.707),
      gain: Signal.constant(1.0),
      mode: Signal.constant(0.0)
    ) * noiseGain

    let mixed = harmonicOut + noiseOut
    let loss = mse(mixed, Signal.constant(0.0))

    _ = try loss.backward(frames: frames)

    let kernelSource = try String(contentsOfFile: kernelPath, encoding: .utf8)
    XCTAssertTrue(kernelSource.contains("kernel void"))

    let hasPathologicalSerialization =
      kernelSource.contains("DispatchMode: perFrameScaled(64)")
      && kernelSource.contains("if (id >= 0 && id < (uint)(1))")
      && kernelSource.contains("for (uint i = 0; i < t")
      && kernelSource.contains("frameCount + _frameIndex")

    XCTAssertFalse(
      hasPathologicalSerialization,
      "Mixed harmonic + time-varying biquad noise backward should avoid serializing frameCount * 64 work in one thread. See \(kernelPath)."
    )
  }

  func testPeekBackwardABAnalytics() throws {
    DGenConfig.sampleRate = 4000.0
    DGenConfig.maxFrameCount = 512
    DGenConfig.kernelOutputPath = "/tmp/peek_ab_fixed_upstream.metal"

    let frames = 256
    let controlFrames = 32
    let harmonics = 16

    func buildPeekLoss(w: DGenLazy.Tensor, b: DGenLazy.Tensor) -> Signal {
      let timeRows = (0..<controlFrames).map { [Float($0) / Float(max(1, controlFrames - 1))] }
      let timeTensor = Tensor(timeRows)
      let amps = sigmoid(timeTensor.matmul(w) + b)
      let playhead = Signal.phasor(DGenConfig.sampleRate / Float(frames)) * Float(controlFrames - 1)
      var pred = Signal.constant(0.0)
      for h in 0..<harmonics {
        let amp = amps.peek(playhead, channel: Signal.constant(Float(h)))
        let osc = sin(Signal.phasor(Float(80 + h * 20)) * 2.0 * Float.pi)
        pred = pred + amp * osc
      }
      return mse(pred, Signal.constant(0.0))
    }

    func makeParams() -> (w: DGenLazy.Tensor, b: DGenLazy.Tensor) {
      let w = Tensor.param(
        [1, harmonics],
        data: (0..<harmonics).map { i in
          let x = Float(i) / Float(max(1, harmonics - 1))
          return 0.1 * Foundation.sin(x * 3.0 * Float.pi)
        }
      )
      let b = Tensor.param([1, harmonics], data: [Float](repeating: 0.0, count: harmonics))
      return (w, b)
    }

    // Compile-only analysis pass
    LazyGraphContext.reset()
    let paramsA = makeParams()
    let lossA = buildPeekLoss(w: paramsA.w, b: paramsA.b)
    let analysis = try lossA.analyze(backward: true, frames: frames)

    // Runtime backward pass for gradient magnitude
    LazyGraphContext.reset()
    let paramsB = makeParams()
    let lossB = buildPeekLoss(w: paramsB.w, b: paramsB.b)
    _ = try lossB.backward(frames: frames)

    let gradData = paramsB.w.grad?.getData() ?? []
    let gradL2 = Foundation.sqrt(gradData.reduce(0.0) { $0 + $1 * $1 })
    let gradNZ = gradData.filter { $0 != 0 && $0.isFinite }.count

    let scalarKernels = analysis.kernels.filter { $0.frameOrder == .sequential }
    let scalarWork = scalarKernels.reduce(0) { $0 + $1.work }

    print("=== Peek Backward Analytics ===")
    print(
      "kernels=\(analysis.kernelCount) work=\(analysis.work) span=\(analysis.span) "
        + "scalarKernels=\(scalarKernels.count) scalarWork=\(scalarWork) "
        + "gradL2=\(gradL2) gradNZ=\(gradNZ)"
    )
    print("kernels: /tmp/peek_ab_fixed_upstream.metal")

    XCTAssertGreaterThan(analysis.kernelCount, 0)
    XCTAssertGreaterThan(gradNZ, 0, "Expected non-zero gradients")
  }

  func testPeekRowTensorPhasorKernelAnalytics() throws {
    struct Metrics {
      let analysis: KernelAnalysis
      let gradL2: Float
      let gradNZ: Int
      let kernelPath: String
    }

    let frames = 256
    let controlFrames = 32
    let harmonics = 16
    let twoPi = Float.pi * 2.0
    let harmonicFreqs = (0..<harmonics).map { Float(80 + $0 * 20) }
    let harmonicTensor: DGenLazy.Tensor = Tensor(harmonicFreqs)

    func runVariant(label: String, useTensorPhasor: Bool) throws -> Metrics {
      func buildLoss(
        w: DGenLazy.Tensor,
        b: DGenLazy.Tensor
      ) -> Signal {
        let timeRows = (0..<controlFrames).map { [Float($0) / Float(max(1, controlFrames - 1))] }
        let timeTensor = Tensor(timeRows)  // [controlFrames, 1]
        let amps = sigmoid(timeTensor.matmul(w) + b)  // [controlFrames, harmonics]
        let playhead =
          Signal.phasor(DGenConfig.sampleRate / Float(frames)) * Float(controlFrames - 1)

        let pred: Signal
        if useTensorPhasor {
          let ampsAtTime = amps.peekRow(playhead)  // [harmonics]
          let phases = Signal.statefulPhasor(harmonicTensor)  // [harmonics]
          let sines = sin(phases * twoPi)  // [harmonics]
          pred = (ampsAtTime * sines).sum() * (1.0 / Float(harmonics))
        } else {
          var out = Signal.constant(0.0)
          for h in 0..<harmonics {
            let amp = amps.peek(playhead, channel: Signal.constant(Float(h)))
            let osc = sin(Signal.phasor(harmonicFreqs[h]) * twoPi)
            out = out + amp * osc
          }
          pred = out * (1.0 / Float(harmonics))
        }
        return mse(pred, Signal.constant(0.0))
      }

      DGenConfig.sampleRate = 4000.0
      DGenConfig.maxFrameCount = 512

      let kernelPath = "/tmp/peek_tensor_phasor_\(label).metal"
      DGenConfig.kernelOutputPath = kernelPath

      // Compile-only analysis pass
      LazyGraphContext.reset()
      let wA = Tensor.param(
        [1, harmonics],
        data: (0..<harmonics).map { i in
          let x = Float(i) / Float(max(1, harmonics - 1))
          return 0.1 * Foundation.sin(x * 3.0 * Float.pi)
        }
      )
      let bA = Tensor.param([1, harmonics], data: [Float](repeating: 0.0, count: harmonics))
      let lossA = buildLoss(w: wA, b: bA)
      let analysis = try lossA.analyze(backward: true, frames: frames)

      // Runtime backward pass for grad magnitude
      LazyGraphContext.reset()
      let wB = Tensor.param(
        [1, harmonics],
        data: (0..<harmonics).map { i in
          let x = Float(i) / Float(max(1, harmonics - 1))
          return 0.1 * Foundation.sin(x * 3.0 * Float.pi)
        }
      )
      let bB = Tensor.param([1, harmonics], data: [Float](repeating: 0.0, count: harmonics))
      let lossB = buildLoss(w: wB, b: bB)
      _ = try lossB.backward(frames: frames)

      let gradData = wB.grad?.getData() ?? []
      let gradL2 = Foundation.sqrt(gradData.reduce(0.0) { $0 + $1 * $1 })
      let gradNZ = gradData.filter { $0 != 0 && $0.isFinite }.count

      return Metrics(
        analysis: analysis,
        gradL2: gradL2,
        gradNZ: gradNZ,
        kernelPath: kernelPath
      )
    }

    let scalarLoop = try runVariant(label: "scalar_loop", useTensorPhasor: false)
    let tensorPhasor = try runVariant(label: "peekrow_tensor_phasor", useTensorPhasor: true)

    let scalarLoopScalar = scalarLoop.analysis.kernels.filter { $0.frameOrder == .sequential }
    let tensorPhasorScalar = tensorPhasor.analysis.kernels.filter { $0.frameOrder == .sequential }
    let scalarLoopScalarWork = scalarLoopScalar.reduce(0) { $0 + $1.work }
    let tensorPhasorScalarWork = tensorPhasorScalar.reduce(0) { $0 + $1.work }

    print("=== PeekRow + Tensor Phasor Kernel Analytics ===")
    print(
      "scalar-loop: kernels=\(scalarLoop.analysis.kernelCount) work=\(scalarLoop.analysis.work) span=\(scalarLoop.analysis.span) "
        + "scalarKernels=\(scalarLoopScalar.count) scalarWork=\(scalarLoopScalarWork) "
        + "gradL2=\(scalarLoop.gradL2) gradNZ=\(scalarLoop.gradNZ)"
    )
    print(
      "peekRow+tensorPhasor: kernels=\(tensorPhasor.analysis.kernelCount) work=\(tensorPhasor.analysis.work) span=\(tensorPhasor.analysis.span) "
        + "scalarKernels=\(tensorPhasorScalar.count) scalarWork=\(tensorPhasorScalarWork) "
        + "gradL2=\(tensorPhasor.gradL2) gradNZ=\(tensorPhasor.gradNZ)"
    )
    print("scalar-loop kernels: \(scalarLoop.kernelPath)")
    print("peekRow+tensorPhasor kernels: \(tensorPhasor.kernelPath)")

    XCTAssertGreaterThan(scalarLoop.analysis.kernelCount, 0)
    XCTAssertGreaterThan(tensorPhasor.analysis.kernelCount, 0)
    XCTAssertGreaterThan(scalarLoop.gradNZ, 0)
    XCTAssertGreaterThan(tensorPhasor.gradNZ, 0)
  }

  // MARK: - Per-Kernel Breakdown

  func testKernelBreakdown() throws {
    let a = Tensor([1, 2, 3, 4])
    let b = Tensor([5, 6, 7, 8])
    let c = (a + b).sum()
    let analysis = try c.analyze()

    for kernel in analysis.kernels {
      print("\(kernel.name): frameOrder=\(kernel.frameOrder), work=\(kernel.work), span=\(kernel.span), "
            + "arith=\(kernel.arithmeticOps), trans=\(kernel.transcendentalOps), mem=\(kernel.memoryOps)")
    }

    // At least one kernel should have arithmetic ops
    let hasArith = analysis.kernels.contains { $0.arithmeticOps > 0 }
    XCTAssertTrue(hasArith)
  }

  // MARK: - Memory Consistency

  func testMemorySlots() throws {
    let a = Tensor([1, 2, 3, 4])
    let b = Tensor([5, 6, 7, 8])
    let c = (a + b).sum()
    let analysis = try c.analyze()

    XCTAssertEqual(analysis.memoryBytes, analysis.memorySlots * 4)
    XCTAssertGreaterThan(analysis.memorySlots, 0)
  }

  // MARK: - Graph Cleanup

  func testAnalyzeDoesNotPolluteGraph() throws {
    // analyze() should call clearComputationGraph(), so a second
    // analyze on a fresh graph should also work
    let a = Tensor([1, 2, 3])
    let b = a * 2
    let _ = try b.analyze()

    // Build a new graph on the same context — should not crash
    LazyGraphContext.reset()
    let c = Tensor([4, 5, 6])
    let d = c + 1
    let analysis = try d.analyze()
    XCTAssertGreaterThan(analysis.kernelCount, 0)
  }
}
