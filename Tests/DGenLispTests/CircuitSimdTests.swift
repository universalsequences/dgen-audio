import Foundation
import XCTest

@testable import DGen
@testable import DGenLazy
@testable import DGenLisp

final class CircuitSimdTests: DGenTestCase {

  private func realizeTwoOutputs(
    _ patch: String, frames: Int = 1024, backend: Backend = .c, sampleRate: Float = 48000
  ) throws -> (l: [Float], r: [Float], cSource: String?) {
    DGenConfig.backend = backend
    DGenConfig.sampleRate = sampleRate
    DGenConfig.maxFrameCount = frames
    LazyGraphContext.reset()

    let ev = LispEvaluator(sourceDirectory: URL(fileURLWithPath: NSTemporaryDirectory()))
    try ev.evaluate(nodes: parseSource(patch))
    XCTAssertEqual(ev.outputs.count, 2, "Expected 2 outputs")

    let sorted = ev.outputs.sorted { $0.channel < $1.channel }
    if backend == .c {
      let lazy = LazyGraphContext.current
      for (idx, out) in sorted.enumerated() {
        lazy.addOutput(out.signal, channel: idx)
      }
      let result = try CompilationPipeline.compile(
        graph: lazy.graph, backend: .c, options: .init(frameCount: frames, debug: false))
      let src = result.kernels.map { $0.source }.joined(separator: "\n")
      let kernel = CCompiledKernel(
        source: src, cellAllocations: result.cellAllocations,
        memorySize: result.totalMemorySlots, defaultHostSampleRate: sampleRate)
      try kernel.compileAndLoad()
      defer { kernel.cleanup() }
      let process = try XCTUnwrap(kernel.getProcessFunction())
      let memCount = max(1024, result.totalMemorySlots)
      let mem = UnsafeMutablePointer<Float>.allocate(capacity: memCount)
      mem.initialize(repeating: 0, count: memCount)
      let outL = UnsafeMutablePointer<Float>.allocate(capacity: frames)
      let outR = UnsafeMutablePointer<Float>.allocate(capacity: frames)
      outL.initialize(repeating: 0, count: frames)
      outR.initialize(repeating: 0, count: frames)
      defer { mem.deallocate(); outL.deallocate(); outR.deallocate() }
      DGen.injectTensorData(result: result, memory: mem)
      var ctx = DGenProcessContextV1(sampleRate: sampleRate)
      let outs: [UnsafeMutablePointer<Float>?] = [outL, outR]
      outs.withUnsafeBufferPointer { op in
        withUnsafePointer(to: &ctx) { cp in
          process(nil, op.baseAddress, UInt32(frames), mem, UnsafeRawPointer(cp), nil)
        }
      }
      return (
        Array(UnsafeBufferPointer(start: outL, count: frames)),
        Array(UnsafeBufferPointer(start: outR, count: frames)),
        src
      )
    } else {
      let l = try sorted[0].signal.realize(frames: frames)
      let r = try sorted[1].signal.realize(frames: frames)
      return (l, r, nil)
    }
  }

  private func verifyStereoMatchesScalar(
    name: String, body: String, extraOptions: String = "", tol: Float = 2e-4
  ) throws {
    let scalarPatch = """
      (def xl (* 1.5 (sin (* 6.283185307179586 (phasor 110)))))
      (def xr (* 0.8 (sin (* 6.283185307179586 (phasor 430)))))
      (def yl (circuit xl \(body) \(extraOptions) :output out))
      (def yr (circuit xr \(body) \(extraOptions) :output out))
      (out yl 1)
      (out yr 2)
      """
    let simdPatch = """
      (def xl (* 1.5 (sin (* 6.283185307179586 (phasor 110)))))
      (def xr (* 0.8 (sin (* 6.283185307179586 (phasor 430)))))
      (def (yl yr) (circuit (tuple xl xr) \(body) \(extraOptions) :output out))
      (out yl 1)
      (out yr 2)
      """
    let sc = try realizeTwoOutputs(scalarPatch, frames: 512, backend: .c)
    let sm = try realizeTwoOutputs(simdPatch, frames: 512, backend: .c)

    let cSrc = try XCTUnwrap(sm.cSource)
    XCTAssertTrue(cSrc.contains("float32x4_t _u0"), "\(name): expected NEON float32x4_t Newton codegen")
    XCTAssertTrue(cSrc.contains("vmaxvq_u32(_notConv)"), "\(name): expected NEON early-convergence check")

    let maxErrL = zip(sc.l, sm.l).map { abs($0 - $1) }.max() ?? 0
    let maxErrR = zip(sc.r, sm.r).map { abs($0 - $1) }.max() ?? 0
    let rmsL = sqrt(sm.l.map { $0 * $0 }.reduce(0, +) / Float(sm.l.count))
    let rmsR = sqrt(sm.r.map { $0 * $0 }.reduce(0, +) / Float(sm.r.count))
    XCTAssertTrue(sm.l.allSatisfy(\.isFinite) && sm.r.allSatisfy(\.isFinite), "\(name): non-finite SIMD output")
    XCTAssertGreaterThan(rmsL, 1e-3, "\(name): silent L output")
    XCTAssertGreaterThan(rmsR, 1e-3, "\(name): silent R output")
    XCTAssertLessThan(maxErrL, tol, "\(name) L SIMD vs scalar max diff \(maxErrL) (rms \(rmsL))")
    XCTAssertLessThan(maxErrR, tol, "\(name) R SIMD vs scalar max diff \(maxErrR) (rms \(rmsR))")
  }

  /// Verifies NEON `float32x4_t` stereo circuits match scalar mono circuits across
  /// triode, diodes, saturating transformer+hysteresis, JFET, OTA, and op-amp.
  func testNeonStereoMatchesScalarAcrossAllDeviceTypes() throws {
    try verifyStereoMatchesScalar(
      name: "triode",
      body: """
        (supply vs 300.0)
        (capacitor Cin in b 22e-9)
        (resistor Rg b gnd 1e6)
        (resistor Rgs b g 68e3)
        (triode V g pl k)
        (resistor Rk k gnd 1500)
        (capacitor Ck k gnd 22e-6)
        (resistor Rp vs pl 100e3)
        (capacitor Cout pl out 22e-9)
        (resistor RL out gnd 1e6)
        """,
      tol: 5e-3)

    try verifyStereoMatchesScalar(
      name: "diode-clipper-2x",
      body: """
        (resistor R1 in out 1000)
        (diode D1 out gnd :is 2.52e-9 :nvt 0.045)
        (diode D2 gnd out :is 2.52e-9 :nvt 0.045)
        """,
      extraOptions: ":oversample 2",
      tol: 5e-4)

    try verifyStereoMatchesScalar(
      name: "transformer-hysteresis",
      body: """
        (resistor Rs in p 600)
        (transformer T p gnd out gnd :l 0.8 :ratio 1.0 :isat 0.002 :rw 40 :rc 10000 :hys 0.12)
        (resistor RL out gnd 10000)
        """,
      tol: 1e-3)

    try verifyStereoMatchesScalar(
      name: "jfet-cs",
      body: """
        (supply vs 18.0)
        (capacitor Cin in g 100e-9)
        (resistor Rg g gnd 1e6)
        (jfet J g d s :beta 1.5e-3 :vp 2.2 :lambda 0.01)
        (resistor Rd vs d 10e3)
        (resistor Rs s gnd 1800)
        (capacitor Cs s gnd 22e-6)
        (capacitor Cout d out 100e-9)
        (resistor RL out gnd 100e3)
        """,
      tol: 2e-3)

    try verifyStereoMatchesScalar(
      name: "ota-lowpass",
      body: """
        (ota U in out out :gm 0.002 :vt 0.026)
        (capacitor C1 out gnd 100e-9)
        (resistor Rleak out gnd 1e6)
        """,
      tol: 5e-4)

    try verifyStereoMatchesScalar(
      name: "opamp-noninv",
      body: """
        (capacitor Cin in pp 22e-9)
        (resistor Rb pp gnd 1e6)
        (opamp U pp m out :sr 0.5e6 :gbw 1e6 :vmax 3.5)
        (resistor Rf m out 10000)
        (capacitor Cf m out 100e-12 :method euler)
        (resistor R1 m gnd 1000)
        """,
      tol: 2e-3)
  }

  /// Driving L hard while R is silent must produce zero crosstalk on R.
  func testNeonStereoHasZeroCrosstalk() throws {
    let patch = """
      (def xl (* 8.0 (sin (* 6.283185307179586 (phasor 80)))))
      (def xr 0.0)
      (def (yl yr) (circuit (tuple xl xr)
        (resistor R1 in out 1000)
        (diode D1 out gnd :is 2.52e-9 :nvt 0.045)
        (diode D2 gnd out :is 2.52e-9 :nvt 0.045)
        :output out))
      (out yl 1)
      (out yr 2)
      """
    let res = try realizeTwoOutputs(patch, frames: 512, backend: .c)
    let peakL = res.l.map { abs($0) }.max() ?? 0
    let peakR = res.r.map { abs($0) }.max() ?? 0
    XCTAssertGreaterThan(peakL, 0.5, "L should be loud")
    XCTAssertLessThan(peakR, 1e-6, "R must have zero crosstalk from L (got \(peakR))")
  }

  /// Multi-channel tuple circuits must also work identically on the Metal backend.
  func testStereoTupleWorksOnMetalBackend() throws {
    let patch = """
      (def xl (* 2.0 (sin (* 6.283185307179586 (phasor 220)))))
      (def xr (* 1.0 (sin (* 6.283185307179586 (phasor 660)))))
      (def (yl yr) (circuit (tuple xl xr)
        (resistor R1 in out 1000)
        (diode D1 out gnd :is 2.52e-9 :nvt 0.045)
        (diode D2 gnd out :is 2.52e-9 :nvt 0.045)
        :output out))
      (out yl 1)
      (out yr 2)
      """
    let cRes = try realizeTwoOutputs(patch, frames: 512, backend: .c)
    let mRes = try realizeTwoOutputs(patch, frames: 512, backend: .metal)
    let errL = zip(cRes.l, mRes.l).map { abs($0 - $1) }.max() ?? 0
    let errR = zip(cRes.r, mRes.r).map { abs($0 - $1) }.max() ?? 0
    XCTAssertLessThan(errL, 5e-4, "C NEON vs Metal L diff \(errL)")
    XCTAssertLessThan(errR, 5e-4, "C NEON vs Metal R diff \(errR)")
  }
}
