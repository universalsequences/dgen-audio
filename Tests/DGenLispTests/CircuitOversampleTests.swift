import DGen
import DGenLazy
import Foundation
import XCTest

@testable import DGenLisp

final class CircuitOversampleTests: DGenTestCase {

  /// Evaluates a `(circuit ...)` with an oscillator/inline signal directly via `realize(frames:)`.
  private func realizeCircuitPatch(_ patch: String, frames: Int, backend: Backend = .c, sampleRate: Float = 48000) throws -> [Float] {
    DGenConfig.backend = backend
    DGenConfig.sampleRate = sampleRate
    DGenConfig.maxFrameCount = frames
    LazyGraphContext.reset()

    let ev = LispEvaluator(sourceDirectory: URL(fileURLWithPath: NSTemporaryDirectory()))
    try ev.evaluate(nodes: parseSource(patch))
    let outSig = try XCTUnwrap(ev.outputs.first?.signal)
    return try outSig.realize(frames: frames)
  }

  private func dftMagnitude(_ x: [Float], freqHz: Double, sampleRate: Double) -> Double {
    let n = x.count
    var re = 0.0, im = 0.0
    for k in 0..<n {
      // Hann window to eliminate spectral leakage on non-bin frequencies
      let w = 0.5 * (1.0 - cos(2.0 * .pi * Double(k) / Double(n)))
      let ang = 2.0 * .pi * freqHz * Double(k) / sampleRate
      re += Double(x[k]) * w * cos(ang)
      im -= Double(x[k]) * w * sin(ang)
    }
    // Coherent gain of Hann window is 0.5 -> scale by 4 / n for peak amplitude
    return 4.0 * hypot(re, im) / Double(n)
  }

  /// Linear RC lowpass (fc = 5000 Hz) at 1x, 2x, 4x oversampling:
  /// - Verifies `T_os = T / os` scaling (cutoff stays at 5000 Hz, not 10kHz/20kHz!)
  /// - Verifies unity DC / passband behavior of the HIIR polyphase resampler
  /// - Verifies reduced bilinear frequency warping near 12 kHz at 2x and 4x.
  func testLinearRCOversamplingPreservesCutoffAndReducesWarping() throws {
    let fs = 48000.0
    let frames = 2048
    // R = 1000 ohm, C = 1 / (2*pi*1000*5000) = 31.8309886e-9 F => exact analog fc = 5000 Hz
    let cVal = 1.0 / (2.0 * .pi * 1000.0 * 5000.0)
    func patch(freq: Double, os: Int) -> String {
      """
      (def x (sin (* 6.283185307179586 (phasor \(freq)))))
      (out (circuit x
        (resistor R1 in out 1000)
        (capacitor C1 out gnd \(cVal))
        :oversample \(os)
        :output out) 1)
      """
    }

    // Check at f = 5000 Hz (exact -3.01 dB = 0.7071) and f = 12000 Hz (exact analog = 1/sqrt(1 + (12/5)^2) = 0.3846)
    let exact5k = 1.0 / sqrt(1.0 + pow(5000.0 / 5000.0, 2))
    let exact12k = 1.0 / sqrt(1.0 + pow(12000.0 / 5000.0, 2))

    var err12k: [Int: Double] = [:]
    for os in [1, 2, 4] {
      let y5k = try realizeCircuitPatch(patch(freq: 5000.0, os: os), frames: frames, backend: .c)
      let y12k = try realizeCircuitPatch(patch(freq: 12000.0, os: os), frames: frames, backend: .c)
      let g5k = dftMagnitude(Array(y5k.dropFirst(512)), freqHz: 5000.0, sampleRate: fs)
      let g12k = dftMagnitude(Array(y12k.dropFirst(512)), freqHz: 12000.0, sampleRate: fs)
      err12k[os] = abs(g12k - exact12k)
      // Cutoff must remain at 5 kHz for all oversample factors (proves T_os = T / os!)
      XCTAssertLessThan(abs(g5k - exact5k), 0.04, "os=\(os): 5kHz gain \(g5k) vs analog \(exact5k)")
      if os >= 2 {
        XCTAssertLessThan(abs(g5k - exact5k), 0.01, "os=\(os): 5kHz gain \(g5k) should closely match analog \(exact5k)")
      }
    }
    // Higher oversampling strictly reduces bilinear warping error at 12 kHz
    XCTAssertLessThan(err12k[2]!, err12k[1]! * 0.35, "2x warping error \(err12k[2]!) should be much smaller than 1x \(err12k[1]!)")
    XCTAssertLessThan(err12k[4]!, err12k[2]! * 0.35, "4x warping error \(err12k[4]!) should be much smaller than 2x \(err12k[2]!)")
  }

  /// Hard antiparallel diode clipper driven by a hot 4700 Hz sine:
  /// 7th harmonic (32.9 kHz) aliases to 15.1 kHz; 9th (42.3 kHz) aliases to 5.7 kHz;
  /// 11th (51.7 kHz) aliases to 3.7 kHz. `:oversample 2` and `:oversample 4` must
  /// dramatically crush these inharmonic foldback spurs on both C and Metal backends.
  func testHardDiodeClipperOversamplingCrushesAliasing() throws {
    let fs = 48000.0
    let frames = 4096
    let f0 = 4700.0

    func patch(os: Int) -> String {
      """
      (def x (* 6.0 (sin (* 6.283185307179586 (phasor \(f0))))))
      (out (circuit x
        (resistor R1 in out 1000)
        (diode D1 out gnd :is 2.52e-9 :nvt 0.045)
        (diode D2 gnd out :is 2.52e-9 :nvt 0.045)
        :oversample \(os)
        :output out) 1)
      """
    }

    // Aliased odd harmonics of 4700 Hz at fs = 48000 Hz:
    // 7*4700 = 32900 -> 15100 Hz; 9*4700 = 42300 -> 5700 Hz; 11*4700 = 51700 -> 3700 Hz
    let aliasFreqs = [15100.0, 5700.0, 3700.0]

    func measureAliasDB(os: Int, backend: Backend) throws -> Double {
      let y = try realizeCircuitPatch(patch(os: os), frames: frames, backend: backend)
      XCTAssertTrue(y.allSatisfy(\.isFinite), "os=\(os) backend=\(backend) produced non-finite samples")
      let seg = Array(y.dropFirst(1024))
      let fund = dftMagnitude(seg, freqHz: f0, sampleRate: fs)
      XCTAssertGreaterThan(fund, 0.3, "os=\(os) lost fundamental")
      let aliasPower = aliasFreqs.reduce(0.0) { acc, fa in
        let m = dftMagnitude(seg, freqHz: fa, sampleRate: fs)
        return acc + m * m
      }
      return 10.0 * log10((aliasPower + 1e-18) / (fund * fund))
    }

    let db1 = try measureAliasDB(os: 1, backend: .c)
    let db2 = try measureAliasDB(os: 2, backend: .c)
    let db4 = try measureAliasDB(os: 4, backend: .c)
    let db2Metal = try measureAliasDB(os: 2, backend: .metal)

    print(String(format: "Diode clipper 4.7kHz aliasing: 1x=%.1f dB, 2x=%.1f dB (metal=%.1f dB), 4x=%.1f dB",
                 db1, db2, db2Metal, db4))
    XCTAssertLessThan(db2, db1 - 15.0, "2x oversampling should cut aliasing by >15 dB (1x=\(db1), 2x=\(db2))")
    XCTAssertLessThan(db4, db1 - 28.0, "4x oversampling should cut aliasing by >28 dB (1x=\(db1), 4x=\(db4))")
    XCTAssertLessThan(abs(db2 - db2Metal), 1.0, "C and Metal 2x oversampling must match (c=\(db2), metal=\(db2Metal))")
  }
}
