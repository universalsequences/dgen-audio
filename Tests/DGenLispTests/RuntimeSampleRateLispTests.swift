import DGenLazy
import XCTest

@testable import DGenLisp

final class RuntimeSampleRateLispTests: DGenTestCase {
  override func setUp() {
    super.setUp()
    // `backend` is process-wide and later suites read it without setting it;
    // restore exactly what was here on entry so suite order cannot change results.
    let savedBackend = DGenConfig.backend
    addTeardownBlock { DGenConfig.backend = savedBackend }
    DGenConfig.backend = .c
    DGenConfig.sampleRate = 44_100
    DGenConfig.maxFrameCount = 64
    LazyGraphContext.reset()
  }

  func testSamplerateIsRuntimeSignalInArithmeticAndMacros() throws {
    let evaluator = LispEvaluator()
    try evaluator.evaluate(nodes: parseSource("""
      (defmacro half-samplerate ()
        (/ samplerate 2.0))
      (out (half-samplerate) 1 @name audio)
      """))

    let graph = LazyGraphContext.current
    for output in evaluator.outputs {
      graph.addOutput(output.signal, channel: output.channel)
    }
    let compilation = try graph.compileOnly(frameCount: 64, voiceCount: 1)
    let source = compilation.kernels.map(\.source).joined(separator: "\n")

    XCTAssertTrue(source.contains("float hostSampleRate"))
    XCTAssertTrue(source.contains("hostSampleRate"))
    XCTAssertFalse(source.contains("44100.000000"))
  }
}
