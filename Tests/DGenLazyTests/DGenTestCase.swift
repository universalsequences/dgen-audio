import DGenLazy
import XCTest

/// Base class for tests that change global `DGenConfig` settings: every test
/// runs with the settings it started with restored afterwards, so a test that
/// sets e.g. `maxFrameCount = 64` without cleaning up cannot break later tests
/// in a serial run. (`invokeTest` wraps setUp, the test and tearDown.)
class DGenTestCase: XCTestCase {
  override func invokeTest() {
    let saved = DGenConfig.snapshot()
    defer { DGenConfig.restore(saved) }
    super.invokeTest()
  }
}
