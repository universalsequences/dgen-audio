import DGen
import DGenLazy
import Foundation

extension LispEvaluator {
  /// `@lr SCALE`: a positive learning-rate multiplier for a form's weights.
  func learningRateScale(_ attributes: [(name: String, value: String)], form: String) throws -> Float {
    guard let raw = attrValue(attributes, "@lr") else { return 1 }
    guard let scale = Float(raw), scale > 0 else {
      throw LispError.invalidArgument("\(form) @lr must be a positive number, got \(raw)")
    }
    return scale
  }

  /// A learnable weight tensor stored as a JSON tensor file beside the patch
  /// (shared by `lstm` and `fir`). Under a trainer it is a parameter leaf
  /// initialized from the file when present, else from `initial()`; compiling
  /// loads the file as constant data.
  func learnableWeight(
    _ full: String, file: String, shape: [Int], form: String, lrScale: Float = 1,
    initial: () -> [Float]?
  ) throws -> Tensor {
    let url = URL(fileURLWithPath: file, relativeTo: sourceDirectory).standardizedFileURL
    let fileData = try WeightFiles.load(url, expectedShape: shape) {
      try loadTensorData(file: file, expectedShape: shape)
    }
    if !learnableTensors.contains(where: { $0.name == full }) {
      learnableTensors.append(LearnableTensorInfo(
        name: full, shape: shape, file: file, initKind: "file", lrScale: lrScale))
    }
    if let dataset {
      let leaf = try dataset.learnable(full, shape, fileData ?? initial(), "file")
      guard leaf.shape == shape else {
        throw LispError.invalidArgument("\(form) \(full): trainer supplied \(leaf.shape), expected \(shape)")
      }
      return leaf
    }
    guard let fileData else {
      throw LispError.invalidArgument(
        "\(form) \(full): weight file \(file) not found (train it first with dgenlisp train-effect)")
    }
    return Tensor(fileData).reshape(shape)
  }
}

/// Weight files are read on every evaluation of a patch (every training step
/// under train-effect), so parsed data is cached by path, mtime, size, and shape.
enum WeightFiles {
  private struct Entry {
    let modified: Date
    let size: Int64
    let shape: [Int]
    let data: [Float]
  }
  private static let lock = NSLock()
  private static var cache: [String: Entry] = [:]

  /// Drop a cached entry after rewriting a file (protects against same-second
  /// mtime collisions on filesystems with coarse timestamp granularity).
  static func invalidate(_ url: URL) {
    lock.lock()
    defer { lock.unlock() }
    cache.removeValue(forKey: url.standardizedFileURL.path)
  }

  /// The file's data, or nil when it doesn't exist.
  static func load(_ url: URL, expectedShape: [Int], _ read: () throws -> [Float]) throws -> [Float]? {
    let path = url.standardizedFileURL.path
    guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
      let modified = attrs[.modificationDate] as? Date
    else { return nil }
    let size = (attrs[.size] as? NSNumber)?.int64Value ?? -1
    lock.lock()
    let hit = cache[path]
    lock.unlock()
    if let hit, hit.modified == modified, hit.size == size, hit.shape == expectedShape {
      return hit.data
    }
    let data = try read()
    lock.lock()
    cache[path] = Entry(modified: modified, size: size, shape: expectedShape, data: data)
    lock.unlock()
    return data
  }
}
