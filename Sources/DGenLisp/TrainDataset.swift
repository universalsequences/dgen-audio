// TrainDataset.swift — `dgenlisp train-dataset`: train a row-batched patch (DatasetForms.swift)
// against a folder of target WAVs.
//
//   dgenlisp train-dataset --patch voice.lisp --dataset DIR --job-dir RUN --stage STAGE
//       [--rows rows.json] [--init-from RUN] [--resume] [--steps N] [--lr X] [--frames F] …
//
// Stages (SPEC §4):
//   refine    `param-row` is a free learnable [N,P] table initialised from --rows (natural
//             values per layout segment); audio loss (+ optional anchor to the initial rows).
//   pretrain  decoder only, parameter space: codes + learnable tensors regress U(codes) onto
//             --rows. No audio.
//   audio     decoder + codes against the targets, two-pass: (1) U = decoder(codes) realised;
//             (2) the voice renders from a leaf U, audio loss backprops to dL/dU; (3) the
//             decoder graph backprops Σ U·dL/dU (+ anchor) to codes and weights.
//   encode    an --encoder patch (features → z, `row-data` → `latent-out`) bound into the
//             frozen voice's latent-table; supervised on --codes (code MSE + decoded-param
//             term), minibatched, with a held-out --val split (EncoderTrainer.swift).
//             With --amortized the encoder defines the codes instead: encoder and decoder train
//             jointly on --rows (no --codes).
//   render    decode and render --z-rows; writes renders/labels.json beside the WAVs.
//
// Everything the run produces goes under --job-dir: ckpt/ (resumable: leaves + Adam moments +
// step), export/ (the patch's @file tensors, codes.json, rows.json, decoder_layout.json),
// renders/, targets/, loss.csv. Progress goes to stderr; stdout carries one JSON summary line.

import DGen
import DGenLazy
import DGenTrainProtocol
import Foundation

#if !canImport(Darwin)
  /// `autoreleasepool` is an Objective-C runtime facility with no equivalent
  /// (and nothing to drain) off Apple platforms; run the body directly.
  @inline(__always)
  private func autoreleasepool<Result>(invoking body: () throws -> Result) rethrows -> Result {
    try body()
  }
#endif

struct TrainDatasetOptions {
  var patch = ""
  var dataset = ""
  var jobDir = ""
  var stage = "refine"
  var rows: String?
  var initFrom: String?
  var resume = false
  var steps = 200
  var lr: Float = 1e-2
  var frames = 32768
  var anchor: Float = 0
  var codeL2: Float = 1e-3
  /// `--stage pretrain --z-rows Z --code-anchor W`: start the codes at Z (e.g. an embedding of
  /// each target's measured traits) and pull them back toward it, W · mean ‖z − Z‖², in place of
  /// --code-l2. Keeps similar-sounding targets' codes close, so the latent space is searchable,
  /// mappable and predictable from the audio.
  var codeAnchor: Float = 0
  /// `--freeze-code-from K`: code columns K… get no updates (any stage that trains codes). With
  /// --z-rows they hold measured values, e.g. a kick's ln F0 that the voice multiplies in while
  /// the decoder reads only columns 0..<K: pitch from analysis, still interpolated by morphing.
  var freezeCodeFrom: Int?
  /// `--stage pretrain --code-noise S`: during training steps, each code's learned columns (those
  /// below --freeze-code-from) get fresh N(0, S²) noise, so the decoder must make a neighbourhood of
  /// every code decode right, not just the point (VAE-style smoothing). Exports and renders use the
  /// clean codes.
  var codeNoise: Float = 0
  /// Path regulariser weight (pretrain): in-between latents decode near the straight line
  /// between the two ends' decoded rows (u space).
  var path: Float = 0
  var pathPairs = 64
  var windows = [64, 128, 256, 512, 1024, 2048, 4096]
  /// metric: the acceptance metrics on CPU (MetricLoss), gradient injected as Σ y·g;
  /// dgen: in-graph batched MR-STFT (windows ≤ 2048 on Metal).
  var loss = "metric"
  var bandWeight: Double = 0.3
  /// Low-band waveform loss (phase-aware), weight and cutoff (Hz).
  var waveWeight: Double = 0
  var waveCutoff: Double = 600
  /// Band-loss gradient weight for bands at or above hfFrom Hz (the score stays unweighted).
  var hfWeight: Double = 1
  var hfFrom: Double = 4000
  var mrWeight: Double = 1
  var linWeight: Float = 1
  var logWeight: Float = 1
  var checkpointEvery = 50
  var reportEvery = 10
  var evalEvery = 0
  var seed: UInt64 = 1
  var initFiles = false
  /// Comma-separated segment names. refine: those leaf columns do not move (their gradient
  /// is zeroed). pretrain/audio: the columns are only dropped from the anchor term; the audio
  /// gradient still reaches them through the decoder.
  var freeze: Set<String> = []
  var pitchHz: Double = 261.6255653
  var noRender = false
  /// `--stage render`: z rows to decode and render, {"names": [...], "z": [[...], ...]}.
  /// `--fit-codes`: optional starting codes, matched to the dataset's targets by name.
  var zRows: String?
  /// `--stage audio --fit-codes`: label new targets with codes for a trained voice. The
  /// --init-from decoder weights stay frozen; only a fresh code table (one row per target,
  /// from --z-rows or the default init) is trained.
  var fitCodes = false
  /// Per-leaf gradient-norm clip (0: off) and decoupled weight decay (0: off).
  var clip: Float = 0
  var weightDecay: Float = 0

  // encode (EncoderTrainer.swift)
  var encoder: String?
  /// Comma-separated codes files ({names, codes, dim}), one per --dataset directory.
  var codes: [String] = []
  /// Precomputed raw features {names, shape: [bands, frames], data: [[...]]} instead of host log-mel.
  var features: String?
  var batch = 32
  var val = 10
  /// Held-out rows by name (instead of a seeded --val shuffle of the first dataset).
  var valNames: [String] = []
  /// Amortized latent: the encoder DEFINES the codes. Encoder and decoder train jointly so that
  /// U(enc(x)) matches the --rows targets (+ --path, --code-l2 on the encoder's codes); no
  /// --codes labels, and --init-from is optional (it warm-starts whichever weights it has).
  var amortized = false
  /// Leaf-name prefixes that train (default: the encoder's own leaves).
  var trainOnly: [String] = []
  /// Decoded-param term weight: ‖U(enc(x)) − U(z)‖².
  var uWeight: Float = 1
  /// Prior: squared distance from each predicted code to the nearest training code.
  var prior: Float = 0
  var augment = false
  /// --augment without the additive white noise (it teaches the encoder to ignore hiss level).
  var augNoise = true
  /// --audio-loss: grade the encoder on sound -- its code is decoded by the frozen voice,
  /// rendered, and scored with the metric loss against the batch's targets (+ code-weight ·
  /// code MSE to the --codes labels).
  var audioLoss = false
  var codeWeight: Float = 1
  /// Per-band feature normalisation from a file (e.g. the warm-start encoder's
  /// export/feat_stats.json) instead of refitting it on the training rows.
  var featStats: String?
  /// --aux-features: per-row encoder input vectors ({names, features}).
  var auxFeatures: String?
  /// --row-extra: more per-row vectors ({names, features}) appended RAW (not z-scored) to the aux
  /// row data (or, without --aux-features, as all of it), e.g. analysis values the encoder passes
  /// straight through into its code.
  var rowExtra: String?
  /// --low-weight: under --audio-loss, anchor the decoded low end (every mode whose --rows
  /// frequency is below 250 Hz: pitch curve, level, decay) to the row (the MR loss barely hears
  /// 40-60 Hz, so sound grading alone lets the low modes drift out of tune).
  var lowWeight: Float = 0
  var featWindow = 1024
  var featHop = 256
  var featBands = 64
  var featSeconds: Float = 0.5

  static func parse(_ args: [String]) throws -> TrainDatasetOptions {
    var o = TrainDatasetOptions()
    var i = 0
    func value() throws -> String {
      i += 1
      guard i < args.count else { throw TrainProtocolError("missing value for \(args[i - 1])") }
      return args[i]
    }
    while i < args.count {
      let a = args[i]
      switch a {
      case "--patch": o.patch = try value()
      case "--dataset": o.dataset = try value()
      case "--job-dir": o.jobDir = try value()
      case "--stage": o.stage = try value()
      case "--rows": o.rows = try value()
      case "--init-from": o.initFrom = try value()
      case "--resume": o.resume = true
      case "--steps": o.steps = Int(try value()) ?? o.steps
      case "--lr": o.lr = Float(try value()) ?? o.lr
      case "--frames": o.frames = Int(try value()) ?? o.frames
      case "--anchor": o.anchor = Float(try value()) ?? o.anchor
      case "--code-l2": o.codeL2 = Float(try value()) ?? o.codeL2
      case "--code-anchor": o.codeAnchor = Float(try value()) ?? o.codeAnchor
      case "--freeze-code-from": o.freezeCodeFrom = Int(try value())
      case "--code-noise": o.codeNoise = Float(try value()) ?? o.codeNoise
      case "--path": o.path = Float(try value()) ?? o.path
      case "--path-pairs": o.pathPairs = Int(try value()) ?? o.pathPairs
      case "--windows": o.windows = try value().split(separator: ",").compactMap { Int($0) }
      case "--loss": o.loss = try value()
      case "--band-weight": o.bandWeight = Double(try value()) ?? o.bandWeight
      case "--wave-weight": o.waveWeight = Double(try value()) ?? o.waveWeight
      case "--hf-weight": o.hfWeight = Double(try value()) ?? o.hfWeight
      case "--hf-from": o.hfFrom = Double(try value()) ?? o.hfFrom
      case "--wave-cutoff": o.waveCutoff = Double(try value()) ?? o.waveCutoff
      case "--mr-weight": o.mrWeight = Double(try value()) ?? o.mrWeight
      case "--lin-weight": o.linWeight = Float(try value()) ?? o.linWeight
      case "--log-weight": o.logWeight = Float(try value()) ?? o.logWeight
      case "--checkpoint-every": o.checkpointEvery = Int(try value()) ?? o.checkpointEvery
      case "--report-every": o.reportEvery = Int(try value()) ?? o.reportEvery
      case "--eval-every": o.evalEvery = Int(try value()) ?? o.evalEvery
      case "--seed": o.seed = UInt64(try value()) ?? o.seed
      case "--init-files": o.initFiles = true
      case "--freeze": o.freeze = Set(try value().split(separator: ",").map(String.init))
      case "--pitch-hz": o.pitchHz = Double(try value()) ?? o.pitchHz
      case "--no-render": o.noRender = true
      case "--z-rows": o.zRows = try value()
      case "--fit-codes": o.fitCodes = true
      case "--clip": o.clip = Float(try value()) ?? o.clip
      case "--weight-decay": o.weightDecay = Float(try value()) ?? o.weightDecay
      case "--encoder": o.encoder = try value()
      case "--codes": o.codes = try value().split(separator: ",").map(String.init)
      case "--features": o.features = try value()
      case "--features-from":
        let v = try value()
        guard v == "host-logmel" else { throw TrainProtocolError("--features-from: only host-logmel") }
      case "--batch": o.batch = Int(try value()) ?? o.batch
      case "--val": o.val = Int(try value()) ?? o.val
      case "--val-names": o.valNames = try value().split(separator: ",").map(String.init)
      case "--amortized": o.amortized = true
      case "--train-only": o.trainOnly = try value().split(separator: ",").map(String.init)
      case "--u-weight": o.uWeight = Float(try value()) ?? o.uWeight
      case "--prior": o.prior = Float(try value()) ?? o.prior
      case "--augment": o.augment = true
      case "--no-aug-noise": o.augNoise = false
      case "--audio-loss": o.audioLoss = true
      case "--code-weight": o.codeWeight = Float(try value()) ?? o.codeWeight
      case "--feat-stats": o.featStats = try value()
      case "--aux-features": o.auxFeatures = try value()
      case "--row-extra": o.rowExtra = try value()
      case "--low-weight": o.lowWeight = Float(try value()) ?? o.lowWeight
      case "--feat-window": o.featWindow = Int(try value()) ?? o.featWindow
      case "--feat-hop": o.featHop = Int(try value()) ?? o.featHop
      case "--feat-bands": o.featBands = Int(try value()) ?? o.featBands
      case "--feat-seconds": o.featSeconds = Float(try value()) ?? o.featSeconds
      default: throw TrainProtocolError("unknown train-dataset option \(a)")
      }
      i += 1
    }
    guard ["refine", "pretrain", "audio", "render", "encode"].contains(o.stage) else {
      throw TrainProtocolError("--stage must be refine, pretrain, audio, render or encode")
    }
    if o.amortized {
      guard o.stage == "encode", o.encoder != nil, o.rows != nil, o.codes.isEmpty else {
        throw TrainProtocolError("--amortized needs --stage encode, --encoder and --rows (and no --codes: the encoder makes them)")
      }
    } else if o.stage == "encode" {
      guard o.encoder != nil, o.initFrom != nil, !o.codes.isEmpty else {
        throw TrainProtocolError("--stage encode requires --encoder, --codes and --init-from (the trained voice)")
      }
    }
    if o.audioLoss {
      guard o.stage == "encode", !o.amortized, o.loss == "metric" else {
        throw TrainProtocolError("--audio-loss needs --stage encode with a frozen voice (no --amortized) and --loss metric")
      }
    }
    if o.stage == "encode" {
      let dirs = o.dataset.split(separator: ",").count
      guard o.codes.isEmpty || o.codes.count == dirs else {
        throw TrainProtocolError("--codes needs one file per --dataset directory (\(dirs))")
      }
      guard o.features == nil || !o.augment else {
        throw TrainProtocolError("--augment needs audio; it cannot be used with --features")
      }
    }
    if o.codeAnchor > 0, o.stage != "pretrain" || o.zRows == nil {
      throw TrainProtocolError("--code-anchor needs --stage pretrain and --z-rows (the anchor codes)")
    }
    if o.freezeCodeFrom != nil, o.zRows == nil {
      throw TrainProtocolError("--freeze-code-from needs --z-rows (the frozen columns' values)")
    }
    if o.fitCodes {
      guard o.stage == "audio", o.initFrom != nil else {
        throw TrainProtocolError("--fit-codes needs --stage audio and --init-from (the trained voice)")
      }
    }
    if o.stage == "render" {
      guard !o.patch.isEmpty, !o.jobDir.isEmpty, o.zRows != nil, o.initFrom != nil else {
        throw TrainProtocolError("--stage render requires --patch, --job-dir, --z-rows and --init-from")
      }
    } else {
      guard !o.patch.isEmpty, !o.dataset.isEmpty, !o.jobDir.isEmpty else {
        throw TrainProtocolError("train-dataset requires --patch, --dataset and --job-dir")
      }
    }
    return o
  }
}

// MARK: - Targets

struct DatasetTarget {
  let name: String
  /// Prepared: mono, onset-aligned, peak 0.9, cropped/padded to the frame count.
  let samples: [Float]
}

enum DatasetTargets {
  /// Onset = first sample above −40 dB re peak, minus a 2 ms preroll (clamped at 0).
  static let onsetDB: Float = -40
  static let prerollSeconds: Float = 0.002
  static let peak: Float = 0.9

  static func prepare(_ x: [Float], sampleRate: Float, frames: Int) -> [Float] {
    let pk = x.map(abs).max() ?? 0
    guard pk > 0 else { return [Float](repeating: 0, count: frames) }
    let thr = pk * Foundation.pow(10, onsetDB / 20)
    let first = x.firstIndex { abs($0) > thr } ?? 0
    let start = max(0, first - Int((prerollSeconds * sampleRate).rounded()))
    var y = [Float](repeating: 0, count: frames)
    let scale = peak / pk
    for i in 0..<min(frames, x.count - start) { y[i] = x[start + i] * scale }
    return y
  }

  static func load(dir: String, frames: Int) throws -> (targets: [DatasetTarget], sampleRate: Float) {
    let url = URL(fileURLWithPath: dir)
    let files = try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)
      .filter { $0.pathExtension.lowercased() == "wav" }
      .sorted { $0.lastPathComponent < $1.lastPathComponent }
    guard !files.isEmpty else { throw TrainProtocolError("no .wav files in \(dir)") }
    var rate: Float? = nil
    var out: [DatasetTarget] = []
    for f in files {
      let (samples, sr) = try AudioFile.load(url: f, mono: true)
      if let rate, rate != sr {
        throw TrainProtocolError("mixed sample rates in dataset (\(rate) vs \(sr) in \(f.lastPathComponent))")
      }
      rate = sr
      out.append(DatasetTarget(
        name: f.deletingPathExtension().lastPathComponent,
        samples: prepare(samples, sampleRate: sr, frames: frames)))
    }
    return (out, rate!)
  }
}

// MARK: - Rows file

/// `{"layout": NAME, "rows": {"K51": {"seg": [natural values…], …}, …}}`
struct DatasetRows {
  let layout: String
  let rows: [String: [String: [Float]]]

  static func load(_ path: String) throws -> DatasetRows {
    let j = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path)))
    guard let d = j as? [String: Any], let layout = d["layout"] as? String,
      let rows = d["rows"] as? [String: [String: Any]]
    else { throw TrainProtocolError("rows file \(path): expected {layout, rows}") }
    var parsed: [String: [String: [Float]]] = [:]
    for (name, segs) in rows {
      var r: [String: [Float]] = [:]
      for (seg, v) in segs {
        if let a = v as? [NSNumber] { r[seg] = a.map { $0.floatValue } }
        else if let x = v as? NSNumber { r[seg] = [x.floatValue] }
      }
      parsed[name] = r
    }
    return DatasetRows(layout: layout, rows: parsed)
  }

  /// [N*P] u-space matrix in target order; a missing row or segment is an error.
  func uMatrix(_ L: RowLayout, names: [String]) throws -> [Float] {
    var u = [Float](repeating: 0, count: names.count * L.width)
    for (r, n) in names.enumerated() {
      guard let row = rows[n] else { throw TrainProtocolError("rows file has no row for \(n)") }
      for s in L.segments {
        guard let v = row[s.name], v.count == s.width else {
          throw TrainProtocolError("rows \(n).\(s.name): expected \(s.width) values")
        }
        // 1% inside the squash box: an analysis value at a box edge keeps a usable gradient
        for k in 0..<s.width { u[r * L.width + s.offset + k] = s.toU(v[k], margin: 0.01) }
      }
    }
    return u
  }

  static func write(_ path: URL, layout L: RowLayout, names: [String], u: [Float]) throws {
    var rows: [String: Any] = [:]
    for (r, n) in names.enumerated() {
      var segs: [String: Any] = [:]
      for s in L.segments {
        segs[s.name] = (0..<s.width).map { Double(s.fromU(u[r * L.width + s.offset + $0])) }
      }
      rows[n] = segs
    }
    let d: [String: Any] = ["layout": L.name, "rows": rows]
    try JSONSerialization.data(withJSONObject: d, options: [.prettyPrinted, .sortedKeys]).write(to: path)
  }
}

// MARK: - Codes file

/// `{"names": [...], "codes": [[...], ...], "dim": D, "table": NAME}`: export/<table>.json,
/// renders/labels.json and export/encoded.json share it (`--codes` reads any of them).
enum DatasetCodes {
  static func write(_ url: URL, names: [String], codes: [[Float]], table: String,
                    extra: [String: Any] = [:]) throws {
    var d: [String: Any] = [
      "names": names, "codes": codes.map { $0.map(Double.init) }, "dim": codes.first?.count ?? 0,
      "table": table,
    ]
    for (k, v) in extra { d[k] = v }
    try JSONSerialization.data(withJSONObject: d, options: [.prettyPrinted]).write(to: url)
  }

  static func load(_ path: String) throws -> (names: [String], codes: [[Float]], dim: Int) {
    let j = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path)))
    guard let d = j as? [String: Any], let n = d["names"] as? [String],
      let c = d["codes"] as? [[NSNumber]]
    else { throw TrainProtocolError("codes file \(path): expected {names, codes, dim}") }
    let codes = c.map { $0.map(\.floatValue) }
    return (n, codes, (d["dim"] as? NSNumber)?.intValue ?? codes.first?.count ?? 0)
  }
}

/// `{"shape": [...], "data": [...]}`, the @file tensor format.
func writeTensorJSON(_ shape: [Int], _ data: [Float], to url: URL) throws {
  let d: [String: Any] = ["shape": shape, "data": data.map(Double.init)]
  // Atomic: a trainer stopped mid-write (a search's time limit) leaves the old file.
  try JSONSerialization.data(withJSONObject: d).write(to: url, options: .atomic)
}

// MARK: - Leaves and optimiser state

/// Trainer-owned learnable tensors, by name ("w:<tensor>", "z:<table>", "row:<param-row>").
final class LeafStore {
  private(set) var order: [String] = []
  private(set) var leaves: [String: Tensor] = [:]
  /// Initial data for leaves not yet created (checkpoint / --init-from).
  var preset: [String: [Float]] = [:]

  func leaf(_ name: String, _ shape: [Int], _ make: () -> [Float]) -> Tensor {
    if let t = leaves[name] { return t }
    let n = shape.reduce(1, *)
    var data = preset[name] ?? make()
    if data.count != n {
      FileHandle.standardError.write(Data("[train-dataset] \(name): preset has \(data.count) values, expected \(n); reinitialised\n".utf8))
      data = make()
    }
    let t = Tensor.param(shape, data: data)
    leaves[name] = t
    order.append(name)
    return t
  }

  func data(_ name: String) -> [Float] { leaves[name]?.getData() ?? preset[name] ?? [] }
}

struct AdamMoments {
  var m: [String: [Float]] = [:]
  var v: [String: [Float]] = [:]
  var t = 0

  /// `clip`: per-leaf gradient L2-norm ceiling (0: off; non-finite entries count as 0).
  /// `weightDecay`: decoupled (AdamW) decay, x ← x − lr·wd·x.
  mutating func step(_ store: LeafStore, names: [String], grads: [String: [Float]], lr: Float,
                     clip: Float = 0, weightDecay: Float = 0) {
    t += 1
    let b1: Float = 0.9, b2: Float = 0.999, eps: Float = 1e-8
    let c1 = 1 - Foundation.pow(b1, Float(t)), c2 = 1 - Foundation.pow(b2, Float(t))
    for name in names {
      guard let g0 = grads[name], let x = store.leaves[name]?.getData() else { continue }
      var g = g0.map { $0.isFinite ? $0 : 0 }
      if clip > 0 {
        let norm = g.reduce(Float(0)) { $0 + $1 * $1 }.squareRoot()
        if norm > clip { g = g.map { $0 * clip / norm } }
      }
      var mm = m[name] ?? [Float](repeating: 0, count: g.count)
      var vv = v[name] ?? [Float](repeating: 0, count: g.count)
      var y = x
      for i in 0..<g.count {
        let gi = g[i]
        mm[i] = b1 * mm[i] + (1 - b1) * gi
        vv[i] = b2 * vv[i] + (1 - b2) * gi * gi
        y[i] = x[i] - lr * (mm[i] / c1) / ((vv[i] / c2).squareRoot() + eps) - lr * weightDecay * x[i]
      }
      m[name] = mm
      v[name] = vv
      store.leaves[name]!.updateDataLazily(y)
    }
  }
}

// MARK: - Checkpoints

enum DatasetCheckpoint {
  static func write(_ url: URL, stage: String, step: Int, store: LeafStore, adam: AdamMoments,
                    extra: [String: Any] = [:]) throws {
    var leaves: [String: Any] = [:]
    for name in store.order {
      let t = store.leaves[name]!
      leaves[name] = ["shape": t.shape, "data": (t.getData() ?? []).map(Double.init)]
    }
    var d: [String: Any] = [
      "version": 1, "stage": stage, "step": step, "leaves": leaves,
      "adam": ["t": adam.t, "m": adam.m.mapValues { $0.map(Double.init) },
               "v": adam.v.mapValues { $0.map(Double.init) }],
    ]
    for (k, v) in extra { d[k] = v }
    let tmp = url.appendingPathExtension("tmp")
    try JSONSerialization.data(withJSONObject: d, options: [.sortedKeys]).write(to: tmp)
    _ = try? FileManager.default.removeItem(at: url)
    try FileManager.default.moveItem(at: tmp, to: url)
  }

  struct Loaded {
    var stage: String
    var step: Int
    var leaves: [String: [Float]]
    var adam: AdamMoments
  }

  static func load(_ url: URL) throws -> Loaded {
    let j = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
    var leaves: [String: [Float]] = [:]
    for (k, v) in (j["leaves"] as? [String: [String: Any]] ?? [:]) {
      leaves[k] = (v["data"] as? [NSNumber] ?? []).map { $0.floatValue }
    }
    var adam = AdamMoments()
    if let a = j["adam"] as? [String: Any] {
      adam.t = (a["t"] as? NSNumber)?.intValue ?? 0
      for (k, v) in (a["m"] as? [String: [NSNumber]] ?? [:]) { adam.m[k] = v.map { $0.floatValue } }
      for (k, v) in (a["v"] as? [String: [NSNumber]] ?? [:]) { adam.v[k] = v.map { $0.floatValue } }
    }
    return Loaded(stage: j["stage"] as? String ?? "", step: (j["step"] as? NSNumber)?.intValue ?? 0,
                  leaves: leaves, adam: adam)
  }

  /// Newest ckpt/step-*.json in a run directory.
  static func latest(in run: URL) -> URL? {
    let dir = run.appendingPathComponent("ckpt")
    let files = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
    return files.filter { $0.lastPathComponent.hasPrefix("step-") && $0.pathExtension == "json" }
      .sorted { $0.lastPathComponent < $1.lastPathComponent }.last
  }
}

// MARK: - Trainer

final class DatasetTrainer {
  /// The voice's run-invariant frontier (e.g. noise through fixed filters), rendered once and read
  /// back every step instead of re-rendered (`RunInvariantCache`). DGEN_NO_INVARIANT_CACHE=1 off.
  let invariantCache = RunInvariantCache()
  let cacheInvariant = ProcessInfo.processInfo.environment["DGEN_NO_INVARIANT_CACHE"] != "1"
  /// Builds a voice graph, substituting its cached run-invariant frontier.
  func buildVoice<T>(_ build: () throws -> T) throws -> T {
    guard cacheInvariant else { return try build() }
    return try invariantCache.build(frames: o.frames, frameIndex: playhead, build)
  }

  let o: TrainDatasetOptions
  let run: URL
  let names: [String]
  let targets: [[Float]]
  let sampleRate: Float
  let nodes: [ASTNode]
  let patchDir: URL
  /// Row ranges of each --dataset directory (encode: several sources).
  var groups: [Range<Int>] = []
  /// The --encoder patch (encode), and state EncoderTrainer.swift keeps.
  var encoderNodes: [ASTNode] = []
  var encoderDir: URL? = nil
  var enc = EncoderState()
  let store = LeafStore()
  var adam = AdamMoments()
  var startStep = 0
  var zPreset: [Float]? = nil
  var rng: SplitMix64
  /// True only while a pretrain step builds its graph: --code-noise applies then.
  var codeNoiseOn = false

  // discovered on the plan evaluation
  var layouts: [String: RowLayout] = [:]
  var learnables: [LearnableTensorInfo] = []
  var tables: [LatentTableInfo] = []
  var paramRows: [ParamRowInfo] = []
  var rowsU: [String: [Float]] = [:]  // param-row name → [N*P] u-space targets / init

  var N: Int { names.count }

  init(_ o: TrainDatasetOptions) throws {
    self.o = o
    run = URL(fileURLWithPath: o.jobDir)
    rng = SplitMix64(seed: o.seed)
    for sub in ["ckpt", "export", "renders", "targets"] {
      try FileManager.default.createDirectory(
        at: run.appendingPathComponent(sub), withIntermediateDirectories: true)
    }
    if let zPath = o.zRows, o.stage == "render" {
      let j = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: zPath))) as! [String: Any]
      let z = (j["z"] as? [[NSNumber]] ?? []).map { $0.map(\.floatValue) }
      names = j["names"] as? [String] ?? z.indices.map { String(format: "z%03d", $0) }
      zPreset = z.flatMap { $0 }
      targets = names.map { _ in [Float](repeating: 0, count: o.frames) }
      sampleRate = (j["sample_rate"] as? NSNumber)?.floatValue ?? 44100
    } else {
      var allNames: [String] = [], allTargets: [[Float]] = [], rate: Float? = nil
      let dirs = o.stage == "encode" ? o.dataset.split(separator: ",").map(String.init) : [o.dataset]
      for dir in dirs {
        let (t, sr) = try DatasetTargets.load(dir: dir, frames: o.frames)
        if let rate, rate != sr { throw TrainProtocolError("datasets mix sample rates (\(rate) vs \(sr) in \(dir))") }
        rate = sr
        groups.append(allNames.count..<(allNames.count + t.count))
        allNames += t.map(\.name)
        allTargets += t.map(\.samples)
      }
      names = allNames
      targets = allTargets
      sampleRate = rate!
      if let zPath = o.zRows, o.fitCodes || o.codeAnchor > 0 || o.freezeCodeFrom != nil {
        let j = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: zPath))) as! [String: Any]
        let byName = Dictionary(zip(j["names"] as? [String] ?? [],
                                    (j["z"] as? [[NSNumber]] ?? []).map { $0.map(\.floatValue) }),
                                uniquingKeysWith: { a, _ in a })
        zPreset = try names.flatMap { n -> [Float] in
          guard let z = byName[n] else { throw TrainProtocolError("--z-rows has no code for target \(n)") }
          return z
        }
      }
    }
    if let e = o.encoder {
      let url = URL(fileURLWithPath: e)
      encoderDir = url.deletingLastPathComponent()
      encoderNodes = try parseSource(try String(contentsOf: url, encoding: .utf8))
    }
    let patchURL = URL(fileURLWithPath: o.patch)
    patchDir = patchURL.deletingLastPathComponent()
    let source = try String(contentsOf: patchURL, encoding: .utf8)
    // Training lowering: modulation stripped, inlets driven by the one-hit excitation.
    let stripped = ExcitationLowering.stripModulation(nodes: try parseSource(source))
    let lowered = try lowerModulation(in: stripped)
    let driven = ExcitationLowering.drive(nodes: lowered, pitchHz: o.pitchHz, gateFrames: o.frames)
    if !driven.undriven.isEmpty {
      throw TrainProtocolError("inlets outside the excitation convention: \(driven.undriven.joined(separator: ", "))")
    }
    nodes = driven.nodes
    for (n, x) in zip(names, targets) where o.stage != "render" && o.stage != "encode" {
      try MiniWav.write(url: run.appendingPathComponent("targets/\(n).wav"), samples: x,
                        sampleRate: Int(sampleRate))
    }
  }

  func log(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

  func configure() {
    DGenConfig.backend = .metal
    DGenConfig.sampleRate = sampleRate
    DGenConfig.maxFrameCount = o.frames
    DGenConfig.defaultFrameCount = o.frames
    DGenSpectralConfig.logMagnitudeEpsilon = 1e-3
    DGenGradientConfig.detachPhasorFrequency = false
    LazyGraphContext.preserveCompilationCaches = true
    LazyGraphContext.collectExecutionTiming = timing
    // One runtime per pass of a step: static capture, voice forward, voice backward, static
    // backward. With fewer, the passes evict each other and every pass rebuilds its runtime --
    // compiling, allocating and zeroing gigabytes of buffers (3x slower per step, and twice the
    // peak memory). DGENLISP_RUNTIME_CACHE overrides it.
    LazyGraph.runtimeCacheLimit = Int(ProcessInfo.processInfo.environment["DGENLISP_RUNTIME_CACHE"] ?? "") ?? 4
  }

  let timing = ProcessInfo.processInfo.environment["DGENLISP_TRAIN_TIMING"] == "1"

  func logTiming(_ what: String) {
    guard timing else { return }
    let t = LazyGraphContext.current.lastExecutionTiming
    log(String(format: "[timing] %@ compile %.0f ms runtime %.0f ms exec %.0f ms (cache full %@ runtime %@)",
               what, t.compilationMS, t.runtimeCreationMS, t.executionMS,
               t.fullCompilationCacheHit ? "hit" : "miss", t.runtimeCacheHit ? "hit" : "miss"))
  }

  // MARK: initialisation

  func gaussian(_ n: Int, _ sd: Float) -> [Float] { (0..<n).map { _ in rng.gaussian() * sd } }

  func initData(_ info: LearnableTensorInfo, fileData: [Float]?) -> [Float] {
    let n = info.shape.reduce(1, *)
    if let fileData, o.initFiles || info.initKind == "file" { return fileData }
    switch info.initKind {
    case "zeros": return [Float](repeating: 0, count: n)
    case "small": return gaussian(n, 0.01)
    default:
      // fan-in: every axis but the last (a [k, cin, cout] kernel reads k·cin inputs)
      let fanIn = info.shape.count > 1 ? info.shape.dropLast().reduce(1, *) : 1
      let fanOut = info.shape.last ?? 1
      let a = (6 / Float(fanIn + fanOut)).squareRoot()
      return (0..<n).map { _ in (rng.uniform() * 2 - 1) * a }
    }
  }

  /// Codes initialised from the principal components of the row targets (whitened), or
  /// small Gaussians when there are none.
  func initCodes(_ dim: Int) -> [Float] {
    guard let u = rowsU.values.first, !u.isEmpty else { return gaussian(N * dim, 0.5) }
    let P = u.count / N
    var mean = [Float](repeating: 0, count: P)
    for r in 0..<N { for c in 0..<P { mean[c] += u[r * P + c] / Float(N) } }
    var X = [Float](repeating: 0, count: N * P)
    for r in 0..<N { for c in 0..<P { X[r * P + c] = u[r * P + c] - mean[c] } }
    // Gram matrix [N,N] and its top eigenvectors by power iteration with deflation.
    var G = [Float](repeating: 0, count: N * N)
    for a in 0..<N { for b in a..<N {
      var s: Float = 0
      for c in 0..<P { s += X[a * P + c] * X[b * P + c] }
      G[a * N + b] = s; G[b * N + a] = s
    } }
    var codes = [Float](repeating: 0, count: N * dim)
    for d in 0..<dim {
      var v = gaussian(N, 1)
      var lambda: Float = 0
      for _ in 0..<200 {
        var w = [Float](repeating: 0, count: N)
        for a in 0..<N { for b in 0..<N { w[a] += G[a * N + b] * v[b] } }
        let norm = w.reduce(Float(0)) { $0 + $1 * $1 }.squareRoot()
        guard norm > 0 else { break }
        lambda = norm
        v = w.map { $0 / norm }
      }
      for a in 0..<N { for b in 0..<N { G[a * N + b] -= lambda * v[a] * v[b] } }
      // whitened: unit std per dim
      let mu = v.reduce(0, +) / Float(N)
      let sd = (v.map { ($0 - mu) * ($0 - mu) }.reduce(0, +) / Float(N)).squareRoot()
      for a in 0..<N { codes[a * dim + d] = sd > 0 ? (v[a] - mu) / sd : 0 }
    }
    return codes
  }

  // MARK: evaluation

  /// Evaluates the training patch with a dataset context; returns the evaluator.
  /// `rows`/`latent` override the row count and the code rows (the encoder's output, or fixed
  /// codes); by default the rows are the targets and the codes the trainer's `z:` leaf.
  @discardableResult
  func evaluate(mode: DatasetContext.RowMode, latch: DatasetContext.LatchMode = .identity,
                pathSelect: Tensor? = nil, rows: Int? = nil,
                latent: ((String, Int) throws -> Tensor)? = nil) throws
    -> (LispEvaluator, DatasetContext)
  {
    // pathSelect [M, N]: M extra rows decoded at S @ codes (the code rows come first)
    let M = pathSelect?.shape[0] ?? 0
    let ctx = DatasetContext(
      rows: rows ?? (N + M), frames: o.frames, sampleRate: sampleRate, rowMode: mode,
      learnable: { [self] name, shape, fileData, initKind in
        let info = LearnableTensorInfo(name: name, shape: shape, file: nil, initKind: initKind)
        return store.leaf("w:" + name, shape) { initData(info, fileData: fileData) }
      },
      latentRows: { [self] name, dim in
        if let latent { return try latent(name, dim) }
        if let zPreset, zPreset.count != N * dim {
          throw TrainProtocolError("--z-rows: \(zPreset.count / max(N, 1)) values per row; latent-table \(name) has @dim \(dim)")
        }
        var z = store.leaf("z:" + name, [N, dim]) { zPreset ?? initCodes(dim) }
        if codeNoiseOn, o.codeNoise > 0 {
          let k = min(o.freezeCodeFrom ?? dim, dim)
          let noise = (0..<(N * dim)).map { i in i % dim < k ? rng.gaussian() * o.codeNoise : 0 }
          z = z + Tensor(noise).reshape([N, dim])
        }
        guard let S = pathSelect else { return z }
        return z.pad([(0, M), (0, 0)]) + S.matmul(z).pad([(N, 0), (0, 0)])
      })
    ctx.latchMode = latch
    let ev = LispEvaluator(sourceDirectory: patchDir)
    ev.dataset = ctx
    do {
      try ev.evaluate(nodes: nodes)
    } catch is DatasetCaptureDone {
    } catch let e as LispError {
      throw TrainProtocolError("patch evaluation failed: \(e.message)")
    }
    return (ev, ctx)
  }

  func output(_ ev: LispEvaluator, rows: Int? = nil) throws -> SignalTensor {
    let n = rows ?? N
    guard let out = (ev.tensorOutputs.first { $0.channel == 0 } ?? ev.tensorOutputs.first)?.signal
    else { throw TrainProtocolError("patch has no row-out output; end the voice with (out (row-out y) 1)") }
    guard out.shape == [n] else { throw TrainProtocolError("row-out gave \(out.shape), expected [\(n)]") }
    return out
  }

  lazy var targetTable: Tensor = {
    var data = [Float](repeating: 0, count: o.frames * N)
    for (r, x) in targets.enumerated() { for f in 0..<o.frames { data[f * N + r] = x[f] } }
    return Tensor(data).reshape([o.frames, N])
  }()

  let profiling = ProcessInfo.processInfo.environment["DGENLISP_TRAIN_PROFILE"] == "1"

  /// The frame number as an integer-valued signal: the row index into per-frame tables.
  func playhead() -> Signal { floor(seconds() * sampleRate + 0.5) }

  func seconds() -> Signal {
    let n = Float(o.frames)
    return Signal.phasor(Tensor([sampleRate / (2 * n)])).sum() * (2 * n / sampleRate)
  }

  func audioLoss(_ y: SignalTensor) -> Signal {
    let t = targetTable.sampleRow(playhead())
    var loss = Signal.constant(0)
    let ws = o.windows.filter { $0 <= o.frames }
    let scale = 1 / Float(max(ws.count, 1))
    for w in ws {
      let hop = max(1, w / 4)
      if o.linWeight > 0 {
        loss = loss + spectralLossFFT(y, t, windowSize: w, lossMode: .l1, hop: hop, normalize: true)
          * (o.linWeight * scale)
      }
      if o.logWeight > 0 {
        loss = loss + spectralLossFFT(y, t, windowSize: w, useLogMagnitude: true, lossMode: .l1,
                                      hop: hop, normalize: true) * (o.logWeight * scale)
      }
    }
    return loss
  }

  func staticToSignal(_ t: Tensor, frames: Int) -> Signal {
    (Tensor([0.0]) + t).peek(Signal.constant(0)) * (1 / Float(frames))
  }

  /// Mean squared u error to the row targets (frozen columns excluded).
  func anchorLoss(_ u: Tensor, row: String) -> Tensor? {
    guard let target = rowsU[row], let L = layoutOf(row) else { return nil }
    let w = columnWeights(L)
    let d = u - Tensor(target).reshape([N, L.width])
    return (d * d * Tensor(w + [Float](repeating: 0, count: 0)).reshape([1, L.width])).sum()
      * (1 / Float(N * max(1, w.filter { $0 > 0 }.count)))
  }

  func layoutOf(_ row: String) -> RowLayout? {
    paramRows.first { $0.name == row }.flatMap { layouts[$0.layout] }
  }

  func columnWeights(_ L: RowLayout) -> [Float] {
    var w = [Float](repeating: 1, count: L.width)
    for s in L.segments where o.freeze.contains(s.name) {
      for k in s.offset..<(s.offset + s.width) { w[k] = 0 }
    }
    return w
  }

  func grads(_ names: [String]) -> [String: [Float]] {
    var g: [String: [Float]] = [:]
    for n in names { if let d = store.leaves[n]?.grad?.getData() { g[n] = d } }
    if let k = o.freezeCodeFrom {
      for n in names where n.hasPrefix("z:") {
        guard var d = g[n], let dim = store.leaves[n]?.shape.last, k < dim else { continue }
        for r in 0..<(d.count / dim) { for c in k..<dim { d[r * dim + c] = 0 } }
        g[n] = d
      }
    }
    return g
  }

  func zeroGrads() { for t in store.leaves.values { t.grad = nil } }

  // MARK: plan

  func plan() throws {
    configure()
    LazyGraphContext.reset()
    if let initFrom = o.initFrom {
      let url = URL(fileURLWithPath: initFrom)
      let ck = url.pathExtension == "json" ? url : DatasetCheckpoint.latest(in: url)
      guard let ck else { throw TrainProtocolError("--init-from \(initFrom): no checkpoint") }
      store.preset = try DatasetCheckpoint.load(ck).leaves
      if zPreset != nil || o.fitCodes {
        // render / fit-codes: the code table is new (the requested z rows, or one fresh row
        // per target), whatever the run trained -- latentRows initialises the leaf
        for key in store.preset.keys where key.hasPrefix("z:") { store.preset[key] = nil }
      }
      log("[train-dataset] init from \(ck.path) (\(store.preset.count) leaves)")
    }
    if o.resume, let ck = DatasetCheckpoint.latest(in: run) {
      let l = try DatasetCheckpoint.load(ck)
      guard l.stage == o.stage else {
        throw TrainProtocolError("--resume: checkpoint stage \(l.stage) != \(o.stage)")
      }
      store.preset.merge(l.leaves) { _, new in new }
      adam = l.adam
      startStep = l.step
      log("[train-dataset] resume \(ck.lastPathComponent) at step \(startStep)")
    }
    // Discovery pass (decode mode, no leaves created for codes yet — creation is lazy and
    // initCodes needs the rows, which need the layout: read layouts with a compile evaluation).
    let probe = LispEvaluator(sourceDirectory: patchDir)
    probe.dataset = nil
    do { try probe.evaluate(nodes: Self.declarationsOnly(nodes)) } catch {
      throw TrainProtocolError("reading row layouts failed: \(error)")
    }
    layouts = probe.rowLayouts
    if let rowsPath = o.rows {
      let rows = try DatasetRows.load(rowsPath)
      guard let L = layouts[rows.layout] else {
        throw TrainProtocolError("rows layout \(rows.layout) is not declared in the patch")
      }
      rowsU["row"] = try rows.uMatrix(L, names: names)
    }
    let ev: LispEvaluator
    if o.stage == "encode" {
      // decoder-only discovery on one row of zero codes: no code leaves, no voice graph
      ev = try evaluate(mode: .capture, rows: 1, latent: { _, dim in
        Tensor([Float](repeating: 0, count: dim)).reshape([1, dim])
      }).0
    } else {
      ev = try evaluate(mode: .decode).0
    }
    learnables = ev.learnableTensors
    tables = ev.latentTables
    paramRows = ev.paramRows
    // rows keyed "row" above → the real param-row name
    if let u = rowsU.removeValue(forKey: "row") {
      guard let pr = paramRows.first else { throw TrainProtocolError("--rows given but the patch has no param-row") }
      rowsU[pr.name] = u
    }
    // Persistent data tensors must exist before the first step: one created mid-step registers
    // in a different order on later steps, shifting memory offsets and missing the kernel cache.
    if o.stage != "encode" {
      _ = targetTable
      _ = gTable
    }
    if o.path > 0 { _ = pathSelect.tensor }
    log("[train-dataset] \(N) targets @ \(Int(sampleRate)) Hz, \(o.frames) frames; layouts \(layouts.keys.sorted()); learnable \(learnables.map { "\($0.name)\($0.shape)" }); tables \(tables.map { "\($0.name)[\($0.dim)]" }); rows \(paramRows.map(\.name))")
    LazyGraphContext.current.clearComputationGraph()
  }

  /// Only `row-layout` forms and plain numeric defs: layouts can be read without building the
  /// voice.
  static func declarationsOnly(_ nodes: [ASTNode]) -> [ASTNode] {
    nodes.filter {
      if case .list(let e) = $0, case .atom("row-layout")? = e.first { return true }
      return false
    }
  }

  // MARK: stages

  func train() throws -> [String: Any] {
    try plan()
    switch o.stage {
    case "render": return try finish()
    case "refine": return try refine()
    case "pretrain": return try pretrain()
    case "encode": return try encode()
    default: return try audio()
    }
  }

  func checkpoint(_ step: Int) throws {
    let url = run.appendingPathComponent(String(format: "ckpt/step-%06d.json", step))
    try DatasetCheckpoint.write(url, stage: o.stage, step: step, store: store, adam: adam,
                                extra: ["names": names, "patch": o.patch])
  }

  func lrAt(_ step: Int) -> Float {
    let p = Float(step) / Float(max(1, o.steps - 1))
    return o.lr * max(0.05, 0.5 * (1 + Foundation.cos(Float.pi * p)))
  }

  var csv = "step,loss,static,sec\n"

  func loop(_ body: (Int) throws -> (Float, Float), trainable: () -> [String]) throws {
    if startStep >= o.steps { log("[train-dataset] already at step \(startStep)"); return }
    let t0 = Date()
    for step in startStep..<o.steps {
      let ts = Date()
      zeroGrads()
      // A command-line tool never drains its autorelease pool: the Metal objects a step creates
      // (a fresh runtime whenever the kernel hash misses the cache) leaked ~4 GB per step.
      var stepResult: Result<(Float, Float), Error> = .failure(TrainProtocolError("step not run"))
      autoreleasepool { stepResult = Result { try body(step) } }
      let (la, ls) = try stepResult.get()
      guard la.isFinite, ls.isFinite else {
        throw TrainProtocolError("loss diverged at step \(step) (audio \(la), static \(ls))")
      }
      let names = trainable()
      adam.step(store, names: names, grads: grads(names), lr: lrAt(step), clip: o.clip,
                weightDecay: o.weightDecay)
      let dt = Date().timeIntervalSince(ts)
      csv += "\(step),\(la),\(ls),\(dt)\n"
      if step % o.reportEvery == 0 || step == o.steps - 1 {
        log(String(format: "[%@] step %d loss %.5f static %.5f (%.2f s/step, %.0f s)", o.stage,
                   step, la, ls, dt, Date().timeIntervalSince(t0)))
      }
      if (step + 1) % o.checkpointEvery == 0 || step == o.steps - 1 { try checkpoint(step + 1) }
    }
    try? csv.write(to: run.appendingPathComponent("loss-\(o.stage).csv"), atomically: true, encoding: .utf8)
  }

  func refine() throws -> [String: Any] {
    guard let pr = paramRows.first, let L = layouts[pr.layout] else {
      throw TrainProtocolError("refine needs a param-row")
    }
    guard let u0 = rowsU[pr.name] else { throw TrainProtocolError("refine needs --rows") }
    let leafName = "row:" + pr.name
    let leaf = store.leaf(leafName, [N, L.width]) { u0 }
    let w = columnWeights(L)
    if let seg = ProcessInfo.processInfo.environment["DGENLISP_FDCHECK"] {
      try fdcheck(leaf: leaf, layout: L, row: pr.name, segments: seg.split(separator: ",").map(String.init))
      throw TrainProtocolError("fdcheck-only run (DGENLISP_FDCHECK)")
    }
    try loop({ step in
      let r = try latchStep(step, rowMode: .leaf(leaf), row: pr.name, anchorOn: leaf)
      // frozen columns: zero their gradient
      if w.contains(0), let g = leaf.grad?.getData() {
        leaf.grad = Tensor(zip(g.indices, g).map { i, x in w[i % L.width] > 0 ? x : 0 }).reshape([N, L.width])
      }
      return r
    }, trainable: { [leafName] })
    try export()
    return try finish()
  }

  /// Central finite differences of the refine loss vs the latch-step gradient, for a few rows of
  /// each named segment (u space). Prints one line per probe.
  func fdcheck(leaf: Tensor, layout L: RowLayout, row: String, segments: [String]) throws {
    let base = leaf.getData()!
    func lossAt(_ u: [Float]) throws -> Float {
      leaf.updateDataLazily(u)
      zeroGrads()
      return try latchStep(0, rowMode: .leaf(leaf), row: row, anchorOn: leaf).0
    }
    _ = try lossAt(base)
    let g = leaf.grad?.getData() ?? []
    let h = Float(ProcessInfo.processInfo.environment["DGENLISP_FD_H"].flatMap(Double.init) ?? 1e-2)
    for name in segments {
      guard let s = L.segment(name) else { log("[fd] no segment \(name)"); continue }
      for r in [0, N / 2, N - 1] {
        let i = r * L.width + s.offset
        var up = base, dn = base
        up[i] += h; dn[i] -= h
        let fd = (try lossAt(up) - lossAt(dn)) / (2 * h)
        log(String(format: "[fd] %@ row %d: fd %.6g ad %.6g ratio %.4f", name, r, fd, g[i], g[i] != 0 ? fd / g[i] : .nan))
      }
    }
    leaf.updateDataLazily(base)
  }

  func pretrain() throws -> [String: Any] {
    guard let pr = paramRows.first, rowsU[pr.name] != nil else {
      throw TrainProtocolError("pretrain needs a param-row and --rows")
    }
    let staticFrames = 1
    try loop({ step in
      LazyGraphContext.current.clearComputationGraph()
      var S: Tensor? = nil
      if o.path > 0 { S = pathSelect.updated(self) }
      codeNoiseOn = true
      defer { codeNoiseOn = false }
      let (_, ctx) = try evaluate(mode: .capture, pathSelect: S)
      guard let uAll = ctx.captured[pr.name] else { throw TrainProtocolError("param-row was not reached") }
      let P = uAll.shape[1]
      let u = S == nil ? uAll : uAll.shrink([(0, N), (0, P)])
      var reg = anchorLoss(u, row: pr.name)!
      if let S {
        let M = S.shape[0]
        let mid = uAll.shrink([(N, N + M), (0, P)])
        let d = mid - S.matmul(u)
        reg = reg + (d * d).sum() * (o.path / Float(M * P))
      }
      for t in tables where o.codeL2 > 0 || o.codeAnchor > 0 {
        guard let z = store.leaves["z:" + t.name] else { continue }
        if o.codeAnchor > 0, let zPreset {
          let d = z - Tensor(zPreset).reshape([N, t.dim])
          reg = reg + (d * d).sum() * (o.codeAnchor / Float(N * t.dim))
        } else {
          reg = reg + (z * z).sum() * (o.codeL2 / Float(N * t.dim))
        }
      }
      let v = try staticToSignal(reg, frames: staticFrames).backward(frames: staticFrames).reduce(0, +)
      return (0, v)
    }, trainable: { store.order.filter { !$0.hasPrefix("row:") } })
    try export()
    return try finish()
  }

  func audio() throws -> [String: Any] {
    guard let pr = paramRows.first else { throw TrainProtocolError("audio needs a param-row") }
    try loop({ step in
      try latchStep(step, rowMode: .decode, row: pr.name, anchorOn: nil)
    }, trainable: { [o] in
      store.order.filter { o.fitCodes ? $0.hasPrefix("z:") : !$0.hasPrefix("row:") }
    })
    try export()
    return try finish()
  }

  /// Persistent [M, N] selector of random in-between latents: row m = (1-t) e_a + t e_b.
  lazy var pathSelect = PathSelect(M: o.pathPairs, N: N)

  final class PathSelect {
    let M: Int, N: Int
    let tensor: Tensor
    init(M: Int, N: Int) {
      self.M = M; self.N = N
      tensor = Tensor([Float](repeating: 0, count: M * N)).reshape([M, N])
    }
    func updated(_ t: DatasetTrainer) -> Tensor {
      var s = [Float](repeating: 0, count: M * N)
      for m in 0..<M {
        let a = Int(t.rng.uniform() * Float(N)) % N
        var b = Int(t.rng.uniform() * Float(N)) % N
        if b == a { b = (a + 1) % N }
        let w = 0.2 + 0.6 * t.rng.uniform()
        s[m * N + a] += 1 - w
        s[m * N + b] += w
      }
      tensor.updateDataLazily(s)
      return tensor
    }
  }

  // MARK: latch-boundary step

  /// Persistent voice-side leaves (one per static latch) and their gradient tensors.
  var latchLeaves: [Tensor] = []
  var latchGrads: [Tensor] = []

  /// One gradient of (audio loss + static terms) w.r.t. the static side (row leaf, or decoder
  /// weights and codes), cut at the latches:
  ///   1. static pass: realise every latched value;
  ///   2. voice pass: render from leaves holding those values, audio loss backward → dL/dleaf
  ///      (already summed over frames);
  ///   3. static pass: backward of Σ latched·dL/dleaf (+ anchor, code prior).
  func latchStep(_ step: Int, rowMode: DatasetContext.RowMode, row: String, anchorOn: Tensor?)
    throws -> (Float, Float)
  {
    // 1
    let tPhase0 = Date()
    LazyGraphContext.current.clearComputationGraph()
    if ProcessInfo.processInfo.environment["DGENLISP_LIVE_TENSORS"] != nil {
      let live = LazyGraphContext.current.liveTensorSummary
      log("[live] \(live.count) tensors (\(live.filter(\.data).count) with data), signals: \(LazyGraphContext.current.liveSignalCount)")
    }
    let (_, c1) = try evaluate(mode: rowMode, latch: .capture)
    let values = try realizeAll(c1.latched)
    if latchLeaves.count != values.count {
      guard latchLeaves.isEmpty else { throw TrainProtocolError("latch count changed between steps") }
      latchLeaves = zip(c1.latched, values).map { Tensor.param($0.shape, data: $1) }
      latchGrads = c1.latched.map { Tensor([Float](repeating: 0, count: $0.shape.reduce(1, *))).reshape($0.shape) }
      log("[train-dataset] \(values.count) latch leaves, \(values.reduce(0) { $0 + $1.count }) values")
    }
    // 2
    LazyGraphContext.current.clearComputationGraph()
    for (leaf, v) in zip(latchLeaves, values) { leaf.updateDataLazily(v); leaf.grad = nil }
    let (ev, _) = try evaluate(mode: rowMode, latch: .leaves(latchLeaves))
    if let dump = ProcessInfo.processInfo.environment["DGENLISP_KERNEL_DUMP"] {
      DGenConfig.kernelOutputPath = "\(dump)/step\(step)"
    }
    let te = Date()
    var la: Float
    var tFwd = 0.0, tLoss = 0.0
    if o.loss == "metric" {
      // forward render, CPU loss + dL/dy, then backward of Σ y·g in a fresh voice graph
      let flat = try output(ev).realize(frames: o.frames)
      tFwd = Date().timeIntervalSince(te)
      let tl = Date()
      let (loss, g) = metricGradient(flat)
      tLoss = Date().timeIntervalSince(tl)
      la = loss
      LazyGraphContext.current.clearComputationGraph()
      for leaf in latchLeaves { leaf.grad = nil }
      gTable.updateDataLazily(g)
      let (ev2, _) = try evaluate(mode: rowMode, latch: .leaves(latchLeaves))
      _ = try (try output(ev2) * gTable.sampleRow(playhead())).sum().backward(frames: o.frames)
    } else {
      la = try audioLoss(try output(ev)).backward(frames: o.frames).reduce(0, +)
    }
    DGenConfig.kernelOutputPath = nil
    logTiming(String(format: "voice backward %.0f ms wall", Date().timeIntervalSince(te) * 1000))
    if profiling && step == 2 { LazyGraphContext.current.profileGPU(frames: o.frames) }   // per-kernel GPU times of the backward runtime
    let tVoice = Date().timeIntervalSince(te), tStatic1 = te.timeIntervalSince(tPhase0)
    let tg = Date()
    let grads = latchLeaves.map { l in l.grad?.getData() ?? [Float](repeating: 0, count: l.shape.reduce(1, *)) }
    let tGrads = Date().timeIntervalSince(tg)
    let tp3 = Date()
    defer {
      if timing {
        log(String(format: "[phase] static capture + voice graph build %.0f ms | forward render %.0f ms | cpu loss %.0f ms | backward (2nd render + reverse) %.0f ms | grad readback %.0f ms | static backward %.0f ms",
                   tStatic1 * 1000, tFwd * 1000, tLoss * 1000, (tVoice - tFwd - tLoss) * 1000, tGrads * 1000, Date().timeIntervalSince(tp3) * 1000))
      }
    }
    // 3
    LazyGraphContext.current.clearComputationGraph()
    for (g, v) in zip(latchGrads, grads) { g.updateDataLazily(v) }
    for l in latchLeaves { l.grad = nil }
    let (_, c3) = try evaluate(mode: rowMode, latch: .capture)
    guard c3.latched.count == latchGrads.count else { throw TrainProtocolError("latch count changed in pass 3") }
    var reg = Tensor([0.0]).sum()
    for (x, g) in zip(c3.latched, latchGrads) { reg = reg + (x * g).sum() }
    if o.anchor > 0 {
      let u = anchorOn ?? c3.captured[row]
      if let u, let a = anchorLoss(u, row: row) { reg = reg + a * o.anchor }
    }
    for t in tables where o.codeL2 > 0 && anchorOn == nil {
      guard let z = store.leaves["z:" + t.name] else { continue }
      reg = reg + (z * z).sum() * (o.codeL2 / Float(N * t.dim))
    }
    let staticFrames = 1
    let ls = try staticToSignal(reg, frames: staticFrames).backward(frames: staticFrames).reduce(0, +)
    return (la, ls)
  }

  /// [frames, N] time-major dL/dy for the injected surrogate (persistent data tensor).
  lazy var gTable: Tensor = Tensor([Float](repeating: 0, count: o.frames * N)).reshape([o.frames, N])

  /// CPU metric loss of a [frames × N] interleaved render: (mean loss, time-major gradient of
  /// the mean).
  var lastMetric: (band: [Double], mr: [Double]) = ([], [])
  /// Above this many targets metricGradient computes target spectra per call instead of caching all.
  static let metricCacheLimit = 2048
  /// Each target's loss spectra, computed once (the targets do not change between steps).
  lazy var metricTargets: [MetricLoss.Target] = {
    var out = [MetricLoss.Target?](repeating: nil, count: N)
    let lock = NSLock()
    DispatchQueue.concurrentPerform(iterations: N) { r in
      let t = MetricLoss.target(targets[r].map(Double.init), windows: o.windows,
                                waveCutoff: o.waveWeight > 0 ? Double(o.waveCutoff) : nil, sampleRate: Double(sampleRate))
      lock.lock(); out[r] = t; lock.unlock()
    }
    return out.map { $0! }
  }()

  /// `rows`: the target of each rendered column (default: column r is target r).
  func metricGradient(_ flat: [Float], rows: [Int]? = nil) -> (Float, [Float]) {
    let rows = rows ?? Array(0..<N)
    let N = rows.count
    let ml = MetricLoss(windows: o.windows, bandWeight: o.bandWeight, mrWeight: o.mrWeight,
                        waveWeight: o.waveWeight, waveCutoff: o.waveCutoff, sampleRate: Double(sampleRate),
                        hfWeight: o.hfWeight, hfFrom: o.hfFrom)
    var results = [MetricLoss.Result?](repeating: nil, count: N)
    let lock = NSLock()
    // Large datasets: computing every target's spectra up front costs a few MB per target (~25 GB at
    // 6.6k targets), so each minibatch computes its own targets' spectra instead of using the cache.
    let cached: [MetricLoss.Target]? = self.N <= Self.metricCacheLimit ? metricTargets : nil
    DispatchQueue.concurrentPerform(iterations: N) { r in
      var y = [Float](repeating: 0, count: o.frames)
      for f in 0..<o.frames { y[f] = flat[f * N + r] }
      let res = ml.lossAndGradient(y, targets[rows[r]], target: cached?[rows[r]])
      lock.lock(); results[r] = res; lock.unlock()
    }
    var g = [Float](repeating: 0, count: o.frames * N)
    var total = 0.0
    for r in 0..<N {
      let res = results[r]!
      total += res.loss
      for f in 0..<o.frames { g[f * N + r] = res.grad[f] / Float(N) }
    }
    lastMetric = (results.map { $0!.band }, results.map { $0!.mr })
    return (Float(total / Double(N)), g)
  }

  /// Realises several static tensors in one compile (flattened, padded and summed into one).
  func realizeAll(_ ts: [Tensor]) throws -> [[Float]] {
    let counts = ts.map { $0.shape.reduce(1, *) }
    let total = counts.reduce(0, +)
    guard total > 0 else { return ts.map { _ in [] } }
    var packed: Tensor? = nil
    var off = 0
    for (t, n) in zip(ts, counts) {
      let p = t.reshape([n]).pad([(off, total - off - n)])
      packed = packed.map { $0 + p } ?? p
      off += n
    }
    let flat = try realizeStatic(packed!, count: total)
    var out: [[Float]] = []
    off = 0
    for n in counts { out.append(Array(flat[off..<(off + n)])); off += n }
    return out
  }

  /// Realises a static tensor's values (one frame).
  func realizeStatic(_ t: Tensor, count: Int) throws -> [Float] {
    let flat = t.reshape([count])
    let st = SignalTensor.lift(flat)
    let v = try st.realize(frames: 1)
    return Array(v.prefix(count))
  }

  // MARK: export, renders

  func currentRows() throws -> (RowLayout, String, [Float])? {
    guard let pr = paramRows.first, let L = layouts[pr.layout] else { return nil }
    if let leaf = store.leaves["row:" + pr.name] { return (L, pr.name, leaf.getData() ?? []) }
    LazyGraphContext.current.clearComputationGraph()
    let (_, ctx) = try evaluate(mode: .capture)
    guard let u = ctx.captured[pr.name] else { return nil }
    return (L, pr.name, try realizeStatic(u, count: N * L.width))
  }

  func export() throws {
    let ex = run.appendingPathComponent("export")
    try exportLearnables(learnables)
    for t in tables {
      guard let z = store.leaves["z:" + t.name]?.getData() else { continue }
      try DatasetCodes.write(ex.appendingPathComponent("\(t.name).json"), names: names,
                             codes: (0..<N).map { Array(z[($0 * t.dim)..<(($0 + 1) * t.dim)]) },
                             table: t.name)
    }
    for (name, L) in layouts {
      let segs = L.segments.map {
        ["name": $0.name, "offset": $0.offset, "width": $0.width, "squash": $0.squash.rawValue,
         "lo": Double($0.lo), "hi": Double($0.hi)] as [String: Any]
      }
      let d: [String: Any] = ["layout": name, "P": L.width, "segments": segs]
      try JSONSerialization.data(withJSONObject: d, options: [.prettyPrinted]).write(
        to: ex.appendingPathComponent("layout-\(name).json"))
    }
    if let (L, _, u) = try currentRows() {
      try DatasetRows.write(ex.appendingPathComponent("rows.json"), layout: L, names: names, u: u)
    }
  }

  /// Writes each learnable leaf to export/ under its @file name (else NAME.json).
  func exportLearnables(_ infos: [LearnableTensorInfo]) throws {
    let ex = run.appendingPathComponent("export")
    for info in infos {
      guard let t = store.leaves["w:" + info.name] else { continue }
      let file = info.file.map { URL(fileURLWithPath: $0).lastPathComponent } ?? "\(info.name).json"
      try writeTensorJSON(info.shape, t.getData() ?? [], to: ex.appendingPathComponent(file))
    }
  }

  /// Forward render of every row from the current state; per-row MR-STFT (the CPU scorer).
  func finish() throws -> [String: Any] {
    guard !o.noRender, let (L, _, u) = try currentRows() else { return ["stage": o.stage] }
    LazyGraphContext.current.clearComputationGraph()
    let leaf = Tensor(u).reshape([N, L.width])
    let (ev, _) = try evaluate(mode: .leaf(leaf))
    let flat = try output(ev).realize(frames: o.frames)
    var rowsOut: [String: Any] = [:]
    var bands: [Double] = [], mrs: [Double] = []
    let renders = names.indices.map { r in (0..<o.frames).map { flat[$0 * N + r] } }
    var sc = [(Double, Double)](repeating: (0, 0), count: N)
    var lowSNR = [Double](repeating: 0, count: N)
    DispatchQueue.concurrentPerform(iterations: N) { r in
      let y = renders[r]
      guard o.stage != "render" else { return }
      sc[r] = y.allSatisfy(\.isFinite)
        ? MetricLoss.scores(y, targets[r], windows: [64, 128, 256, 512, 1024, 2048, 4096])
        : (.infinity, .infinity)
      let w = MetricLoss.lowWave(y.map(Double.init), targets[r].map(Double.init), cutoff: o.waveCutoff,
                                 sampleRate: Double(sampleRate)).0
      lowSNR[r] = -10 * Foundation.log10(max(w, 1e-12))
    }
    if o.stage == "render", let t = tables.first, let z = store.leaves["z:" + t.name]?.getData() {
      // labels beside the WAVs, in the codes.json format (`--codes` for an encode stage)
      try DatasetCodes.write(run.appendingPathComponent("renders/labels.json"), names: names,
                             codes: (0..<N).map { Array(z[($0 * t.dim)..<(($0 + 1) * t.dim)]) },
                             table: t.name)
    }
    for (r, n) in names.enumerated() {
      try FloatWav.write(run.appendingPathComponent("renders/\(n).wav"), renders[r], sampleRate: Int(sampleRate))
      rowsOut[n] = ["band": sc[r].0, "mr": sc[r].1, "low_snr_db": lowSNR[r]]
      bands.append(sc[r].0); mrs.append(sc[r].1)
    }
    func q(_ v: [Double], _ p: Double) -> Double {
      let s = v.sorted(); return s[min(s.count - 1, Int((Double(s.count - 1) * p).rounded()))]
    }
    let summary: [String: Any] = [
      "stage": o.stage, "steps": o.steps,
      "band_median": q(bands, 0.5), "band_p90": q(bands, 0.9),
      "mr_median": q(mrs, 0.5), "mr_p90": q(mrs, 0.9), "scores": rowsOut,
      "low_snr_median_db": q(lowSNR, 0.5), "low_snr_p10_db": q(lowSNR, 0.1),
    ]
    try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
      .write(to: run.appendingPathComponent("summary-\(o.stage).json"))
    log(String(format: "[train-dataset] %@ done: band median %.3f p90 %.3f, MR median %.4f p90 %.4f, low-band SNR median %.1f dB p10 %.1f dB",
               o.stage, q(bands, 0.5), q(bands, 0.9), q(mrs, 0.5), q(mrs, 0.9), q(lowSNR, 0.5), q(lowSNR, 0.1)))
    return summary
  }
}

enum TrainDatasetCommand {
  static func run(arguments: [String]) -> Never {
    do {
      let o = try TrainDatasetOptions.parse(arguments)
      let trainer = try DatasetTrainer(o)
      let summary = try trainer.train()
      let line = try JSONSerialization.data(withJSONObject: summary.filter { $0.key != "scores" })
      print(String(data: line, encoding: .utf8)!)
      exit(0)
    } catch {
      fputs("train-dataset error: \(error)\n", stderr)
      exit(1)
    }
  }
}

/// Deterministic initialisation RNG (SplitMix64).
struct SplitMix64 {
  var state: UInt64
  init(seed: UInt64) { state = seed }
  mutating func next() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
  mutating func uniform() -> Float { Float(next() >> 40) / Float(1 << 24) }
  /// Fisher–Yates.
  mutating func shuffle<T>(_ a: inout [T]) {
    for i in stride(from: a.count - 1, to: 0, by: -1) { a.swapAt(i, Int(next() % UInt64(i + 1))) }
  }
  mutating func gaussian() -> Float {
    let u1 = max(uniform(), 1e-7), u2 = uniform()
    return (-2 * Foundation.log(u1)).squareRoot() * Foundation.cos(2 * Float.pi * u2)
  }
}

/// 32-bit float mono WAV (renders keep levels above full scale; MiniWav clamps to 16-bit).
enum FloatWav {
  static func write(_ url: URL, _ samples: [Float], sampleRate: Int) throws {
    var d = Data()
    func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
    func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
    d.append(contentsOf: Array("RIFF".utf8)); u32(UInt32(36 + samples.count * 4))
    d.append(contentsOf: Array("WAVEfmt ".utf8)); u32(16); u16(3); u16(1)
    u32(UInt32(sampleRate)); u32(UInt32(sampleRate * 4)); u16(4); u16(32)
    d.append(contentsOf: Array("data".utf8)); u32(UInt32(samples.count * 4))
    for x in samples { withUnsafeBytes(of: x.bitPattern.littleEndian) { d.append(contentsOf: $0) } }
    try d.write(to: url, options: .atomic)
  }
}
