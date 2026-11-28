#if canImport(Metal)
import Accelerate
import Foundation
import Metal

/// Hand-fused Metal LSTM (forward + BPTT backward), NAM-style: stacked LSTM
/// layers over a mono stream, then a linear head.
///
/// This is the *reference* fast path for audio-rate LSTM training. Its weight
/// layout and gate order (i, f, g, o) match `LSTMModel`, so a `snapshot()` from
/// either loads into the other, and `LSTMModel` (built from validated dgen
/// graph ops) is the correctness oracle for these kernels.
///
/// GPU mapping: time is sequential, but batch lanes are independent and the
/// 4H gate rows within a frame are independent. Each lane is one threadgroup;
/// each thread owns gate rows (forward) / hidden units (backward), and two
/// threadgroup barriers per frame separate "compute gates" from "update state".
public final class FusedLSTM {
  public let hidden: Int
  public let layerCount: Int
  public let batch: Int
  public let frames: Int

  /// Parameters, same names/layout as `LSTMModel.snapshot()`:
  /// l{n}.wx [in,4H], l{n}.wh [H,4H], l{n}.b [4H], head.w [H], head.b [1].
  public var params: [String: [Float]]

  private let device: MTLDevice
  private let queue: MTLCommandQueue
  private let fwdPSO: MTLComputePipelineState
  private let bwdPSO: MTLComputePipelineState
  private let wgradPSO: MTLComputePipelineState
  private let wgradChunks = 64

  private struct LayerBuffers {
    let inSize: Int
    let wx, wh, bias: MTLBuffer
    let xin: MTLBuffer  // [B,T,in] (layer 0 owns it; others alias prev hseq)
    let hseq, cseq, gates: MTLBuffer
    let hInit, cInit: MTLBuffer  // [B,H] state carried between forward calls
    let hInitSaved, cInitSaved: MTLBuffer  // the init used by the last forward
    let dz, dx, dhExt: MTLBuffer
    let partials: MTLBuffer  // [(in+H+1), 4H, chunks]
  }
  private var layerBufs: [LayerBuffers] = []
  /// Head weights the last forward used (backward must differentiate the same function).
  private var forwardHeadW: [Float] = []

  public init(
    hidden: Int, layers: Int = 1, batch: Int, frames: Int, seed: UInt64 = 1,
    device: MTLDevice? = nil
  ) throws {
    precondition(hidden <= 256, "FusedLSTM supports hidden <= 256")
    self.hidden = hidden
    self.layerCount = layers
    self.batch = batch
    self.frames = frames
    guard let dev = device ?? MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue()
    else { throw NSError(domain: "FusedLSTM", code: 1, userInfo: [NSLocalizedDescriptionKey: "no Metal device"]) }
    self.device = dev
    self.queue = q
    let opts = MTLCompileOptions()
    if #available(macOS 15.0, *) { opts.mathMode = .safe } else { opts.fastMathEnabled = false }
    let lib = try dev.makeLibrary(source: FusedLSTM.kernelSource, options: opts)
    func pso(_ n: String) throws -> MTLComputePipelineState {
      guard let fn = lib.makeFunction(name: n) else {
        throw NSError(domain: "FusedLSTM", code: 2, userInfo: [NSLocalizedDescriptionKey: "missing kernel \(n)"])
      }
      return try dev.makeComputePipelineState(function: fn)
    }
    fwdPSO = try pso("lstm_fwd")
    bwdPSO = try pso("lstm_bwd")
    wgradPSO = try pso("lstm_wgrad")

    // Same init as LSTMModel(seed:) so the two can be compared directly.
    params = LSTMModel.initialParams(hidden: hidden, layers: layers, seed: seed)

    let G = 4 * hidden
    func buf(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: max(n, 1) * 4, options: .storageModeShared)! }
    var prevH: MTLBuffer? = nil
    for l in 0..<layers {
      let inSize = l == 0 ? 1 : hidden
      let hseq = buf(batch * frames * hidden)
      let lb = LayerBuffers(
        inSize: inSize,
        wx: buf(inSize * G), wh: buf(hidden * G), bias: buf(G),
        xin: prevH ?? buf(batch * frames),
        hseq: hseq, cseq: buf(batch * frames * hidden), gates: buf(batch * frames * G),
        hInit: buf(batch * hidden), cInit: buf(batch * hidden),
        hInitSaved: buf(batch * hidden), cInitSaved: buf(batch * hidden),
        dz: buf(batch * frames * G), dx: buf(batch * frames * inSize),
        dhExt: buf(batch * frames * hidden),
        partials: buf((inSize + hidden + 1) * G * wgradChunks))
      layerBufs.append(lb)
      prevH = hseq
    }
  }

  /// Zero the carried recurrent state (start of a new set of segments).
  public func resetState() {
    for lb in layerBufs {
      memset(lb.hInit.contents(), 0, lb.hInit.length)
      memset(lb.cInit.contents(), 0, lb.cInit.length)
    }
  }

  private func upload() {
    for (l, lb) in layerBufs.enumerated() {
      copy(params[LSTMModel.paramName(layer: l, "wx")]!, lb.wx)
      copy(params[LSTMModel.paramName(layer: l, "wh")]!, lb.wh)
      copy(params[LSTMModel.paramName(layer: l, "b")]!, lb.bias)
    }
  }

  private func copy(_ a: [Float], _ b: MTLBuffer) {
    a.withUnsafeBytes { _ = memcpy(b.contents(), $0.baseAddress!, $0.count) }
  }

  private func floats(_ b: MTLBuffer, _ n: Int) -> UnsafeMutablePointer<Float> {
    b.contents().bindMemory(to: Float.self, capacity: n)
  }

  private struct Dims { var B: UInt32; var T: UInt32; var I: UInt32; var H: UInt32; var chunks: UInt32 }

  private func dims(_ inSize: Int) -> Dims {
    Dims(B: UInt32(batch), T: UInt32(frames), I: UInt32(inSize), H: UInt32(hidden), chunks: UInt32(wgradChunks))
  }

  /// Forward over `x` laid out [B, T] (lane-major). Returns y [B, T].
  /// The final recurrent state is kept, so consecutive calls stream; call
  /// `resetState()` to start lanes from zero.
  @discardableResult
  public func forward(_ x: [Float]) -> [Float] {
    precondition(x.count == batch * frames)
    upload()
    copy(x, layerBufs[0].xin)
    let cb = queue.makeCommandBuffer()!
    for lb in layerBufs {
      // Keep the init state this forward used (backward needs c[-1], h[-1]).
      let blit = cb.makeBlitCommandEncoder()!
      blit.copy(from: lb.hInit, sourceOffset: 0, to: lb.hInitSaved, destinationOffset: 0, size: lb.hInit.length)
      blit.copy(from: lb.cInit, sourceOffset: 0, to: lb.cInitSaved, destinationOffset: 0, size: lb.cInit.length)
      blit.endEncoding()
      let enc = cb.makeComputeCommandEncoder()!
      enc.setComputePipelineState(fwdPSO)
      for (i, b) in [lb.xin, lb.wx, lb.wh, lb.bias, lb.hseq, lb.cseq, lb.gates, lb.hInit, lb.cInit].enumerated() {
        enc.setBuffer(b, offset: 0, index: i)
      }
      var d = dims(lb.inSize)
      enc.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 9)
      let tg = min(4 * hidden, fwdPSO.maxTotalThreadsPerThreadgroup)
      enc.dispatchThreadgroups(MTLSize(width: batch, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
      enc.endEncoding()
    }
    cb.commit()
    cb.waitUntilCompleted()

    // Linear head on the top layer: y = top[BT,H] · w[H] + b (BLAS gemv).
    let top = floats(layerBufs.last!.hseq, batch * frames * hidden)
    forwardHeadW = params["head.w"]!
    let hb = params["head.b"]![0]
    var y = [Float](repeating: hb, count: batch * frames)
    cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(batch * frames), Int32(hidden), 1,
      top, Int32(hidden), forwardHeadW, 1, 1, &y, 1)
    return y
  }

  /// dL/d(input) [B, T] from the last `backward` (layer 0's input gradient),
  /// for chaining the LSTM behind other trainable stages.
  public func inputGradient() -> [Float] {
    let lb = layerBufs[0]
    return Array(UnsafeBufferPointer(start: floats(lb.dx, batch * frames), count: batch * frames))
  }

  /// BPTT for the last `forward`, given dL/dy [B, T]. Returns dL/dparam.
  public func backward(_ dy: [Float]) -> [String: [Float]] {
    precondition(dy.count == batch * frames)
    let H = hidden, G = 4 * H, BT = batch * frames
    var grads: [String: [Float]] = [:]

    // Head grads and dL/dh_top.
    // Head grads (BLAS): dW = topᵀ·dy, db = Σdy, dL/dh_top = dy ⊗ W.
    let top = floats(layerBufs.last!.hseq, BT * H)
    let hw = forwardHeadW.count == H ? forwardHeadW : params["head.w"]!
    var dhw = [Float](repeating: 0, count: H)
    var dhb: Float = 0
    cblas_sgemv(CblasRowMajor, CblasTrans, Int32(BT), Int32(H), 1, top, Int32(H), dy, 1, 0, &dhw, 1)
    vDSP_sve(dy, 1, &dhb, vDSP_Length(BT))
    let dhTop = floats(layerBufs.last!.dhExt, BT * H)
    memset(dhTop, 0, BT * H * 4)
    cblas_sger(CblasRowMajor, Int32(BT), Int32(H), 1, dy, 1, hw, 1, dhTop, Int32(H))
    grads["head.w"] = dhw
    grads["head.b"] = [dhb]

    let cb = queue.makeCommandBuffer()!
    for l in stride(from: layerCount - 1, through: 0, by: -1) {
      let lb = layerBufs[l]
      var d = dims(lb.inSize)
      let enc = cb.makeComputeCommandEncoder()!
      enc.setComputePipelineState(bwdPSO)
      for (i, b) in [lb.xin, lb.wx, lb.wh, lb.cseq, lb.gates, lb.dhExt, lb.dz, lb.dx, lb.cInitSaved].enumerated() {
        enc.setBuffer(b, offset: 0, index: i)
      }
      enc.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 9)
      let tg = min(max(H, lb.inSize), bwdPSO.maxTotalThreadsPerThreadgroup)
      enc.dispatchThreadgroups(MTLSize(width: batch, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))

      // Weight grads: rows = in + H (+1 bias row), cols = 4H, split over chunks of B*T.
      enc.setComputePipelineState(wgradPSO)
      for (i, b) in [lb.xin, lb.hseq, lb.dz, lb.partials, lb.hInitSaved].enumerated() {
        enc.setBuffer(b, offset: 0, index: i)
      }
      enc.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 5)
      let rows = lb.inSize + H + 1
      enc.dispatchThreads(MTLSize(width: G, height: rows, depth: wgradChunks),
        threadsPerThreadgroup: MTLSize(width: min(G, 64), height: 1, depth: 1))
      enc.endEncoding()

      if l > 0 {
        // dL/dh of the layer below = this layer's dx. Copy into its dhExt.
        let blit = cb.makeBlitCommandEncoder()!
        blit.copy(from: lb.dx, sourceOffset: 0, to: layerBufs[l - 1].dhExt, destinationOffset: 0,
          size: BT * H * 4)
        blit.endEncoding()
      }
    }
    cb.commit()
    cb.waitUntilCompleted()

    for (l, lb) in layerBufs.enumerated() {
      let rows = lb.inSize + H + 1
      // Sum chunk partials: partials is [rows*G, chunks] row-major, so a
      // matrix·ones gemv reduces every row at once.
      let part = floats(lb.partials, rows * G * wgradChunks)
      var full = [Float](repeating: 0, count: rows * G)
      let ones = [Float](repeating: 1, count: wgradChunks)
      cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(rows * G), Int32(wgradChunks), 1,
        part, Int32(wgradChunks), ones, 1, 0, &full, 1)
      grads[LSTMModel.paramName(layer: l, "wx")] = Array(full[0..<(lb.inSize * G)])
      grads[LSTMModel.paramName(layer: l, "wh")] = Array(full[(lb.inSize * G)..<((lb.inSize + H) * G)])
      grads[LSTMModel.paramName(layer: l, "b")] = Array(full[((lb.inSize + H) * G)..<(rows * G)])
    }
    return grads
  }

  static let kernelSource = """
    #include <metal_stdlib>
    using namespace metal;
    struct Dims { uint B, T, I, H, chunks; };

    // One threadgroup per lane. xin [B,T,I], wx [I,4H], wh [H,4H], bias [4H].
    kernel void lstm_fwd(device const float* xin [[buffer(0)]],
                         device const float* wx [[buffer(1)]],
                         device const float* wh [[buffer(2)]],
                         device const float* bias [[buffer(3)]],
                         device float* hseq [[buffer(4)]],
                         device float* cseq [[buffer(5)]],
                         device float* gates [[buffer(6)]],
                         device float* hinit [[buffer(7)]],
                         device float* cinit [[buffer(8)]],
                         constant Dims& d [[buffer(9)]],
                         uint b [[threadgroup_position_in_grid]],
                         uint j [[thread_position_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]]) {
      threadgroup float h[256];
      threadgroup float c[256];
      threadgroup float x[256];
      threadgroup float a[1024];
      const uint H = d.H, G = 4 * H, I = d.I, T = d.T;
      for (uint k = j; k < H; k += nt) { h[k] = hinit[b * H + k]; c[k] = cinit[b * H + k]; }
      for (uint t = 0; t < T; t++) {
        const uint bt = b * T + t;
        for (uint k = j; k < I; k += nt) x[k] = xin[bt * I + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = j; g < G; g += nt) {
          float z = bias[g];
          for (uint k = 0; k < I; k++) z = fma(x[k], wx[k * G + g], z);
          for (uint k = 0; k < H; k++) z = fma(h[k], wh[k * G + g], z);
          float v = (g >= 2 * H && g < 3 * H) ? precise::tanh(z) : 1.0f / (1.0f + precise::exp(-z));
          a[g] = v;
          gates[bt * G + g] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = j; k < H; k += nt) {
          float cn = a[H + k] * c[k] + a[k] * a[2 * H + k];
          float hn = a[3 * H + k] * precise::tanh(cn);
          c[k] = cn; h[k] = hn;
          cseq[bt * H + k] = cn; hseq[bt * H + k] = hn;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = j; k < H; k += nt) { hinit[b * H + k] = h[k]; cinit[b * H + k] = c[k]; }
    }

    // Reverse-time BPTT, one threadgroup per lane. Writes dz [B,T,4H] (pre-
    // activation gate grads) and dx [B,T,I] (grad into this layer's input).
    kernel void lstm_bwd(device const float* xin [[buffer(0)]],
                         device const float* wx [[buffer(1)]],
                         device const float* wh [[buffer(2)]],
                         device const float* cseq [[buffer(3)]],
                         device const float* gates [[buffer(4)]],
                         device const float* dhext [[buffer(5)]],
                         device float* dz [[buffer(6)]],
                         device float* dx [[buffer(7)]],
                         device const float* cinit [[buffer(8)]],
                         constant Dims& d [[buffer(9)]],
                         uint b [[threadgroup_position_in_grid]],
                         uint j [[thread_position_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]]) {
      threadgroup float dh[256];
      threadgroup float dc[256];
      threadgroup float z[1024];
      const uint H = d.H, G = 4 * H, I = d.I, T = d.T;
      for (uint k = j; k < H; k += nt) { dh[k] = 0; dc[k] = 0; }
      for (int t = int(T) - 1; t >= 0; t--) {
        const uint bt = b * T + uint(t);
        for (uint k = j; k < H; k += nt) {
          const float ig = gates[bt * G + k], fg = gates[bt * G + H + k];
          const float gg = gates[bt * G + 2 * H + k], og = gates[bt * G + 3 * H + k];
          const float cn = cseq[bt * H + k];
          const float cp = t > 0 ? cseq[(bt - 1) * H + k] : cinit[b * H + k];
          const float tc = precise::tanh(cn);
          const float dhk = dhext[bt * H + k] + dh[k];
          const float dck = dc[k] + dhk * og * (1.0f - tc * tc);
          z[k] = dck * gg * ig * (1.0f - ig);
          z[H + k] = dck * cp * fg * (1.0f - fg);
          z[2 * H + k] = dck * ig * (1.0f - gg * gg);
          z[3 * H + k] = dhk * tc * og * (1.0f - og);
          dc[k] = dck * fg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = j; g < G; g += nt) dz[bt * G + g] = z[g];
        for (uint k = j; k < H; k += nt) {
          float s = 0;
          for (uint g = 0; g < G; g++) s = fma(wh[k * G + g], z[g], s);
          dh[k] = s;
        }
        for (uint k = j; k < I; k += nt) {
          float s = 0;
          for (uint g = 0; g < G; g++) s = fma(wx[k * G + g], z[g], s);
          dx[bt * I + k] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    // Partial weight grads. Row r < I: dWx[r] = sum x[r]*dz; r < I+H: dWh with
    // h[t-1]; r == I+H: bias. Grid (4H, rows, chunks); chunk c covers a slice of
    // the B*T samples. Partials [(rows*4H + g)*chunks + c].
    kernel void lstm_wgrad(device const float* xin [[buffer(0)]],
                           device const float* hseq [[buffer(1)]],
                           device const float* dz [[buffer(2)]],
                           device float* partials [[buffer(3)]],
                           device const float* hinit [[buffer(4)]],
                           constant Dims& d [[buffer(5)]],
                           uint3 gid [[thread_position_in_grid]]) {
      const uint H = d.H, G = 4 * H, I = d.I, T = d.T, BT = d.B * d.T;
      const uint g = gid.x, r = gid.y, c = gid.z;
      if (g >= G || r > I + H || c >= d.chunks) return;
      const uint per = (BT + d.chunks - 1) / d.chunks;
      const uint n0 = c * per, n1 = min(BT, n0 + per);
      float s = 0;
      for (uint n = n0; n < n1; n++) {
        float v;
        if (r < I) {
          v = xin[n * I + r];
        } else if (r < I + H) {
          const uint t = n % T, k = r - I;
          v = t > 0 ? hseq[(n - 1) * H + k] : hinit[(n / T) * H + k];
        } else {
          v = 1.0f;
        }
        s = fma(v, dz[n * G + g], s);
      }
      partials[(r * G + g) * d.chunks + c] = s;
    }
    """
}
#endif
