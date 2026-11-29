public enum ANSI {
    public static let reset = "\u{001B}[0m"
    public static let bold = "\u{001B}[1m"

    public static let red = "\u{001B}[38;5;196m"  // bright red
    public static let green = "\u{001B}[38;5;46m"  // neon green
    public static let yellow = "\u{001B}[38;5;226m"  // bright yellow
    public static let blue = "\u{001B}[38;5;39m"  // electric blue
    public static let magenta = "\u{001B}[38;5;201m"  // hot pink
    public static let cyan = "\u{001B}[38;5;51m"  // aqua blue
    public static let orange = "\u{001B}[38;5;208m"  // deep orange
    public static let gray = "\u{001B}[38;5;245m"  // soft gray
    public static let white = "\u{001B}[38;5;15m"  // bright white
}

extension UOp {
    public func prettyDescription() -> String {
        let opStr: String
        switch op {
        case let .blockGateTest(value, varying):
            opStr = "blockGateTest(\(value), frameVarying: \(varying))"
        case let .circuitNewton(spec, ins, _):
            opStr = "circuitNewton(P=\(spec.distinctPorts), R=\(spec.rawPorts), iters=\(spec.iterations), ins=\(ins.count))"
        case let .frameGateTest(value):
            opStr = "frameGateTest(\(value))"
        case let .add(a, b):
            opStr = "\(ANSI.green)add\(ANSI.reset)(\(a), \(b))"
        case let .sub(a, b):
            opStr = "\(ANSI.green)sub\(ANSI.reset)(\(a), \(b))"
        case let .mul(a, b):
            opStr = "\(ANSI.green)mul\(ANSI.reset)(\(a), \(b))"
        case let .div(a, b):
            opStr = "\(ANSI.green)div\(ANSI.reset)(\(a), \(b))"
        case let .and(a, b):
            opStr = "\(ANSI.green)and\(ANSI.reset)(\(a), \(b))"
        case let .or(a, b):
            opStr = "\(ANSI.green)or\(ANSI.reset)(\(a), \(b))"
        case let .xor(a, b):
            opStr = "\(ANSI.green)xor\(ANSI.reset)(\(a), \(b))"
        case let .abs(a):
            opStr = "\(ANSI.green)abs\(ANSI.reset)(\(a))"
        case let .sign(a):
            opStr = "\(ANSI.green)sign\(ANSI.reset)(\(a))"
        case let .floor(a):
            opStr = "\(ANSI.green)floor\(ANSI.reset)(\(a))"
        case let .ceil(a):
            opStr = "\(ANSI.green)ceil\(ANSI.reset)(\(a))"
        case let .round(a):
            opStr = "\(ANSI.green)round\(ANSI.reset)(\(a))"
        case let .noise(cellId):
            opStr = "\(ANSI.green)noise\(ANSI.reset)(\(cellId))"
        case let .memoryRead(base, offset):
            opStr = "\(ANSI.cyan)memoryRead\(ANSI.reset)(\(base), \(offset))"
        case let .memoryWrite(base, offset, value):
            opStr = "\(ANSI.cyan)memoryWrite\(ANSI.reset)(\(base), \(offset), \(value))"
        case let .memoryAccumulate(base, offset, value):
            opStr = "\(ANSI.cyan)memoryAccumulate\(ANSI.reset)(\(base), \(offset), \(value))"
        case let .simdBroadcastLoad(base, offset):
            opStr = "\(ANSI.cyan)simdBroadcastLoad\(ANSI.reset)(\(base), \(offset))"
        case let .broadcastScalar(src):
            opStr = "\(ANSI.cyan)broadcastScalar\(ANSI.reset)(\(src))"
        case let .sin(a):
            opStr = "\(ANSI.green)sin\(ANSI.reset)(\(a))"
        case let .cos(a):
            opStr = "\(ANSI.green)cos\(ANSI.reset)(\(a))"
        case let .tan(a):
            opStr = "\(ANSI.green)tan\(ANSI.reset)(\(a))"
        case let .atan(a):
            opStr = "\(ANSI.green)atan\(ANSI.reset)(\(a))"
        case let .tanh(a):
            opStr = "\(ANSI.green)tanh\(ANSI.reset)(\(a))"
        case let .exp(a):
            opStr = "\(ANSI.green)exp\(ANSI.reset)(\(a))"
        case let .log(a):
            opStr = "\(ANSI.green)log\(ANSI.reset)(\(a))"
        case let .log10(a):
            opStr = "\(ANSI.green)log10\(ANSI.reset)(\(a))"
        case let .delay1(a, b):
            opStr = "\(ANSI.cyan)delay1\(ANSI.reset)(\(a), \(b))"
        case let .sqrt(a):
            opStr = "\(ANSI.green)sqrt\(ANSI.reset)(\(a))"
        case let .pow(base, exponent):
            opStr = "\(ANSI.green)pow\(ANSI.reset)(\(base), \(exponent))"
        case let .atan2(y, x):
            opStr = "\(ANSI.green)atan2\(ANSI.reset)(\(y), \(x))"
        case let .min(y, x):
            opStr = "\(ANSI.green)min\(ANSI.reset)(\(y), \(x))"
        case let .max(y, x):
            opStr = "\(ANSI.green)max\(ANSI.reset)(\(y), \(x))"
        case let .gt(a, b):
            opStr = "\(ANSI.yellow)gt\(ANSI.reset)(\(a), \(b))"
        case let .gte(a, b):
            opStr = "\(ANSI.yellow)gte\(ANSI.reset)(\(a), \(b))"
        case let .lte(a, b):
            opStr = "\(ANSI.yellow)lte\(ANSI.reset)(\(a), \(b))"
        case let .lt(a, b):
            opStr = "\(ANSI.yellow)lt\(ANSI.reset)(\(a), \(b))"
        case let .eq(a, b):
            opStr = "\(ANSI.yellow)eq\(ANSI.reset)(\(a), \(b))"
        case let .mod(a, b):
            opStr = "\(ANSI.yellow)mod\(ANSI.reset)(\(a), \(b))"
        case let .selector(_, _):
            opStr = "\(ANSI.yellow)selector\(ANSI.reset)()"
        case let .load(cell):
            opStr = "\(ANSI.cyan)load\(ANSI.reset)(\(cell))"
        case let .store(cell, val):
            opStr = "\(ANSI.cyan)store\(ANSI.reset)(\(cell), \(val))"
        case let .mutate(varID, val):
            opStr = "\(ANSI.red)mutate\(ANSI.reset)(\(varID), \(val))"
        case let .beginIf(cond):
            opStr = "\(ANSI.magenta)beginIf\(ANSI.reset)(\(cond))"
        case let .defineGlobal(cond):
            opStr = "\(ANSI.magenta)defineGlobal\(ANSI.reset)(\(cond))"
        case let .loadGlobal(cond):
            opStr = "\(ANSI.magenta)loadGlobal\(ANSI.reset)(\(cond))"
        case .endIf:
            opStr = "\(ANSI.magenta)endIf\(ANSI.reset)"
        case let .gswitch(a, b, t):
            opStr = "\(ANSI.green)switch\(ANSI.reset)(\(a), \(b), \(t))"
        case let .latch(a, b):
            opStr = "\(ANSI.green)latch\(ANSI.reset)(\(a), \(b))"
        case let .eventLatch(c, a, b):
            opStr = "\(ANSI.green)eventLatch\(ANSI.reset)(\(c), \(a), \(b))"
        case let .beginLoop(a, b):
            opStr = "\(ANSI.green)begin_loop\(ANSI.reset)(\(a), \(b))"
        case let .beginReverseLoop(a):
            opStr = "\(ANSI.green)begin_reverse_loop\(ANSI.reset)(\(a))"
        case let .beginForLoop(loopVar, count):
            opStr = "\(ANSI.green)beginForLoop\(ANSI.reset)(\(loopVar), \(count))"
        case let .defineConstant(constantId, value):
            opStr = "\(ANSI.green)defineConstant\(ANSI.reset)(\(constantId),\(value))"
        case .endLoop:
            opStr = "\(ANSI.green)endLoop\(ANSI.reset)"
        case let .beginRange(a, b):
            opStr = "\(ANSI.green)beginRange\(ANSI.reset)(\(a), \(b))"
        case .endRange:
            opStr = "\(ANSI.green)endRange\(ANSI.reset)"
        case let .output(a, b):
            opStr = "\(ANSI.green)output\(ANSI.reset)(\(a), \(b))"
        case let .input(a):
            opStr = "\(ANSI.green)input\(ANSI.reset)(\(a))"
        case .frameCount:
            opStr = "\(ANSI.magenta)frameCount\(ANSI.reset)"
        case .hostSampleRate:
            opStr = "\(ANSI.magenta)hostSampleRate\(ANSI.reset)"
        case let .loadTape(val, offset):
            opStr = "\(ANSI.magenta)loadTape\(ANSI.reset)(\(val), \(offset))"
        case let .mse(a, b):
            opStr = "\(ANSI.green)mse\(ANSI.reset)(\(a), \(b))"
        // removed ring-only spectral printouts
        case .frameIndex:
            opStr = "\(ANSI.magenta)frameIndex\(ANSI.reset)"
        case .threadIndex:
            opStr = "\(ANSI.magenta)threadIndex\(ANSI.reset)"
        case let .identity(a):
            opStr = "\(ANSI.green)identity\(ANSI.reset)(\(a))"
        case let .cast(expr, castType):
            let typeStr = castType == .int ? "int" : "float"
            opStr = "\(ANSI.green)cast\(ANSI.reset)(\(expr), \(typeStr))"
        case let .declareVar(value):
            opStr = "\(ANSI.cyan)declareVar\(ANSI.reset)(\(value))"
        case let .beginParallelRange(count):
            opStr = "\(ANSI.magenta)beginParallelRange\(ANSI.reset)(\(count))"
        case .endParallelRange:
            opStr = "\(ANSI.magenta)endParallelRange\(ANSI.reset)"
        case let .setThreadCountScale(scale):
            opStr = "\(ANSI.magenta)setThreadCountScale\(ANSI.reset)(\(scale))"
        case let .setFrameIndex(idx):
            opStr = "\(ANSI.magenta)setFrameIndex\(ANSI.reset)(\(idx))"
        case let .reshape(shape):
            opStr = "\(ANSI.cyan)reshape\(ANSI.reset)(\(shape))"
        case let .transpose(axes):
            opStr = "\(ANSI.cyan)transpose\(ANSI.reset)(\(axes))"
        case let .shrink(ranges):
            opStr = "\(ANSI.cyan)shrink\(ANSI.reset)(\(ranges))"
        case let .pad(padding):
            opStr = "\(ANSI.cyan)pad\(ANSI.reset)(\(padding))"
        case let .expandView(shape):
            opStr = "\(ANSI.cyan)expandView\(ANSI.reset)(\(shape))"
        case let .repeatView(repeats):
            opStr = "\(ANSI.cyan)repeatView\(ANSI.reset)(\(repeats))"
        case .broadcastAccess:
            opStr = "\(ANSI.cyan)broadcastAccess\(ANSI.reset)"
        case let .sumAxisMarker(nodeId, axis, inShape, outShape, inFrameAware, outFrameAware):
            opStr = "\(ANSI.cyan)sumAxisMarker\(ANSI.reset)(node=\(nodeId), axis=\(axis), in=\(inShape), out=\(outShape), inFA=\(inFrameAware), outFA=\(outFrameAware))"
        case let .maxAxisMarker(nodeId, axis, inShape, outShape, inFrameAware, outFrameAware):
            opStr = "\(ANSI.cyan)maxAxisMarker\(ANSI.reset)(node=\(nodeId), axis=\(axis), in=\(inShape), out=\(outShape), inFA=\(inFrameAware), outFA=\(outFrameAware))"
        case let .meanAxisMarker(nodeId, axis, inShape, outShape, inFrameAware, outFrameAware):
            opStr = "\(ANSI.cyan)meanAxisMarker\(ANSI.reset)(node=\(nodeId), axis=\(axis), in=\(inShape), out=\(outShape), inFA=\(inFrameAware), outFA=\(outFrameAware))"
        case let .expandAxisMarker(nodeId, axis, inShape, outShape, inFrameAware, outFrameAware):
            opStr = "\(ANSI.cyan)expandAxisMarker\(ANSI.reset)(node=\(nodeId), axis=\(axis), in=\(inShape), out=\(outShape), inFA=\(inFrameAware), outFA=\(outFrameAware))"
        case let .beginHopCheck(cond):
            opStr = "\(ANSI.magenta)beginHopCheck\(ANSI.reset)(\(cond))"
        case .endHopCheck:
            opStr = "\(ANSI.magenta)endHopCheck\(ANSI.reset)"
        case .threadgroupPositionX:
            opStr = "\(ANSI.cyan)threadgroupPositionX\(ANSI.reset)"
        case .threadgroupPositionY:
            opStr = "\(ANSI.cyan)threadgroupPositionY\(ANSI.reset)"
        case .threadgroupPositionZ:
            opStr = "\(ANSI.cyan)threadgroupPositionZ\(ANSI.reset)"
        case .simdgroupMatrixZero:
            opStr = "\(ANSI.cyan)simdgroupMatrixZero\(ANSI.reset)"
        case let .simdgroupLoad(cellId, offset, stride, transpose):
            opStr = "\(ANSI.cyan)simdgroupLoad\(ANSI.reset)(cell=\(cellId), offset=\(offset), stride=\(stride)\(transpose ? ", T" : ""))"
        case let .simdgroupLoadScratch(scratchId, offset, stride, transpose):
            opStr = "\(ANSI.cyan)simdgroupLoadScratch\(ANSI.reset)(scratch=\(scratchId), offset=\(offset), stride=\(stride)\(transpose ? ", T" : ""))"
        case let .simdgroupStore(src, cellId, offset, stride):
            opStr = "\(ANSI.cyan)simdgroupStore\(ANSI.reset)(src=\(src), cell=\(cellId), offset=\(offset), stride=\(stride))"
        case let .simdgroupMultiplyAccumulate(a, b, acc):
            opStr = "\(ANSI.cyan)simdgroupMAD\(ANSI.reset)(\(a), \(b), acc=\(acc))"
        case let .threadgroupArrayDecl(scratchId, size):
            opStr = "\(ANSI.cyan)threadgroupArrayDecl\(ANSI.reset)(scratch=\(scratchId), size=\(size))"
        case let .threadgroupRead(scratchId, offset):
            opStr = "\(ANSI.cyan)threadgroupRead\(ANSI.reset)(scratch=\(scratchId), \(offset))"
        case let .threadgroupWrite(scratchId, offset, value):
            opStr = "\(ANSI.cyan)threadgroupWrite\(ANSI.reset)(scratch=\(scratchId), \(offset), \(value))"
        case .threadgroupBarrier:
            opStr = "\(ANSI.magenta)threadgroupBarrier\(ANSI.reset)"
        case .threadgroupDeviceBarrier:
            opStr = "\(ANSI.magenta)threadgroupDeviceBarrier\(ANSI.reset)"
        case .threadIndexInThreadgroup:
            opStr = "\(ANSI.magenta)tidInThreadgroup\(ANSI.reset)"
        case .simdgroupIndexInThreadgroup:
            opStr = "\(ANSI.magenta)sgidInThreadgroup\(ANSI.reset)"
        case let .acceleratedFFTCall(log2N, reCell, imCell, inverse):
            let dir = inverse ? "inverse" : "forward"
            opStr = "\(ANSI.magenta)acceleratedFFTCall\(ANSI.reset)(log2N=\(log2N), re=\(reCell), im=\(imCell), \(dir))"
        case let .matVecCall(M, K, N, xCell, _, wCell, _, yCell, _, _):
            opStr = "\(ANSI.magenta)matVecCall\(ANSI.reset)(M=\(M), K=\(K), N=\(N), x=\(xCell), w=\(wCell), y=\(yCell))"
        case let .partitionedSpectralMACCall(K, N, pIdx, rRe, rIm, iRe, iIm, oRe, oIm):
            opStr = "\(ANSI.magenta)partitionedSpectralMACCall\(ANSI.reset)(K=\(K), N=\(N), pIdx=\(pIdx), ring=[\(rRe),\(rIm)], ir=[\(iRe),\(iIm)], out=[\(oRe),\(oIm)])"
        }

        return "\(ANSI.bold)UOp\(ANSI.reset)(op: \(opStr), value: \(value))"
    }
}
