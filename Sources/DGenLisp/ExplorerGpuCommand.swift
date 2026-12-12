// ExplorerGpuCommand.swift — Persistent compile-once Metal GPU forward batch
// renderer (`explorer-gpu-render`) and batched Metal GPU autograd refiner
// (`explorer-gpu-refine`) for eseq's Synth Explorer Recreation Mode.
//
// Keeping render (`realize`) and refine (`backward`) as separate subcommands
// strictly preserves DGenLazy's process-isolation invariant while enabling
// zero-recompile GPU batch rendering across thousands of Sobol/CMA-ES
// candidates and simultaneous multi-avenue GPU Adam polish.

import DGen
import DGenLazy
import DGenTrainProtocol
import Foundation
#if !canImport(Darwin)
import CoreFoundation
#endif

enum ExplorerGpuCommand {
    private static func emitJSONLine(_ object: [String: Any]) {
        if let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) {
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data("\n".utf8))
        }
    }

    private static func failAndExit(_ message: String, code: Int32 = 0) -> Never {
        emitJSONLine(["ok": false, "error": message])
        exit(code)
    }

    private struct DeclaredParam {
        let name: String
        let min: Float
        let max: Float
        let defaultValue: Float
        let hidden: Bool
        let generated: Bool
    }

    /// Parse & lower an instrument patch for single-note evaluation, returning
    /// the lowered AST nodes plus every declared parameter's bounds/default.
    private static func lowerForForward(
        patchSource: String,
        assetBase: URL,
        sampleRate: Float,
        pitchHz: Double,
        gateFrames: Int,
        analyticADSR: Bool,
        filterSurrogate: Bool
    ) throws -> (nodes: [ASTNode], params: [DeclaredParam]) {
        let rawNodes = try parseSource(patchSource)
        let stripped = ExcitationLowering.stripModulation(nodes: rawNodes)
        let modLowered = try lowerModulation(in: stripped)
        let driven = ExcitationLowering.drive(
            nodes: modLowered,
            pitchHz: pitchHz,
            gateFrames: gateFrames,
            sampleRate: Double(sampleRate)
        )
        var nodes = driven.nodes
        if analyticADSR {
            nodes = try AnalyticADSRLowering.lower(nodes: nodes, gateFrames: gateFrames)
        }
        if filterSurrogate {
            nodes = FilterSurrogateLowering.lower(nodes: nodes, window: 512, hop: 128)
        }

        // Scalar dry-run on C backend to inspect declared params and defaults.
        DGenConfig.backend = .c
        DGenConfig.sampleRate = sampleRate
        LazyGraphContext.reset()
        let probeEval = LispEvaluator(sourceDirectory: assetBase)
        probeEval.probesEnabled = false
        probeEval.skipHostOnlyOutputs = true
        try probeEval.evaluate(nodes: nodes)
        guard !probeEval.outputs.isEmpty else {
            throw TrainProtocolError("patch produced no audio outputs")
        }

        let declared: [DeclaredParam] = probeEval.params.map { p in
            let lo = p.min ?? p.defaultValue
            let hi = p.max ?? p.defaultValue
            return DeclaredParam(
                name: p.canonicalName,
                min: lo,
                max: hi,
                defaultValue: p.defaultValue,
                hidden: p.hidden,
                generated: p.generatedKind != nil
            )
        }
        return (nodes, declared)
    }

    /// Combine all audio output channels (excluding modulator and `@amp`
    /// channels) by averaging them, matching `ExplorerDylibPool`'s mono sum.
    private static func combinedAudioOutput(from evaluator: LispEvaluator) -> SignalTensor? {
        let audio = evaluator.tensorOutputs.filter { out in
            out.modulatorSlot == nil && out.name?.lowercased() != "amp"
        }
        guard !audio.isEmpty else {
            return (evaluator.tensorOutputs.first { $0.channel == 0 } ?? evaluator.tensorOutputs.first)?.signal
        }
        if audio.count == 1 {
            return audio[0].signal
        }
        var sum = audio[0].signal
        for extra in audio.dropFirst() {
            sum = sum + extra.signal
        }
        return sum * Signal.constant(1.0 / Float(audio.count))
    }

    // MARK: - Persistent Compile-Once Metal GPU Forward Batch Renderer

    static func runRender(arguments: [String]) -> Never {
        var patchPath: String?
        var assetBasePath: String?
        var sampleRate: Float = 44100
        var lanes: Int = 64
        var frames: Int = 16384
        var gateFrames: Int = 8192
        var pitchHz: Double = 110.0
        var backendName: String = "metal"

        var i = 0
        while i < arguments.count {
            let arg = arguments[i]
            func nextVal() -> String {
                i += 1
                guard i < arguments.count else { failAndExit("missing value for \(arg)", code: 2) }
                return arguments[i]
            }
            switch arg {
            case "--patch": patchPath = nextVal()
            case "--asset-base": assetBasePath = nextVal()
            case "--sample-rate": sampleRate = Float(nextVal()) ?? 44100
            case "--lanes": lanes = max(1, min(2048, Int(nextVal()) ?? 64))
            case "--frames": frames = max(1024, min(65536, Int(nextVal()) ?? 16384))
            case "--gate-frames": gateFrames = max(64, Int(nextVal()) ?? 8192)
            case "--pitch-hz": pitchHz = Double(nextVal()) ?? 110.0
            case "--backend": backendName = nextVal().lowercased()
            default:
                failAndExit("unknown option: \(arg)", code: 2)
            }
            i += 1
        }

        guard let patchPath else {
            failAndExit("missing required --patch <file.lisp>", code: 2)
        }
        let patchURL = URL(fileURLWithPath: patchPath)
        let assetBase = assetBasePath.map { URL(fileURLWithPath: $0) }
            ?? patchURL.deletingLastPathComponent()

        let patchSource: String
        do {
            patchSource = try String(contentsOf: patchURL, encoding: .utf8)
        } catch {
            failAndExit("cannot read patch: \(error)")
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let lowered: (nodes: [ASTNode], params: [DeclaredParam])
        do {
            lowered = try lowerForForward(
                patchSource: patchSource,
                assetBase: assetBase,
                sampleRate: sampleRate,
                pitchHz: pitchHz,
                gateFrames: min(gateFrames, frames),
                analyticADSR: false,
                filterSurrogate: false
            )
        } catch {
            failAndExit("lower failed: \(error)")
        }

        // Compile the [lanes]-wide Metal forward graph ONCE.
        DGenConfig.backend = backendName == "c" ? .c : .metal
        DGenConfig.sampleRate = sampleRate
        DGenConfig.maxFrameCount = frames
        DGenConfig.defaultFrameCount = frames
        LazyGraphContext.preserveCompilationCaches = true
        LazyGraphContext.reset()

        let one = Signal.constant(1)
        var paramTensors: [(param: DeclaredParam, tensor: Tensor)] = []
        var batchParamValues: [String: EvalResult] = [:]
        for p in lowered.params {
            let t = Tensor([Float](repeating: p.defaultValue, count: lanes), requiresGrad: false)
            paramTensors.append((p, t))
            batchParamValues[p.name] = .signalTensor(t * one)
        }

        let runner: CompiledSignalTensorRunner
        do {
            let evaluator = LispEvaluator(
                sourceDirectory: assetBase,
                batchLaneCount: lanes,
                batchParameterValues: batchParamValues
            )
            evaluator.probesEnabled = false
            evaluator.skipHostOnlyOutputs = true
            try evaluator.evaluate(nodes: lowered.nodes)
            guard let output = combinedAudioOutput(from: evaluator) else {
                failAndExit("batched patch produced no tensor output")
            }
            runner = try output.compileRunner(frames: frames)
        } catch {
            failAndExit("gpu batch compile failed: \(error)")
        }

        let compileMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        emitJSONLine([
            "ok": true,
            "backend": backendName == "c" ? "c" : "metal",
            "lanes": lanes,
            "frames": frames,
            "params": lowered.params.map(\.name),
            "compile_ms": compileMs,
        ])

        // Persistent request loop: each stdin line is a JSON command.
        while let line = readLine(strippingNewline: true) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            guard let data = trimmed.data(using: .utf8),
                  let req = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let op = req["op"] as? String
            else {
                emitJSONLine(["ok": false, "error": "invalid JSON request"])
                continue
            }

            if op == "quit" {
                emitJSONLine(["ok": true, "op": "quit"])
                exit(0)
            }

            if op != "render" {
                emitJSONLine(["ok": false, "error": "unknown op: \(op)"])
                continue
            }

            guard let outBin = req["out_bin"] as? String,
                  let candidates = req["candidates"] as? [[String: Any]]
            else {
                emitJSONLine(["ok": false, "error": "render expects out_bin and candidates"])
                continue
            }

            let count = candidates.count
            if count == 0 {
                let empty = Data()
                try? empty.write(to: URL(fileURLWithPath: outBin))
                emitJSONLine(["ok": true, "count": 0, "frames": frames, "gpu_ms": 0.0])
                continue
            }

            let tRun = CFAbsoluteTimeGetCurrent()
            var outFlat = [Float](repeating: 0, count: count * frames)
            var start = 0
            var runError: String? = nil

            while start < count {
                let actual = min(lanes, count - start)
                var updates: [(Tensor, [Float])] = []
                updates.reserveCapacity(paramTensors.count)
                for (p, tensor) in paramTensors {
                    var col = [Float](repeating: p.defaultValue, count: lanes)
                    for lane in 0..<actual {
                        let cand = candidates[start + lane]
                        if let num = cand[p.name] as? NSNumber {
                            let v = num.floatValue
                            if v.isFinite {
                                col[lane] = p.min < p.max ? min(max(v, p.min), p.max) : v
                            }
                        }
                    }
                    if actual < lanes {
                        let padVal = col[actual - 1]
                        for lane in actual..<lanes {
                            col[lane] = padVal
                        }
                    }
                    updates.append((tensor, col))
                }

                do {
                    let interleaved = try runner.run(updates: updates)
                    // Deinterleave [frames, lanes] -> row-major [count, frames]
                    interleaved.withUnsafeBufferPointer { src in
                        outFlat.withUnsafeMutableBufferPointer { dst in
                            let srcBase = src.baseAddress!
                            let dstBase = dst.baseAddress!
                            for lane in 0..<actual {
                                let dstRow = dstBase + (start + lane) * frames
                                for f in 0..<frames {
                                    dstRow[f] = srcBase[f * lanes + lane]
                                }
                            }
                        }
                    }
                } catch {
                    runError = "\(error)"
                    break
                }
                start += actual
            }

            if let runError {
                emitJSONLine(["ok": false, "error": runError])
                continue
            }

            do {
                let bytes = outFlat.withUnsafeBufferPointer { buf in
                    Data(buffer: buf)
                }
                try bytes.write(to: URL(fileURLWithPath: outBin), options: .atomic)
            } catch {
                emitJSONLine(["ok": false, "error": "failed writing out_bin: \(error)"])
                continue
            }

            let gpuMs = (CFAbsoluteTimeGetCurrent() - tRun) * 1000.0
            emitJSONLine([
                "ok": true,
                "count": count,
                "frames": frames,
                "gpu_ms": gpuMs,
            ])
        }
        exit(0)
    }

    // MARK: - Batched Metal GPU Autograd Refinement (Top-K Avenues in Parallel)

    static func runRefine(arguments: [String]) -> Never {
        var patchPath: String?
        var assetBasePath: String?
        var targetWavPath: String?
        var candidatesPath: String?
        var outPath: String?
        var sampleRate: Float = 44100
        var frames: Int = 16384
        var gateFrames: Int = 8192
        var pitchHz: Double = 110.0
        var steps: Int = 60
        var lr: Float = 0.008
        var maxSeconds: Double = 25.0
        var learnableFilter: Set<String>? = nil
        var filterSurrogate: Bool = false
        var backendName: String = "metal"

        var i = 0
        while i < arguments.count {
            let arg = arguments[i]
            func nextVal() -> String {
                i += 1
                guard i < arguments.count else { failAndExit("missing value for \(arg)", code: 2) }
                return arguments[i]
            }
            switch arg {
            case "--patch": patchPath = nextVal()
            case "--asset-base": assetBasePath = nextVal()
            case "--target": targetWavPath = nextVal()
            case "--candidates": candidatesPath = nextVal()
            case "--out": outPath = nextVal()
            case "--sample-rate": sampleRate = Float(nextVal()) ?? 44100
            case "--frames": frames = max(1024, min(65536, Int(nextVal()) ?? 16384))
            case "--gate-frames": gateFrames = max(64, Int(nextVal()) ?? 8192)
            case "--pitch-hz": pitchHz = Double(nextVal()) ?? 110.0
            case "--steps": steps = max(1, min(400, Int(nextVal()) ?? 60))
            case "--lr": lr = max(1e-4, min(0.1, Float(nextVal()) ?? 0.008))
            case "--max-seconds": maxSeconds = max(2.0, min(300.0, Double(nextVal()) ?? 25.0))
            case "--learnable":
                let raw = nextVal()
                let names = raw.split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }
                    .filter { !$0.isEmpty }
                learnableFilter = Set(names)
            case "--filter-surrogate":
                filterSurrogate = true
            case "--no-filter-surrogate":
                filterSurrogate = false
            case "--backend": backendName = nextVal().lowercased()
            default:
                failAndExit("unknown option: \(arg)", code: 2)
            }
            i += 1
        }

        guard let patchPath, let targetWavPath, let candidatesPath, let outPath else {
            failAndExit("explorer-gpu-refine requires --patch --target --candidates --out", code: 2)
        }

        let patchURL = URL(fileURLWithPath: patchPath)
        let assetBase = assetBasePath.map { URL(fileURLWithPath: $0) }
            ?? patchURL.deletingLastPathComponent()

        let patchSource: String
        let targetAudio: (samples: [Float], sampleRate: Float)
        let rawCandidates: [[String: Double]]
        do {
            patchSource = try String(contentsOf: patchURL, encoding: .utf8)
            targetAudio = try AudioFile.load(url: URL(fileURLWithPath: targetWavPath), mono: true)
            let cData = try Data(contentsOf: URL(fileURLWithPath: candidatesPath))
            guard let parsed = try JSONSerialization.jsonObject(with: cData) as? [[String: Double]] else {
                failAndExit("candidates JSON must be an array of param dicts")
            }
            rawCandidates = parsed
        } catch {
            failAndExit("failed loading refine inputs: \(error)")
        }

        guard !rawCandidates.isEmpty else {
            failAndExit("no candidates supplied to explorer-gpu-refine")
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let effectiveSR = targetAudio.sampleRate > 0 ? targetAudio.sampleRate : sampleRate
        let crop = min(frames, max(2048, targetAudio.samples.count))
        let prepared = DirectionTrainer.preparedTarget(targetAudio.samples, frames: crop)

        let lowered: (nodes: [ASTNode], params: [DeclaredParam])
        do {
            lowered = try lowerForForward(
                patchSource: patchSource,
                assetBase: assetBase,
                sampleRate: effectiveSR,
                pitchHz: pitchHz,
                gateFrames: min(gateFrames, crop),
                analyticADSR: true,
                filterSurrogate: filterSurrogate
            )
        } catch {
            failAndExit("refine lowering failed: \(error)")
        }

        // Determine gradient-reachable continuous parameters.
        DGenConfig.backend = .c
        DGenConfig.sampleRate = effectiveSR
        LazyGraphContext.reset()
        let gradEval = LispEvaluator(sourceDirectory: assetBase)
        let gradReachable: Set<CellID>
        do {
            try gradEval.evaluate(nodes: lowered.nodes)
            if let out = (gradEval.outputs.first { $0.channel == 0 } ?? gradEval.outputs.first) {
                gradReachable = LazyGraphContext.current.gradientReachableParamCells(from: out.signal)
            } else {
                gradReachable = []
            }
        } catch {
            failAndExit("grad-reachability analysis failed: \(error)")
        }

        var transforms: [DirectionTrainer.TransformedParam] = []
        var fixedDefaults: [String: Float] = [:]
        for p in gradEval.params {
            let lo = p.min ?? p.defaultValue
            let hi = p.max ?? p.defaultValue
            fixedDefaults[p.canonicalName] = p.defaultValue
            guard !p.hidden, p.generatedKind == nil, lo < hi else { continue }
            if let cell = p.cellId, !gradReachable.contains(cell) { continue }
            if let allowed = learnableFilter, !allowed.contains(p.canonicalName) { continue }
            transforms.append(
                DirectionTrainer.TransformedParam(
                    LearnableParam(name: p.canonicalName, min: lo, max: hi, seedValue: p.defaultValue)
                )
            )
        }

        guard !transforms.isEmpty else {
            failAndExit("no gradient-reachable learnable continuous parameters")
        }

        // Build per-lane initial z vectors and per-lane fixed params.
        // Note: any parameter NOT in `transforms` is held at lane-specific values
        // via constant [lanes] tensors so different avenues keep their own
        // discrete waveform/filter choices intact during continuous autograd!
        let lanes = rawCandidates.count
        var initZ: [[Float]] = []
        for cand in rawCandidates {
            let zVec = transforms.map { t -> Float in
                let nat = cand[t.name].map(Float.init) ?? fixedDefaults[t.name] ?? t.min
                let clamped = min(max(nat, t.min), t.max)
                return min(1, max(0, t.toZ(clamped)))
            }
            initZ.append(zVec)
        }

        let learnableNames = Set(transforms.map(\.name))
        var fixedPerLane: [String: [Float]] = [:]
        for (name, defVal) in fixedDefaults where !learnableNames.contains(name) {
            fixedPerLane[name] = rawCandidates.map { cand in
                cand[name].map(Float.init) ?? defVal
            }
        }

        DGenConfig.backend = backendName == "c" ? .c : .metal
        DGenConfig.sampleRate = effectiveSR
        DGenConfig.maxFrameCount = crop
        DGenConfig.defaultFrameCount = crop
        DGenSpectralConfig.logMagnitudeEpsilon = DirectionTrainer.logEpsilon
        DGenGradientConfig.detachPhasorFrequency = false
        LazyGraphContext.preserveCompilationCaches = true
        LazyGraphContext.reset()

        let zTensors = transforms.indices.map { d in
            Tensor(initZ.map { $0[d] }, requiresGrad: true)
        }
        let fixedTensors: [String: Tensor] = fixedPerLane.mapValues { Tensor($0, requiresGrad: false) }
        var m = [[Float]](repeating: [Float](repeating: 0, count: lanes), count: transforms.count)
        var v = m
        let targetTensor = Tensor(prepared)
        let ones = Tensor([Float](repeating: 1, count: lanes))
        let oneSig = Signal.constant(1)

        var initLoss: Float = .infinity
        var bestLoss: Float = .infinity
        var bestLaneZ: [[Float]] = initZ
        var stepsCompleted = 0

        for step in 1...steps {
            do {
                var paramSignals: [String: EvalResult] = [:]
                for (name, t) in fixedTensors {
                    paramSignals[name] = .signalTensor(t * oneSig)
                }
                for (d, tr) in transforms.enumerated() {
                    let frameVal = zTensors[d] * oneSig
                    if tr.useLog {
                        paramSignals[tr.name] = .signalTensor(
                            DGenLazy.exp(frameVal * tr.span + Foundation.log(tr.min))
                        )
                    } else {
                        paramSignals[tr.name] = .signalTensor(frameVal * tr.span + tr.min)
                    }
                }

                let evaluator = LispEvaluator(
                    sourceDirectory: assetBase,
                    batchLaneCount: lanes,
                    batchParameterValues: paramSignals
                )
                evaluator.probesEnabled = false
                evaluator.skipHostOnlyOutputs = true
                try evaluator.evaluate(nodes: lowered.nodes)
                guard let output = combinedAudioOutput(from: evaluator) else {
                    failAndExit("batched autograd produced no tensor output")
                }

                let targetSignal = ones * targetTensor.toSignal(maxFrames: crop)
                let loss = DirectionTrainer.multiResolutionSpectralLoss(
                    synth: output, target: targetSignal, frames: crop
                ) * Signal.constant(Float(lanes))
                let lossValues = try loss.backward(frames: crop)
                let aggregateLoss = lossValues.reduce(0, +) / Float(lanes)
                guard aggregateLoss.isFinite else {
                    break
                }
                if step == 1 { initLoss = aggregateLoss }
                if aggregateLoss < bestLoss {
                    bestLoss = aggregateLoss
                    let curData = zTensors.map { $0.getData() ?? [Float](repeating: 0.5, count: lanes) }
                    bestLaneZ = (0..<lanes).map { lane in curData.map { $0[lane] } }
                }

                let progress = Float(step - 1) / Float(max(steps - 1, 1))
                let stepLr = lr * (0.05 + 0.95 * 0.5 * (1 + Foundation.cos(Float.pi * progress)))
                for p in zTensors.indices {
                    guard let grads = zTensors[p].grad?.getData(),
                          let vals = zTensors[p].getData()
                    else { continue }
                    var updated = vals
                    for lane in 0..<lanes {
                        let gRaw = grads[lane]
                        guard gRaw.isFinite else { continue }
                        let g = min(DirectionTrainer.gradClip, max(-DirectionTrainer.gradClip, gRaw))
                        m[p][lane] = 0.9 * m[p][lane] + 0.1 * g
                        v[p][lane] = 0.999 * v[p][lane] + 0.001 * g * g
                        let mh = m[p][lane] / (1 - Foundation.pow(0.9, Float(step)))
                        let vh = v[p][lane] / (1 - Foundation.pow(0.999, Float(step)))
                        updated[lane] = min(1, max(0, vals[lane] - stepLr * mh / (sqrt(vh) + 1e-8)))
                    }
                    zTensors[p].updateDataLazily(updated)
                    zTensors[p].grad = nil
                }
                stepsCompleted = step
                if (CFAbsoluteTimeGetCurrent() - t0) >= maxSeconds {
                    break
                }
            } catch {
                if stepsCompleted == 0 {
                    failAndExit("batched autograd failed at step \(step): \(error)")
                }
                break
            }
        }

        // Emit natural-unit refined candidates preserving every fixed/discrete param per lane.
        var outCandidates: [[String: Double]] = []
        for lane in 0..<lanes {
            var merged = rawCandidates[lane]
            for (d, tr) in transforms.enumerated() {
                merged[tr.name] = Double(tr.fromZ(bestLaneZ[lane][d]))
            }
            outCandidates.append(merged)
        }

        let gpuMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let payload: [String: Any] = [
            "ok": true,
            "backend": backendName == "c" ? "c" : "metal",
            "lanes": lanes,
            "steps": stepsCompleted,
            "learnable_count": transforms.count,
            "learnable": transforms.map(\.name),
            "init_loss": initLoss.isFinite ? Double(initLoss) : 0.0,
            "final_loss": bestLoss.isFinite ? Double(bestLoss) : 0.0,
            "gpu_ms": gpuMs,
            "candidates": outCandidates,
        ]
        do {
            let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
            try data.write(to: URL(fileURLWithPath: outPath), options: .atomic)
        } catch {
            failAndExit("failed writing refine output: \(error)")
        }
        emitJSONLine([
            "ok": true,
            "lanes": lanes,
            "steps": stepsCompleted,
            "learnable_count": transforms.count,
            "init_loss": initLoss.isFinite ? Double(initLoss) : 0.0,
            "final_loss": bestLoss.isFinite ? Double(bestLoss) : 0.0,
            "gpu_ms": gpuMs,
        ])
        exit(0)
    }
}
