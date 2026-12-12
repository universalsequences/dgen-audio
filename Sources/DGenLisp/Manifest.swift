// Manifest - JSON manifest generation for compiled patches
//
// Produces a JSON manifest with all metadata needed by a host application
// (DAW plugin, etc.) to load and interact with the compiled dylib.

import DGen
import DGenLazy
import Foundation

// MARK: - Manifest types

struct PatchManifest: Codable {
    let version: Int
    let processAbi: String
    let dylib: String
    let cSourcePath: String
    let sampleRate: Float
    let maxFrameCount: Int
    let voiceCount: Int
    let voiceCellId: Int?
    let totalMemorySlots: Int
    let params: [ManifestParam]
    let groups: [ManifestGroup]
    let envelopes: [ManifestEnvelope]
    let inputs: [ManifestInput]
    let outputs: [ManifestOutput]
    let modulators: [ManifestModulator]
    let modOutputs: [ManifestModOutput]
    /// The output marked `@amp true`, if any: nonzero while a voice is audible.
    let ampOutput: ManifestAmpOutput?
    /// `probe` forms, each on a compiler-assigned channel after every
    /// user-declared output. The channels are also listed in `outputs`.
    let probes: [ManifestProbe]
    let modDestinations: [ManifestModDestination]
    let tensors: [ManifestTensor]
    let tensorInitData: [ManifestTensorInit]
    /// Top-level binding name → its kind and shape, so a patch editor can
    /// tell scalar cables from tensor (multichannel) ones. Also written as
    /// `<name>.shapes.json`, which a failed compile writes too.
    let bindingShapes: [String: BindingShape]
}

struct ManifestParam: Codable {
    /// Canonical host-facing identity (`group.name` for grouped params).
    let name: String
    /// Short source declaration name for UI labels.
    let displayName: String
    let cellId: Int
    let cellSpan: Int
    let defaultValue: Float  // JSON key: "default"
    let min: Float?
    let max: Float?
    let unit: String?
    let hidden: Bool?
    let group: String?
    let env: String?
    let role: String?
    /// Label source for a discrete `@options` param; absent for plain knobs.
    let options: ManifestParamOptions?
    /// Authored attributes the compiler does not consume, carried through as
    /// inert UI hints instead of being dropped.
    let attrs: [String: String]?
    /// Structural DSP signal roles inferred from the realized graph
    /// (e.g. `"pitch"` for params feeding a phasor frequency input).
    let signalRoles: [String]?

    enum CodingKeys: String, CodingKey {
        case name, displayName, cellId, cellSpan
        case defaultValue = "default"
        case min, max, unit, hidden, group, env, role, options, attrs, signalRoles
    }
}

/// Either baked inline labels (`{"labels": […]}`) or a reference to the asset
/// backing a tensor binding (`{"tensor", "file", "key"}`), which the host
/// re-resolves so labels track bank swaps and `tensor-param` pushes.
struct ManifestParamOptions: Codable {
    let labels: [String]?
    let tensor: String?
    let file: String?
    let key: String?

    init(_ options: ParamOptions) {
        switch options {
        case .labels(let labels):
            self.labels = labels
            self.tensor = nil
            self.file = nil
            self.key = nil
        case .asset(let tensor, let file, let key):
            self.labels = nil
            self.tensor = tensor
            self.file = file
            self.key = key
        }
    }
}

struct ManifestGroup: Codable {
    let name: String
}

struct ManifestEnvelope: Codable {
    let name: String
    let group: String?
    let roles: ManifestEnvelopeRoles

    enum CodingKeys: String, CodingKey {
        case name, group, roles
    }

    init(name: String, group: String?, roles: ManifestEnvelopeRoles) {
        self.name = name
        self.group = group
        self.roles = roles
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        name = try container.decode(String.self, forKey: .name)
        group = try container.decodeIfPresent(String.self, forKey: .group)
        roles = try container.decode(ManifestEnvelopeRoles.self, forKey: .roles)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(name, forKey: .name)
        if let group {
            try container.encode(group, forKey: .group)
        } else {
            try container.encodeNil(forKey: .group)
        }
        try container.encode(roles, forKey: .roles)
    }
}

struct ManifestEnvelopeRoles: Codable {
    let attack: String?
    let decay: String?
    let sustain: String?
    let release: String?

    enum CodingKeys: String, CodingKey {
        case attack, decay, sustain, release
    }

    init(attack: String?, decay: String?, sustain: String?, release: String?) {
        self.attack = attack
        self.decay = decay
        self.sustain = sustain
        self.release = release
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        attack = try container.decodeIfPresent(String.self, forKey: .attack)
        decay = try container.decodeIfPresent(String.self, forKey: .decay)
        sustain = try container.decodeIfPresent(String.self, forKey: .sustain)
        release = try container.decodeIfPresent(String.self, forKey: .release)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try encodeNullable(attack, in: &container, forKey: .attack)
        try encodeNullable(decay, in: &container, forKey: .decay)
        try encodeNullable(sustain, in: &container, forKey: .sustain)
        try encodeNullable(release, in: &container, forKey: .release)
    }

    private func encodeNullable(
        _ value: String?,
        in container: inout KeyedEncodingContainer<CodingKeys>,
        forKey key: CodingKeys
    ) throws {
        if let value {
            try container.encode(value, forKey: key)
        } else {
            try container.encodeNil(forKey: key)
        }
    }
}

struct ManifestInput: Codable {
    let channel: Int
    let name: String?
}

struct ManifestOutput: Codable {
    let channel: Int
    let name: String?
}

struct ManifestModulator: Codable {
    let slot: Int
    let inputChannel: Int
    let name: String?
    /// Set when `(ext N)` claimed this slot: the host feeds it from ext input N.
    let ext: Int?
}

struct ManifestModOutput: Codable {
    let slot: Int
    let channel: Int
    let name: String?
    let range: String
    /// Optional sequencer/routing role declared via `@role <role>`
    /// (`trigger`, `gate`, `velocity`, `duration`, `note`, `mod`).
    let role: String?
}

struct ManifestAmpOutput: Codable {
    let channel: Int
    let name: String?
}

struct ManifestProbe: Codable {
    let id: String
    let occurrence: Int
    /// 0-indexed output channel for scalar probes, like `ampOutput.channel`.
    let channel: Int?
    /// Physical memory cell offset for tensor probes.
    let cellId: Int?
    /// Tensor shape for tensor probes.
    let shape: [Int]?
    let view: String
    let name: String?

    enum CodingKeys: String, CodingKey {
        case id, occurrence, channel, cellId, shape, view, name
    }

    init(
        id: String,
        occurrence: Int,
        channel: Int?,
        cellId: Int? = nil,
        shape: [Int]? = nil,
        view: String,
        name: String?
    ) {
        self.id = id
        self.occurrence = occurrence
        self.channel = channel
        self.cellId = cellId
        self.shape = shape
        self.view = view
        self.name = name
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        occurrence = try container.decode(Int.self, forKey: .occurrence)
        channel = try container.decodeIfPresent(Int.self, forKey: .channel)
        cellId = try container.decodeIfPresent(Int.self, forKey: .cellId)
        shape = try container.decodeIfPresent([Int].self, forKey: .shape)
        view = try container.decode(String.self, forKey: .view)
        name = try container.decodeIfPresent(String.self, forKey: .name)
    }

    /// Always writes `name`, as `null` when absent.
    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(occurrence, forKey: .occurrence)
        if let channel {
            try container.encode(channel, forKey: .channel)
        }
        if let cellId {
            try container.encode(cellId, forKey: .cellId)
        }
        if let shape {
            try container.encode(shape, forKey: .shape)
        }
        try container.encode(view, forKey: .view)
        if let name {
            try container.encode(name, forKey: .name)
        } else {
            try container.encodeNil(forKey: .name)
        }
    }
}

struct ManifestModDestination: Codable {
    let name: String
    let paramCellId: Int
    let mode: String
    let activeCellId: Int
    let depthLanes: [ManifestModDepthLane]
    let min: Float
    let max: Float
    let unit: String?
    let depthMin: Float?
    let depthMax: Float?
}

struct ManifestModDepthLane: Codable {
    let slot: Int
    let depthCellId: Int
}

struct ManifestTensorInit: Codable {
    let offset: Int
    let data: [Float]
}

struct ManifestTensor: Codable {
    let name: String
    let cellOffset: Int
    let shape: [Int]
    let kind: String
    let mutable: Bool
    let sourceFile: String?
    let sourceSampleRate: Float?
}

// MARK: - Manifest generation

func generateManifest(
    compilerResult: CompilerResult,
    evaluator: LispEvaluator,
    options: CompilerOptions,
    graph: LazyGraph? = nil
) -> PatchManifest {
    let compilation = compilerResult.compilationResult
    let cellMappings = compilation.cellAllocations.cellMappings
    let cellVectorWidths = compilation.cellAllocations.cellVectorWidths
    let cellAllocationSizes = compilation.graph.cellAllocationSizes
    let frequencyParamCells = graph?.analyzePhasorFrequencies().frequencyParamCells ?? []

    // Map param cell IDs to physical cell IDs
    let manifestParams = evaluator.params.map { param -> ManifestParam in
        let physicalCellId: Int
        let cellSpan: Int
        var inferredRoles: [String] = []
        if let logicalId = param.cellId {
            physicalCellId = cellMappings[logicalId] ?? logicalId
            cellSpan = max(
                cellVectorWidths[logicalId] ?? 1,
                cellAllocationSizes[logicalId] ?? 1
            )
            if frequencyParamCells.contains(logicalId) {
                inferredRoles.append("pitch")
            }
        } else {
            physicalCellId = -1
            cellSpan = 1
        }
        return ManifestParam(
            name: param.canonicalName,
            displayName: param.name,
            cellId: physicalCellId,
            cellSpan: cellSpan,
            defaultValue: param.defaultValue,
            min: param.min,
            max: param.max,
            unit: param.unit,
            hidden: param.hidden ? true : nil,
            group: param.group,
            env: param.env,
            role: param.role?.rawValue,
            options: param.options.map(ManifestParamOptions.init),
            attrs: param.extraAttributes.isEmpty ? nil : param.extraAttributes,
            signalRoles: inferredRoles.isEmpty ? nil : inferredRoles
        )
    }

    let manifestGroups = deriveManifestGroups(from: evaluator.params)
    let manifestEnvelopes = deriveManifestEnvelopes(from: evaluator.params)

    let manifestInputs = evaluator.inputs.map { input in
        ManifestInput(channel: input.channel, name: input.name)
    }

    let manifestOutputs = evaluator.outputs.map { output in
        ManifestOutput(channel: output.channel, name: output.name)
    }

    let manifestModulators = evaluator.inputs.compactMap { input -> ManifestModulator? in
        guard let slot = input.modulatorSlot else { return nil }
        return ManifestModulator(
            slot: slot,
            inputChannel: input.channel,
            name: input.name,
            ext: evaluator.extSlots.contains(slot) ? slot : nil
        )
    }
    .sorted { $0.slot < $1.slot }

    let manifestModOutputs = evaluator.outputs.compactMap { output -> ManifestModOutput? in
        guard let slot = output.modulatorSlot else { return nil }
        return ManifestModOutput(
            slot: slot,
            channel: output.channel,
            name: output.name,
            range: "unipolar",
            role: output.modulatorRole
        )
    }
    .sorted { $0.slot < $1.slot }

    let manifestAmpOutput = evaluator.outputs.first(where: \.amp).map { output in
        ManifestAmpOutput(channel: output.channel, name: output.name)
    }

    let manifestProbes = evaluator.probes.map { probe in
        let physicalCellId = probe.cellId.map { cellMappings[$0] ?? $0 }
        return ManifestProbe(
            id: probe.id,
            occurrence: probe.occurrence,
            channel: probe.channel,
            cellId: physicalCellId,
            shape: probe.shape,
            view: probe.view,
            name: probe.name)
    }

    let paramsByName = Dictionary(
        uniqueKeysWithValues: evaluator.params.map { ($0.canonicalName, $0) })
    let manifestModDestinations = evaluator.params.compactMap { param -> ManifestModDestination? in
        guard let mode = param.modulationMode,
              let activeName = param.modulationActiveParamName,
              let min = param.min,
              let max = param.max,
              let paramCell = param.cellId,
              let activeParam = paramsByName[activeName],
              let activeCell = activeParam.cellId
        else {
            return nil
        }

        let depthLanes = evaluator.params.compactMap { depthParam -> ManifestModDepthLane? in
            guard depthParam.generatedKind == "modulation-depth",
                  depthParam.generatedFor == param.canonicalName,
                  let slot = depthParam.generatedModulatorSlot,
                  let depthCell = depthParam.cellId
            else {
                return nil
            }
            return ManifestModDepthLane(
                slot: slot,
                depthCellId: cellMappings[depthCell] ?? depthCell
            )
        }
        .sorted { $0.slot < $1.slot }

        return ManifestModDestination(
            name: param.canonicalName,
            paramCellId: cellMappings[paramCell] ?? paramCell,
            mode: mode.rawValue,
            activeCellId: cellMappings[activeCell] ?? activeCell,
            depthLanes: depthLanes,
            min: min,
            max: max,
            unit: param.unit,
            depthMin: param.modulationDepthMin,
            depthMax: param.modulationDepthMax
        )
    }

    // Collect tensor init data
    let tensorInitPairs = collectTensorInitData(
        graph: compilerResult.compilationResult.graph,
        cellAllocations: compilerResult.compilationResult.cellAllocations
    )
    let manifestTensorInit = tensorInitPairs.map { (offset, data) in
        ManifestTensorInit(offset: offset, data: data)
    }
    // Locate tensors through the full layout: zero-filled ones have no init entry.
    let manifestTensors = mapTensorMetadata(
        evaluatorTensors: evaluator.tensors,
        tensorInitPairs: collectTensorLayout(
            graph: compilerResult.compilationResult.graph,
            cellAllocations: compilerResult.compilationResult.cellAllocations
        )
    )

    return PatchManifest(
        version: 3,
        processAbi: "dgen-host-abi-v1",
        dylib: "\(options.name).\(DGenToolchainPolicy.artifactExtension)",
        cSourcePath: compilerResult.cSourcePath,
        sampleRate: options.sampleRate,
        maxFrameCount: options.maxFrames,
        voiceCount: options.voiceCount,
        voiceCellId: compilerResult.compilationResult.voiceCellId.flatMap { cellMappings[$0] ?? $0 },
        totalMemorySlots: compilerResult.compilationResult.totalMemorySlots,
        params: manifestParams,
        groups: manifestGroups,
        envelopes: manifestEnvelopes,
        inputs: manifestInputs,
        outputs: manifestOutputs,
        modulators: manifestModulators,
        modOutputs: manifestModOutputs,
        ampOutput: manifestAmpOutput,
        probes: manifestProbes,
        modDestinations: manifestModDestinations,
        tensors: manifestTensors,
        tensorInitData: manifestTensorInit,
        bindingShapes: evaluator.bindingShapes
    )
}

/// Write `<dir>/<name>.shapes.json`: the binding shapes known so far and,
/// after a failed evaluation, the top-level form that failed. Best effort; a host
/// that never reads it loses nothing.
func writeBindingShapes(_ evaluator: LispEvaluator, to dir: String, name: String) {
    let report = BindingShapesReport(
        bindingShapes: evaluator.bindingShapes,
        failedForm: evaluator.failedForm)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    guard let data = try? encoder.encode(report) else { return }
    // Evaluation runs before the compile step creates the output directory.
    try? FileManager.default.createDirectory(
        atPath: dir, withIntermediateDirectories: true)
    try? data.write(to: URL(fileURLWithPath: "\(dir)/\(name).shapes.json"), options: .atomic)
}

private func deriveManifestGroups(from params: [ParamInfo]) -> [ManifestGroup] {
    var seen = Set<String>()
    var groups: [ManifestGroup] = []
    for param in params {
        guard let group = param.group, !seen.contains(group) else { continue }
        seen.insert(group)
        groups.append(ManifestGroup(name: group))
    }
    return groups
}

private func deriveManifestEnvelopes(from params: [ParamInfo]) -> [ManifestEnvelope] {
    struct EnvelopeAccumulator {
        var group: String?
        var roles: [UIEnvelopeRole: String] = [:]
    }

    var order: [String] = []
    var byName: [String: EnvelopeAccumulator] = [:]

    for param in params {
        guard let env = param.env else { continue }
        if byName[env] == nil {
            order.append(env)
            byName[env] = EnvelopeAccumulator()
        }
        if let group = param.group {
            byName[env]?.group = group
        }
        if let role = param.role {
            byName[env]?.roles[role] = param.canonicalName
        }
    }

    return order.compactMap { name in
        guard let envelope = byName[name] else { return nil }
        return ManifestEnvelope(
            name: name,
            group: envelope.group,
            roles: ManifestEnvelopeRoles(
                attack: envelope.roles[.attack],
                decay: envelope.roles[.decay],
                sustain: envelope.roles[.sustain],
                release: envelope.roles[.release]
            )
        )
    }
}

private func mapTensorMetadata(
    evaluatorTensors: [TensorInfo],
    tensorInitPairs: [(Int, [Float])]
) -> [ManifestTensor] {
    var searchStart = 0
    return evaluatorTensors.enumerated().compactMap { index, info in
        let expectedCount = info.shape.reduce(1, *)
        var matchIndex: Int? = nil

        for i in searchStart..<tensorInitPairs.count {
            let data = tensorInitPairs[i].1
            guard data.count == expectedCount else { continue }
            if let expectedData = info.data, expectedData.count == data.count {
                let prefixMatches = zip(expectedData.prefix(16), data.prefix(16)).allSatisfy { abs($0 - $1) < 0.000001 }
                if !prefixMatches { continue }
            }
            matchIndex = i
            break
        }

        guard let i = matchIndex else { return nil }
        searchStart = i + 1
        return ManifestTensor(
            name: info.name.isEmpty ? "tensor\(index)" : info.name,
            cellOffset: tensorInitPairs[i].0,
            shape: info.shape,
            kind: info.kind,
            mutable: info.mutable,
            sourceFile: info.sourceFile,
            sourceSampleRate: info.sourceSampleRate
        )
    }
}

func writeManifest(_ manifest: PatchManifest, to dir: String, name: String) throws -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(manifest)
    let jsonString = String(data: data, encoding: .utf8)!

    let path = "\(dir)/\(name).json"
    try jsonString.write(toFile: path, atomically: true, encoding: .utf8)

    return jsonString
}
