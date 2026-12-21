import Foundation
import JetlinkKit
import JetlinkONNX
import JetlinkRegistry
import JetlinkServer

/// Where onnxruntime runs a model: the sessions the graph is prepared into
/// and what runs each, CoreML's units on Apple platforms, QNN's on a
/// Snapdragon, the CPU provider anywhere. The raw value is what `--device`
/// and the apps' settings name, and the device part of the artifact's tag.
public enum OrtProfile: String, CaseIterable, Sendable {
  /// The vision trunk on the Neural Engine, everything after it on the GPU.
  case ane
  /// The `ane` cut with the policy on the Neural Engine too, and nothing on
  /// the GPU. In the iPhone app on an iPad Air (M1) with Light Speed 2, CPU
  /// keep-warm on, 3,600 real frames at 20 Hz: 25.1 ms median and 26.5 worst,
  /// against 32.2 and 44.6 for `ane` with its GPU keep-alive off, and 33.5 and
  /// 53.7 (159 frames over 46 ms) with it on.
  /// The policy's LayerNormalizations then run in the Neural Engine's fp16,
  /// which on another model took road_transform below the parity gate
  /// (docs/mac-performance.md). Light Speed 2 on that iPad passes
  /// scripts/verify_parity.py against the CPU, hidden state included, on its
  /// 32 frames and on 300 real night frames; lead_prob is closest to its bound
  /// (0.18 of 0.68), and the policy's mean errors are 1.5 to 8 times `ane`'s.
  /// Check a model's parity on this profile before driving it.
  case aneBoth = "ane-both"
  /// The whole graph on the GPU, for when something else holds the Neural Engine.
  case coreml
  /// The whole graph as one CoreML program with every compute unit allowed,
  /// prepared for the Neural Engine (the policy's norms prescaled, the vision
  /// heads in fp32): what a phone, whose GPU is far weaker than its Neural
  /// Engine, wants.
  case aneWhole = "ane-whole"
  /// The vision trunk on the Hexagon NPU in fp16, everything after it on the
  /// Adreno GPU.
  case htp
  /// The whole graph on the NPU, prepared as `ane-whole`. The NPU computes in
  /// fp16 whatever the graph says, so its fp32 heads are fp16 there too, and
  /// only the parity check can say whether that is close enough.
  case htpWhole = "htp-whole"
  /// The whole graph on the Adreno GPU.
  case gpu
  /// onnxruntime's CPU provider alone: for tests, the emulator and Linux,
  /// and nowhere near the frame budget with a real model.
  case cpu

  /// What this build's onnxruntime runs, the default first.
  public static var available: [OrtProfile] {
    #if canImport(Metal)
      [.ane, .aneBoth, .aneWhole, .coreml, .cpu]
    #elseif os(Android)
      [.htp, .htpWhole, .gpu, .cpu]
    #else
      [.cpu]
    #endif
  }

  /// (session name, unit) in run order.
  var sessions: [(name: String, unit: OrtUnit)] {
    switch self {
    case .ane: [("vision", .coreML("CPUAndNeuralEngine")), ("policy", .coreML("CPUAndGPU"))]
    case .aneBoth: [("vision", .coreML("CPUAndNeuralEngine")), ("policy", .coreML("CPUAndNeuralEngine"))]
    case .coreml: [("model", .coreML("CPUAndGPU"))]
    case .aneWhole: [("model", .coreML("ALL"))]
    case .htp: [("vision", .htp), ("policy", .qnnGPU)]
    case .htpWhole: [("model", .htp)]
    case .gpu: [("model", .qnnGPU)]
    case .cpu: [("model", .cpu)]
    }
  }

  /// How the preparation lays the graph out for those sessions. On Android
  /// the CPU's is the graph without CoreML's rewrites: onnxruntime's Android
  /// build runs the rewritten fp16 Gemm on one thread, a hundred times slower
  /// than the MatMul it replaces. Apple's build runs it as fast, and the
  /// goldens hold the Mac's CPU to Python's outputs bit for bit.
  var layout: CoreMLPreparation.Layout {
    switch self {
    case .ane, .aneBoth, .htp: .split
    case .aneWhole, .htpWhole: .aneWhole
    case .coreml, .gpu: .whole
    case .cpu:
      #if os(Android)
        .plain
      #else
        .whole
      #endif
    }
  }

  /// Whether the policy runs on the Neural Engine, and so needs the rewrites
  /// its compiler takes (CoreMLPreparation, step 6a).
  var policyOnNeuralEngine: Bool {
    self == .aneBoth || self == .aneWhole
  }

  /// Whether the policy's LayerNormalizations are prescaled for fp16 beyond
  /// the `ane-whole` layout, which always has them: `htp`'s policy runs on
  /// the GPU.
  var prescaleLayerNorm: Bool { self == .htp }

  /// The most weight bytes one piece of the vision trunk may hold, where the
  /// trunk runs on the Neural Engine of an iPhone or iPad: Apple documents
  /// that the Neural Engine there needs models of under 1 GB of weights
  /// (ml-stable-diffusion's `--chunk-unet`), and CoreML runs what it does not
  /// take on the CPU. Cut, Lebowski's 1.7 GB trunk ran wholly on an iPad Air's
  /// (M1) Neural Engine at about 40 ms a frame. A Mac takes it whole, and a cut
  /// costs it a millisecond, so it is cut on iOS only (CoreMLPreparation,
  /// step 7).
  var visionWeightLimit: Int64? {
    #if os(iOS)
      switch self {
      case .ane, .aneBoth: CoreMLPreparation.neuralEngineWeightLimit
      default: nil
      }
    #else
      nil
    #endif
  }

  /// What a build writes: 5 is every graph split on `ane` and Expand as Tile
  /// on both, 6 the plain graph, 7 the policy rewritten for the Neural
  /// Engine, 8 its constant gathers as slices too, 9 the hidden state read
  /// from where it is made, 10 the NPU compiled without advanced activation
  /// fusion (`htp`'s policy norms prescaled too). An artifact prepared under
  /// another rebuilds.
  public var prepareVersion: Int {
    // 11: the tuned HTP options (fp16, burst, finalization mode 3) are
    // part of what the compiled context was built with; an artifact from
    // the earlier minimal-option build must be rebuilt.
    // 15: diagnostic build (gen6-diag-qnn): same graph and options as 11,
    // bumped only so the phone recompiles and the verbose partition and
    // profiling logs are captured.
    // 16: diagnostic build, second round: profile the prepared graph in a
    // plain session (no EP context) so per-node providers are the original
    // graph's assignment, not the context wrapper's.
    // 17: diagnostic build, third round: the plain profile runs on a copy
    // kept aside before compileContext deletes the prepared source.
    // 18: diagnostic build, fourth round: CPU-vs-QNN intermediate
    // comparison on an exposed-outputs copy of the prepared graph.
    // 19: diagnostic build, fifth round: the comparison replays captured
    // real frames 0-3 (shared-state and independent-state), and the EP
    // context's node list is logged.
    // 20: diagnostic build, sixth round: feeds are read from the app's
    // external files dir (no storage permission for /sdcard/Download).
    // 21: diagnostic build, seventh round: feed probing logs the real
    // error per candidate, per-frame results are appended to a results
    // file in the external files dir, and the app can import the feeds
    // zip itself (SAF), so shell-written file ownership stops mattering.
    if usesHTP { return 21 }
    if layout == .plain { return 6 }
    return policyOnNeuralEngine ? 9 : 5
  }

  var usesHTP: Bool { sessions.contains { $0.unit == .htp } }

  var usesCoreML: Bool {
    sessions.contains { if case .coreML = $0.unit { true } else { false } }
  }
}

/// What runs one session, and how the artifact's manifest names it.
enum OrtUnit: Equatable {
  /// CoreML on these compute units, its compiled model kept in the artifact.
  case coreML(String)
  /// QNN on the Hexagon NPU, compiled into onnxruntime's EP context at build.
  case htp
  /// QNN on the Adreno GPU.
  case qnnGPU
  case cpu

  /// A manifest entry's unit. QNN and CPU sessions name theirs; a CoreML one
  /// names its compute units, or null for the CPU in older artifacts.
  init?(entry: [String: Any]) {
    switch entry["unit"] as? String {
    case "htp": self = .htp
    case "gpu": self = .qnnGPU
    case "cpu": self = .cpu
    case nil where entry.keys.contains("units"): self = (entry["units"] as? String).map(OrtUnit.coreML) ?? .cpu
    default: return nil
    }
  }

  func entry(model file: String, session: String) -> [String: Any] {
    switch self {
    case .coreML(let units): ["model": file, "units": units, "cache": "coreml-\(session)"]
    case .htp: ["model": file, "unit": "htp"]
    case .qnnGPU: ["model": file, "unit": "gpu"]
    case .cpu: ["model": file, "unit": "cpu"]
    }
  }
}

/// onnxruntime in process, on one of its profiles: the Swift form of the
/// Python ort backend. The artifact is a directory of the sessions' models
/// and their manifest (OrtArtifact), CoreML's compiled models or QNN's EP
/// context beside them.
///
/// Nothing QNN has run on a Snapdragon yet: its options follow onnxruntime
/// 1.29's QNN documentation and source.
public final class OrtBackend: EngineBackend {
  /// A first NPU compile with no earlier build to go by. The QNN graph
  /// finalization of a big model is minutes on a phone (unmeasured).
  static let expectedCompileSeconds = 180.0

  public let name = "ort"
  /// A directory: the prepared model and the compiled caches.
  public let suffix = ".ortcache"
  public let profile: OrtProfile
  /// Keep the GPU clocked up between frames (Metal), or the NPU in burst
  /// mode rather than sustained (QNN).
  public let keepAlive: Bool
  /// Keep the CPU warm between the frames the Neural Engine or the NPU runs.
  public let keepCPUWarm: Bool
  /// Load validated single-subgraph Core ML sessions directly through Apple's Core ML framework.
  public let nativeCoreML: Bool
  private let preparer: any ModelPreparer
  private let chip: String
  private let log = ServerLog(category: "ort")

  /// `chip` names what the artifacts are valid for: on Android the SoC's
  /// model, "SM8650" (Build.SOC_MODEL), which a QNN context is compiled for.
  /// Nil is the Apple chip on Apple platforms and "cpu" elsewhere.
  public init(
    profile: OrtProfile, preparer: any ModelPreparer, keepAlive: Bool = true, keepCPUWarm: Bool = true, nativeCoreML: Bool = true, chip: String? = nil
  ) {
    self.profile = profile
    self.preparer = preparer
    self.keepAlive = keepAlive
    self.keepCPUWarm = keepCPUWarm
    self.nativeCoreML = nativeCoreML
    self.chip = HostChip.resolve(chip)
  }

  public var runtimeVersion: String { OrtRuntime.version }

  /// Where the model is prepared for CoreML: the prepared copy, CoreML's
  /// working copy while it builds, and the Neural Engine's compiled copy.
  public func storageNeed(modelBytes: Int64) -> StorageNeed? {
    profile.usesCoreML ? .coreML(modelBytes: modelBytes) : nil
  }

  /// An artifact of any profile on this chip that this build can never load:
  /// made by another onnxruntime, or by an older preparation of its profile
  /// (OrtArtifact.open would only rebuild it). An artifact of another chip,
  /// or without the sidecar's fields, is not judged.
  public func isStale(artifactMeta meta: [String: Any]) -> Bool {
    guard meta["backend"] as? String == name, let device = meta["device"] as? String,
      let built = OrtProfile.allCases.first(where: { sanitize("\($0.rawValue)-\(chip)") == device })
    else { return false }
    if let runtime = meta["onnxruntime"] as? String, runtime != runtimeVersion { return true }
    guard let prepare = (meta["prepare"] as? NSNumber)?.intValue else { return false }
    return prepare != built.prepareVersion
  }

  public func deviceTag() -> String {
    sanitize("\(profile.rawValue)-\(chip)")
  }

  public func deriveSpec(model: URL, sha256: String, nbytes: Int64, frameSkip: Int) throws -> ModelSpec {
    try preparer.readSpec(model: model, sha256: sha256, nbytes: nbytes, frameSkip: frameSkip)
  }

  /// QNN's options for a unit, as onnxruntime 1.29 names them. `diagDir`
  /// is where this diagnostic build leaves QNN's per-op profile.
  func providerOptions(_ unit: OrtUnit, diagDir: URL? = nil) -> [String: String] {
    if case .htp = unit {
      // Gen 6 (v85) uses the same tuned HTP options as the other Snapdragon
      // generations: FP16 precision (HTP's native type; fp32 was far slower
      // and made the NPU crash), the no-activation-fusion wrapper for parity,
      // burst clocks between frames, and mode-3 graph finalization.
      var options = [
        // libQnnHtp.so with advanced activation fusion off
        // (android/qnn/htp_no_activation_fusion.c): fused, the fp16 NPU
        // failed verify_parity on six slices on an SM8650 (#18).
        "backend_path": "libJetlinkQnnHtpNoFusion.so",
        // burst holds the clocks up between frames, the counterpart of the
        // Mac's GPU keep-alive; sustained trades speed for less heat.
        "htp_performance_mode": keepAlive ? "burst" : "sustained_high_performance",
        // the slowest finalization and the fastest graph: it runs once, at build
        "htp_graph_finalization_optimization_mode": "3",
        "enable_htp_fp16_precision": "1",
        // the NPU's wake between frames, in microseconds
        "rpc_control_latency": "10",
        "qnn_context_priority": "high",
      ]
      if let diagDir {
        options["profiling_level"] = "detailed"
        options["profiling_file_path"] = diagDir.appending(path: "qnn_profile.csv").path
      }
      return options
    }
    if case .qnnGPU = unit { return ["backend_type": "gpu", "qnn_context_priority": "high"] }
    return [:]
  }

  /// A session of `unit` on `model`, with today's options: the performance
  /// mode is a setting, not part of the artifact.
  func plan(_ unit: OrtUnit, model: URL, cache: URL?, native: Bool? = nil, diagDir: URL? = nil) -> SessionPlan {
    switch unit {
    case .coreML(let units): SessionPlan(model: model, computeUnits: units, cacheDirectory: cache, native: native)
    case .htp:
      SessionPlan(
        model: model, provider: "QNN", options: providerOptions(unit, diagDir: diagDir),
        config: diagDir.map { ["jl.profiling_prefix": $0.appending(path: "ort_profile").path] } ?? [:],
        label: "QNN(htp)", usesNeuralEngine: true)
    case .qnnGPU: SessionPlan(model: model, provider: "QNN", options: providerOptions(unit), label: "QNN(gpu)", usesGPU: true)
    case .cpu: SessionPlan(model: model, provider: nil, threads: HostChip.cpuThreads, label: "CPU")
    }
  }

  private func plans(_ artifact: URL, _ manifest: [[String: Any]]) -> [SessionPlan] {
    let diagDir = artifact.appending(path: "diag", directoryHint: .isDirectory)
    try? FileManager.default.createDirectory(at: diagDir, withIntermediateDirectories: true)
    return manifest.map { entry in
      plan(
        OrtUnit(entry: entry)!, model: artifact.appending(path: entry["model"] as! String),
        cache: (entry["cache"] as? String).map { artifact.appending(path: $0, directoryHint: .isDirectory) },
        native: entry["native"] as? Bool, diagDir: diagDir)
    }
  }

  /// Diagnostic build: after a run, say which nodes onnxruntime executed
  /// outside QNN (the CPU fallback set) and where the raw profiles are.
  /// Each profiling json is summarized on its own: the plain session's
  /// (ort_profile_plain_*) is the one that names the original graph's
  /// nodes; the EP-context sessions only ever show their wrapper node.
  func summarizeDiagnostics(in diagDir: URL) {
    let files = (try? FileManager.default.contentsOfDirectory(at: diagDir, includingPropertiesForKeys: nil)) ?? []
    for file in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
      let size = (try? FileManager.default.attributesOfItem(atPath: file.path)[.size] as? NSNumber)?.intValue ?? 0
      log.info("diag file \(file.path) (\(size) bytes)")
    }
    for file in files.filter({ $0.pathExtension == "json" }).sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
      summarizeProfile(file)
    }
    if let csv = files.first(where: { $0.lastPathComponent == "qnn_profile.csv" }),
      let text = try? String(contentsOf: csv, encoding: .utf8)
    {
      let lines = text.split(separator: "\n")
      for line in lines.prefix(3) {
        log.info("diag: qnn_profile.csv head: \(line)")
      }
      // The op-name column is not the first; find it from the header row.
      let header = lines.first.map { $0.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) } } ?? []
      let opColumn = header.firstIndex { $0.lowercased().contains("op") } ?? 0
      log.info("diag: qnn_profile.csv \(lines.count) lines, header: \(header.joined(separator: " | "))")
      let ops = Set(
        lines.dropFirst().map { line -> String in
          let fields = line.split(separator: ",")
          return opColumn < fields.count ? String(fields[opColumn]).trimmingCharacters(in: .whitespaces) : ""
        }
      ).filter { !$0.isEmpty }
      log.info("diag: qnn_profile.csv \(ops.count) distinct op values in column \(opColumn)")
      if ops.count <= 300 {
        let sorted = ops.sorted()
        for chunk in stride(from: 0, to: sorted.count, by: 40) {
          log.info("diag: qnn ops: \(sorted[chunk..<min(chunk + 40, sorted.count)].joined(separator: ", "))")
        }
      }
    }
  }

  private func summarizeProfile(_ file: URL) {
    guard let data = try? Data(contentsOf: file),
      let events = (try? JSONSerialization.jsonObject(with: data)) as? [[String: Any]]
    else {
      log.warning("diag: cannot parse \(file.lastPathComponent)")
      return
    }
    var byProvider: [String: Int] = [:]
    var fallback: [String] = []
    for event in events where (event["cat"] as? String) == "Node" {
      let provider = ((event["args"] as? [String: Any])?["provider"] as? String) ?? "?"
      byProvider[provider, default: 0] += 1
      if provider != "QNNExecutionProvider", var name = event["name"] as? String {
        if name.hasSuffix("_kernel_time") { name = String(name.dropLast("_kernel_time".count)) }
        fallback.append(name)
      }
    }
    let counts = byProvider.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: ", ")
    log.info("diag: \(file.lastPathComponent): node events by provider: \(counts.isEmpty ? "none" : counts)")
    if fallback.isEmpty {
      log.info("diag: \(file.lastPathComponent): no node executed outside QNNExecutionProvider")
    } else {
      let unique = Array(Set(fallback)).sorted()
      log.info("diag: \(file.lastPathComponent): \(unique.count) distinct non-QNN nodes")
      for chunk in stride(from: 0, to: unique.count, by: 40) {
        log.info("diag: non-QNN nodes: \(unique[chunk..<min(chunk + 40, unique.count)].joined(separator: ", "))")
      }
    }
  }

  /// Diagnostic build: run the prepared graph with intermediates exposed
  /// on the CPU and on QNN with the same inputs, and log per-tensor
  /// agreement. With captured frame feeds on the device
  /// (/sdcard/Download/jetlink-diag) it replays real frames 0-3, shared
  /// state first (localizes per-frame execution divergence), then
  /// independent state (shows compounding). Without feeds it falls back
  /// to one synthetic frame, whose divergence is diffuse and cannot
  /// localize the real drift.
  func compareIntermediates(model: URL, diagDir: URL) throws {
    let cuts = [
      // off-policy temporal attention, layers 0, 1 and 3
      "squeeze", "layer_norm_64", "layer_norm_65", "matmul", "mul_49", "masked_fill", "softmax", "matmul_1",
      "linear_124", "add_58", "gelu_53", "add_59",
      "layer_norm_68", "layer_norm_69", "matmul_2", "softmax_1", "matmul_3",
      "layer_norm_76", "layer_norm_77", "matmul_6", "mul_52", "masked_fill_3", "softmax_3", "matmul_7",
      // trunk exit and hydras
      "add_64", "add_65", "select_4", "layer_norm_79", "layer_norm_80", "gelu_57", "gelu_58",
      "add_66", "add_67", "linear_141", "linear_144", "mul_53", "mul_54",
      // state path and a point-policy control
      "slice_11", "add_49",
    ]
    let exposedURL = diagDir.appending(path: "plain-exposed.onnx")
    let exposed = try ModelDiagnostics.exposingOutputs(source: model, names: cuts, into: exposedURL)
    defer { try? FileManager.default.removeItem(at: exposedURL) }
    log.info("diag: exposed \(exposed.count) intermediates for CPU-vs-QNN comparison")

    let cpu = try OrtSession(model: exposedURL, provider: nil, threads: HostChip.cpuThreads, label: "CPU-diag")
    let qnn = try OrtSession(model: exposedURL, provider: "QNN", options: providerOptions(.htp, diagDir: diagDir), label: "QNN-diag")

    var buffers: [UnsafeMutableRawPointer] = []
    defer { buffers.forEach { $0.deallocate() } }
    func buffer(_ spec: TensorSpec) -> UnsafeMutableRawPointer {
      let p = UnsafeMutableRawPointer.allocate(byteCount: max(1, spec.byteCount), alignment: 16)
      p.initializeMemory(as: UInt8.self, repeating: 0, count: max(1, spec.byteCount))
      buffers.append(p)
      return p
    }
    // Inputs: one buffer per graph input, shared by both sessions. State
    // inputs are fed from the CPU session's next_state outputs (shared
    // mode) or each session's own (independent mode).
    var inputBuffers: [String: UnsafeMutableRawPointer] = [:]
    var inputPairs: [(TensorSpec, UnsafeMutableRawPointer)] = []
    for spec in cpu.inputs {
      let p = buffer(spec)
      inputBuffers[spec.name] = p
      inputPairs.append((spec, p))
    }
    let statePairs: [(input: TensorSpec, output: String)] = cpu.inputs.compactMap { spec in
      let next = "next_" + spec.name
      return spec.name.hasPrefix("state_") && cpu.outputs.contains { $0.name == next } ? (spec, next) : nil
    }
    var ownStateBuffers: [String: UnsafeMutableRawPointer] = [:]
    var ownInputPairs: [(TensorSpec, UnsafeMutableRawPointer)] = []
    for spec in cpu.inputs {
      if statePairs.contains(where: { $0.input.name == spec.name }) {
        let p = buffer(spec)
        ownStateBuffers[spec.name] = p
        ownInputPairs.append((spec, p))
      } else {
        ownInputPairs.append((spec, inputBuffers[spec.name]!))
      }
    }
    func outputBuffers(_ session: OrtSession) -> ([String: UnsafeMutableRawPointer], [(TensorSpec, UnsafeMutableRawPointer)]) {
      var byName: [String: UnsafeMutableRawPointer] = [:]
      var pairs: [(TensorSpec, UnsafeMutableRawPointer)] = []
      for spec in session.outputs {
        let p = buffer(spec)
        byName[spec.name] = p
        pairs.append((spec, p))
      }
      return (byName, pairs)
    }
    let (cpuOut, cpuOutPairs) = outputBuffers(cpu)
    let (qnnOut, qnnOutPairs) = outputBuffers(qnn)
    let cpuBinding = try cpu.bind(inputs: inputPairs, outputs: cpuOutPairs)
    let qnnSharedBinding = try qnn.bind(inputs: inputPairs, outputs: qnnOutPairs)
    let qnnOwnBinding = try qnn.bind(inputs: ownInputPairs, outputs: qnnOutPairs)

    func floats(_ spec: TensorSpec, _ p: UnsafeMutableRawPointer) -> [Float] {
      switch spec.type {
      case .float:
        return Array(UnsafeBufferPointer(start: p.bindMemory(to: Float.self, capacity: spec.count), count: spec.count))
      case .float16:
        let raw = UnsafeBufferPointer(start: p.bindMemory(to: UInt16.self, capacity: spec.count), count: spec.count)
        return raw.map { bits in
          let sign = (bits >> 15) & 1
          let exp = Int((bits >> 10) & 0x1f)
          let frac = Int(bits & 0x3ff)
          let v: Float
          switch exp {
          case 0: v = Float(frac) * powf(2, -24)
          case 31: v = frac == 0 ? .infinity : .nan
          default: v = (1 + Float(frac) / 1024) * powf(2, Float(exp - 15))
          }
          return sign == 1 ? -v : v
        }
      default:
        return []
      }
    }
    func compare(frame: Int, fullTable: Bool) {
      var rows: [(name: String, corr: Double, relRMS: Double, gain: Double)] = []
      for spec in cpu.outputs {
        guard spec.type == .float || spec.type == .float16, let a = cpuOut[spec.name], let b = qnnOut[spec.name] else { continue }
        let x = floats(spec, a)
        let y = floats(spec, b)
        let n = Double(x.count)
        var mx = 0.0, my = 0.0
        for i in x.indices { mx += Double(x[i]); my += Double(y[i]) }
        mx /= n; my /= n
        var sxy = 0.0, sxx = 0.0, syy = 0.0, sdd = 0.0
        for i in x.indices {
          let dx = Double(x[i]) - mx, dy = Double(y[i]) - my
          sxy += dx * dy; sxx += dx * dx; syy += dy * dy
          let d = Double(y[i]) - Double(x[i])
          sdd += d * d
        }
        let corr = sxx > 0 && syy > 0 ? sxy / (sxx * syy).squareRoot() : 1
        let relRMS = sxx > 0 ? (sdd / sxx).squareRoot() : 0
        let gain = sxx > 0 ? sxy / sxx : 1
        rows.append((spec.name, corr, relRMS, gain))
      }
      let sorted = rows.sorted(by: { $0.relRMS > $1.relRMS })
      for row in fullTable ? sorted : Array(sorted.prefix(8)) {
        record(
          "diag f\(frame) tensor \(row.name): corr \(String(format: "%.6f", row.corr)) relRMS \(String(format: "%.5f", row.relRMS)) gain \(String(format: "%.4f", row.gain))"
        )
      }
      if let out = rows.first(where: { $0.name == "outputs" }) {
        record(
          "diag f\(frame) outputs: corr \(String(format: "%.6f", out.corr)) relRMS \(String(format: "%.5f", out.relRMS)) gain \(String(format: "%.4f", out.gain))"
        )
      }
    }
    func advanceState(from outputs: [String: UnsafeMutableRawPointer], into targets: [String: UnsafeMutableRawPointer]) {
      for pair in statePairs {
        guard let src = outputs[pair.output], let dst = targets[pair.input.name] else { continue }
        dst.copyMemory(from: src, byteCount: pair.input.byteCount)
      }
    }
    func zeroState(_ targets: [String: UnsafeMutableRawPointer]) {
      for pair in statePairs {
        targets[pair.input.name]?.initializeMemory(as: UInt8.self, repeating: 0, count: pair.input.byteCount)
      }
    }

    // Real captured frames when the user pushed them (frame<k>_<input>.bin,
    // made by make_diag_feeds.py); otherwise one synthetic frame, which
    // cannot reproduce the real drift. The app has no storage permission,
    // so the feeds live in its external files dir (readable without one);
    // /sdcard/Download is only a fallback candidate. Readability is
    // probed with an actual read: fileExists passes where reads are
    // denied, and files written by the shell can be unreadable to the
    // app's uid despite sitting in its own directory.
    let externalDir: URL? = {
      let parts = diagDir.pathComponents
      guard let i = parts.firstIndex(of: "files"), i >= 1 else { return nil }
      return URL(fileURLWithPath: "/sdcard/Android/data/\(parts[i - 1])/files", isDirectory: true)
    }()
    // Per-frame results also land in a file the user can pull, appended
    // and flushed as they are produced: the in-app log ring is flooded
    // by ORT info lines and keeps only the last hundred or so.
    let resultsURL = (externalDir ?? diagDir).appending(path: "diag-result.txt")
    func record(_ line: String) {
      log.info(line)
      try? FileManager.default.createDirectory(at: resultsURL.deletingLastPathComponent(), withIntermediateDirectories: true)
      if !FileManager.default.fileExists(atPath: resultsURL.path) {
        FileManager.default.createFile(atPath: resultsURL.path, contents: nil)
      }
      if let handle = try? FileHandle(forWritingTo: resultsURL) {
        handle.seekToEndOfFile()
        handle.write(Data((line + "\n").utf8))
        try? handle.synchronize()
        try? handle.close()
      }
    }
    record("diag: build start prepareVersion \(profile.prepareVersion) \(ISO8601DateFormatter().string(from: Date()))")
    record("diag: results file \(resultsURL.path)")
    var feedCandidates: [URL] = []
    if let externalDir { feedCandidates.append(externalDir.appending(path: "jetlink-diag")) }
    feedCandidates.append(URL(fileURLWithPath: "/sdcard/Download/jetlink-diag", isDirectory: true))
    var feedDir: URL?
    for candidate in feedCandidates {
      let probe = candidate.appending(path: "frame0_desire.bin")
      do {
        _ = try Data(contentsOf: probe)
        record("diag: feed candidate \(candidate.path): readable")
        feedDir = candidate
        break
      } catch {
        let ns = error as NSError
        let attrs = try? FileManager.default.attributesOfItem(atPath: probe.path)
        let perms = (attrs?[.posixPermissions] as? NSNumber).map { String(format: "%o", $0.intValue) } ?? "?"
        let owner = attrs?[.ownerAccountName] as? String ?? "?"
        record("diag: feed candidate \(candidate.path): FAILED \(ns.domain) \(ns.code) \(ns.localizedDescription); perms \(perms) owner \(owner)")
      }
    }
    let haveFeeds = feedDir != nil
    if let feedDir {
      record("diag: replaying captured frames 0-3 from \(feedDir.path)")
      func fillFrame(_ frame: Int) throws {
        for name in ["new_img", "desire", "traffic_convention", "action_t"] {
          guard let spec = cpu.inputs.first(where: { $0.name == name }), let p = inputBuffers[name] else { continue }
          let data = try Data(contentsOf: feedDir.appending(path: "frame\(frame)_\(name).bin"))
          guard data.count == spec.byteCount else {
            throw OrtError("diag feed frame\(frame)_\(name).bin is \(data.count) bytes, graph wants \(spec.byteCount)")
          }
          data.withUnsafeBytes { p.copyMemory(from: $0.baseAddress!, byteCount: spec.byteCount) }
        }
      }
      func checkReference(_ frame: Int) {
        guard let spec = cpu.outputs.first(where: { $0.name == "outputs" }), let p = cpuOut["outputs"],
          let data = try? Data(contentsOf: feedDir.appending(path: "frame\(frame)_ref_outputs.bin")), data.count == spec.byteCount
        else { return }
        let mine = floats(spec, p)
        let ref = data.withUnsafeBytes {
          Array(UnsafeBufferPointer(start: $0.baseAddress!.bindMemory(to: Float.self, capacity: spec.count), count: spec.count))
        }
        var maxDiff = 0.0
        for i in mine.indices { maxDiff = max(maxDiff, abs(Double(mine[i]) - Double(ref[i]))) }
        record("diag f\(frame) cpu-vs-reference outputs max abs diff \(String(format: "%.6f", maxDiff))")
      }
      // Shared-state replay: both sessions read the CPU session's state,
      // so per-frame execution divergence localizes without compounding.
      record("diag: phase shared-state")
      zeroState(inputBuffers)
      for frame in 0..<4 {
        try fillFrame(frame)
        try cpuBinding.run()
        try qnnSharedBinding.run()
        checkReference(frame)
        compare(frame: frame, fullTable: frame == 0)
        advanceState(from: cpuOut, into: inputBuffers)
      }
      // Independent-state replay: each session feeds its own state back,
      // as the link does; only the outputs line is logged per frame.
      record("diag: phase independent-state")
      zeroState(inputBuffers)
      zeroState(ownStateBuffers)
      for frame in 0..<4 {
        try fillFrame(frame)
        try cpuBinding.run()
        try qnnOwnBinding.run()
        compare(frame: frame, fullTable: false)
        advanceState(from: cpuOut, into: inputBuffers)
        advanceState(from: qnnOut, into: ownStateBuffers)
      }
    } else {
      record("diag: phase synthetic")
      record("diag: no readable captured feeds; synthetic frame only (cannot reproduce the real drift)")
      var rng: UInt64 = 0x9E3779B97F4A7C15
      func nextRandom() -> Float {
        rng = rng &* 6364136223846793005 &+ 1442695040888963407
        return Float(rng >> 40) / Float(1 << 24)
      }
      for spec in cpu.inputs where spec.name.contains("img") {
        guard let p = inputBuffers[spec.name] else { continue }
        switch spec.type {
        case .float16:
          let out = p.bindMemory(to: UInt16.self, capacity: spec.count)
          for i in 0..<spec.count { out[i] = Float16(nextRandom()).bitPattern }
        case .float:
          let out = p.bindMemory(to: Float.self, capacity: spec.count)
          for i in 0..<spec.count { out[i] = nextRandom() }
        case .uint8:
          let out = p.bindMemory(to: UInt8.self, capacity: spec.count)
          for i in 0..<spec.count { out[i] = UInt8(nextRandom() * 255) }
        default:
          break
        }
      }
      try cpuBinding.run()
      try qnnSharedBinding.run()
      compare(frame: 0, fullTable: true)
    }
  }

  // MARK: build

  public func build(model: URL, artifact: URL, report: @escaping ProgressFn, metaExtra: [String: Any]) throws {
    let started = Date()
    let expect = Artifact.sidecar(artifact)
    try Artifact.build(artifact, metaExtra: metaExtra, report: report) { staged in
      try FileManager.default.createDirectory(at: staged, withIntermediateDirectories: true)
      report("patch", 0, profile.usesCoreML ? "preparing the model for CoreML" : "preparing the model")
      let prepared = try preparer.prepare(
        model: model, into: staged, layout: profile.layout, policyOnNeuralEngine: profile.policyOnNeuralEngine,
        prescaleLayerNorm: profile.prescaleLayerNorm, visionWeightLimit: profile.visionWeightLimit
      ) {
        CoreMLPreparation.cacheKey(stem: artifact.deletingPathExtension().lastPathComponent, part: $0)
      }
      log.info("prepared \(model.lastPathComponent): \(prepared.summary)")
      let sessions = try OrtBackend.sessions(for: prepared.parts.map(\.name), profile.sessions)
      report("patch", 1, "prepared")

      let took = (expect["compile_seconds"] as? NSNumber)?.doubleValue ?? OrtBackend.expectedCompileSeconds
      let compileStarted = Date()
      // Diagnostic build: compileContext deletes each prepared source once
      // its EP context exists, so keep a copy for the plain-session
      // profile below. Removed again once that profile has run.
      let diagDir = staged.appending(path: "diag", directoryHint: .isDirectory)
      var plainCopies: [String: URL] = [:]
      for (session, part) in zip(sessions, prepared.parts) where session.unit == .htp {
        try FileManager.default.createDirectory(at: diagDir, withIntermediateDirectories: true)
        let copy = diagDir.appending(path: "plain-\(part.file)")
        try FileManager.default.copyItem(at: staged.appending(path: part.file), to: copy)
        plainCopies[session.name] = copy
      }
      var manifest: [[String: Any]] = []
      for (session, part) in zip(sessions, prepared.parts) {
        let entry = session.unit.entry(model: part.file, session: session.name)
        switch session.unit {
        case .coreML:
          let cache = staged.appending(path: entry["cache"] as! String, directoryHint: .isDirectory)
          try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
          manifest.append(entry)
        case .htp:
          let ctxFile = try compileContext(session.name, file: part.file, in: staged, took: took, report: report)
          manifest.append(entry.merging(["model": ctxFile]) { $1 })
          // Diagnostic build: the context graph's nodes are the shipped
          // fallback set (EPContext fused nodes plus whatever stayed out).
          if let nodes = try? ModelDiagnostics.nodeSummary(source: staged.appending(path: ctxFile)) {
            let fused = nodes.filter { $0.hasPrefix("EPContext") }
            let rest = nodes.filter { !$0.hasPrefix("EPContext") }
            log.info("diag: context \(ctxFile): \(nodes.count) nodes, \(fused.count) EPContext, \(rest.count) outside")
            for chunk in stride(from: 0, to: rest.count, by: 40) {
              log.info("diag: context non-EPContext nodes: \(rest[chunk..<min(chunk + 40, rest.count)].joined(separator: ", "))")
            }
          }
        case .qnnGPU, .cpu:
          manifest.append(entry)
        }
      }
      let compileSeconds = Date().timeIntervalSince(compileStarted)
      if sessions.contains(where: { $0.unit == .htp }) {
        report("compile", 1, "compiled in \(Int(compileSeconds.rounded())) s")
      }
      try OrtArtifact.writeManifest(manifest, in: staged)

      if profile.usesCoreML {
        return try checkCoreML(
          staged, manifest, weightBytes: prepared.parts.reduce(0) { $0 + $1.weightBytes }, expect: expect, model: model, started: started, report: report)
      }
      // Prove it runs before calling it built: minutes on a CPU, so it ticks.
      let providers = try Ticker.during(interval: 1, Ticker.paced("load", "loading the model to check it runs", took: 0, report: report)) {
        let engine = try OrtEngine(plans: plans(staged, manifest), device: deviceTag(), keepAlive: false, keepCPUWarm: false)
        defer { engine.close() }
        try engine.run()
        return engine.providers
      }
      summarizeDiagnostics(in: staged.appending(path: "diag", directoryHint: .isDirectory))
      // Diagnostic build: the EP-context sessions above only ever show
      // their one wrapper node. Profile the prepared graph in a plain
      // session instead, where partitioning assigns the original nodes.
      for (session, _) in zip(sessions, prepared.parts) where session.unit == .htp {
        guard let copy = plainCopies[session.name] else { continue }
        // Diagnostic steps never fail the build: a diag error is logged
        // and the artifact still ships.
        do {
          let plan = SessionPlan(
            model: copy, provider: "QNN",
            options: providerOptions(.htp, diagDir: diagDir),
            config: ["jl.profiling_prefix": diagDir.appending(path: "ort_profile_plain").path],
            label: "QNN(htp-diag)", usesNeuralEngine: true)
          let engine = try OrtEngine(plans: [plan], device: deviceTag(), keepAlive: false, keepCPUWarm: false)
          try engine.run()
          engine.close()
          log.info("diag: plain-session profile run done for \(session.name)")
          try compareIntermediates(model: copy, diagDir: diagDir)
        } catch {
          log.warning("diag: plain-session diagnostics failed for \(session.name): \(error)")
        }
        try? FileManager.default.removeItem(at: copy)
      }
      summarizeDiagnostics(in: staged.appending(path: "diag", directoryHint: .isDirectory))
      var meta = OrtArtifact.meta(self, manifest: manifest, providers: providers, model: model, started: started)
      meta["compile_seconds"] = pythonRound(compileSeconds, 1)
      meta["artifact_bytes"] = Files.size(of: staged)
      return meta
    }
  }

  /// Compiles an NPU session into its EP context, which then replaces its
  /// prepared model: the context carries the compiled graph and any nodes
  /// left to the CPU with their weights. Returns the file the session loads.
  private func compileContext(_ session: String, file: String, in staged: URL, took: Double, report: @escaping ProgressFn) throws -> String {
    let source = staged.appending(path: file)
    let context = staged.appending(path: "\(session)_ctx.onnx")
    report("compile", 0, "compiling \(session) for the NPU")
    try Ticker.during(interval: 2, Ticker.paced("compile", "compiling \(session) for the NPU", took: took, report: report)) {
      let diagDir = staged.appending(path: "diag", directoryHint: .isDirectory)
      try FileManager.default.createDirectory(at: diagDir, withIntermediateDirectories: true)
      let config = [
        "ep.context_enable": "1",
        "ep.context_file_path": context.path,
        // the context binary in a file of its own beside the model, not base64 inside it
        "ep.context_embed_mode": "0",
        "jl.profiling_prefix": diagDir.appending(path: "ort_profile_compile").path,
      ]
      _ = try OrtSession(model: source, provider: "QNN", options: providerOptions(.htp, diagDir: diagDir), config: config)
    }
    guard FileManager.default.fileExists(atPath: context.path) else {
      log.warning("onnxruntime wrote no EP context for \(session); each load will compile it again")
      return file
    }
    try? FileManager.default.removeItem(at: source)
    return context.lastPathComponent
  }

  /// A CoreML build's first session creation is the conversion and CoreML's
  /// compile, so its progress is read off the cache directories as they fill.
  private func checkCoreML(
    _ staged: URL, _ manifest: [[String: Any]], weightBytes: Int64, expect: [String: Any], model: URL, started: Date, report: @escaping ProgressFn
  ) throws -> [String: Any] {
    let caches = manifest.compactMap { ($0["cache"] as? String).map { staged.appending(path: $0, directoryHint: .isDirectory) } }
    let progress = CoreMLProgress(caches: caches, weightBytes: weightBytes, expect: expect)
    report("convert", 0, "converting for CoreML")
    let engineStarted = Date()
    let tick: @Sendable (TimeInterval) -> Void = { elapsed in
      let (stage, frac, msg) = progress.tick(elapsed: elapsed)
      report(stage, frac, msg)
    }
    let sessions = plans(staged, manifest)
    // The engine is gone before the native probe below loads a model again.
    let (providers, converted, compiled, compileSeconds) = try {
      let engine = try Ticker.during(interval: 2, tick) {
        try OrtEngine(plans: sessions, device: deviceTag(), keepAlive: false, keepCPUWarm: false, nativeCoreML: false)
      }
      defer { engine.close() }
      let (converted, compiled) = progress.measure()
      let compileSeconds = Date().timeIntervalSince(engineStarted)
      report("convert", 1, "converted \(formatBytes(converted))")
      report("compile", 1, "compiled in \(Int(compileSeconds.rounded())) s")
      // Prove it runs before calling it built.
      try engine.run()
      return (engine.providers, converted, compiled, compileSeconds)
    }()
    // A load reads only the compiled model, so the MLProgram onnxruntime
    // converted each session to is dead weight beside it: on an M1 Pro with
    // 1.29.0 the artifact went from 2.2 GB to 1.4 GB, loading in 0.5 s with
    // outputs bit for bit the same. A phone has no room for both.
    let freed = CoreMLProgress.dropConvertedModels(caches)
    if freed > 0 {
      log.info("removed \(formatBytes(freed)) of converted model the compiled one replaces")
    }
    // Whether each CoreML session loads natively, decided once here and kept
    // in sessions.json: a load skips the probe for one recorded false. A cache
    // from before this (no "native") is probed at every load.
    var updatedManifest = manifest
    for (index, plan) in sessions.enumerated() where plan.provider == "CoreML" {
      updatedManifest[index]["native"] = CoreMLSession.loadsNatively(plan)
    }
    try OrtArtifact.writeManifest(updatedManifest, in: staged)
    var meta = OrtArtifact.meta(self, manifest: updatedManifest, providers: providers, model: model, started: started)
    if let limit = profile.visionWeightLimit {
      meta["vision_weight_limit"] = limit
    }
    let placement = placements(staged, manifest)
    if !placement.isEmpty {
      meta["placement"] = placement
    }
    meta["convert_bytes"] = converted
    meta["compile_bytes"] = compiled
    meta["compile_seconds"] = pythonRound(compileSeconds, 1)
    meta["freed_bytes"] = freed
    return meta
  }

  /// Where CoreML plans to run each session, logged and kept in the sidecar:
  /// the only place a session the Neural Engine's compiler has stopped taking
  /// shows, short of a benchmark.
  private func placements(_ staged: URL, _ manifest: [[String: Any]]) -> [[String: Any]] {
    var entries: [[String: Any]] = []
    for entry in manifest {
      guard case .coreML(let units) = OrtUnit(entry: entry), let cache = entry["cache"] as? String,
        let placement = CoreMLPlacement.read(cache: staged.appending(path: cache, directoryHint: .isDirectory), units: units)
      else { continue }
      let session = (entry["model"] as? String).map { ($0 as NSString).deletingPathExtension } ?? cache
      log.info("placement, \(placement.summary(session: session, wantsNeuralEngine: units.contains("NeuralEngine") || units == "ALL"))")
      entries.append(placement.entry(session: session))
    }
    return entries
  }

  /// Each prepared part's session, in order: the profile's own, or for a
  /// trunk in pieces (vision, vision2, ...) the vision session's unit for
  /// every piece.
  static func sessions(for parts: [String], _ named: [(name: String, unit: OrtUnit)]) throws -> [(name: String, unit: OrtUnit)] {
    let sessions = parts.compactMap { part in
      named.first { $0.name == part || ($0.name == "vision" && part.hasPrefix("vision")) }.map { (name: part, unit: $0.unit) }
    }
    let kinds = parts.map { $0.hasPrefix("vision") ? "vision" : $0 }.reduce(into: [String]()) { if $0.last != $1 { $0.append($1) } }
    guard sessions.count == parts.count, kinds == named.map(\.name) else {
      throw HostError.failed("the preparation wrote \(parts), expected \(named.map(\.name))")
    }
    return sessions
  }

  /// Whether an artifact prepared before the trunk was cut holds it as one
  /// vision model of more than `limit` bytes. Its file is the weights and
  /// the graph, so a piece within the limit is never mistaken for one: the
  /// graph is a few MB, and the margin 64.
  static func oneOversizedTrunk(_ artifact: URL, _ manifest: [[String: Any]], limit: Int64) -> Bool {
    let vision = manifest.compactMap { $0["model"] as? String }.filter { $0.hasPrefix("vision") }
    guard vision.count == 1 else { return false }
    return Files.size(of: artifact.appending(path: vision[0])) > limit + 64_000_000
  }

  // MARK: load

  public func load(artifact: URL, report: @escaping ProgressFn) throws -> any Engine {
    let (manifest, meta) = try OrtArtifact.open(artifact, version: profile.prepareVersion) { entry in
      guard let unit = OrtUnit(entry: entry) else { return "a session names no unit" }
      // Without its compile, onnxruntime would recompile under a "loading"
      // that never moves. Rebuild instead, which reports progress. Only the
      // compile is looked for: the converted MLProgram beside it is dropped
      // after the build (dropConvertedModels).
      guard case .coreML = unit, let cache = entry["cache"] as? String else { return nil }
      let contents = (try? FileManager.default.contentsOfDirectory(atPath: artifact.appending(path: cache, directoryHint: .isDirectory).path)) ?? []
      return contents.isEmpty ? "the CoreML cache for \(entry["model"] as? String ?? cache) is empty" : nil
    }
    if let limit = profile.visionWeightLimit, (meta["vision_weight_limit"] as? NSNumber)?.int64Value != limit,
      OrtBackend.oneOversizedTrunk(artifact, manifest, limit: limit)
    {
      throw ArtifactInvalid(
        "\(artifact.lastPathComponent): its vision trunk is one piece of over \(limit / 1_000_000) MB, which the Neural Engine does not take here")
    }
    let what = profile.usesCoreML ? "the CoreML model" : "the model"
    let (engine, seconds) = try Artifact.load(artifact, meta: meta, what: what, report: report) {
      try OrtEngine(plans: plans(artifact, manifest), device: deviceTag(), keepAlive: keepAlive, keepCPUWarm: keepCPUWarm, nativeCoreML: nativeCoreML)
    }
    log.info("onnxruntime sessions on \(profile.rawValue) in \(String(format: "%.1f", seconds)) s: \(engine.providers.joined(separator: " then "))")
    return engine
  }
}

/// What a CoreML session creation is doing, read off its cache directory:
/// onnxruntime writes the converted MLProgram first, then CoreML compiles it
/// into `compiled_model.mlmodelc`. Which one is growing is the stage.
final class CoreMLProgress: @unchecked Sendable {
  static let compiledDir = "compiled_model.mlmodelc"
  /// The last resort for the compile's fraction, only on a first build.
  static let expectedCompileSeconds = 10.0

  let caches: [URL]
  let weightBytes: Int64
  let expect: [String: Any]

  init(caches: [URL], weightBytes: Int64, expect: [String: Any]) {
    self.caches = caches
    self.weightBytes = weightBytes
    self.expect = expect
  }

  func measure() -> (converted: Int64, compiled: Int64) {
    var converted: Int64 = 0
    var compiled: Int64 = 0
    for cache in caches {
      guard let walker = FileManager.default.enumerator(at: cache, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]) else { continue }
      for case let file as URL in walker {
        guard let values = try? file.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]), values.isRegularFile == true else { continue }
        let size = Int64(values.fileSize ?? 0)
        if file.pathComponents.contains(CoreMLProgress.compiledDir) {
          compiled += size
        } else {
          converted += size
        }
      }
    }
    return (converted, compiled)
  }

  func tick(elapsed: TimeInterval) -> (String, Double, String) {
    let (converted, compiled) = measure()
    if compiled == 0 {
      let total = weightBytes > 0 ? weightBytes : ((expect["convert_bytes"] as? NSNumber)?.int64Value ?? 0)
      let frac = total > 0 ? min(0.95, Double(converted) / Double(total)) : 0
      let of = total > 0 ? " of \(formatBytes(total))" : ""
      return ("convert", frac, "converting for CoreML, \(formatBytes(converted))\(of) written")
    }
    if let total = (expect["compile_bytes"] as? NSNumber)?.int64Value, total > 0 {
      return ("compile", min(0.95, Double(compiled) / Double(total)), "compiling for CoreML, \(formatBytes(compiled)) of \(formatBytes(total)) written")
    }
    let took = (expect["compile_seconds"] as? NSNumber)?.doubleValue ?? CoreMLProgress.expectedCompileSeconds
    return ("compile", min(0.95, elapsed / took), "compiling for CoreML, \(formatBytes(compiled)) written, \(Int(elapsed)) s elapsed")
  }

  /// Deletes each session's MLProgram `Data` directory once CoreML's
  /// compile of it exists beside it. Returns the bytes freed.
  static func dropConvertedModels(_ caches: [URL]) -> Int64 {
    let fm = FileManager.default
    var freed: Int64 = 0
    for cache in caches {
      guard let walker = fm.enumerator(at: cache, includingPropertiesForKeys: [.isDirectoryKey]) else { continue }
      var converted: [URL] = []
      for case let url as URL in walker where url.lastPathComponent == "Data" {
        guard (try? url.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true else { continue }
        if fm.fileExists(atPath: url.deletingLastPathComponent().appending(path: compiledDir, directoryHint: .isDirectory).path) {
          converted.append(url)
        }
        walker.skipDescendants()
      }
      for url in converted {
        freed += Files.size(of: url)
        try? fm.removeItem(at: url)
      }
    }
    return freed
  }
}
