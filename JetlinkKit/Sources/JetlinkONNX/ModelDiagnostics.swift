import Foundation

/// Diagnostic builds only: a copy of a prepared model with intermediate
/// tensors added as graph outputs, so a session can read them and a
/// layerwise comparison can find where two providers first diverge.
public enum ModelDiagnostics {
  /// Writes `source` to `destination` with every tensor in `names` that
  /// the graph's value_info knows added to its outputs. Returns the names
  /// actually exposed, in the order given.
  public static func exposingOutputs(source: URL, names: [String], into destination: URL) throws -> [String] {
    let data = try Data(contentsOf: source, options: .alwaysMapped)
    return try data.withUnsafeBytes { buf in
      let src = Source(bytes: buf)
      var (model, g) = try Decode.preparable(src)
      var exposed: [String] = []
      let existing = Set(g.outputs.map(\.key))
      for name in names where !existing.contains(name) {
        if let info = g.valueInfo.first(where: { $0.key == name }) {
          g.outputs.append(info)
          exposed.append(name)
        }
      }
      model.graph = g
      try PartWriter.write(Encode.model(model, src), src, to: destination) { _ in }
      return exposed
    }
  }

  /// Every node's "opType name", in graph order. On an EP-context model
  /// this shows the fused EPContext node(s) and any nodes left outside
  /// them, which is the shipped artifact's fallback set.
  public static func nodeSummary(source: URL) throws -> [String] {
    let data = try Data(contentsOf: source, options: .alwaysMapped)
    return try data.withUnsafeBytes { buf in
      let (_, g) = try Decode.preparable(Source(bytes: buf))
      return g.nodes.map { "\($0.op) \($0.name ?? "")" }
    }
  }
}
