import Foundation

/// The n16 `navigation` input: 47 floats telling the model the next
/// manoeuvre and how far away it is, fed for real instead of the zeros it
/// was pinned to.
///
/// The layout is the carrotpilot fork's (gitcode.com/Tore/geely,
/// selfdrive/navigation/helpers.py `navigation_input`): 46 one-hot
/// Valhalla manoeuvre commands, then the remaining distance to the chosen
/// manoeuvre in units of 100 m. The first manoeuvre whose command is
/// known, numbered above 6, and 0...3000 m away wins; farther ones are
/// skipped, not clamped, so a long motorway cruise stays all-zero rather
/// than feeding a distance far outside the training distribution.
///
/// Manoeuvres arrive from the platform layer (Android: an OSRM route to a
/// destination set in Settings) as (type, modifier, distance from route
/// start), with how far along the route the phone currently is. No route,
/// or one older than `maxAge`, stages zeros: the old behaviour.
public enum NavigationInput {
  public static let count = 47
  public static let maxDistance: Double = 3000
  /// A vector is fed for this long after the fix it was built from.
  public static let maxAge: TimeInterval = 2

  public struct Maneuver: Sendable {
    public var type: String
    public var modifier: String?
    /// Metres from the start of the route to this manoeuvre.
    public var distance: Double
    public init(type: String, modifier: String?, distance: Double) {
      self.type = type
      self.modifier = modifier
      self.distance = distance
    }
  }

  private static let lock = NSLock()
  // Guarded by lock; written from the platform layer, read per frame.
  nonisolated(unsafe) private static var vector: [Float]?
  nonisolated(unsafe) private static var builtAt: Date?
  nonisolated(unsafe) private static var enabled = true

  /// The same Settings switch as nav_map. Off stages zeros.
  public static func setEnabled(_ on: Bool) {
    lock.withLock { enabled = on }
  }

  /// Builds and keeps the vector for `maneuvers` with the phone
  /// `traveled` metres along the route.
  public static func update(maneuvers: [Maneuver], traveled: Double, at date: Date = Date()) {
    let built = self.vector(maneuvers: maneuvers, traveled: traveled)
    lock.withLock {
      vector = built
      builtAt = date
    }
  }

  /// No route: destination cleared, or location lost.
  public static func clear() {
    lock.withLock {
      vector = nil
      builtAt = nil
    }
  }

  /// The vector to stage now, or nil to stage zeros.
  static func current(at date: Date = Date()) -> [Float]? {
    lock.withLock {
      guard enabled, let vector, let builtAt, date.timeIntervalSince(builtAt) <= maxAge else { return nil }
      return vector
    }
  }

  /// The 47-wide vector for the next manoeuvre, all-zero when none of
  /// them qualifies.
  public static func vector(maneuvers: [Maneuver], traveled: Double) -> [Float] {
    var out = [Float](repeating: 0, count: count)
    for maneuver in maneuvers {
      guard let command = valhallaType(type: maneuver.type, modifier: maneuver.modifier), command > 6 else { continue }
      let distance = maneuver.distance - traveled
      guard distance.isFinite, distance >= 0, distance <= maxDistance else { continue }
      out[command] = 1
      out[count - 1] = Float(distance / 100)
      break
    }
    return out
  }

  /// Mapbox/OSRM step type+modifier to the Valhalla command number the
  /// model was trained with. Nil for merge, notification and anything
  /// unknown, which the reference implementation skips.
  static func valhallaType(type: String, modifier: String?) -> Int? {
    switch type {
    case "turn", "continue", "new name", "end of road":
      switch modifier {
      case "slight right": return 9
      case "right": return 10
      case "sharp right": return 11
      case "uturn": return 13
      case "sharp left": return 14
      case "left": return 15
      case "slight left": return 16
      default: return 8  // straight, or no modifier
      }
    case "on ramp":
      // Sided types match by substring, as the reference does: a
      // "slight right" on-ramp still counts as right.
      if modifier?.contains("right") == true { return 18 }
      if modifier?.contains("left") == true { return 19 }
      return 17
    case "off ramp":
      return modifier?.contains("left") == true ? 21 : 20
    case "fork":
      if modifier?.contains("right") == true { return 23 }
      if modifier?.contains("left") == true { return 24 }
      return 22
    case "roundabout", "rotary", "roundabout turn":
      return 26
    case "exit roundabout", "exit rotary":
      return 27
    default:
      return nil
    }
  }
}
