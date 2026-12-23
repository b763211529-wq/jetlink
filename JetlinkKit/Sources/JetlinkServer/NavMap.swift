import Foundation

/// The n16 navigation map, rendered on the host and fed for real instead of
/// the zeros `Pinned.zeroInputs` used to pin it to.
///
/// The raster matches the training-compatible renderer the carrotpilot
/// fork ships (gitcode.com/Tore/geely, selfdrive/navigation/renderer.py):
/// 256x256 at 1 metre per pixel, heading-up, the ego vehicle at y=192 so
/// about 192 m ahead and 64 m behind are visible, roads as white lines.
/// Pixels go to the model as float32 in 0...255; the graph divides by 255.
///
/// Roads arrive from the platform layer (Android: GPS + OpenStreetMap road
/// geometry fetched online) as polylines of (latitude, longitude). A map
/// older than `maxAge`, or none at all, stages zeros: the old behaviour,
/// and the fallback whenever location or network is missing. The
/// reference gates its rendered map at 0.5 s because it renders
/// continuously; this renders per location fix (1 Hz), so `maxAge`
/// matches the 2 s turn-by-turn gate instead of flickering between
/// fixes. The 47-wide `navigation` vector is NavigationInput.
public enum NavMap {
  public static let size = 256
  public static let egoY = 192
  /// A rendered map is fed for this long after the fix it was drawn from.
  public static let maxAge: TimeInterval = 2

  private static let lock = NSLock()
  // Guarded by lock; written from the platform layer, read per frame.
  nonisolated(unsafe) private static var pixels: [UInt8]?
  nonisolated(unsafe) private static var renderedAt: Date?
  nonisolated(unsafe) private static var enabled = true

  /// The Settings switch. Off stages zeros, exactly as before this input
  /// was fed.
  public static func setEnabled(_ on: Bool) {
    lock.withLock { enabled = on }
  }

  /// Renders and keeps a map for `latitude`/`longitude` facing
  /// `headingDegrees` (0 = north, clockwise), from road polylines.
  public static func update(
    roads: [[(Double, Double)]], route: [(Double, Double)] = [], latitude: Double, longitude: Double, headingDegrees: Double, at date: Date = Date()
  ) {
    let rendered = render(roads: roads, route: route, latitude: latitude, longitude: longitude, headingDegrees: headingDegrees)
    lock.withLock {
      pixels = rendered
      renderedAt = date
    }
  }

  /// No map: location lost, or the switch turned off upstream.
  public static func clear() {
    lock.withLock {
      pixels = nil
      renderedAt = nil
    }
  }

  /// The map to stage now, or nil to stage zeros.
  static func current(at date: Date = Date()) -> [UInt8]? {
    lock.withLock {
      guard enabled, let pixels, let renderedAt, date.timeIntervalSince(renderedAt) <= maxAge else { return nil }
      return pixels
    }
  }

  /// Heading-up raster: a point `east`/`north` metres from the ego vehicle
  /// lands at x = 128 + right, y = egoY - forward, where forward/right are
  /// the offset rotated into the heading frame.
  public static func render(roads: [[(Double, Double)]], route: [(Double, Double)] = [], latitude: Double, longitude: Double, headingDegrees: Double) -> [UInt8]
  {
    var image = [UInt8](repeating: 0, count: size * size)
    let heading = headingDegrees * .pi / 180
    let sinH = sin(heading)
    let cosH = cos(heading)
    let metresPerDegreeLat = 111_320.0
    let metresPerDegreeLon = metresPerDegreeLat * cos(latitude * .pi / 180)

    func project(_ point: (Double, Double)) -> (Double, Double) {
      let east = (point.1 - longitude) * metresPerDegreeLon
      let north = (point.0 - latitude) * metresPerDegreeLat
      let forward = east * sinH + north * cosH
      let right = east * cosH - north * sinH
      return (Double(size) / 2 + right, Double(egoY) - forward)
    }

    func stamp(_ x: Double, _ y: Double, _ value: UInt8, radius: Int = 1) {
      // Roads 3 px wide, as the desktop validation rendered; the route
      // overlay 5 px, as the reference renderer draws it.
      for dy in -radius...radius {
        for dx in -radius...radius {
          let px = Int(x.rounded()) + dx
          let py = Int(y.rounded()) + dy
          if px >= 0, px < size, py >= 0, py < size {
            image[py * size + px] = value
          }
        }
      }
    }

    func draw(_ line: [(Double, Double)], _ value: UInt8, radius: Int = 1) {
      let points = line.map(project)
      for (a, b) in zip(points, points.dropFirst()) {
        let steps = max(1, Int(max(abs(b.0 - a.0), abs(b.1 - a.1)).rounded()))
        for step in 0...steps {
          let t = Double(step) / Double(steps)
          stamp(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t, value, radius: radius)
        }
      }
    }

    for road in roads { draw(road, 255) }
    // The planned route over the roads, grey as the reference draws it.
    if route.count > 1 { draw(route, 128, radius: 2) }

    // The ego arrow, as the reference renderer draws it.
    for y in (egoY - 10)...(egoY + 8) {
      let half = y < egoY ? max(0, (y - (egoY - 10)) * 6 / 10) : 6
      for x in (size / 2 - half)...(size / 2 + half) {
        image[y * size + x] = 255
      }
    }
    return image
  }
}
