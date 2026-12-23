import Foundation
import Testing

@testable import JetlinkServer

@Suite("NavMap", .serialized)
struct NavMapTests {
  // A straight road running north through the ego vehicle, 300 m each way.
  private var northRoad: [[(Double, Double)]] {
    let lat = 31.8834
    let lon = 120.281657
    let dLat = 300.0 / 111_320.0
    return [[(lat - dLat, lon), (lat + dLat, lon)]]
  }

  private func pixel(_ image: [UInt8], _ x: Int, _ y: Int) -> UInt8 {
    image[y * NavMap.size + x]
  }

  @Test("Heading north, a north road is the vertical line through the ego vehicle")
  func northUp() {
    let image = NavMap.render(roads: northRoad, latitude: 31.8834, longitude: 120.281657, headingDegrees: 0)
    #expect(image.count == 256 * 256)
    // 100 m ahead and 50 m behind, on the centre column
    #expect(pixel(image, 128, NavMap.egoY - 100) == 255)
    #expect(pixel(image, 128, NavMap.egoY + 50) == 255)
    // 20 m to the side is empty, ahead and behind
    #expect(pixel(image, 148, NavMap.egoY - 100) == 0)
    #expect(pixel(image, 108, NavMap.egoY + 50) == 0)
    // the ego arrow is drawn
    #expect(pixel(image, 128, NavMap.egoY) == 255)
  }

  @Test("Heading east, the same north road lies to the left, running across")
  func headingUp() {
    let image = NavMap.render(roads: northRoad, latitude: 31.8834, longitude: 120.281657, headingDegrees: 90)
    // the road crosses the ego row, extending left (north) and right (south)
    #expect(pixel(image, 28, NavMap.egoY) == 255)
    #expect(pixel(image, 228, NavMap.egoY) == 255)
    // ahead (east) of the ego vehicle there is no road
    #expect(pixel(image, 128, NavMap.egoY - 100) == 0)
  }

  @Test("No roads still draws the ego arrow and nothing else")
  func empty() {
    let image = NavMap.render(roads: [], latitude: 31.8834, longitude: 120.281657, headingDegrees: 0)
    #expect(pixel(image, 128, NavMap.egoY) == 255)
    #expect(image.filter { $0 != 0 }.count < 200)
  }

  @Test("A fresh map is staged, a stale or disabled one stages zeros")
  func freshness() {
    defer {
      NavMap.clear()
      NavMap.setEnabled(true)
    }
    let now = Date()
    NavMap.update(roads: northRoad, latitude: 31.8834, longitude: 120.281657, headingDegrees: 0, at: now)
    #expect(NavMap.current(at: now) != nil)
    #expect(NavMap.current(at: now.addingTimeInterval(NavMap.maxAge + 1)) == nil)
    NavMap.setEnabled(false)
    #expect(NavMap.current(at: now) == nil)
    NavMap.setEnabled(true)
    NavMap.clear()
    #expect(NavMap.current(at: now) == nil)
  }
}
