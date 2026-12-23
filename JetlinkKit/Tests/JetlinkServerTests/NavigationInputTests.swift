import Foundation
import Testing

@testable import JetlinkServer

@Suite("NavigationInput", .serialized)
struct NavigationInputTests {
  private func maneuver(_ type: String, _ modifier: String?, _ distance: Double) -> NavigationInput.Maneuver {
    NavigationInput.Maneuver(type: type, modifier: modifier, distance: distance)
  }

  @Test("Right turn 500 m ahead sets index 10 and distance 5")
  func rightTurn() {
    let vector = NavigationInput.vector(maneuvers: [maneuver("turn", "right", 1500)], traveled: 1000)
    #expect(vector.count == 47)
    #expect(vector[10] == 1)
    #expect(vector[46] == 5)
    #expect(vector.filter { $0 != 0 }.count == 2)
  }

  @Test("A manoeuvre over 3000 m away is skipped for the next one")
  func skipFar() {
    let vector = NavigationInput.vector(
      maneuvers: [maneuver("turn", "left", 5000), maneuver("turn", "right", 800)],
      traveled: 0)
    // The left turn is 5000 m out and skipped; the right turn at 800 m
    // is taken even though it is listed second, as the reference does.
    #expect(vector[15] == 0)
    #expect(vector[10] == 1)
    #expect(vector[46] == 8)
  }

  @Test("No qualifying manoeuvre is all zero")
  func none() {
    #expect(NavigationInput.vector(maneuvers: [], traveled: 0).allSatisfy { $0 == 0 })
    // merge and notification have no Valhalla command
    let merged = NavigationInput.vector(
      maneuvers: [maneuver("merge", "slight right", 100), maneuver("notification", nil, 200)],
      traveled: 0)
    #expect(merged.allSatisfy { $0 == 0 })
    // already passed
    let passed = NavigationInput.vector(maneuvers: [maneuver("turn", "right", 100)], traveled: 200)
    #expect(passed.allSatisfy { $0 == 0 })
  }

  @Test("Command mapping covers ramps, forks and roundabouts")
  func mapping() {
    func index(_ type: String, _ modifier: String?) -> Int? {
      NavigationInput.vector(maneuvers: [maneuver(type, modifier, 100)], traveled: 0)
        .firstIndex(of: 1)
    }
    #expect(index("turn", "straight") == 8)
    #expect(index("continue", nil) == 8)
    #expect(index("turn", "uturn") == 13)
    #expect(index("on ramp", nil) == 17)
    #expect(index("on ramp", "right") == 18)
    #expect(index("off ramp", "straight") == 20)
    #expect(index("off ramp", "left") == 21)
    #expect(index("fork", "left") == 24)
    #expect(index("roundabout", nil) == 26)
    #expect(index("exit roundabout", nil) == 27)
    #expect(index("on ramp", "slight right") == 18)
    #expect(index("fork", "slight left") == 24)
    #expect(index("depart", nil) == nil)
    #expect(index("arrive", "right") == nil)
  }

  @Test("A fresh vector is staged, a stale or disabled one stages zeros")
  func freshness() {
    defer {
      NavigationInput.clear()
      NavigationInput.setEnabled(true)
    }
    let now = Date()
    NavigationInput.update(maneuvers: [maneuver("turn", "right", 500)], traveled: 0, at: now)
    #expect(NavigationInput.current(at: now)?[10] == 1)
    #expect(NavigationInput.current(at: now.addingTimeInterval(NavigationInput.maxAge + 1)) == nil)
    NavigationInput.setEnabled(false)
    #expect(NavigationInput.current(at: now) == nil)
    NavigationInput.setEnabled(true)
    NavigationInput.clear()
    #expect(NavigationInput.current(at: now) == nil)
  }

  @Test("Every reachable command lands in the reference's reachable set")
  func reachableSet() {
    // The reference valhalla_type can only produce these indices above
    // the >6 filter; depart/arrive map to 1...6 and are filtered,
    // merge/notification/unknown map to nothing.
    let reachable: Set<Int> = [8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27]
    let types = ["depart", "arrive", "turn", "continue", "new name", "end of road",
      "on ramp", "off ramp", "fork", "roundabout", "rotary", "roundabout turn",
      "exit roundabout", "exit rotary", "merge", "notification", "bogus"]
    let modifiers: [String?] = [nil, "straight", "slight right", "right", "sharp right",
      "uturn", "sharp left", "left", "slight left"]
    var seen: Set<Int> = []
    for type in types {
      for modifier in modifiers {
        if let index = NavigationInput.vector(maneuvers: [maneuver(type, modifier, 100)], traveled: 0)
          .firstIndex(of: 1) {
          #expect(reachable.contains(index))
          seen.insert(index)
        }
      }
    }
    #expect(seen == reachable)
  }

  @Test("Continue is selected, arrive and depart never are")
  func continueNotSkipped() {
    // A continue 100 m ahead wins over a turn 500 m ahead, exactly as
    // the reference: command 8 passes the >6 filter.
    let vector = NavigationInput.vector(
      maneuvers: [maneuver("continue", "straight", 100), maneuver("turn", "left", 500)],
      traveled: 0)
    #expect(vector[8] == 1)
    #expect(vector[46] == 1)
    // Depart/arrive are skipped even when they are the only manoeuvre
    // in range, and do not block a later qualifying one.
    let afterArrive = NavigationInput.vector(
      maneuvers: [maneuver("arrive", "right", 100), maneuver("turn", "right", 200)],
      traveled: 0)
    #expect(afterArrive[10] == 1)
    #expect(afterArrive[46] == 2)
  }

  @Test("Distance boundaries match the reference exactly")
  func boundaries() {
    // 3000 m is included, just over is skipped, 0 is included.
    #expect(NavigationInput.vector(maneuvers: [maneuver("turn", "right", 3000)], traveled: 0)[46] == 30)
    #expect(NavigationInput.vector(maneuvers: [maneuver("turn", "right", 3000.01)], traveled: 0)
      .allSatisfy { $0 == 0 })
    let atManeuver = NavigationInput.vector(maneuvers: [maneuver("turn", "right", 500)], traveled: 500)
    #expect(atManeuver[10] == 1)
    #expect(atManeuver[46] == 0)
    // Just passed: the next manoeuvre takes over.
    let passed = NavigationInput.vector(
      maneuvers: [maneuver("turn", "right", 500), maneuver("turn", "left", 900)],
      traveled: 501)
    #expect(passed[15] == 1)
    #expect(abs(passed[46] - 3.99) < 0.001)
    // Non-finite distances never qualify.
    #expect(NavigationInput.vector(maneuvers: [maneuver("turn", "right", .nan)], traveled: 0)
      .allSatisfy { $0 == 0 })
    #expect(NavigationInput.vector(maneuvers: [maneuver("turn", "right", 100)], traveled: .nan)
      .allSatisfy { $0 == 0 })
  }

  @Test("Roundabout exit ignores side, uturn is the left command")
  func roundaboutAndUturn() {
    func index(_ type: String, _ modifier: String?) -> Int? {
      NavigationInput.vector(maneuvers: [maneuver(type, modifier, 100)], traveled: 0)
        .firstIndex(of: 1)
    }
    #expect(index("exit roundabout", "left") == 27)
    #expect(index("exit roundabout", "right") == 27)
    #expect(index("roundabout", "left") == 26)
    // OSRM gives no side for a uturn; the reference maps it to
    // kUturnLeft (13), never kUturnRight (12).
    #expect(index("turn", "uturn") == 13)
  }

  @Test("Freshness gates are 2 seconds, as the reference TBT gate")
  func gates() {
    #expect(NavMap.maxAge == 2)
    #expect(NavigationInput.maxAge == 2)
  }

  @Test("The route is drawn grey over the roads")
  func routeOverlay() {
    let lat = 31.8834
    let lon = 120.281657
    let dLat = 300.0 / 111_320.0
    let route = [(lat - dLat, lon), (lat + dLat, lon)]
    let image = NavMap.render(roads: [], route: route, latitude: lat, longitude: lon, headingDegrees: 0)
    #expect(image[(NavMap.egoY - 100) * NavMap.size + 128] == 128)
  }
}
