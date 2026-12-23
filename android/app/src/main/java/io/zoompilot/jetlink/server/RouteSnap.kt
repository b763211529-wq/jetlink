package io.zoompilot.jetlink.server

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Progress of the phone along a planned route, and the map pose at that
 * progress, following the reference RouteTracker (Tore/geely route.py):
 * projection searches only a window around the previous progress
 * (-30 m to +100 m), so a loop, a parallel carriageway or the return leg
 * of an out-and-back route cannot capture the ego, and progress never
 * moves backwards. Progress commits only when the resulting pose is
 * within [MAX_OFF_ROUTE_METRES] of GPS; a rejected fix leaves the
 * previous progress untouched.
 *
 * One check the reference does not need (its route comes from the nav
 * app already matched to the car) but an OSRM route does: when GPS
 * bearing is trustworthy (speed above [BEARING_MIN_SPEED]), travelling
 * against the route heading means the opposite carriageway inside the
 * 50 m gate, and the fix is rejected. A parallel road in the same
 * direction inside 50 m still cannot be told apart by position alone.
 */
class RouteSnap(points: List<Pair<Double, Double>>) {
    /** Route geometry as (latitude, longitude) pairs. */
    private val points: List<Pair<Double, Double>> = points

    /** Cumulative haversine metres at each point. */
    val cumulative: DoubleArray = DoubleArray(points.size).also { along ->
        for (i in 1 until points.size) {
            along[i] = along[i - 1] + haversine(points[i - 1], points[i])
        }
    }

    /** Committed progress in metres; the first fix may land anywhere. */
    private var progress = Double.NEGATIVE_INFINITY

    class Pose(val latitude: Double, val longitude: Double, val heading: Double, val traveled: Double)

    /**
     * Snaps a GPS fix to the route. [advance] metres (speed times fix
     * age, as the reference renders) moves the pose ahead of the
     * projection without committing it. Null when the pose is over
     * [MAX_OFF_ROUTE_METRES] from GPS or the car travels against the
     * route; progress is not committed then.
     */
    @Synchronized
    fun update(
        latitude: Double,
        longitude: Double,
        advance: Double = 0.0,
        bearingDegrees: Double? = null,
        speed: Double = 0.0,
    ): Pose? {
        if (points.size < 2) return null
        val origin = points[0]
        val lonScale = 111_320.0 * cos(Math.toRadians(origin.first))
        fun x(lon: Double) = (lon - origin.second) * lonScale
        fun y(lat: Double) = (lat - origin.first) * LAT_SCALE
        val px = x(longitude)
        val py = y(latitude)
        var best = Double.MAX_VALUE
        var bestAlong = 0.0
        for (i in 1 until points.size) {
            // Window around the previous progress; unbounded on the
            // first fix, when progress is still -infinity.
            if (progress.isFinite()) {
                if (cumulative[i] < progress + WINDOW_BEHIND) continue
                if (cumulative[i - 1] > progress + WINDOW_AHEAD) continue
            }
            val ax = x(points[i - 1].second); val ay = y(points[i - 1].first)
            val dx = x(points[i].second) - ax; val dy = y(points[i].first) - ay
            val length2 = dx * dx + dy * dy
            val t = if (length2 == 0.0) 0.0 else
                min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / length2))
            val ex = ax + dx * t - px; val ey = ay + dy * t - py
            val distance = sqrt(ex * ex + ey * ey)
            if (distance < best) {
                best = distance
                bestAlong = cumulative[i - 1] + (cumulative[i] - cumulative[i - 1]) * t
            }
        }
        if (best == Double.MAX_VALUE) return null
        val committed = max(progress, bestAlong)
        val traveled = min(cumulative.last(), committed + max(0.0, advance))
        val pose = pointAt(traveled)
        val offRoute = sqrt(
            sq((pose.second - longitude) * lonScale) + sq((pose.first - latitude) * LAT_SCALE))
        if (!offRoute.isFinite() || offRoute > MAX_OFF_ROUTE_METRES) return null
        val heading = headingAt(traveled, lonScale)
        if (bearingDegrees != null && speed > BEARING_MIN_SPEED) {
            var diff = abs((bearingDegrees - heading) % 360.0)
            if (diff > 180.0) diff = 360.0 - diff
            if (diff > OPPOSITE_DEGREES) return null
        }
        progress = committed
        return Pose(pose.first, pose.second, heading, traveled)
    }

    /** Route point [along] metres from the start, clamped to the ends. */
    private fun pointAt(along: Double): Pair<Double, Double> {
        val target = along.coerceIn(0.0, cumulative.last())
        var i = 1
        while (i < cumulative.size - 1 && cumulative[i] < target) i++
        val span = cumulative[i] - cumulative[i - 1]
        val t = if (span == 0.0) 0.0 else (target - cumulative[i - 1]) / span
        val a = points[i - 1]
        val b = points[i]
        return (a.first + (b.first - a.first) * t) to (a.second + (b.second - a.second) * t)
    }

    /** Heading of the route chord 50 m behind and ahead, as the reference. */
    private fun headingAt(along: Double, lonScale: Double): Double {
        val behind = pointAt(along - HEADING_HALF_WINDOW)
        val ahead = pointAt(along + HEADING_HALF_WINDOW)
        val heading = Math.toDegrees(
            atan2((ahead.second - behind.second) * lonScale,
                (ahead.first - behind.first) * LAT_SCALE))
        return (heading + 360.0) % 360.0
    }

    private fun sq(v: Double) = v * v

    companion object {
        /** Projection window around the previous progress, metres. */
        const val WINDOW_BEHIND = -30.0
        const val WINDOW_AHEAD = 100.0
        const val HEADING_HALF_WINDOW = 50.0
        const val MAX_OFF_ROUTE_METRES = 50.0
        /** GPS bearing is only trusted against the route above this speed. */
        const val BEARING_MIN_SPEED = 5.0
        const val OPPOSITE_DEGREES = 120.0
        /** Metres per degree of latitude, as the reference projection. */
        const val LAT_SCALE = 110_540.0

        /** Haversine metres between two (latitude, longitude) points. */
        fun haversine(a: Pair<Double, Double>, b: Pair<Double, Double>): Double {
            val lat1 = Math.toRadians(a.first)
            val lat2 = Math.toRadians(b.first)
            val dLat = lat2 - lat1
            val dLon = Math.toRadians(b.second - a.second)
            val h = sq(sin(dLat / 2)) + cos(lat1) * cos(lat2) * sq(sin(dLon / 2))
            return 2 * 6_371_008.8 * atan2(sqrt(h), sqrt(1 - h))
        }

        private fun sq(v: Double) = v * v
    }
}
