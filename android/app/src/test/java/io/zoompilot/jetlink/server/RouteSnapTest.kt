package io.zoompilot.jetlink.server

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos

/**
 * RouteSnap against the reference RouteTracker rules: projection in a
 * window around the previous progress, progress monotonic and committed
 * only inside the 50 m gate, opposite travel rejected.
 */
class RouteSnapTest {
    private val baseLat = 31.8834
    private val baseLon = 120.281657

    /** (east, north) metres from the base point as (lat, lon). */
    private fun at(east: Double, north: Double): Pair<Double, Double> =
        (baseLat + north / 111_195.0) to
            (baseLon + east / (111_195.0 * cos(Math.toRadians(baseLat))))

    private fun eastRoute(length: Double, step: Double = 100.0): RouteSnap {
        val points = mutableListOf<Pair<Double, Double>>()
        var x = 0.0
        while (x < length) {
            points.add(at(x, 0.0))
            x += step
        }
        points.add(at(length, 0.0))
        return RouteSnap(points)
    }

    @Test
    fun haversineMeasuresMetres() {
        assertEquals(1000.0, RouteSnap.haversine(at(0.0, 0.0), at(0.0, 1000.0)), 2.0)
        assertEquals(1000.0, RouteSnap.haversine(at(0.0, 0.0), at(1000.0, 0.0)), 2.0)
    }

    @Test
    fun returnLegDoesNotCapture() {
        // East 500 m, north 20 m, west 500 m: the return leg runs 20 m
        // from the outbound leg, inside the 50 m gate.
        val points = listOf(
            at(0.0, 0.0), at(500.0, 0.0), at(500.0, 20.0), at(0.0, 20.0))
        val snap = RouteSnap(points)
        val outbound = snap.update(at(400.0, 0.0).first, at(400.0, 0.0).second)
        assertNotNull(outbound)
        assertEquals(400.0, outbound!!.traveled, 5.0)
        // A fix on the return leg must not jump progress to ~620 m or
        // flip the heading west; the window ahead ends at 500 m.
        val fix = at(400.0, 20.0)
        val pose = snap.update(fix.first, fix.second)
        assertNotNull(pose)
        assertTrue(pose!!.traveled <= 505.0)
        assertEquals(90.0, pose.heading, 15.0)
    }

    @Test
    fun progressNeverMovesBackwards() {
        val snap = eastRoute(1000.0)
        val at300 = at(300.0, 0.0)
        assertEquals(300.0, snap.update(at300.first, at300.second)!!.traveled, 5.0)
        val at260 = at(260.0, 0.0)
        assertTrue(snap.update(at260.first, at260.second)!!.traveled >= 295.0)
    }

    @Test
    fun offRouteFixDoesNotCommitProgress() {
        val snap = eastRoute(1000.0)
        val off = at(400.0, 60.0)
        assertNull(snap.update(off.first, off.second))
        val on = at(100.0, 0.0)
        assertEquals(100.0, snap.update(on.first, on.second)!!.traveled, 5.0)
    }

    @Test
    fun oppositeTravelIsRejected() {
        val snap = eastRoute(1000.0)
        val fix = at(300.0, 0.0)
        // Eastbound route, westbound GPS bearing at speed: the opposite
        // carriageway inside the 50 m gate.
        assertNull(snap.update(fix.first, fix.second, bearingDegrees = 270.0, speed = 10.0))
        // Same fix eastbound is accepted, and slow bearing noise is not
        // trusted against the route.
        assertNotNull(snap.update(fix.first, fix.second, bearingDegrees = 90.0, speed = 10.0))
        val snap2 = eastRoute(1000.0)
        assertNotNull(snap2.update(fix.first, fix.second, bearingDegrees = 270.0, speed = 1.0))
    }

    @Test
    fun advanceMovesPoseWithoutCommitting() {
        val snap = eastRoute(1000.0)
        val fix = at(300.0, 0.0)
        val advanced = snap.update(fix.first, fix.second, advance = 20.0)
        assertEquals(320.0, advanced!!.traveled, 5.0)
        // The next fix at the same spot is back at the projection.
        assertEquals(300.0, snap.update(fix.first, fix.second)!!.traveled, 5.0)
    }
}
