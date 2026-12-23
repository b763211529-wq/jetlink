package io.zoompilot.jetlink.server

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** GCJ-02 conversion and SDK guidance shaping. */
class AmapSdkNaviTest {
    @Test
    fun gcjRoundTrip() {
        // Wuxi, near the user: GCJ-02 shifts a few hundred metres.
        val lat = 31.8834
        val lon = 120.2817
        val gcj = AmapSdkNavi.wgsToGcj(lat, lon)
        val shift = kotlin.math.hypot(gcj.first - lat, gcj.second - lon)
        assertTrue("shift $shift", shift in 0.001..0.01)
        val back = AmapSdkNavi.gcjToWgs(gcj.first, gcj.second)
        assertEquals(lat, back.first, 1e-5)
        assertEquals(lon, back.second, 1e-5)
    }

    @Test
    fun outsideChinaUnchanged() {
        assertEquals(37.4 to -122.1, AmapSdkNavi.wgsToGcj(37.4, -122.1))
        assertEquals(37.4 to -122.1, AmapSdkNavi.gcjToWgs(37.4, -122.1))
    }

    @Test
    fun originCoordinateValidation() {
        assertTrue(AmapSdkNavi.validChinaCoordinate(31.8834, 120.2817))
        assertTrue(!AmapSdkNavi.validChinaCoordinate(0.0, 0.0))
        assertTrue(!AmapSdkNavi.validChinaCoordinate(120.2817, 31.8834))
        assertTrue(!AmapSdkNavi.validChinaCoordinate(Double.NaN, 120.2817))
    }

    @Test
    fun guideFromNaviInfo() {
        val guide = AmapSdkNavi.guideFrom(
            iconType = 3,
            curStepRetainDistance = 500,
            nextRoadName = "长江路",
            pathRetainDistance = 3200,
            nextNextIcon = 2,
            nextSegLength = 258,
            nowMs = 10_000,
        )
        assertEquals(
            "[{\"type\":\"turn\",\"modifier\":\"right\",\"distance\":500.0}," +
                "{\"type\":\"turn\",\"modifier\":\"left\",\"distance\":758.0}]",
            guide.maneuversJson(),
        )
        assertTrue(guide.fresh(11_999))
    }
}
