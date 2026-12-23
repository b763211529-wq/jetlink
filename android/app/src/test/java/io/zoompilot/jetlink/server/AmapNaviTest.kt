package io.zoompilot.jetlink.server

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Amap broadcast parsing and the IconType mapping. The (type,
 * modifier) pairs must land on Valhalla commands NavigationInput.swift
 * accepts (numbered above 6), except arrive/notification, which it
 * filters to zeros like the reference.
 */
class AmapNaviTest {
    @Test
    fun iconMapping() {
        assertEquals("turn" to "left", AmapNavi.maneuver(2))
        assertEquals("turn" to "right", AmapNavi.maneuver(3))
        assertEquals("turn" to "slight left", AmapNavi.maneuver(4))
        assertEquals("turn" to "slight right", AmapNavi.maneuver(5))
        assertEquals("turn" to "sharp left", AmapNavi.maneuver(6))
        assertEquals("turn" to "sharp right", AmapNavi.maneuver(7))
        assertEquals("turn" to "uturn", AmapNavi.maneuver(8))
        assertEquals("turn" to "straight", AmapNavi.maneuver(9))
        assertEquals("roundabout" to "straight", AmapNavi.maneuver(11))
        assertEquals("exit roundabout" to "straight", AmapNavi.maneuver(12))
        assertEquals("roundabout" to "straight", AmapNavi.maneuver(21))
        assertEquals("arrive" to "straight", AmapNavi.maneuver(15))
        assertEquals("notification" to "straight", AmapNavi.maneuver(14))
        assertNull(AmapNavi.maneuver(0))
        assertNull(AmapNavi.maneuver(1))
        assertNull(AmapNavi.maneuver(99))
    }

    @Test
    fun parsesGuidanceFrame() {
        val guide = AmapNavi.parse(
            mapOf(
                "KEY_TYPE" to 10001,
                "NEW_ICON" to 3,
                "ICON" to 9,
                "SEG_REMAIN_DIS" to 500,
                "NEXT_ROAD_NAME" to "长江路",
                "ROUTE_REMAIN_DIS" to 3200,
            ), nowMs = 10_000)
        assertEquals(3, guide!!.icon)
        assertEquals(500.0, guide.segRemainDis, 0.0)
        assertEquals("长江路", guide.nextRoadName)
        assertTrue(guide.fresh(11_999))
        assertFalse(guide.fresh(12_001))
        assertEquals(
            "[{\"type\":\"turn\",\"modifier\":\"right\",\"distance\":500.0}]",
            guide.maneuversJson())
    }

    @Test
    fun autoFieldsAndStringNumbers() {
        val guide = AmapNavi.parse(
            mapOf(
                "KEY_TYPE" to 10001,
                "ICON" to 2,
                "SEG_REMAIN_DIS_AUTO" to "250",
                "ROUTE_REMAIN_DIS_AUTO" to 900,
            ), nowMs = 0)
        assertEquals(2, guide!!.icon)
        assertEquals(250.0, guide.segRemainDis, 0.0)
    }

    @Test
    fun cruiseAndOtherFramesDoNotGuide() {
        AmapNavi.clear()
        val cruise = AmapNavi.parse(
            mapOf("KEY_TYPE" to 10001, "ICON" to 0, "SEG_REMAIN_DIS" to 100), nowMs = 0)
        assertFalse(cruise!!.fresh(0))
        assertNull(AmapNavi.guide)
        assertNull(AmapNavi.parse(mapOf("KEY_TYPE" to 13011), nowMs = 0))
        assertNull(AmapNavi.parse(emptyMap(), nowMs = 0))
    }

    @Test
    fun tmcFrameDoesNotOverwriteDebug() {
        // Phone Amap interleaves 13011 TMC frames (~6s) with 10001
        // guidance; the Settings line must keep showing the guide.
        AmapNavi.clear()
        val guideExtras = mapOf<String, Any?>(
            "KEY_TYPE" to 10001, "NEW_ICON" to 55, "SEG_REMAIN_DIS" to 1900,
            "NEXT_ROAD_NAME" to "长江路")
        AmapNavi.parse(guideExtras, nowMs = 0)
        AmapNavi.note(guideExtras, nowMs = 0)
        AmapNavi.note(mapOf("KEY_TYPE" to 13011, "EXTRA_TMC_SEGMENT" to "{}"), nowMs = 1)
        val debug = AmapNavi.debug.value
        assertTrue(debug.contains("10001") && debug.contains("13011"))
        assertTrue(debug.contains("icon=55"))
        assertTrue(debug.contains("未知icon"))
        assertTrue(debug.contains("NEXT_ROAD_NAME=长江路"))
    }

    @Test
    fun navigationEndClearsGuide() {
        AmapNavi.parse(
            mapOf("KEY_TYPE" to 10001, "ICON" to 3, "SEG_REMAIN_DIS" to 100), nowMs = 0)
        assertTrue(AmapNavi.guide != null)
        AmapNavi.parse(mapOf("KEY_TYPE" to 10019, "EXTRA_STATE" to 9), nowMs = 1)
        assertNull(AmapNavi.guide)
    }
}
