package io.zoompilot.jetlink.server

import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/**
 * Amap (Gaode) navigation guidance from its standard broadcast,
 * `AUTONAVI_STANDARD_BROADCAST_SEND` — the same broadcast the
 * carrotpilot companion app (AmapNavi) listens to. While the user
 * navigates in Amap on this phone, the `KEY_TYPE=10001` frame carries
 * the next manoeuvre: `NEW_ICON`/`ICON` (turn icon id, Amap IconType),
 * `SEG_REMAIN_DIS`/`SEG_REMAIN_DIS_AUTO` (metres to it),
 * `NEXT_ROAD_NAME`, `ROUTE_REMAIN_DIS`. `KEY_TYPE=10019` carries
 * `EXTRA_STATE` (9 = navigation ended, 25 = cruise ended).
 *
 * The broadcast has no route geometry, so there is nothing to overlay
 * on nav_map from Amap; the map renders roads at the GPS pose while
 * guidance is fresh, and the 47-wide navigation input gets the one
 * manoeuvre Amap is guiding to. Fresh guidance (< [FRESH_MS]) takes
 * priority over the OSRM destination route in [NavMapSource]; with no
 * broadcast the OSRM route (or zeros) stands, as before.
 */
object AmapNavi {
    const val ACTION = "AUTONAVI_STANDARD_BROADCAST_SEND"
    const val FRESH_MS = 2_000L
    private const val TAG = "JetlinkAmap"

    /** One guidance frame, parsed. [icon] 0 means cruise, no guidance. */
    data class Guide(
        val icon: Int,
        val segRemainDis: Double,
        val nextRoadName: String,
        val routeRemainDis: Double,
        val atMs: Long,
        val nextNextIcon: Int = 0,
        val nextSegRemainDis: Double = -1.0,
    ) {
        fun fresh(nowMs: Long): Boolean = icon != 0 && nowMs - atMs in 0..FRESH_MS

        /**
         * The manoeuvres as JSON for Native.navigation, traveled = 0:
         * the current one, then the next-next (`NEXT_NEXT_TURN_ICON`,
         * at seg + next-seg metres). The Swift side walks the list
         * like the reference and takes the first eligible command,
         * so a depart/notification/unknown current icon falls
         * through to the next-next turn instead of staging zeros.
         * Hand-built: type/modifier are our own constants, and this
         * keeps the parser unit-testable without org.json.
         */
        fun maneuversJson(): String? {
            val items = mutableListOf<String>()
            maneuver(icon)?.let { (type, modifier) ->
                items += "{\"type\":\"$type\",\"modifier\":\"$modifier\"," +
                    "\"distance\":$segRemainDis}"
            }
            if (nextNextIcon != 0 && segRemainDis >= 0 && nextSegRemainDis >= 0) {
                maneuver(nextNextIcon)?.let { (type, modifier) ->
                    items += "{\"type\":\"$type\",\"modifier\":\"$modifier\"," +
                        "\"distance\":${segRemainDis + nextSegRemainDis}}"
                }
            }
            return if (items.isEmpty()) null else items.joinToString(",", "[", "]")
        }
    }

    @Volatile
    var guide: Guide? = null
        private set

    private val _debug = MutableStateFlow("未收到")
    /** Last broadcast, for the Settings screen: what Amap actually sent. */
    val debug: StateFlow<String> = _debug

    private var lastLogMs = 0L
    private val seenTypes = sortedSetOf<Int>()
    private var lastGuideExtras = ""

    /**
     * Amap IconType to the (type, modifier) pair NavigationInput.swift
     * maps to Valhalla commands: 2 left, 3 right, 4 slight left,
     * 5 slight right, 6 sharp left, 7 sharp right, 8 left U-turn,
     * 9 straight, 11 enter roundabout, 12 exit roundabout,
     * 15 arrived destination, 21-24 roundabout left/right/straight/
     * U-turn. Waypoint/service-area/tollgate/tunnel (10/13/14/16) are
     * notifications the reference skips; arrive maps to a command the
     * Swift side filters out (numbered <= 6), so it stages zeros.
     * 55 is the phone app's depart/start-segment icon (seen live
     * 2026-12-23 at CUR_SEG_NUM=0 on an unnamed road, 19 m to the
     * next road, next-next a left turn; absent from the public
     * IconType table and from AmapNavi's convert_tbt_type, which
     * returns -1 for it). Like the reference's depart it is not
     * fed itself; the next-next manoeuvre takes its place.
     */
    fun maneuver(icon: Int): Pair<String, String>? = when (icon) {
        2 -> "turn" to "left"
        3 -> "turn" to "right"
        4 -> "turn" to "slight left"
        5 -> "turn" to "slight right"
        6 -> "turn" to "sharp left"
        7 -> "turn" to "sharp right"
        8 -> "turn" to "uturn"
        9 -> "turn" to "straight"
        11, 21, 22, 23, 24 -> "roundabout" to "straight"
        12 -> "exit roundabout" to "straight"
        15 -> "arrive" to "straight"
        55 -> "depart" to "straight"
        10, 13, 14, 16 -> "notification" to "straight"
        else -> null
    }

    private fun number(extras: Map<String, Any?>, vararg keys: String): Double? {
        for (key in keys) {
            when (val value = extras[key]) {
                is Number -> return value.toDouble()
                is String -> value.toDoubleOrNull()?.let { return it }
            }
        }
        return null
    }

    /**
     * Parses one broadcast's extras. Returns the guide for a 10001
     * guidance frame, null for anything else. Pure, for tests: the
     * receiver hands it the intent's extras as a map.
     */
    fun parse(extras: Map<String, Any?>, nowMs: Long): Guide? {
        val keyType = number(extras, "KEY_TYPE", "EXTRA_TYPE")?.toInt()
        if (keyType == 10019) {
            val state = number(extras, "EXTRA_STATE")?.toInt()
            if (state == 9 || state == 25) guide = null
            return null
        }
        if (keyType != 10001) return null
        val icon = number(extras, "NEW_ICON", "ICON")?.toInt() ?: 0
        val parsed = Guide(
            icon = icon,
            segRemainDis = number(extras, "SEG_REMAIN_DIS", "SEG_REMAIN_DIS_AUTO") ?: -1.0,
            nextRoadName = extras["NEXT_ROAD_NAME"] as? String ?: "",
            routeRemainDis = number(extras, "ROUTE_REMAIN_DIS", "ROUTE_REMAIN_DIS_AUTO") ?: -1.0,
            atMs = nowMs,
            nextNextIcon = number(extras, "NEXT_NEXT_TURN_ICON")?.toInt() ?: 0,
            nextSegRemainDis = number(extras, "NEXT_SEG_REMAIN_DIS") ?: -1.0,
        )
        if (icon != 0) guide = parsed
        return parsed
    }

    /**
     * Records a broadcast for logcat and Settings, throttled to 1/s.
     * Other frame types (13011 TMC traffic every ~6s, 13012 lanes,
     * 60073 lights) must not overwrite the guidance display: the
     * debug line reports the last 10001 guide plus every KEY_TYPE
     * seen, and dumps the last 10001 extras in full so an unknown
     * icon (e.g. 55 on the phone app) can be identified from a
     * screenshot.
     */
    fun note(extras: Map<String, Any?>, nowMs: Long) {
        val keyType = number(extras, "KEY_TYPE", "EXTRA_TYPE")?.toInt()
        keyType?.let { seenTypes += it }
        val summary = extras.entries
            .sortedBy { it.key }
            .joinToString(" ") { (key, value) -> "$key=${value.toString().take(40)}" }
        if (keyType == 10001) lastGuideExtras = summary
        val g = guide
        _debug.value = buildString {
            append("收到类型 $seenTypes\n")
            if (g == null) {
                append("无引导（未收到10001导航帧）")
            } else {
                append("icon=${g.icon} 距离=${g.segRemainDis.toInt()}m 下一道路=${g.nextRoadName}")
                val feedable = setOf("turn", "roundabout", "exit roundabout")
                when {
                    maneuver(g.icon)?.first in feedable -> Unit
                    maneuver(g.nextNextIcon)?.first in feedable ->
                        append("（当前不喂，用下一个 icon=${g.nextNextIcon} " +
                            "${(g.segRemainDis + g.nextSegRemainDis).toInt()}m）")
                    maneuver(g.icon) == null -> append("（未知icon，未喂入）")
                    else -> append("（当前不喂，无下一个）")
                }
            }
            if (lastGuideExtras.isNotEmpty()) append("\n10001字段: $lastGuideExtras")
        }
        if (nowMs - lastLogMs >= 1_000L) {
            lastLogMs = nowMs
            Log.i(TAG, summary.take(1000))
        }
    }

    fun clear() {
        guide = null
    }
}
