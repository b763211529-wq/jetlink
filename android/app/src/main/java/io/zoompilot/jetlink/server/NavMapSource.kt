package io.zoompilot.jetlink.server

import android.Manifest
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Bundle
import android.util.Xml
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import org.xmlpull.v1.XmlPullParser
import java.net.HttpURLConnection
import java.net.URL
import kotlin.math.cos

/**
 * Feeds the n16 nav_map input: phone GPS for position and heading, road
 * geometry from OpenStreetMap's map API (online, no key), rendered and
 * staged on the Swift side (JetlinkServer/NavMap.swift) at 256x256,
 * 1 m/px, heading-up.
 *
 * The map is refetched when the phone has moved [REFETCH_METRES] or
 * [REFETCH_MS] has passed, and re-rendered on every fix in between from
 * the last geometry, so heading changes show at once. No permission, no
 * fix, or no network leaves the last map to go stale on the Swift side,
 * which then stages zeros: the behaviour before this input was fed.
 *
 * With a destination set in Settings ("lat,lon") it also plans a route
 * on the public OSRM service (no key), overlays the route geometry on
 * the map, and feeds the 47-wide navigation input: the next manoeuvre
 * and its remaining distance, built on the Swift side
 * (JetlinkServer/NavigationInput.swift).
 *
 * Gating follows the reference implementation (Tore/geely mapsd.py):
 * no route means both inputs stage zeros, because the model never saw
 * a road-only map in training. The render pose snaps to the route
 * ([RouteSnap]: projection in a window around the previous progress,
 * heading from the route chord ±50 m); a pose over 50 m from GPS, or
 * travel against the route heading, is rejected and the last staged
 * inputs expire on the Swift side within their 2 s freshness gate
 * rather than being cleared by one bad fix. [feedWithoutRoute] lifts
 * the no-route gate for comparison only.
 */
class NavMapSource(private val context: Context, private val scope: CoroutineScope) : LocationListener {
    private var roads: JSONArray? = null
    private var fetchedAt: Location? = null
    private var fetchedMs = 0L
    private var fetching = false
    private var bearing = 0f
    private var running = false
    private var amapRegistered = false

    /**
     * Amap guidance frames: stage the manoeuvre at once, so the input
     * is fresh even between GPS fixes. The map itself re-renders on
     * fixes in [onLocationChanged], which also keeps Amap priority
     * over the OSRM route while guidance is fresh.
     */
    private val amapReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            val extras = intent.extras ?: return
            val map = HashMap<String, Any?>()
            for (key in extras.keySet()) map[key] = extras.get(key)
            val now = System.currentTimeMillis()
            val guide = AmapNavi.parse(map, now)
            AmapNavi.note(map, now)
            val sdk = AmapSdkNavi.guide
            if (guide != null && guide.fresh(now) && (sdk == null || guide.atMs >= sdk.atMs)) {
                guide.maneuversJson()?.let { Native.navigation(it, 0.0) }
            }
        }
    }

    /** "lat,lon" from Settings; changing it drops the current route. */
    var destination: String = ""
        set(value) {
            if (field == value) return
            field = value
            routeGeneration++
            route = null
            offRouteStreak = 0
            Native.navigationClear()
            Native.navMapClear()
        }
    /** Comparison switch: feed the road-only map with no route. */
    var feedWithoutRoute: Boolean = false
    private var route: Route? = null
    /** Bumped on destination change so an in-flight plan cannot land. */
    private var routeGeneration = 0
    private var routing = false
    private var lastRouteAttemptMs = 0L
    private var offRouteStreak = 0

    private class Route(
        /** Manoeuvres as JSON for Native.navigation. */
        val maneuvers: JSONArray,
        /** Route geometry as [[lat, lon], ...] for the map overlay. */
        val geometry: JSONArray,
        /** Progress tracker over the route geometry. */
        val snap: RouteSnap,
    )

    fun start() {
        if (running) return
        if (!amapRegistered) {
            // Exported: the broadcast comes from the Amap app.
            ContextCompat.registerReceiver(
                context, amapReceiver, IntentFilter(AmapNavi.ACTION),
                ContextCompat.RECEIVER_EXPORTED)
            amapRegistered = true
        }
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED) return
        val manager = context.getSystemService(LocationManager::class.java) ?: return
        try {
            // No minimum distance: a stationary car must keep staging
            // fresh inputs, or the 2 s freshness gate flickers to zeros.
            manager.requestLocationUpdates(LocationManager.GPS_PROVIDER, 1000L, 0f, this)
            manager.requestLocationUpdates(LocationManager.NETWORK_PROVIDER, 1000L, 0f, this)
            running = true
        } catch (_: SecurityException) {
            // permission withdrawn between the check and the request
        } catch (_: IllegalArgumentException) {
            // a provider this phone does not have
        }
    }

    fun stop() {
        if (amapRegistered) {
            context.unregisterReceiver(amapReceiver)
            amapRegistered = false
        }
        AmapNavi.clear()
        if (!running) return
        running = false
        context.getSystemService(LocationManager::class.java)?.removeUpdates(this)
        Native.navMapClear()
        Native.navigationClear()
    }

    // SDK route snap cache, rebuilt when the selected route changes.
    private var sdkSnap: RouteSnap? = null
    private var sdkSnapVersion = -1
    private var sdkGeometry: JSONArray? = null

    override fun onLocationChanged(location: Location) {
        if (location.hasBearing() && location.speed > 1f) bearing = location.bearing
        val now = System.currentTimeMillis()
        // Broadcast (car-edition Amap app) and built-in SDK navigation
        // produce the same guide shape; whichever spoke last wins.
        val broadcast = AmapNavi.guide?.takeIf { it.fresh(now) }
        val sdk = AmapSdkNavi.guide?.takeIf { it.fresh(now) }
        val guide = listOfNotNull(broadcast, sdk).maxByOrNull { it.atMs }
        if (guide != null) {
            // Amap is navigating: its manoeuvre wins over the OSRM
            // route. The broadcast has no route geometry (roads at
            // the GPS pose, no overlay); the SDK route overlays and
            // snaps the pose like the OSRM route does.
            if (guide === sdk && AmapSdkNavi.routePoints.size >= 2) {
                if (sdkSnapVersion != AmapSdkNavi.routeVersion) {
                    sdkSnapVersion = AmapSdkNavi.routeVersion
                    sdkSnap = RouteSnap(AmapSdkNavi.routePoints)
                    sdkGeometry = JSONArray().also { geometry ->
                        AmapSdkNavi.routePoints.forEach { (lat, lon) ->
                            geometry.put(JSONArray().put(lat).put(lon))
                        }
                    }
                }
                val pose = sdkSnap?.let { snap ->
                    val ageSeconds = ((now - location.time) / 1000.0).coerceIn(0.0, 2.0)
                    val speed = if (location.hasSpeed()) location.speed.toDouble() else 0.0
                    snap.update(
                        location.latitude, location.longitude,
                        advance = speed * ageSeconds,
                        bearingDegrees = if (location.hasBearing()) location.bearing.toDouble() else null,
                        speed = speed)
                }
                if (pose != null) {
                    roads?.let {
                        Native.navMap(it.toString(), sdkGeometry.toString(),
                            pose.latitude, pose.longitude, pose.heading)
                    }
                } else {
                    // Off the SDK route (replan pending): roads at the
                    // GPS pose rather than expiring the map.
                    roads?.let {
                        Native.navMap(it.toString(), sdkGeometry.toString(),
                            location.latitude, location.longitude, bearing.toDouble())
                    }
                }
            } else {
                roads?.let {
                    Native.navMap(it.toString(), "[]",
                        location.latitude, location.longitude, bearing.toDouble())
                }
            }
            guide.maneuversJson()?.let { Native.navigation(it, 0.0) }
            maybeFetchRoads(location)
            return
        }
        val currentRoute = route
        if (currentRoute != null) {
            val pose = pose(currentRoute, location)
            if (pose == null) {
                // Off route, or against it: stage nothing and let the
                // 2 s freshness gate expire the last inputs, so one bad
                // fix at the 50 m boundary does not flicker them.
                offRouteStreak++
            } else {
                offRouteStreak = 0
                roads?.let {
                    Native.navMap(it.toString(), currentRoute.geometry.toString(),
                        pose.latitude, pose.longitude, pose.heading)
                }
                Native.navigation(currentRoute.maneuvers.toString(), pose.traveled)
            }
        } else if (feedWithoutRoute) {
            roads?.let {
                Native.navMap(it.toString(), "[]",
                    location.latitude, location.longitude, bearing.toDouble())
            }
            Native.navigationClear()
        } else {
            Native.navMapClear()
            Native.navigationClear()
        }
        maybeRoute(location)
        maybeFetchRoads(location)
    }

    private fun maybeFetchRoads(location: Location) {
        val moved = fetchedAt?.distanceTo(location) ?: Float.MAX_VALUE
        val age = System.currentTimeMillis() - fetchedMs
        if (!fetching && (moved > REFETCH_METRES || age > REFETCH_MS)) {
            fetching = true
            scope.launch(Dispatchers.IO) {
                try {
                    fetchRoads(location)?.let { fetched ->
                        roads = fetched
                        fetchedAt = location
                        fetchedMs = System.currentTimeMillis()
                        val guide = AmapNavi.guide
                        val currentRoute = route
                        if (guide != null && guide.fresh(System.currentTimeMillis())) {
                            Native.navMap(fetched.toString(), "[]",
                                location.latitude, location.longitude, bearing.toDouble())
                        } else if (currentRoute != null) {
                            pose(currentRoute, location)?.let { snapped ->
                                Native.navMap(fetched.toString(), currentRoute.geometry.toString(),
                                    snapped.latitude, snapped.longitude, snapped.heading)
                            }
                        } else if (feedWithoutRoute) {
                            Native.navMap(fetched.toString(), "[]",
                                location.latitude, location.longitude, bearing.toDouble())
                        }
                    }
                } finally {
                    fetching = false
                }
            }
        }
    }

    /**
     * The route pose for a fix, advanced by speed times fix age as the
     * reference renders, with GPS bearing for the against-route check.
     */
    private fun pose(route: Route, location: Location): RouteSnap.Pose? {
        val ageSeconds = ((System.currentTimeMillis() - location.time) / 1000.0).coerceIn(0.0, 2.0)
        val speed = if (location.hasSpeed()) location.speed.toDouble() else 0.0
        return route.snap.update(
            location.latitude, location.longitude,
            advance = speed * ageSeconds,
            bearingDegrees = if (location.hasBearing()) location.bearing.toDouble() else null,
            speed = speed)
    }

    @Deprecated("Deprecated in Java")
    override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) = Unit

    override fun onProviderEnabled(provider: String) = Unit

    override fun onProviderDisabled(provider: String) = Unit

    /**
     * Plans the route when there is none, and replans only after the
     * car has stayed off it: a planned route stays valid for the whole
     * trip, and replanning on a timer or every few hundred metres only
     * risks the route (and its manoeuvres) flipping under the model.
     * Attempts are throttled so a failing service is not hammered per fix.
     */
    private fun maybeRoute(location: Location) {
        val dest = destination.split(",").map { it.trim().toDoubleOrNull() }
        if (dest.size != 2 || dest.any { it == null }) {
            if (route != null) {
                route = null
                Native.navigationClear()
                Native.navMapClear()
            }
            return
        }
        if (routing) return
        if (route != null && offRouteStreak < REPLAN_OFF_ROUTE_FIXES) return
        val now = System.currentTimeMillis()
        if (now - lastRouteAttemptMs < ROUTE_ATTEMPT_MS) return
        lastRouteAttemptMs = now
        routing = true
        val generation = routeGeneration
        val target = dest[0]!! to dest[1]!!
        scope.launch(Dispatchers.IO) {
            try {
                fetchRoute(location, target)?.let { fetched ->
                    // The destination may have changed while planning.
                    if (generation == routeGeneration) {
                        route = fetched
                        offRouteStreak = 0
                        pose(fetched, location)?.let {
                            Native.navigation(fetched.maneuvers.toString(), it.traveled)
                        }
                    }
                }
            } finally {
                routing = false
            }
        }
    }

    /**
     * OSRM driving route with steps. Each step's manoeuvre sits at the
     * cumulative distance of the steps before it; geometry is the route
     * polyline in GeoJSON order, flipped to [lat, lon].
     */
    private fun fetchRoute(from: Location, dest: Pair<Double, Double>): Route? {
        val url = "https://router.project-osrm.org/route/v1/driving/" +
            "${from.longitude},${from.latitude};${dest.second},${dest.first}" +
            "?steps=true&overview=full&geometries=geojson"
        val connection = URL(url).openConnection() as HttpURLConnection
        connection.connectTimeout = 10_000
        connection.readTimeout = 15_000
        connection.setRequestProperty("User-Agent", "Jetlink navigation (openpilot model input)")
        return try {
            if (connection.responseCode != 200) return null
            val body = connection.inputStream.bufferedReader().readText()
            val route0 = JSONObject(body).optJSONArray("routes")?.optJSONObject(0) ?: return null
            val steps = mutableListOf<Triple<String, String, Double>>()
            var stepCumulative = 0.0
            val legs = route0.optJSONArray("legs") ?: return null
            for (i in 0 until legs.length()) {
                val legSteps = legs.getJSONObject(i).optJSONArray("steps") ?: continue
                for (j in 0 until legSteps.length()) {
                    val step = legSteps.getJSONObject(j)
                    val maneuver = step.optJSONObject("maneuver") ?: continue
                    steps.add(Triple(
                        maneuver.optString("type"),
                        maneuver.optString("modifier"),
                        stepCumulative))
                    stepCumulative += step.optDouble("distance", 0.0)
                }
            }
            val coords = route0.optJSONObject("geometry")?.optJSONArray("coordinates") ?: return null
            val geometry = JSONArray()
            val points = mutableListOf<Pair<Double, Double>>()
            for (i in 0 until coords.length()) {
                val point = coords.getJSONArray(i)
                val lat = point.getDouble(1)
                val lon = point.getDouble(0)
                geometry.put(JSONArray().put(lat).put(lon))
                points.add(lat to lon)
            }
            if (points.size < 2) return null
            val snap = RouteSnap(points)
            // Manoeuvre distances are OSRM step distances; traveled is
            // measured along the geometry. Scale the former onto the
            // latter so the two share one ruler (the totals differ by
            // geometry rounding and simplification).
            val geometryTotal = snap.cumulative.last()
            val scale = if (stepCumulative > 0 && geometryTotal > 0) {
                (geometryTotal / stepCumulative).coerceIn(0.9, 1.1)
            } else {
                1.0
            }
            val maneuvers = JSONArray()
            for ((type, modifier, distance) in steps) {
                maneuvers.put(JSONObject()
                    .put("type", type)
                    .put("modifier", modifier)
                    .put("distance", distance * scale))
            }
            Route(maneuvers, geometry, snap)
        } catch (_: Exception) {
            null
        } finally {
            connection.disconnect()
        }
    }

    /** Highway ways around [location] as [[[lat, lon], ...], ...]. */
    private fun fetchRoads(location: Location): JSONArray? {
        val dLat = RADIUS_METRES / 111_320.0
        val dLon = RADIUS_METRES / (111_320.0 * cos(Math.toRadians(location.latitude)))
        val bbox = "${location.longitude - dLon},${location.latitude - dLat}," +
            "${location.longitude + dLon},${location.latitude + dLat}"
        val connection = URL("https://api.openstreetmap.org/api/0.6/map?bbox=$bbox")
            .openConnection() as HttpURLConnection
        connection.connectTimeout = 10_000
        connection.readTimeout = 15_000
        connection.setRequestProperty("User-Agent", "Jetlink nav_map (openpilot model input)")
        return try {
            if (connection.responseCode != 200) return null
            connection.inputStream.use { parseRoads(it) }
        } catch (_: Exception) {
            null
        } finally {
            connection.disconnect()
        }
    }

    private fun parseRoads(input: java.io.InputStream): JSONArray {
        val nodes = HashMap<String, Pair<Double, Double>>()
        val roads = JSONArray()
        val parser = Xml.newPullParser()
        parser.setInput(input, null)
        var way: MutableList<String>? = null
        var highway = false
        var event = parser.eventType
        while (event != XmlPullParser.END_DOCUMENT) {
            when (event) {
                XmlPullParser.START_TAG -> when (parser.name) {
                    "node" -> nodes[parser.getAttributeValue(null, "id")] =
                        parser.getAttributeValue(null, "lat").toDouble() to
                        parser.getAttributeValue(null, "lon").toDouble()
                    "way" -> {
                        way = mutableListOf()
                        highway = false
                    }
                    "nd" -> way?.add(parser.getAttributeValue(null, "ref"))
                    "tag" -> if (parser.getAttributeValue(null, "k") == "highway") highway = true
                }
                XmlPullParser.END_TAG -> if (parser.name == "way") {
                    if (highway) {
                        val line = JSONArray()
                        way?.forEach { ref ->
                            nodes[ref]?.let { (lat, lon) -> line.put(JSONArray().put(lat).put(lon)) }
                        }
                        if (line.length() > 1) roads.put(line)
                    }
                    way = null
                }
            }
            event = parser.next()
        }
        return roads
    }

    private companion object {
        /** Covers the 256 m map plus refetch slack. */
        const val RADIUS_METRES = 350.0
        const val REFETCH_METRES = 80f
        const val REFETCH_MS = 60_000L
        /** Consecutive off-route fixes before replanning from here. */
        const val REPLAN_OFF_ROUTE_FIXES = 3
        /** Minimum spacing between route planning attempts. */
        const val ROUTE_ATTEMPT_MS = 15_000L
    }
}
