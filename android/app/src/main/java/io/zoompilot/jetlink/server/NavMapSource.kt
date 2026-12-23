package io.zoompilot.jetlink.server

import android.Manifest
import android.content.Context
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
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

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
 * (JetlinkServer/NavigationInput.swift). No destination, no route, or a
 * stale fix stages zeros, as before.
 */
class NavMapSource(private val context: Context, private val scope: CoroutineScope) : LocationListener {
    private var roads: JSONArray? = null
    private var fetchedAt: Location? = null
    private var fetchedMs = 0L
    private var fetching = false
    private var bearing = 0f
    private var running = false

    /** "lat,lon" from Settings; changing it drops the current route. */
    var destination: String = ""
        set(value) {
            if (field == value) return
            field = value
            route = null
            routeFetchedAt = null
            Native.navigationClear()
        }
    private var route: Route? = null
    private var routeFetchedAt: Location? = null
    private var routeFetchedMs = 0L
    private var routing = false

    private class Route(
        /** Manoeuvres as JSON for Native.navigation. */
        val maneuvers: JSONArray,
        /** Route geometry as [[lat, lon], ...] for the map overlay. */
        val geometry: JSONArray,
        /** Cumulative metres at each geometry point. */
        val cumulative: DoubleArray,
    )

    fun start() {
        if (running) return
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED) return
        val manager = context.getSystemService(LocationManager::class.java) ?: return
        try {
            manager.requestLocationUpdates(LocationManager.GPS_PROVIDER, 1000L, 5f, this)
            manager.requestLocationUpdates(LocationManager.NETWORK_PROVIDER, 5000L, 10f, this)
            running = true
        } catch (_: SecurityException) {
            // permission withdrawn between the check and the request
        } catch (_: IllegalArgumentException) {
            // a provider this phone does not have
        }
    }

    fun stop() {
        if (!running) return
        running = false
        context.getSystemService(LocationManager::class.java)?.removeUpdates(this)
        Native.navMapClear()
        Native.navigationClear()
    }

    override fun onLocationChanged(location: Location) {
        if (location.hasBearing() && location.speed > 1f) bearing = location.bearing
        roads?.let {
            Native.navMap(it.toString(), route?.geometry?.toString() ?: "[]",
                location.latitude, location.longitude, bearing.toDouble())
        }
        route?.let { Native.navigation(it.maneuvers.toString(), traveled(it, location)) }
        maybeRoute(location)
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
                        Native.navMap(fetched.toString(), route?.geometry?.toString() ?: "[]",
                            location.latitude, location.longitude, bearing.toDouble())
                    }
                } finally {
                    fetching = false
                }
            }
        }
    }

    @Deprecated("Deprecated in Java")
    override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) = Unit

    override fun onProviderEnabled(provider: String) = Unit

    override fun onProviderDisabled(provider: String) = Unit

    /** Plans or replans the route when the destination is set and stale. */
    private fun maybeRoute(location: Location) {
        val dest = destination.split(",").map { it.trim().toDoubleOrNull() }
        if (dest.size != 2 || dest.any { it == null }) {
            if (route != null) { route = null; Native.navigationClear() }
            return
        }
        val moved = routeFetchedAt?.distanceTo(location) ?: Float.MAX_VALUE
        val age = System.currentTimeMillis() - routeFetchedMs
        if (routing || (moved <= ROUTE_REFETCH_METRES && age <= ROUTE_REFETCH_MS)) return
        routing = true
        val target = dest[0]!! to dest[1]!!
        scope.launch(Dispatchers.IO) {
            try {
                fetchRoute(location, target)?.let { fetched ->
                    route = fetched
                    routeFetchedAt = location
                    routeFetchedMs = System.currentTimeMillis()
                    Native.navigation(fetched.maneuvers.toString(), traveled(fetched, location))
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
            val maneuvers = JSONArray()
            var cumulative = 0.0
            val legs = route0.optJSONArray("legs") ?: return null
            for (i in 0 until legs.length()) {
                val steps = legs.getJSONObject(i).optJSONArray("steps") ?: continue
                for (j in 0 until steps.length()) {
                    val step = steps.getJSONObject(j)
                    val maneuver = step.optJSONObject("maneuver") ?: continue
                    maneuvers.put(JSONObject()
                        .put("type", maneuver.optString("type"))
                        .put("modifier", maneuver.optString("modifier"))
                        .put("distance", cumulative))
                    cumulative += step.optDouble("distance", 0.0)
                }
            }
            val coords = route0.optJSONObject("geometry")?.optJSONArray("coordinates") ?: return null
            val geometry = JSONArray()
            val along = DoubleArray(coords.length())
            var previous: Pair<Double, Double>? = null
            for (i in 0 until coords.length()) {
                val point = coords.getJSONArray(i)
                val lat = point.getDouble(1)
                val lon = point.getDouble(0)
                geometry.put(JSONArray().put(lat).put(lon))
                if (i > 0 && previous != null) {
                    along[i] = along[i - 1] + metres(previous.first, previous.second, lat, lon)
                }
                previous = lat to lon
            }
            if (geometry.length() < 2) null else Route(maneuvers, geometry, along)
        } catch (_: Exception) {
            null
        } finally {
            connection.disconnect()
        }
    }

    /** Metres along the route geometry nearest to [location]. */
    private fun traveled(route: Route, location: Location): Double {
        val lat0 = location.latitude
        val lonScale = 111_320.0 * cos(Math.toRadians(lat0))
        fun x(lon: Double) = (lon - location.longitude) * lonScale
        fun y(lat: Double) = (lat - lat0) * 111_320.0
        var best = Double.MAX_VALUE
        var bestAlong = 0.0
        for (i in 1 until route.geometry.length()) {
            val a = route.geometry.getJSONArray(i - 1)
            val b = route.geometry.getJSONArray(i)
            val ax = x(a.getDouble(1)); val ay = y(a.getDouble(0))
            val bx = x(b.getDouble(1)); val by = y(b.getDouble(0))
            val dx = bx - ax; val dy = by - ay
            val length2 = dx * dx + dy * dy
            val t = if (length2 == 0.0) 0.0 else min(1.0, max(0.0, -(ax * dx + ay * dy) / length2))
            val px = ax + dx * t; val py = ay + dy * t
            val distance = sqrt(px * px + py * py)
            if (distance < best) {
                best = distance
                bestAlong = route.cumulative[i - 1] +
                    (route.cumulative[i] - route.cumulative[i - 1]) * t
            }
        }
        return bestAlong
    }

    private fun metres(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val dy = (lat2 - lat1) * 111_320.0
        val dx = (lon2 - lon1) * 111_320.0 * cos(Math.toRadians((lat1 + lat2) / 2))
        return sqrt(dx * dx + dy * dy)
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
        const val ROUTE_REFETCH_METRES = 200f
        const val ROUTE_REFETCH_MS = 60_000L
    }
}
