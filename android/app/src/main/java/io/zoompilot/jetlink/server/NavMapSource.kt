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
 */
class NavMapSource(private val context: Context, private val scope: CoroutineScope) : LocationListener {
    private var roads: JSONArray? = null
    private var fetchedAt: Location? = null
    private var fetchedMs = 0L
    private var fetching = false
    private var bearing = 0f
    private var running = false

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
    }

    override fun onLocationChanged(location: Location) {
        if (location.hasBearing() && location.speed > 1f) bearing = location.bearing
        roads?.let { Native.navMap(it.toString(), location.latitude, location.longitude, bearing.toDouble()) }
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
                        Native.navMap(fetched.toString(), location.latitude, location.longitude, bearing.toDouble())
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
    }
}
