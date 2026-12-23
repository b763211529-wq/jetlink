package io.zoompilot.jetlink.server

import android.content.Context
import android.location.LocationManager
import android.os.Handler
import android.os.Looper
import android.util.Log
import com.amap.api.location.AMapLocation
import com.amap.api.location.AMapLocationClient
import com.amap.api.location.AMapLocationClientOption
import com.amap.api.location.AMapLocationListener
import com.amap.api.maps.MapsInitializer
import com.amap.api.maps.model.LatLng
import com.amap.api.navi.AMapNavi
import com.amap.api.navi.AMapNaviListener
import com.amap.api.navi.NaviSetting
import com.amap.api.navi.enums.NaviType
import com.amap.api.navi.enums.PathPlanningStrategy
import com.amap.api.navi.model.AMapCalcRouteResult
import com.amap.api.navi.model.AMapLaneInfo
import com.amap.api.navi.model.AMapModelCross
import com.amap.api.navi.model.AMapNaviCameraInfo
import com.amap.api.navi.model.AMapNaviCross
import com.amap.api.navi.model.AMapNaviLocation
import com.amap.api.navi.model.AMapNaviRouteNotifyData
import com.amap.api.navi.model.AMapNaviTrafficFacilityInfo
import com.amap.api.navi.model.AMapServiceAreaInfo
import com.amap.api.navi.model.AimLessModeCongestionInfo
import com.amap.api.navi.model.AimLessModeStat
import com.amap.api.navi.model.NaviInfo
import com.amap.api.navi.model.NaviPoi
import com.amap.api.services.core.PoiItem
import com.amap.api.services.core.ServiceSettings
import com.amap.api.services.poisearch.PoiResult
import com.amap.api.services.poisearch.PoiSearch
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Built-in Amap navigation (map+navi+location+search SDK, key in the
 * manifest): POI search, drive-route planning, background GPS
 * navigation. Guidance callbacks become the same [AmapNavi.Guide]
 * the broadcast path produces, so both feed the 47-wide navigation
 * input through one mapping; [NavMapSource] takes whichever guide
 * is newer. Unlike the broadcast, the SDK also has the route
 * geometry, which overlays nav_map (converted GCJ-02 to WGS-84).
 *
 * Nothing here runs until the user opens the 高德导航 screen:
 * privacy consent is recorded then, per the SDK's compliance flow.
 */
object AmapSdkNavi {
    private const val TAG = "JetlinkAmapSdk"

    data class Poi(val name: String, val address: String, val lat: Double, val lon: Double, val id: String)
    data class RouteOption(val id: Int, val lengthM: Int, val timeS: Int, val label: String)

    sealed interface State {
        data object Idle : State
        data object Searching : State
        data class Results(val pois: List<Poi>) : State
        data object Planning : State
        data class Routes(val dest: Poi, val options: List<RouteOption>) : State
        data class Navigating(val dest: Poi) : State
        data class Failed(val message: String) : State
    }

    private val _state = MutableStateFlow<State>(State.Idle)
    val state: StateFlow<State> = _state

    private val _status = MutableStateFlow("")
    /** Live guidance line for the navigation screen. */
    val status: StateFlow<String> = _status

    private val _voiceEnabled = MutableStateFlow(true)
    /** Inner-voice guidance, on by default; toggle on the navi screen. */
    val voiceEnabled: StateFlow<Boolean> = _voiceEnabled

    /** Applies to background navigation and the AMapNaviView alike:
     *  both speak through the same AMapNavi inner voice. */
    fun setVoiceEnabled(enabled: Boolean) {
        _voiceEnabled.value = enabled
        try {
            navi?.setUseInnerVoice(enabled)
            if (enabled) navi?.startSpeak() else navi?.stopSpeak()
        } catch (e: Throwable) {
            Log.e(TAG, "setVoiceEnabled", e)
        }
    }

    /** Latest SDK guidance, same shape as the broadcast guide. */
    @Volatile
    var guide: AmapNavi.Guide? = null
        private set

    /** Selected route geometry in WGS-84, for the nav_map overlay. */
    @Volatile
    var routePoints: List<Pair<Double, Double>> = emptyList()
        private set

    /** Bumped whenever [routePoints] changes, so NavMapSource re-snaps. */
    @Volatile
    var routeVersion: Int = 0
        private set

    private var navi: AMapNavi? = null
    // Strong reference for the in-flight search: a local PoiSearch can
    // be GC'd before its async callback, leaving 搜索中 forever.
    private var activeSearch: PoiSearch? = null
    private var activeLocationClient: AMapLocationClient? = null
    private var searchGeneration = 0
    private var planGeneration = 0
    private val mainHandler = Handler(Looper.getMainLooper())
    private var dest: Poi? = null

    /** Privacy consent for each SDK, before any of its calls. */
    private fun ensurePrivacy(context: Context) {
        // The user reaching the 高德导航 screen is the agreement point;
        // the screen says so. Each SDK records consent separately.
        MapsInitializer.updatePrivacyShow(context, true, true)
        MapsInitializer.updatePrivacyAgree(context, true)
        ServiceSettings.updatePrivacyShow(context, true, true)
        ServiceSettings.updatePrivacyAgree(context, true)
        AMapLocationClient.updatePrivacyShow(context, true, true)
        AMapLocationClient.updatePrivacyAgree(context, true)
        // The navi SDK has its own consent, required before
        // AMapNavi.getInstance; without it navi silently does nothing.
        NaviSetting.updatePrivacyShow(context, true, true)
        NaviSetting.updatePrivacyAgree(context, true)
    }

    private fun ensureInit(context: Context): AMapNavi {
        ensurePrivacy(context)
        return navi ?: AMapNavi.getInstance(context.applicationContext).also {
            it.addAMapNaviListener(listener)
            it.setUseInnerVoice(_voiceEnabled.value)
            navi = it
        }
    }

    /** SDK failures show on screen instead of taking the app down. */
    private fun fail(what: String, e: Throwable) {
        Log.e(TAG, what, e)
        _state.value = State.Failed("$what：${e.javaClass.simpleName} ${e.message ?: ""}".trim())
    }

    fun search(context: Context, keyword: String) {
        if (keyword.isBlank()) return
        // Search needs only the search SDK; creating AMapNavi here
        // loaded the navi native libraries on the search tap, and a
        // failure there crashed before any search happened.
        try {
            searchInner(context, keyword)
        } catch (e: Throwable) {
            fail("搜索失败", e)
        }
    }

    private fun searchInner(context: Context, keyword: String) {
        ensurePrivacy(context)
        _state.value = State.Searching
        val query = PoiSearch.Query(keyword, "", "")
        query.pageSize = 20
        query.pageNum = 1
        query.cityLimit = false
        // Sort by distance from here when a fix is known (GCJ-02).
        lastFix(context)?.let { (lat, lon) ->
            val gcj = wgsToGcj(lat, lon)
            query.setLocation(com.amap.api.services.core.LatLonPoint(gcj.first, gcj.second))
            query.setDistanceSort(true)
        }
        val generation = ++searchGeneration
        val search = PoiSearch(context.applicationContext, query)
        activeSearch = search
        // No callback at all (network/auth) must not spin forever.
        mainHandler.postDelayed({
            if (generation == searchGeneration && _state.value is State.Searching) {
                Log.e(TAG, "poi search timeout, no callback")
                _state.value = State.Failed("搜索超时无回调（网络或Key鉴权？）")
            }
        }, 15_000)
        search.setOnPoiSearchListener(object : PoiSearch.OnPoiSearchListener {
            override fun onPoiSearched(result: PoiResult?, code: Int) = try {
                onPoiSearchedInner(result, code)
            } catch (e: Throwable) {
                fail("搜索失败", e)
            }

            private fun onPoiSearchedInner(result: PoiResult?, code: Int) {
                Log.i(TAG, "poi search callback code=$code")
                if (code != 1000) {
                    val hint = when (code) {
                        1008 -> "Key鉴权失败（包名/SHA1）"
                        1009 -> "Key过期或配额"
                        1012 -> "无权限/配额超限"
                        1802, 1803, 1804, 1806 -> "网络不通"
                        else -> ""
                    }
                    _state.value = State.Failed("搜索失败（$code $hint）".trim())
                    return
                }
                val pois = (result?.pois ?: emptyList()).mapNotNull { item: PoiItem ->
                    val point = item.latLonPoint ?: return@mapNotNull null
                    Poi(
                        name = item.title ?: "",
                        address = listOfNotNull(item.cityName, item.adName, item.snippet)
                            .filter { it.isNotBlank() }.joinToString(" "),
                        lat = point.latitude,
                        lon = point.longitude,
                        id = item.poiId ?: "",
                    )
                }
                _state.value = if (pois.isEmpty()) State.Failed("没搜到") else State.Results(pois)
            }

            override fun onPoiItemSearched(item: PoiItem?, code: Int) = Unit
        })
        search.searchPOIAsyn()
    }

    fun plan(context: Context, poi: Poi) = try {
        planInner(context, poi)
    } catch (e: Throwable) {
        fail("路线规划失败", e)
    }

    private fun planInner(context: Context, poi: Poi) {
        val amapNavi = ensureInit(context)
        dest = poi
        _state.value = State.Planning
        val generation = ++planGeneration
        if (!validChinaCoordinate(poi.lat, poi.lon)) {
            _state.value = State.Failed("目的地坐标无效（${poi.lat}, ${poi.lon}）")
            return
        }

        // Error 3 is "invalid origin". The old code passed a null
        // start whenever Android had no cached fix and expected the
        // navi SDK to locate itself; on the user's phone that path
        // produced exactly error 3. Resolve a real GCJ-02 origin
        // first and never hand the SDK an empty/invalid start.
        val cached = lastFix(context)?.let { (lat, lon) -> wgsToGcj(lat, lon) }
        if (cached != null && validChinaCoordinate(cached.first, cached.second)) {
            calculateRoute(amapNavi, poi, cached, generation)
            return
        }
        locateOrigin(context) { origin, error ->
            if (generation != planGeneration || _state.value !is State.Planning) return@locateOrigin
            if (origin == null) {
                _state.value = State.Failed("定位不到起点：$error")
            } else {
                try {
                    calculateRoute(amapNavi, poi, origin, generation)
                } catch (e: Throwable) {
                    fail("路线规划失败", e)
                }
            }
        }
    }

    private fun calculateRoute(
        amapNavi: AMapNavi,
        poi: Poi,
        originGcj: Pair<Double, Double>,
        generation: Int,
    ) {
        val start = NaviPoi("当前位置", LatLng(originGcj.first, originGcj.second), "")
        val end = NaviPoi(poi.name, LatLng(poi.lat, poi.lon), poi.id)
        Log.i(
            TAG,
            "calculateDriveRoute origin=${originGcj.first},${originGcj.second} " +
                "dest=${poi.lat},${poi.lon} poiId=${poi.id}",
        )
        // Official examples pass null (not an empty list) for no
        // waypoints in the NaviPoi overload.
        val ok = amapNavi.calculateDriveRoute(
            start, end, null,
            PathPlanningStrategy.DRIVING_MULTIPLE_ROUTES_DEFAULT,
        )
        if (!ok) {
            _state.value = State.Failed("路线规划启动失败")
            return
        }
        mainHandler.postDelayed({
            if (generation == planGeneration && _state.value is State.Planning) {
                Log.e(TAG, "route planning timeout, no callback")
                _state.value = State.Failed("路线规划超时无回调（网络或Key鉴权？）")
            }
        }, 20_000)
    }

    /** One high-accuracy Amap fix; its coordinates are already GCJ-02. */
    private fun locateOrigin(
        context: Context,
        done: (Pair<Double, Double>?, String) -> Unit,
    ) {
        var finished = false
        lateinit var client: AMapLocationClient
        fun finish(origin: Pair<Double, Double>?, error: String) {
            if (finished) return
            finished = true
            try {
                client.stopLocation()
                client.onDestroy()
            } catch (e: Throwable) {
                Log.e(TAG, "destroy location client", e)
            }
            if (activeLocationClient === client) activeLocationClient = null
            done(origin, error)
        }

        client = AMapLocationClient(context.applicationContext)
        activeLocationClient = client
        val option = AMapLocationClientOption().apply {
            locationMode = AMapLocationClientOption.AMapLocationMode.Hight_Accuracy
            isOnceLocation = true
            isOnceLocationLatest = true
            isNeedAddress = false
            httpTimeOut = 10_000
        }
        client.setLocationOption(option)
        client.setLocationListener(object : AMapLocationListener {
            override fun onLocationChanged(location: AMapLocation?) {
                if (location == null) {
                    finish(null, "定位无结果")
                    return
                }
                if (location.errorCode != 0) {
                    finish(
                        null,
                        "高德定位错误 ${location.errorCode} ${location.errorInfo ?: ""}".trim(),
                    )
                    return
                }
                val origin = location.latitude to location.longitude
                if (!validChinaCoordinate(origin.first, origin.second)) {
                    finish(null, "定位坐标无效（${origin.first}, ${origin.second}）")
                } else {
                    Log.i(
                        TAG,
                        "origin fix ${origin.first},${origin.second} " +
                            "accuracy=${location.accuracy}m type=${location.locationType}",
                    )
                    finish(origin, "")
                }
            }
        })
        mainHandler.postDelayed({ finish(null, "定位超时") }, 12_000)
        client.startLocation()
    }

    internal fun validChinaCoordinate(lat: Double, lon: Double): Boolean =
        lat.isFinite() && lon.isFinite() &&
            lat in 3.0..54.0 && lon in 73.0..136.0 &&
            !(lat == 0.0 && lon == 0.0)

    /** Picks a planned route and starts background GPS navigation. */
    fun start(routeId: Int) = try {
        startInner(routeId)
    } catch (e: Throwable) {
        fail("启动导航失败", e)
    }

    private fun startInner(routeId: Int) {
        val amapNavi = navi ?: return
        val poi = dest ?: return
        if (!amapNavi.selectRouteId(routeId)) {
            _state.value = State.Failed("选路线失败")
            return
        }
        captureRouteGeometry(amapNavi)
        if (amapNavi.startNavi(NaviType.GPS)) {
            _state.value = State.Navigating(poi)
            _status.value = "导航中：${poi.name}"
        } else {
            _state.value = State.Failed("启动导航失败")
        }
    }

    fun stop() {
        try {
            navi?.stopNavi()
        } catch (e: Throwable) {
            Log.e(TAG, "stopNavi", e)
        }
        guide = null
        routePoints = emptyList()
        routeVersion++
        _status.value = ""
        _state.value = State.Idle
    }

    private fun captureRouteGeometry(amapNavi: AMapNavi) {
        val coords = amapNavi.naviPath?.coordList ?: return
        routePoints = coords.map { gcjToWgs(it.latitude, it.longitude) }
        routeVersion++
        Log.i(TAG, "route geometry ${routePoints.size} points")
    }

    /** Fresh last fix in WGS-84, if the system has a usable one. */
    private fun lastFix(context: Context): Pair<Double, Double>? {
        val manager = context.getSystemService(LocationManager::class.java) ?: return null
        return try {
            val now = System.currentTimeMillis()
            manager.allProviders
                .mapNotNull { provider ->
                    try {
                        manager.getLastKnownLocation(provider)
                    } catch (_: IllegalArgumentException) {
                        null
                    }
                }
                .filter {
                    validChinaCoordinate(it.latitude, it.longitude) &&
                        now - it.time in 0..300_000 &&
                        (!it.hasAccuracy() || it.accuracy <= 500f)
                }
                .maxByOrNull { it.time }
                ?.let { it.latitude to it.longitude }
        } catch (_: SecurityException) {
            null
        }
    }

    /**
     * NaviInfo to the shared guide shape. The next-next manoeuvre
     * comes from the guide list after the current step, mirroring
     * the broadcast's NEXT_NEXT_TURN_ICON fall-through.
     */
    fun guideFrom(
        iconType: Int,
        curStepRetainDistance: Int,
        nextRoadName: String?,
        pathRetainDistance: Int,
        nextNextIcon: Int,
        nextSegLength: Int,
        nowMs: Long,
    ): AmapNavi.Guide = AmapNavi.Guide(
        icon = iconType,
        segRemainDis = curStepRetainDistance.toDouble(),
        nextRoadName = nextRoadName ?: "",
        routeRemainDis = pathRetainDistance.toDouble(),
        atMs = nowMs,
        nextNextIcon = nextNextIcon,
        nextSegRemainDis = if (nextSegLength >= 0) nextSegLength.toDouble() else -1.0,
    )

    private val listener = object : AMapNaviListener {
        override fun onNaviInfoUpdate(info: NaviInfo) {
            val guides = navi?.naviGuideList ?: emptyList()
            val next = guides.getOrNull(info.curStep + 1)
            val parsed = guideFrom(
                iconType = info.iconType,
                curStepRetainDistance = info.curStepRetainDistance,
                nextRoadName = info.nextRoadName,
                pathRetainDistance = info.pathRetainDistance,
                nextNextIcon = next?.iconType ?: 0,
                nextSegLength = next?.length ?: -1,
                nowMs = System.currentTimeMillis(),
            )
            guide = parsed
            _status.value = "icon=${parsed.icon} ${parsed.segRemainDis.toInt()}m " +
                "下一道路=${parsed.nextRoadName} 全程剩=${parsed.routeRemainDis.toInt()}m"
            // Stage at once, like the broadcast receiver does, unless a
            // newer broadcast guide is the one being fed.
            val broadcast = AmapNavi.guide
            if (broadcast == null || parsed.atMs >= broadcast.atMs) {
                parsed.maneuversJson()?.let { Native.navigation(it, 0.0) }
            }
        }

        override fun onCalculateRouteSuccess(ids: IntArray) {
            val amapNavi = navi ?: return
            val paths = amapNavi.naviPaths
            val options = ids.toList().mapNotNull { id ->
                val path = paths[id] ?: return@mapNotNull null
                RouteOption(id, path.allLength, path.allTime, path.labels ?: "")
            }
            val poi = dest ?: return
            _state.value = if (options.isEmpty()) {
                State.Failed("没规划出路线")
            } else {
                State.Routes(poi, options)
            }
        }

        override fun onCalculateRouteFailure(code: Int) {
            val hint = if (code == 3) "起点错误" else ""
            _state.value = State.Failed("路线规划失败（$code $hint）".trim())
        }

        override fun onArriveDestination() {
            _status.value = "已到达"
            guide = null
        }

        override fun onReCalculateRouteForYaw() {
            // The SDK replans on its own; refresh the overlay when the
            // new route lands via onCalculateRouteSuccess. While
            // navigating that callback must not flip the screen back
            // to route choice, so only geometry is recaptured there.
            Log.i(TAG, "recalculate for yaw")
        }

        override fun onInitNaviFailure() {
            _state.value = State.Failed("导航初始化失败（Key/签名？）")
        }

        override fun onInitNaviSuccess() = Unit
        override fun onStartNavi(type: Int) = Unit
        override fun onTrafficStatusUpdate() = Unit
        override fun onLocationChange(location: AMapNaviLocation) = Unit
        override fun onGetNavigationText(type: Int, text: String) = Unit
        override fun onGetNavigationText(text: String) = Unit
        override fun onEndEmulatorNavi() = Unit
        override fun onReCalculateRouteForTrafficJam() = Unit
        override fun onArrivedWayPoint(wayId: Int) = Unit
        override fun onGpsOpenStatus(open: Boolean) = Unit
        override fun updateCameraInfo(cameras: Array<AMapNaviCameraInfo>) = Unit
        override fun updateIntervalCameraInfo(
            start: AMapNaviCameraInfo, end: AMapNaviCameraInfo, status: Int,
        ) = Unit
        override fun onServiceAreaUpdate(areas: Array<AMapServiceAreaInfo>) = Unit
        override fun showCross(cross: AMapNaviCross) = Unit
        override fun hideCross() = Unit
        override fun showModeCross(cross: AMapModelCross) = Unit
        override fun hideModeCross() = Unit
        override fun showLaneInfo(lanes: Array<AMapLaneInfo>, laneBackground: ByteArray, laneSelect: ByteArray) = Unit
        override fun showLaneInfo(lane: AMapLaneInfo) = Unit
        override fun hideLaneInfo() = Unit
        override fun notifyParallelRoad(type: Int) = Unit
        override fun OnUpdateTrafficFacility(facilities: Array<AMapNaviTrafficFacilityInfo>) = Unit
        override fun OnUpdateTrafficFacility(facility: AMapNaviTrafficFacilityInfo) = Unit
        override fun updateAimlessModeStatistics(stat: AimLessModeStat) = Unit
        override fun updateAimlessModeCongestionInfo(info: AimLessModeCongestionInfo) = Unit
        override fun onPlayRing(type: Int) = Unit
        override fun onCalculateRouteSuccess(result: AMapCalcRouteResult) {
            // Yaw/traffic replans land here while navigating: keep the
            // overlay on the new geometry, keep the screen navigating.
            if (_state.value is State.Navigating) {
                navi?.let { captureRouteGeometry(it) }
            } else {
                onCalculateRouteSuccess(result.routeid)
            }
        }
        override fun onCalculateRouteFailure(result: AMapCalcRouteResult) {
            Log.e(
                TAG,
                "calculate route failure code=${result.errorCode} " +
                    "detail=${result.errorDetail} description=${result.errorDescription}",
            )
            if (_state.value !is State.Navigating) {
                val detail = listOfNotNull(result.errorDetail, result.errorDescription)
                    .filter { it.isNotBlank() }
                    .distinct()
                    .joinToString(" ")
                _state.value = State.Failed(
                    "路线规划失败（${result.errorCode} $detail）".trim(),
                )
            }
        }
        override fun onNaviRouteNotify(data: AMapNaviRouteNotifyData) = Unit
        override fun onGpsSignalWeak(weak: Boolean) = Unit
    }

    // GCJ-02 <-> WGS-84, the standard closed-form approximation
    // (metre-level, plenty for a 256 m map at 1 m/px).
    private const val A = 6378245.0
    private const val EE = 0.00669342162296594323

    private fun outOfChina(lat: Double, lon: Double): Boolean =
        lon !in 72.004..137.8347 || lat !in 0.8293..55.8271

    private fun transformLat(x: Double, y: Double): Double {
        var ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * sqrt(abs(x))
        ret += (20.0 * sin(6.0 * x * PI) + 20.0 * sin(2.0 * x * PI)) * 2.0 / 3.0
        ret += (20.0 * sin(y * PI) + 40.0 * sin(y / 3.0 * PI)) * 2.0 / 3.0
        ret += (160.0 * sin(y / 12.0 * PI) + 320.0 * sin(y * PI / 30.0)) * 2.0 / 3.0
        return ret
    }

    private fun transformLon(x: Double, y: Double): Double {
        var ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * sqrt(abs(x))
        ret += (20.0 * sin(6.0 * x * PI) + 20.0 * sin(2.0 * x * PI)) * 2.0 / 3.0
        ret += (20.0 * sin(x * PI) + 40.0 * sin(x / 3.0 * PI)) * 2.0 / 3.0
        ret += (150.0 * sin(x / 12.0 * PI) + 300.0 * sin(x / 30.0 * PI)) * 2.0 / 3.0
        return ret
    }

    fun wgsToGcj(lat: Double, lon: Double): Pair<Double, Double> {
        if (outOfChina(lat, lon)) return lat to lon
        var dLat = transformLat(lon - 105.0, lat - 35.0)
        var dLon = transformLon(lon - 105.0, lat - 35.0)
        val radLat = lat / 180.0 * PI
        var magic = sin(radLat)
        magic = 1 - EE * magic * magic
        val sqrtMagic = sqrt(magic)
        dLat = dLat * 180.0 / ((A * (1 - EE)) / (magic * sqrtMagic) * PI)
        dLon = dLon * 180.0 / (A / sqrtMagic * cos(radLat) * PI)
        return (lat + dLat) to (lon + dLon)
    }

    fun gcjToWgs(lat: Double, lon: Double): Pair<Double, Double> {
        if (outOfChina(lat, lon)) return lat to lon
        // One fixed-point iteration on the forward transform.
        val gcj = wgsToGcj(lat, lon)
        return (lat * 2 - gcj.first) to (lon * 2 - gcj.second)
    }
}
