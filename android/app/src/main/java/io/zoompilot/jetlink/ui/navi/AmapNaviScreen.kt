package io.zoompilot.jetlink.ui.navi

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.amap.api.navi.AMapNaviView
import com.amap.api.navi.AMapNaviViewListener
import io.zoompilot.jetlink.server.AmapSdkNavi
import io.zoompilot.jetlink.ui.JetlinkTheme
import io.zoompilot.jetlink.ui.components.ActionRow
import io.zoompilot.jetlink.ui.components.CardSpacing
import io.zoompilot.jetlink.ui.components.FormFooter
import io.zoompilot.jetlink.ui.components.FormSection
import io.zoompilot.jetlink.ui.components.PushedScreen
import io.zoompilot.jetlink.ui.components.RowDivider
import io.zoompilot.jetlink.ui.components.SwitchRow

/**
 * Built-in Amap navigation: search a destination, pick a route,
 * navigate in the background. Guidance feeds the model's
 * navigation input and the route overlays nav_map, the same as
 * the broadcast path but without the car-edition Amap app.
 * Opening this screen records the Amap SDK privacy consent.
 */
@Composable
fun AmapNaviScreen(back: () -> Unit) {
    val context = LocalContext.current
    val state by AmapSdkNavi.state.collectAsStateWithLifecycle()
    val status by AmapSdkNavi.status.collectAsStateWithLifecycle()
    val voice by AmapSdkNavi.voiceEnabled.collectAsStateWithLifecycle()
    var keyword by remember { mutableStateOf("") }

    PushedScreen("高德导航", back) { padding ->
        val navigating = state as? AmapSdkNavi.State.Navigating
        if (navigating != null) {
            // Upper half keeps status/performance info; the navi
            // map (route, arrow, remain distance/time) embeds in
            // the lower half. Guidance feeding is unchanged.
            Column(
                Modifier.padding(padding).consumeWindowInsets(padding).fillMaxSize(),
            ) {
                Column(
                    Modifier.weight(1f).fillMaxWidth()
                        .verticalScroll(rememberScrollState())
                        .padding(horizontal = CardSpacing, vertical = 8.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(20.dp),
                ) {
                    FormSection("导航中") {
                        Column(
                            Modifier.fillMaxWidth()
                                .padding(horizontal = 16.dp, vertical = 12.dp),
                        ) {
                            Text(
                                navigating.dest.name,
                                style = MaterialTheme.typography.bodyLarge,
                            )
                            if (status.isNotBlank()) {
                                Text(
                                    status,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = JetlinkTheme.colors.secondaryText,
                                )
                            }
                        }
                        RowDivider()
                        SwitchRow("导航语音", voice, { AmapSdkNavi.setVoiceEnabled(it) })
                        RowDivider()
                        ActionRow(
                            "结束导航",
                            { AmapSdkNavi.stop() },
                            color = JetlinkTheme.colors.bad,
                            chevron = false,
                        )
                    }
                }
                NaviMapView(voice, Modifier.weight(1f).fillMaxWidth())
            }
            return@PushedScreen
        }
        Column(
            Modifier
                .padding(padding)
                .consumeWindowInsets(padding)
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = CardSpacing)
                .padding(top = 8.dp, bottom = 24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(20.dp),
        ) {
            FormSection(
                "目的地",
                footer = {
                    FormFooter(
                        "使用高德地图导航SDK搜索与导航，引导喂入模型 navigation 输入、" +
                            "路线叠加到 nav_map；与车机版高德广播谁新用谁。继续使用即同意高德隐私政策。",
                    )
                },
            ) {
                Row(
                    Modifier.fillMaxWidth().heightIn(min = 48.dp)
                        .padding(horizontal = 16.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    BasicTextField(
                        value = keyword,
                        onValueChange = { keyword = it.take(40) },
                        singleLine = true,
                        textStyle = MaterialTheme.typography.bodyLarge
                            .copy(color = MaterialTheme.colorScheme.onSurface),
                        cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                        keyboardActions = KeyboardActions(
                            onSearch = { AmapSdkNavi.search(context, keyword) },
                        ),
                        modifier = Modifier.weight(1f),
                        decorationBox = { inner ->
                            if (keyword.isEmpty()) {
                                Text(
                                    "搜目的地",
                                    style = MaterialTheme.typography.bodyLarge,
                                    color = JetlinkTheme.colors.secondaryText,
                                )
                            }
                            inner()
                        },
                    )
                }
                RowDivider()
                ActionRow(
                    "搜索",
                    { AmapSdkNavi.search(context, keyword) },
                    color = MaterialTheme.colorScheme.primary,
                    chevron = false,
                )
            }

            when (val current = state) {
                AmapSdkNavi.State.Idle -> Unit
                AmapSdkNavi.State.Searching -> FormSection(null) {
                    ActionRow("搜索中…", {}, chevron = false)
                }
                AmapSdkNavi.State.Planning -> FormSection(null) {
                    ActionRow("规划路线中…", {}, chevron = false)
                }
                is AmapSdkNavi.State.Failed -> FormSection(null) {
                    ActionRow(current.message, {}, color = JetlinkTheme.colors.bad, chevron = false)
                }
                is AmapSdkNavi.State.Results -> FormSection("搜索结果") {
                    current.pois.forEachIndexed { index, poi ->
                        if (index > 0) RowDivider()
                        Column(Modifier.fillMaxWidth()) {
                            ActionRow(poi.name, { AmapSdkNavi.plan(context, poi) })
                            if (poi.address.isNotBlank()) {
                                Text(
                                    poi.address,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = JetlinkTheme.colors.secondaryText,
                                    modifier = Modifier.padding(start = 16.dp, bottom = 8.dp),
                                )
                            }
                        }
                    }
                }
                is AmapSdkNavi.State.Routes -> FormSection("路线到 ${current.dest.name}") {
                    current.options.forEachIndexed { index, option ->
                        if (index > 0) RowDivider()
                        val km = option.lengthM / 1000.0
                        val minutes = option.timeS / 60
                        val label = buildString {
                            append("%.1f km · %d 分钟".format(km, minutes))
                            if (option.label.isNotBlank()) append(" · ${option.label}")
                            append("，开始导航")
                        }
                        ActionRow(label, { AmapSdkNavi.start(option.id) })
                    }
                }
                is AmapSdkNavi.State.Navigating -> Unit // handled above
            }
        }
    }
}

/**
 * The SDK's own navigation view: map, route, guidance arrow and
 * remaining distance/time. Lifecycle follows the host; destroying
 * the view does not stop navigation (background feeding continues).
 */
@Composable
private fun NaviMapView(voice: Boolean, modifier: Modifier = Modifier) {
    val lifecycleOwner = LocalLifecycleOwner.current
    var naviView by remember { mutableStateOf<AMapNaviView?>(null) }
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> naviView?.onResume()
                Lifecycle.Event.ON_PAUSE -> naviView?.onPause()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            naviView?.onPause()
            naviView?.onDestroy()
            naviView = null
        }
    }
    AndroidView(
        modifier = modifier,
        factory = { ctx ->
            AMapNaviView(ctx).also { view ->
                view.onCreate(null)
                view.setAMapNaviViewListener(object : AMapNaviViewListener {
                    override fun onNaviSetting() = Unit
                    override fun onNaviCancel() = Unit
                    override fun onNaviBackClick(): Boolean = false
                    override fun onNaviMapMode(mode: Int) = Unit
                    override fun onNaviTurnClick() = Unit
                    override fun onNextRoadClick() = Unit
                    override fun onScanViewButtonClick() = Unit
                    override fun onLockMap(locked: Boolean) = Unit
                    override fun onNaviViewLoaded() = Unit
                    override fun onMapTypeChanged(type: Int) = Unit
                    override fun onNaviViewShowMode(mode: Int) = Unit
                    override fun onStopSpeaking() = Unit
                    override fun onViewTypeChanged(type: com.amap.api.navi.AmapPageType) = Unit
                    override fun onAMapNaviViewExit() = Unit
                    override fun onStrategyChanged(strategy: Int) = Unit
                    override fun onBroadcastModeChanged(mode: Int) = Unit
                    override fun onDayAndNightModeChanged(mode: Int) = Unit
                    override fun onScaleAutoChanged(auto: Boolean) = Unit
                    override fun onListenToVoiceDuringCallChanged(listen: Boolean) = Unit
                    override fun onControlMusicVolumeModeChanged(mode: Int) = Unit
                    override fun onEagleChanged(show: Boolean) = Unit
                    override fun onNaviRouteHighlightChange(routeId: Long, status: Int) = Unit
                })
                view.setUseInnerVoice(voice)
                view.onResume()
                naviView = view
            }
        },
        update = { view -> view.setUseInnerVoice(voice) },
    )
}
