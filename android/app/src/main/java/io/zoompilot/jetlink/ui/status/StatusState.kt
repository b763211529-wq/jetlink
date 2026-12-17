package io.zoompilot.jetlink.ui.status

import io.zoompilot.jetlink.device.DeviceHealth
import io.zoompilot.jetlink.server.Engine
import io.zoompilot.jetlink.server.HistorySample
import io.zoompilot.jetlink.server.Medium
import io.zoompilot.jetlink.server.ModelRow
import io.zoompilot.jetlink.server.RunState
import io.zoompilot.jetlink.server.Snapshot
import io.zoompilot.jetlink.server.Stats
import io.zoompilot.jetlink.ui.Format
import io.zoompilot.jetlink.ui.Thermal
import io.zoompilot.jetlink.ui.Tone
import io.zoompilot.jetlink.usb.UsbState

/**
 * Everything the Status tab draws, as plain values, so the views are a
 * function of it and previews need no server.
 */
data class StatusState(
    val runState: RunState = RunState.Serving,
    val snapshot: Snapshot = Snapshot(),
    val health: DeviceHealth = DeviceHealth(),
    val usb: UsbState = UsbState.None,
) {
    val engine: Engine get() = snapshot.engine
    val connected: Boolean get() = snapshot.connected

    /** The engine's model by name. */
    val modelName: String? get() = snapshot.modelName(engine.sha256)

    /** The last ten seconds of frames. */
    val recent: Stats? get() = snapshot.recent
    val history: List<HistorySample> get() = snapshot.history

    /** What the connected comma's link is carried over; the server sends it only while one is. */
    val medium: Medium? get() = snapshot.medium

    /** The model a comma nobody changed asks for, for the empty state. */
    val defaultModel: ModelRow? get() = snapshot.models.firstOrNull { it.isDefault }
    val hasPreparedModel: Boolean get() = snapshot.models.any { it.isPrepared }

    /** The model list could not be fetched, and there is none cached. */
    val catalogUnavailable: Boolean
        get() {
            val catalog = snapshot.catalog ?: return false
            return !catalog.error.isNullOrBlank() && catalog.count == 0
        }

    val isServingFrames: Boolean get() = connected && engine.state == "ready" && recent != null

    /** What the main card shows. */
    sealed interface Hero {
        /** The comma is connected to a loaded model; null until its first frames land. */
        data class Budget(val stats: Stats?) : Hero
        data class Progress(val engine: Engine) : Hero
        data object Waiting : Hero
        data object NoModel : Hero
        /** The server failed (`model` false) or the model did. */
        data class Failed(val model: Boolean) : Hero
        /** Stopped from the notification or Settings. */
        data object Stopped : Hero
    }

    val hero: Hero
        get() {
            when (runState) {
                is RunState.Failed -> return Hero.Failed(model = false)
                RunState.Stopped -> return Hero.Stopped
                else -> {}
            }
            return when (engine.state) {
                "building", "loading" -> Hero.Progress(engine)
                "failed" -> Hero.Failed(model = true)
                "ready" -> if (connected) Hero.Budget(recent) else Hero.Waiting
                else -> if (hasPreparedModel) Hero.Waiting else Hero.NoModel
            }
        }

    /** One word or two for where things stand, and what it means. */
    enum class Summary(val title: String, val tone: Tone) {
        Failed("已停止", Tone.Bad),
        Starting("启动中", Tone.Info),
        Stopped("已停止", Tone.Neutral),
        Preparing("正在准备模型", Tone.Info),
        Loading("正在加载模型", Tone.Info),
        ModelFailed("模型加载失败", Tone.Bad),
        AllowUsb("允许 USB 访问", Tone.Warning),
        Connected("已连接", Tone.Good),
        ConnectedSlow("已连接", Tone.Warning),
        NoModel("无模型", Tone.Warning),
        Waiting("等待 comma 连接", Tone.Neutral),
        Disconnected("已断开连接", Tone.Warning),
    }

    val summary: Summary
        get() {
            when (runState) {
                is RunState.Failed -> return Summary.Failed
                RunState.Starting -> return Summary.Starting
                RunState.Stopped -> return Summary.Stopped
                RunState.Serving -> {}
            }
            when (engine.state) {
                "building" -> return Summary.Preparing
                "loading" -> return Summary.Loading
                "failed" -> return Summary.ModelFailed
            }
            if (usb == UsbState.NeedsPermission && !connected) return Summary.AllowUsb
            return when (snapshot.link.state) {
                // orange over USB 2: the title is the one line both orientations show
                "connected" -> when {
                    engine.state != "ready" -> Summary.NoModel
                    medium?.slow == true -> Summary.ConnectedSlow
                    else -> Summary.Connected
                }
                "disconnected" -> Summary.Disconnected
                else -> Summary.Waiting
            }
        }

    /** The summary with the link it is over: "Connected over USB 3". */
    val headline: String
        get() {
            val summary = summary
            val medium = medium
            return if ((summary == Summary.Connected || summary == Summary.ConnectedSlow) && medium != null) {
                "已通过 ${medium.title} 连接"
            } else {
                summary.title
            }
        }

    /** The line under the title: the summary and the model. */
    val subtitle: String get() = listOfNotNull(headline, modelName).joinToString(" · ")

    /** Beside the summary away from Status: the headroom while serving, else the model. */
    val accessoryDetail: String
        get() {
            val p99 = recent?.servedMs?.p99
            return if (isServingFrames && p99 != null) Format.headroomText(p99) else modelName.orEmpty()
        }

    /** Under the Link tile: why there is none, or that a slow one costs frames. */
    val linkNote: String
        get() {
            val medium = medium ?: return if (usb is UsbState.Attached) "连接中" else "等待中"
            return if (medium.slow) "速度较慢，请使用 USB 3" else "已连接"
        }

    /** Under Waiting for Comma. */
    val waitingDescription: String
        get() = if (usb is UsbState.Attached) "正在通过 USB 连接。" else "请连接 comma 设备。"
}

/** The Phone tiles' words, from DeviceHealth. */
object DeviceText {
    fun thermal(health: DeviceHealth): Thermal = Thermal.of(health.thermal)

    /** "Throttling" when the heat costs frames, else the battery's temperature. */
    fun temperatureNote(health: DeviceHealth): String? =
        thermal(health).note ?: health.batteryTemp?.let { "电池 ${Math.round(it)} °C" }

    /** "82", the unit set beside it; "--" when unknown. */
    fun batteryValue(health: DeviceHealth): String = health.batteryLevel?.toString() ?: "--"

    fun powerText(health: DeviceHealth): String = when {
        health.charging -> if ((health.batteryLevel ?: 0) >= 100) "已充满" else "充电中"
        health.batteryLevel == null -> "未知"
        health.powerSave -> "省电模式"
        else -> "未充电"
    }

    /** A phone running a model twenty times a second belongs on power. */
    fun batteryTone(health: DeviceHealth): Tone = when {
        health.charging || health.batteryLevel == null -> Tone.Neutral
        health.batteryLevel < 20 -> Tone.Bad
        else -> Tone.Warning
    }

    /** "2.4", in GB, beside the unit; "--" when unknown. */
    fun memoryValue(health: DeviceHealth): String =
        if (health.availableMemory > 0) Format.gigabytes(health.availableMemory) else "--"

    fun memoryNote(health: DeviceHealth): String? = when {
        health.availableMemory <= 0 -> null
        health.memoryTight -> "偏低"
        else -> "充足"
    }

    fun memoryTone(health: DeviceHealth): Tone = if (health.memoryTight) Tone.Warning else Tone.Neutral
}
