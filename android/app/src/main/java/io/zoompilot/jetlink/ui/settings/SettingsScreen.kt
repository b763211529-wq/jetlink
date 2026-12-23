package io.zoompilot.jetlink.ui.settings

import android.widget.Toast
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.zoompilot.jetlink.AppGraph
import io.zoompilot.jetlink.BuildConfig
import io.zoompilot.jetlink.server.AmapNavi
import io.zoompilot.jetlink.server.RunState
import io.zoompilot.jetlink.server.ServerService
import io.zoompilot.jetlink.server.Snapshot
import io.zoompilot.jetlink.settings.Chip
import io.zoompilot.jetlink.settings.Processor
import io.zoompilot.jetlink.settings.SettingsValues
import io.zoompilot.jetlink.ui.Format
import io.zoompilot.jetlink.ui.JetlinkTheme
import io.zoompilot.jetlink.ui.PreviewData
import io.zoompilot.jetlink.ui.components.ActionRow
import io.zoompilot.jetlink.ui.components.CardSpacing
import io.zoompilot.jetlink.ui.components.FormFooter
import io.zoompilot.jetlink.ui.components.FormSection
import io.zoompilot.jetlink.ui.components.RowDivider
import io.zoompilot.jetlink.ui.components.SwitchRow
import io.zoompilot.jetlink.ui.components.ValueRow
import io.zoompilot.jetlink.ui.components.rememberWifiAddress
import io.zoompilot.jetlink.usb.UsbState
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** What the Settings rows show beyond the settings themselves. */
data class SettingsInfo(
    val snapshot: Snapshot,
    val runState: RunState,
    val usb: UsbState,
    val wifi: String?,
    /** onnxruntime's version, from the server's info. */
    val runtime: String?,
    val chip: String,
    val version: String,
    /** What the Processor row offers. */
    val processors: List<Processor>,
    /** A Snapdragon, whose NPU and GPU QNN can drive. */
    val snapdragon: Boolean = true,
    /** What Automatic runs on here. */
    val automatic: Processor = Processor.Gpu,
    /** What runs the loaded model, when its engine says ("GPU(fp16)"). */
    val accelerator: String? = null,
)

/** What the Settings rows do. */
class SettingsActions(
    val update: ((SettingsValues) -> SettingsValues) -> Unit = {},
    val openConnect: () -> Unit = {},
    val openLogs: () -> Unit = {},
    val openAmapNavi: () -> Unit = {},
    val stopServer: () -> Unit = {},
    val startServer: () -> Unit = {},
    val restartServer: () -> Unit = {},
)

/**
 * Connection, performance, display, storage, help and versions. A change the
 * server runs with restarts it (ServerService does that).
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(graph: AppGraph, openConnect: () -> Unit, openLogs: () -> Unit, openAmapNavi: () -> Unit = {}) {
    val context = LocalContext.current
    val values by graph.settings.values.collectAsStateWithLifecycle()
    val snapshot by graph.server.snapshot.collectAsStateWithLifecycle()
    val runState by graph.server.runState.collectAsStateWithLifecycle()
    val usb by graph.usb.usb.collectAsStateWithLifecycle()
    val wifi = rememberWifiAddress()
    val runtime by produceState<String?>(null, runState) {
        value = withContext(Dispatchers.IO) { graph.server.runtimeVersion() }
    }
    val info = SettingsInfo(
        snapshot = snapshot,
        runState = runState,
        usb = usb,
        wifi = wifi,
        runtime = snapshot.server?.runtimeVersion ?: runtime,
        chip = Chip.name,
        version = BuildConfig.VERSION_NAME,
        processors = Chip.processors(values.processor),
        snapdragon = Chip.isQualcomm || Chip.isEmulator,
        automatic = Chip.automatic,
        accelerator = snapshot.engine.takeIf { it.state == "ready" }?.accelerator,
    )
    val actions = SettingsActions(
        update = graph.settings::update,
        openConnect = openConnect,
        openLogs = openLogs,
        openAmapNavi = openAmapNavi,
        stopServer = { ServerService.start(context, ServerService.ACTION_STOP) },
        startServer = { ServerService.start(context) },
        restartServer = { graph.restartServer(context) },
    )
    Scaffold(
        containerColor = JetlinkTheme.colors.grouped,
        topBar = {
            TopAppBar(
                title = { Text("设置", fontWeight = FontWeight.Bold) },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = JetlinkTheme.colors.grouped,
                    scrolledContainerColor = JetlinkTheme.colors.grouped,
                ),
            )
        },
    ) { padding ->
        SettingsContent(values, info, actions, Modifier.padding(padding).consumeWindowInsets(padding))
    }
}

@Composable
fun SettingsContent(values: SettingsValues, info: SettingsInfo, actions: SettingsActions, modifier: Modifier = Modifier) {
    Column(
        modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = CardSpacing)
            .padding(top = 8.dp, bottom = 24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(20.dp),
    ) {
        Connection(info)
        Performance(values, info, actions)
        FormSection("显示", footer = { FormFooter("屏幕关闭后 Jetlink 仍继续提供服务。") }) {
            SwitchRow("保持屏幕常亮", values.keepScreenOn, { on -> actions.update { it.copy(keepScreenOn = on) } })
        }
        FormSection("导航地图", footer = { FormFooter("用手机 GPS 和 OpenStreetMap 道路渲染 n16 的 nav_map 输入；高德开导航时直接听其广播喂入 navigation（优先）；或填目的地经纬度用 OSRM 规划路线并在地图上叠加。无路线时两输入为零，与训练分布一致；关闭或无定位时也为零。") }) {
            SwitchRow("喂入 nav_map", values.navMap, { on -> actions.update { it.copy(navMap = on) } })
            RowDivider()
            ActionRow("高德导航（内置）", actions.openAmapNavi)
            RowDivider()
            DestinationRow(values, actions)
            RowDivider()
            SwitchRow("无路线也喂道路图（对比）", values.navMapWithoutRoute, { on -> actions.update { it.copy(navMapWithoutRoute = on) } })
            RowDivider()
            // What Amap last broadcast, so a drive can check the fields
            // are really arriving before trusting the input.
            val amapDebug by AmapNavi.debug.collectAsStateWithLifecycle()
            Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp)) {
                Text("高德广播", style = MaterialTheme.typography.bodyLarge)
                SelectionContainer {
                    Text(
                        amapDebug,
                        style = MaterialTheme.typography.bodySmall,
                        color = JetlinkTheme.colors.secondaryText,
                    )
                }
            }
        }
        info.snapshot.disk?.let { disk ->
            FormSection("存储") {
                ValueRow("已下载", Format.bytes(disk.modelsBytes))
                RowDivider()
                ValueRow("已准备", Format.bytes(disk.enginesBytes))
                disk.freeBytes?.let {
                    RowDivider()
                    ValueRow("可用", Format.bytes(it))
                }
            }
        }
        FormSection("帮助") {
            ActionRow("连接 Comma 设备", actions.openConnect)
            RowDivider()
            ActionRow("日志", actions.openLogs)
        }
        if (values.developer) {
            Developer(values, info, actions)
        }
        About(values, info, actions)
    }
}

@Composable
private fun DestinationRow(values: SettingsValues, actions: SettingsActions) {
    val colors = JetlinkTheme.colors
    val focus = LocalFocusManager.current
    var text by remember(values.destination) { mutableStateOf(values.destination) }
    val parsed = text.split(",").map { it.trim().toDoubleOrNull() }
    val valid = text.isBlank() || (parsed.size == 2 && parsed.all { it != null })
    val apply = {
        if (valid && text != values.destination) actions.update { it.copy(destination = text.trim()) }
        focus.clearFocus()
    }
    Row(
        Modifier.fillMaxWidth().heightIn(min = 48.dp).padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text("目的地", style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
        BasicTextField(
            value = text,
            onValueChange = { text = it.take(40) },
            singleLine = true,
            textStyle = MaterialTheme.typography.bodyLarge.copy(color = colors.secondaryText, textAlign = TextAlign.End),
            cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Text, imeAction = ImeAction.Done),
            keyboardActions = KeyboardActions(onDone = { apply() }),
            modifier = Modifier.width(180.dp),
            decorationBox = { inner ->
                if (text.isEmpty()) {
                    Text("纬度,经度", style = MaterialTheme.typography.bodyLarge, color = colors.secondaryText, textAlign = TextAlign.End, modifier = Modifier.fillMaxWidth())
                }
                inner()
            },
        )
    }
    if (valid && text.trim() != values.destination) {
        RowDivider()
        ActionRow(if (text.isBlank()) "清除目的地" else "使用该目的地", { apply() }, color = MaterialTheme.colorScheme.primary, chevron = false)
    }
}

@Composable
private fun Connection(info: SettingsInfo) {
    val link = info.snapshot.medium?.title
        ?: if (info.usb is UsbState.Attached) "连接中" else "未连接"
    FormSection("连接") {
        ValueRow("链路", link)
    }
}

/**
 * The port bench tools reach the server on, and where on Wi-Fi. Shown, and
 * the port open, only with the developer setting on.
 */
@Composable
private fun Developer(values: SettingsValues, info: SettingsInfo, actions: SettingsActions) {
    val colors = JetlinkTheme.colors
    val focus = LocalFocusManager.current
    var portText by remember(values.port) { mutableStateOf(values.port.toString()) }
    val typed = portText.toIntOrNull()?.takeIf { it in 1..65535 }
    val apply = {
        if (typed != null && typed != values.port) {
            actions.update { it.copy(port = typed) }
        } else {
            portText = values.port.toString()
        }
        focus.clearFocus()
    }
    val footer = "供 Mac 上的基准测试工具通过 Wi-Fi 或 adb 使用。comma 不使用此端口。连续点击版本号 7 次可隐藏此项。"
    FormSection("开发者", footer = { FormFooter(footer) }) {
        Row(
            Modifier.fillMaxWidth().heightIn(min = 48.dp).padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("端口", style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
            BasicTextField(
                value = portText,
                onValueChange = { text -> portText = text.filter(Char::isDigit).take(5) },
                singleLine = true,
                textStyle = MaterialTheme.typography.bodyLarge.copy(color = colors.secondaryText, textAlign = TextAlign.End),
                cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number, imeAction = ImeAction.Done),
                keyboardActions = KeyboardActions(onDone = { apply() }),
                modifier = Modifier.width(96.dp),
            )
        }
        if (typed != null && typed != values.port) {
            RowDivider()
            ActionRow("使用端口 $typed", { apply() }, color = MaterialTheme.colorScheme.primary, chevron = false)
        }
        info.wifi?.let { address ->
            RowDivider()
            Row(
                Modifier.fillMaxWidth().heightIn(min = 48.dp).padding(horizontal = 16.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text("Wi-Fi", style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
                SelectionContainer {
                    Text("$address:${info.snapshot.port ?: values.port}", style = MaterialTheme.typography.bodyLarge, color = colors.secondaryText)
                }
            }
        }
    }
}

@Composable
private fun Performance(values: SettingsValues, info: SettingsInfo, actions: SettingsActions) {
    val colors = JetlinkTheme.colors
    var choosing by remember { mutableStateOf(false) }
    val choices = info.processors
    val footer = when {
        values.processor.fellBack(info.accelerator, info.automatic) ->
            "NPU 未接管该模型，因此它运行在 GPU 上。日志（在“帮助”中）说明了原因。" +
                "更改处理器会重新准备模型。"
        info.automatic == Processor.TensorNpu ->
            "自动模式会在 Tensor NPU 上运行模型，首次使用时需要进行准备。" +
                "NPU 无法接管的模型会运行在 GPU 上。更改处理器会重新准备模型。"
        info.snapdragon -> "自动模式当前会在 GPU 上运行模型。更改处理器会重新准备模型。"
        else -> "此手机没有 Jetlink 可用的 NPU，因此模型会运行在 GPU 上。请运行基准测试查看是否能够跟上。"
    }
    FormSection("性能", footer = { FormFooter(footer) }) {
        Box {
            Row(
                Modifier
                    .fillMaxWidth()
                    .clickable(role = Role.DropdownList) { choosing = true }
                    .heightIn(min = 48.dp)
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text("处理器", style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
                Spacer(Modifier.width(12.dp))
                Text(
                    values.processor.summary(info.accelerator, info.automatic),
                    style = MaterialTheme.typography.bodyLarge,
                    color = MaterialTheme.colorScheme.primary,
                )
            }
            DropdownMenu(expanded = choosing, onDismissRequest = { choosing = false }, modifier = Modifier.background(colors.card)) {
                choices.forEach { processor ->
                    DropdownMenuItem(
                        text = { Text(processor.title, fontWeight = if (processor == values.processor) FontWeight.SemiBold else null) },
                        onClick = {
                            choosing = false
                            if (processor != values.processor) actions.update { it.copy(processor = processor) }
                        },
                    )
                }
            }
        }
        if (values.processor.usesQnn) {
            RowDivider()
            SwitchRow(
                "保持 NPU 唤醒", values.keepNpuAwake, { on -> actions.update { it.copy(keepNpuAwake = on) } },
                supporting = "在帧之间让 NPU 保持全速运行。",
            )
        }
        RowDivider()
        SwitchRow(
            "保持 CPU 唤醒", values.keepCpuAwake, { on -> actions.update { it.copy(keepCpuAwake = on) } },
            supporting = "在帧之间保持 CPU 高频运行。",
        )
    }
}

@Composable
private fun About(values: SettingsValues, info: SettingsInfo, actions: SettingsActions) {
    val colors = JetlinkTheme.colors
    val context = LocalContext.current
    // seven taps on Version show or hide the Developer section, as Android's build number does
    var taps by remember { mutableIntStateOf(0) }
    val tapVersion = {
        taps += 1
        if (taps >= DEVELOPER_TAPS) {
            taps = 0
            val on = !values.developer
            actions.update { it.copy(developer = on) }
            Toast.makeText(context, if (on) "开发者设置已开启" else "开发者设置已关闭", Toast.LENGTH_SHORT).show()
        }
    }
    val server = when (info.runState) {
        RunState.Stopped -> "已停止"
        RunState.Starting -> "启动中"
        RunState.Serving -> "运行中"
        is RunState.Failed -> "失败"
    }
    FormSection("关于") {
        ValueRow("版本", info.version, Modifier.clickable(onClick = tapVersion))
        RowDivider()
        ValueRow("运行时", info.runtime?.let { "onnxruntime $it" } ?: "onnxruntime")
        RowDivider()
        ValueRow("芯片", info.chip)
        RowDivider()
        ValueRow("服务", server, valueColor = if (info.runState is RunState.Failed) colors.bad else null)
        RowDivider()
        if (info.runState == RunState.Stopped) {
            ActionRow("启动服务", actions.startServer, color = MaterialTheme.colorScheme.primary, chevron = false)
        } else {
            // a failed server's service still runs: it starts again, it is not started
            ActionRow("重启服务", actions.restartServer, color = MaterialTheme.colorScheme.primary, chevron = false)
            RowDivider()
            ActionRow("停止服务", actions.stopServer, color = colors.bad, chevron = false)
        }
    }
}

private const val DEVELOPER_TAPS = 7

@Preview(showBackground = true, heightDp = 1500)
@Composable
private fun SettingsPreview() {
    JetlinkTheme {
        Column(Modifier.background(JetlinkTheme.colors.grouped)) {
            SettingsContent(
                SettingsValues(developer = true),
                SettingsInfo(
                    snapshot = PreviewData.serving,
                    runState = RunState.Serving,
                    usb = UsbState.Attached,
                    wifi = "192.168.1.23",
                    runtime = "1.29.0",
                    chip = "Snapdragon 8 Gen 3",
                    version = "0.5.0",
                    processors = listOf(Processor.Auto, Processor.Npu, Processor.Gpu, Processor.NpuGpu),
                ),
                SettingsActions(),
            )
        }
    }
}
