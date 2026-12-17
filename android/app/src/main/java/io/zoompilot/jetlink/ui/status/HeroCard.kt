package io.zoompilot.jetlink.ui.status

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Build
import androidx.compose.material.icons.filled.Cable
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.StopCircle
import androidx.compose.material.icons.filled.Usb
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material.icons.outlined.Inventory2
import androidx.compose.material.icons.outlined.ReportProblem
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import io.zoompilot.jetlink.server.Engine
import io.zoompilot.jetlink.server.Stats
import io.zoompilot.jetlink.ui.Format
import io.zoompilot.jetlink.ui.JetlinkTheme
import io.zoompilot.jetlink.ui.Room
import io.zoompilot.jetlink.ui.components.EmptyState
import io.zoompilot.jetlink.ui.components.FigureRow
import io.zoompilot.jetlink.ui.components.HeadroomRing
import io.zoompilot.jetlink.ui.components.SummaryCard
import io.zoompilot.jetlink.ui.components.cardBackground
import io.zoompilot.jetlink.usb.UsbState

/** What the Status tab's buttons do, handed down from the screen. */
class StatusActions(
    val useDefault: () -> Unit = {},
    val openModels: () -> Unit = {},
    val retry: () -> Unit = {},
    val start: () -> Unit = {},
    val refreshCatalog: () -> Unit = {},
    val askUsb: () -> Unit = {},
)

/**
 * The main card: the headroom while the comma is served, and otherwise
 * whatever stands between the comma and the big model.
 */
@Composable
fun HeroCard(state: StatusState, modifier: Modifier = Modifier, compact: Boolean = false, actions: StatusActions = StatusActions()) {
    when (val hero = state.hero) {
        is StatusState.Hero.Budget -> Headroom(hero.stats, modifier, compact)
        is StatusState.Hero.Progress -> Progress(hero.engine, state.modelName, modifier)
        StatusState.Hero.Waiting ->
            if (state.usb == UsbState.NeedsPermission) {
                AllowUsb(modifier, compact, actions.askUsb)
            } else {
                Waiting(state.waitingDescription, modifier, compact)
            }
        StatusState.Hero.NoModel -> NoModel(state, modifier, compact, actions)
        is StatusState.Hero.Failed -> Failed(hero.model, modifier, compact, actions.retry)
        StatusState.Hero.Stopped ->
            EmptyState(Icons.Filled.StopCircle, "Jetlink 已停止", modifier, compact = compact) {
                Button(onClick = actions.start) { Text("开始") }
            }
    }
}

@Composable
private fun Headroom(stats: Stats?, modifier: Modifier, compact: Boolean) {
    val colors = JetlinkTheme.colors
    val p99 = stats?.servedMs?.p99
    val tint = p99?.let { colors.tone(Room.forP99(it).tone) } ?: colors.secondaryText
    SummaryCard("性能余量", Icons.Filled.Speed, tint, modifier, trailing = "最近 10 秒") {
        Column(
            Modifier.fillMaxWidth(),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(if (compact) 12.dp else 20.dp),
        ) {
            HeadroomRing(
                p99,
                Modifier.widthIn(max = if (compact) 180.dp else 290.dp).fillMaxWidth(),
                lineWidth = if (compact) 14.dp else 22.dp,
                compact = compact,
            )
            FigureRow(
                listOf(
                    Triple("P99", p99, Color.Unspecified),
                    Triple("最大值", stats?.servedMs?.max, Color.Unspecified),
                ),
            )
        }
    }
}

@Composable
private fun Progress(engine: Engine, modelName: String?, modifier: Modifier) {
    val colors = JetlinkTheme.colors
    val title = if (engine.state == "loading") "加载中" else "准备中"
    SummaryCard(title, Icons.Filled.Build, colors.info, modifier, trailing = Format.progressAmount(engine.frac, engine.msg)) {
        Text(modelName ?: "模型", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
        // a step with no estimate moves rather than sit at 0%
        if (engine.frac > 0) {
            LinearProgressIndicator(
                progress = { engine.frac.coerceIn(0.0, 1.0).toFloat() },
                modifier = Modifier.fillMaxWidth(),
                color = colors.info,
                trackColor = colors.info.copy(alpha = 0.2f),
            )
        } else {
            LinearProgressIndicator(Modifier.fillMaxWidth(), color = colors.info, trackColor = colors.info.copy(alpha = 0.2f))
        }
        Text(Format.stageName(engine.stage), style = MaterialTheme.typography.bodyMedium, color = colors.secondaryText)
    }
}

@Composable
private fun Waiting(description: String, modifier: Modifier, compact: Boolean) {
    val pulse = rememberInfiniteTransition(label = "waiting").animateFloat(
        initialValue = 1f,
        targetValue = 0.35f,
        animationSpec = infiniteRepeatable(tween(1000, easing = LinearEasing), RepeatMode.Reverse),
        label = "pulse",
    )
    EmptyState(
        Icons.Filled.Cable,
        "等待 comma 连接",
        modifier,
        description = description,
        compact = compact,
        iconAlpha = { pulse.value },
    )
}

/** Android has not let Jetlink use the comma yet. */
@Composable
fun AllowUsb(modifier: Modifier = Modifier, compact: Boolean = false, askAgain: () -> Unit) {
    EmptyState(
        Icons.Filled.Usb,
        "允许 USB 访问",
        modifier,
        description = "当 Android 询问时点按“确定”，并勾选“始终允许”。",
        compact = compact,
    ) {
        Button(onClick = askAgain) { Text("再次请求") }
    }
}

@Composable
private fun NoModel(state: StatusState, modifier: Modifier, compact: Boolean, actions: StatusActions) {
    val unavailable = state.catalogUnavailable
    EmptyState(
        Icons.Outlined.Inventory2,
        "无模型",
        modifier,
        description = if (unavailable) "无法加载模型，请检查网络连接。" else "使用前请先获取模型。",
        compact = compact,
    ) {
        if (unavailable) {
            OutlinedButton(onClick = actions.refreshCatalog) { Text("重试") }
        } else {
            val row = state.defaultModel
            if (row != null && row.canUse) {
                Button(onClick = actions.useDefault) { Text("获取 ${row.displayName}") }
            }
            TextButton(onClick = actions.openModels) { Text("浏览模型") }
        }
    }
}

/** What went wrong, in a line; the error itself is in Logs. */
@Composable
private fun Failed(model: Boolean, modifier: Modifier, compact: Boolean, retry: () -> Unit) {
    EmptyState(
        Icons.Outlined.ReportProblem,
        if (model) "模型加载失败" else "Jetlink 已停止",
        modifier,
        description = if (model) "无法准备该模型，详情请查看日志。" else "详情请查看日志。",
        compact = compact,
    ) {
        OutlinedButton(onClick = retry) { Text("重试") }
    }
}

/** A line of trouble above the cards: Android's reason the comma could not be opened. */
@Composable
fun WarningBanner(text: String, modifier: Modifier = Modifier) {
    val colors = JetlinkTheme.colors
    Row(
        modifier.fillMaxWidth().cardBackground().padding(14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Icons.Filled.Warning, contentDescription = null, tint = colors.warning, modifier = Modifier.size(20.dp))
        Spacer(Modifier.width(10.dp))
        Text(text, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
    }
}
