package io.zoompilot.jetlink.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import io.zoompilot.jetlink.ui.JetlinkTheme
import io.zoompilot.jetlink.ui.components.ActionRow
import io.zoompilot.jetlink.ui.components.CardSpacing
import io.zoompilot.jetlink.ui.components.FormFooter
import io.zoompilot.jetlink.ui.components.FormSection
import io.zoompilot.jetlink.ui.components.PushedScreen
import io.zoompilot.jetlink.ui.components.RowDivider

private const val GUIDE = "https://github.com/zoompilot/jetlink/blob/main/docs/android-app.md#connect-the-comma"

private val steps = listOf(
    "在 comma 上，将 Jetlink 设置为 USB、offroad 模式。",
    "将支持供电直通的 USB 3 集线器插入手机。",
    "用 USB-A 转 USB-C 数据线将集线器连接到 comma。",
    "将充电器插入集线器。",
    "当 Android 弹出提示时，点击“确定”并勾选“始终打开”。",
    "等待显示“已连接”。",
)

private val notes = listOf(
    "一加、OPPO 和 realme：在“设置”中开启 OTG 连接。",
    "只要通知仍在显示，屏幕关闭后 Jetlink 也会继续运行。",
)

/** How the comma and the phone meet, in a few steps for a reader standing at the car. */
@Composable
fun ConnectHelpScreen(back: () -> Unit) {
    val uriHandler = LocalUriHandler.current
    PushedScreen("连接 comma 设备", back) { padding ->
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
                null,
                footer = { FormFooter("也可以使用 USB-C OTG 转接器代替集线器，但这样手机不会充电。") },
            ) {
                steps.forEachIndexed { index, step ->
                    if (index > 0) RowDivider()
                    Step(index + 1, step)
                }
            }
            FormSection(
                "使用提示",
                footer = { FormFooter("每一段链路都必须是 USB 3：手机、集线器和线缆。USB 2 会让每帧的处理时间更少。") },
            ) {
                notes.forEachIndexed { index, note ->
                    if (index > 0) RowDivider()
                    Text(note, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp))
                }
            }
            FormSection(null) {
                ActionRow("了解更多", { runCatching { uriHandler.openUri(GUIDE) } }, color = MaterialTheme.colorScheme.primary, chevron = false)
            }
        }
    }
}

@Composable
private fun Step(number: Int, text: String) {
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp).semantics(mergeDescendants = true) {},
        verticalAlignment = Alignment.Top,
    ) {
        Text(
            number.toString(),
            style = MaterialTheme.typography.bodyLarge,
            fontWeight = FontWeight.SemiBold,
            color = JetlinkTheme.colors.secondaryText,
            textAlign = TextAlign.End,
            modifier = Modifier.width(18.dp),
        )
        Text(text, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.padding(start = 12.dp))
    }
}

@Preview(showBackground = true, heightDp = 800)
@Composable
private fun ConnectHelpPreview() {
    JetlinkTheme { ConnectHelpScreen(back = {}) }
}
