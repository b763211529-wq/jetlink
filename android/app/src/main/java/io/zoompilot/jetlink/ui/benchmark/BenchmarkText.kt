package io.zoompilot.jetlink.ui.benchmark

import io.zoompilot.jetlink.server.BenchReport
import io.zoompilot.jetlink.server.RunState
import io.zoompilot.jetlink.server.Snapshot
import io.zoompilot.jetlink.settings.Chip
import io.zoompilot.jetlink.ui.Format
import io.zoompilot.jetlink.ui.Thermal
import io.zoompilot.jetlink.ui.Tone
import io.zoompilot.jetlink.ui.Verdict

/** The Benchmark tab's words, as plain functions of the state. */
object BenchmarkText {
    /** Why a run cannot start now, in a sentence; null when it can. The server refuses the same things. */
    fun blocker(serving: Boolean, modelLoaded: Boolean, commaConnected: Boolean): String? = when {
        !serving -> "服务未运行。"
        !modelLoaded -> "请先加载模型。"
        commaConnected -> "请先断开 comma 设备。"
        else -> null
    }

    fun blocker(runState: RunState, snapshot: Snapshot): String? =
        blocker(runState == RunState.Serving, loadedSha(snapshot) != null, snapshot.connected)

    /** The model a benchmark would run: the engine's, once it is ready. */
    fun loadedSha(snapshot: Snapshot): String? = snapshot.engine.sha256?.takeIf { snapshot.engine.state == "ready" }

    /** A benchmark that has not finished. */
    fun running(snapshot: Snapshot): Boolean = snapshot.benchmark?.state == "running"

    /** The line under the verdict: what it means, or that no frame finished. */
    fun verdictDetail(report: BenchReport, verdict: Verdict): String =
        if (report.frames == 0 && verdict == Verdict.Slow) "${Format.clock(report.seconds)} 内未完成任何一帧。" else verdict.detail

    /** "1:00 at 20 Hz", under the frame count. */
    fun framesNote(report: BenchReport): String = "${Format.clock(report.seconds)}，20 Hz"

    fun overNote(report: BenchReport): String =
        if (report.over35 > 0) "${Format.integer(report.over35)} 帧超过 35 ms" else "无超过 35 ms"

    /** "Throughout", or where the temperature started: "From normal". */
    fun thermalNote(report: BenchReport): String =
        if (report.thermalAtStart == report.thermalAtEnd) "全程" else "起始为 ${Thermal.of(report.thermalAtStart).title.lowercase()}"

    /** "Snapdragon 8 Gen 3 · NPU v75". */
    fun chipLine(name: String, hexagon: Int?): String = listOfNotNull(name, hexagon?.let { "NPU v$it" }).joinToString(" · ")

    /** How well this phone should do, before a benchmark says for sure. */
    fun expectation(expectation: Chip.Expectation): Pair<String, Tone> = when (expectation) {
        Chip.Expectation.Recommended -> "应该跟得上" to Tone.Good
        Chip.Expectation.Possible -> "可能跟得上" to Tone.Warning
        Chip.Expectation.TooOld -> "NPU 过旧" to Tone.Bad
        Chip.Expectation.Unmeasured -> "尚未测量" to Tone.Warning
    }
}
