package io.zoompilot.jetlink.server

/**
 * libjetlink.so: the jetlink server in Swift, the same code the iPhone and
 * Mac apps run (JetlinkKit/Sources/JetlinkAndroid/Bridge.swift). Strings in
 * and out, JSON where there is structure. The calls that wait (command,
 * snapshot, logs) belong on a background thread.
 */
object Native {
    init {
        System.loadLibrary("jetlink")
    }

    /** Starts the server; null, or why it could not start. */
    external fun start(config: String): String?

    /** Stops the server and releases the engine. */
    external fun stop()

    /** One control command, `{"cmd": "prepare", ...}`; returns its reply. Blocks. */
    external fun command(command: String): String

    /** The app's state once its version passes [after], or after [timeoutMs]; empty when nothing changed. Blocks. */
    external fun snapshot(after: Long, timeoutMs: Int): String

    /** Log lines numbered after [after]: `{"next": n, "lines": [...]}`. */
    external fun logs(after: Long): String

    /**
     * The comma's gadget, opened with its vendor interface claimed: the
     * connection's file descriptor and the bulk endpoints' addresses. Null
     * or an error.
     */
    external fun usbAttach(fd: Int, inEndpoint: Int, outEndpoint: Int): String?

    /** The gadget is going; returns once nothing uses the descriptor. */
    external fun usbDetach()

    /** "nominal", "fair", "serious" or "critical", for the benchmark's reports. */
    external fun reportThermal(label: String)

    /**
     * Road polylines as JSON [[[lat, lon], ...], ...] around a fix, for the
     * n16 nav_map input; rendered and staged on the Swift side.
     */
    external fun navMap(roads: String, route: String, latitude: Double, longitude: Double, headingDegrees: Double)

    /**
     * Route manoeuvres as JSON [{type, modifier, distance}, ...] and how
     * far along the route the phone is, for the n16 navigation input.
     */
    external fun navigation(maneuvers: String, traveled: Double)

    /** No route: the navigation input goes back to zeros. */
    external fun navigationClear()

    /** No fresh map: the nav_map input goes back to zeros. */
    external fun navMapClear()

    /** The Settings switch for feeding nav_map at all. */
    external fun navMapEnabled(enabled: Boolean)

    /** The onnxruntime version, for Settings before the server has said it. */
    external fun runtimeVersion(): String
}
