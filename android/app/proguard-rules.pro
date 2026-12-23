# The JNI functions in libjetlink.so are found by name.
-keep class io.zoompilot.jetlink.server.Native { *; }
# kotlinx.serialization keeps what its plugin generates.
-keepattributes *Annotation*, InnerClasses
# Amap SDK: JNI and reflection into its own namespaces; without these
# a release build crashes on first location/route/navi call.
-keep class com.amap.** { *; }
-keep class com.autonavi.** { *; }
-keep class com.amap.location.** { *; }
-keep class com.amap.api.col.** { *; }
-dontwarn com.amap.**
-dontwarn com.autonavi.**
-dontwarn com.alibaba.**
