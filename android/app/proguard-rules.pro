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
# The Amap navi SDK's inner voice is Alibaba NUI: its native library
# calls back into these by name, and R8 stripped them, crashing with
# NoSuchMethodError NativeNui.onFileTransEventCallback_ on first use.
-keep class com.alibaba.idst.nui.** { *; }
-keep class com.amap.api.** { *; }
# Official Amap keep list (navi/location/search docs).
-keep class com.amap.api.location.** { *; }
-keep class com.amap.api.navi.** { *; }
-keep class com.amap.api.maps.** { *; }
-keep class com.amap.api.services.** { *; }
-keep class com.autonavi.aps.amapapi.model.** { *; }
