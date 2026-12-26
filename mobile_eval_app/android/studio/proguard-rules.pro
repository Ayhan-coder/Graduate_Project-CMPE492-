# Keep WebView @JavascriptInterface methods intact under R8 minification
-keepclassmembers class * {
    @android.webkit.JavascriptInterface <methods>;
}
-keepattributes *Annotation*
-keep class edu.boun.cmpe492.edutermstudio.StudioActivity$EvrenJsBridge { *; }
