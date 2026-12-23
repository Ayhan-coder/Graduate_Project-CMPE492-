package edu.boun.cmpe492.edutermstudio

import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.webkit.JavascriptInterface
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.Locale
import kotlin.concurrent.thread

/**
 * Standalone EduTerm AI Mobile Studio with full PC feature parity:
 * YouTube URL + Local Video/Audio Upload, EVREN Terminology Extraction,
 * Prerequisite Concept Graph (DAG), Socratic Tutor, Cornell Notes,
 * Manimator Animated Explainer + Native TTS, Learner Profile, and EVREN Cloud Settings.
 */
class StudioActivity : AppCompatActivity() {
    private lateinit var webView: WebView
    private var fileCallback: ValueCallback<Array<Uri>>? = null
    private var tts: TextToSpeech? = null
    private var insetsController: WindowInsetsControllerCompat? = null

    @Volatile
    private var insetTop = 0

    @Volatile
    private var insetBottom = 0

    private val filePicker = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        val uris = WebChromeClient.FileChooserParams.parseResult(result.resultCode, result.data)
        fileCallback?.onReceiveValue(uris)
        fileCallback = null
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val engine = tts ?: return@TextToSpeech
                engine.language = Locale.US
                engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String?) = notifyTts(true)
                    override fun onDone(utteranceId: String?) = notifyTts(false)

                    @Deprecated("Deprecated in Java")
                    override fun onError(utteranceId: String?) = notifyTts(false)
                    override fun onStop(utteranceId: String?, interrupted: Boolean) = notifyTts(false)
                })
            }
        }

        WindowCompat.setDecorFitsSystemWindows(window, false)
        insetsController = WindowCompat.getInsetsController(window, window.decorView).apply {
            isAppearanceLightStatusBars = true
            isAppearanceLightNavigationBars = true
        }

        if (BuildConfig.DEBUG) WebView.setWebContentsDebuggingEnabled(true)

        webView = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = true
            settings.allowContentAccess = true
            settings.mediaPlaybackRequiresUserGesture = false
            settings.mixedContentMode = WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE
            webViewClient = object : WebViewClient() {
                override fun shouldInterceptRequest(
                    view: WebView,
                    request: WebResourceRequest
                ): WebResourceResponse? {
                    val uri = request.url ?: return null
                    if (uri.scheme == "https" && uri.host == "eduterm.app") {
                        val path = (uri.path ?: "/mobile_studio.html").trimStart('/').ifEmpty { "mobile_studio.html" }
                        return try {
                            val mime = when {
                                path.endsWith(".html", true) -> "text/html"
                                path.endsWith(".js", true) -> "application/javascript"
                                path.endsWith(".css", true) -> "text/css"
                                path.endsWith(".svg", true) -> "image/svg+xml"
                                path.endsWith(".webp", true) -> "image/webp"
                                path.endsWith(".png", true) -> "image/png"
                                else -> "application/octet-stream"
                            }
                            val encoding = if (mime.startsWith("text/") || mime == "application/javascript" || mime == "image/svg+xml") "UTF-8" else null
                            WebResourceResponse(mime, encoding, assets.open(path))
                        } catch (_: Exception) {
                            null
                        }
                    }
                    return null
                }
            }
            webChromeClient = object : WebChromeClient() {
                override fun onShowFileChooser(
                    view: WebView,
                    callback: ValueCallback<Array<Uri>>,
                    params: FileChooserParams
                ): Boolean {
                    fileCallback?.onReceiveValue(null)
                    fileCallback = callback
                    val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                        addCategory(Intent.CATEGORY_OPENABLE)
                        type = "*/*"
                        putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("video/*", "audio/*"))
                    }
                    filePicker.launch(intent)
                    return true
                }
            }
            addJavascriptInterface(EvrenJsBridge(), "EvrenBridge")
        }

        // The page draws edge-to-edge and consumes safe-area insets through CSS variables;
        // the view itself only pads for the software keyboard while it is visible.
        ViewCompat.setOnApplyWindowInsetsListener(webView) { view, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
            val keyboardOpen = ime.bottom > bars.bottom
            insetTop = bars.top
            insetBottom = if (keyboardOpen) 0 else bars.bottom
            view.setPadding(bars.left, 0, bars.right, if (keyboardOpen) ime.bottom else 0)
            webView.evaluateJavascript(
                "window.__setInsets && window.__setInsets($insetTop, $insetBottom)", null
            )
            insets
        }

        setContentView(webView)

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (webView.canGoBack()) webView.goBack() else finish()
            }
        })

        webView.loadUrl("https://eduterm.app/mobile_studio.html")
    }

    override fun onDestroy() {
        tts?.stop()
        tts?.shutdown()
        super.onDestroy()
    }

    private fun resolveJs(cbId: String, ok: Boolean, payload: String) {
        val quoted = JSONObject.quote(payload)
        runOnUiThread {
            webView.evaluateJavascript("window.__evrenResolve(${JSONObject.quote(cbId)}, $ok, $quoted);", null)
        }
    }

    private fun notifyTts(speaking: Boolean) {
        runOnUiThread {
            if (::webView.isInitialized) {
                webView.evaluateJavascript("window.__onTts && window.__onTts($speaking);", null)
            }
        }
    }

    inner class EvrenJsBridge {
        @JavascriptInterface
        fun fetchYoutubeMeta(cbId: String, ytUrl: String) {
            thread(name = "yt-meta") {
                try {
                    val enc = URLEncoder.encode(ytUrl.trim(), "UTF-8")
                    val conn = (URL("https://www.youtube.com/oembed?url=$enc&format=json").openConnection() as HttpURLConnection).apply {
                        connectTimeout = 10000
                        readTimeout = 10000
                    }
                    val code = conn.responseCode
                    val raw = (if (code in 200..299) conn.inputStream else conn.errorStream)
                        ?.let { BufferedReader(InputStreamReader(it, Charsets.UTF_8)).readText() }.orEmpty()
                    conn.disconnect()
                    if (code !in 200..299) {
                        resolveJs(cbId, false, "Could not fetch YouTube metadata (HTTP $code)")
                    } else {
                        resolveJs(cbId, true, raw)
                    }
                } catch (e: Exception) {
                    resolveJs(cbId, false, e.message ?: e.toString())
                }
            }
        }

        @JavascriptInterface
        fun extractTerms(cbId: String, transcript: String, lang: String, model: String, apiKey: String) {
            thread(name = "evren-extract") {
                try {
                    val res = EvrenApiClient.extractTermsJson(transcript, lang, model, apiKey, BuildConfig.EVREN_BASE_URL)
                    resolveJs(cbId, true, res.toString())
                } catch (e: Exception) {
                    resolveJs(cbId, false, e.message ?: e.toString())
                }
            }
        }

        @JavascriptInterface
        fun socraticChat(
            cbId: String,
            historyJson: String,
            msg: String,
            level: String,
            termsJson: String,
            transcript: String,
            model: String,
            apiKey: String,
        ) {
            thread(name = "evren-chat") {
                try {
                    val res = EvrenApiClient.socraticReply(
                        historyJson, msg, level, termsJson, transcript, model, apiKey, BuildConfig.EVREN_BASE_URL
                    )
                    resolveJs(cbId, true, res.toString())
                } catch (e: Exception) {
                    resolveJs(cbId, false, e.message ?: e.toString())
                }
            }
        }

        @JavascriptInterface
        fun generateManimator(cbId: String, topic: String, lang: String, contextJson: String, model: String, apiKey: String) {
            thread(name = "evren-manimator") {
                try {
                    val res = EvrenApiClient.manimatorScript(
                        topic, lang, contextJson, model, apiKey, BuildConfig.EVREN_BASE_URL
                    )
                    resolveJs(cbId, true, res.toString())
                } catch (e: Exception) {
                    resolveJs(cbId, false, e.message ?: e.toString())
                }
            }
        }

        @JavascriptInterface
        fun speakText(text: String, lang: String) {
            runOnUiThread {
                val engine = tts ?: run {
                    notifyTts(false)
                    return@runOnUiThread
                }
                val locale = if (lang.startsWith("tr", ignoreCase = true)) Locale("tr", "TR") else Locale.US
                val available = engine.setLanguage(locale)
                if (available == TextToSpeech.LANG_MISSING_DATA || available == TextToSpeech.LANG_NOT_SUPPORTED) {
                    engine.language = Locale.US
                }
                val result = engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, "eduterm_tts")
                if (result == TextToSpeech.ERROR) notifyTts(false)
            }
        }

        @JavascriptInterface
        fun stopSpeaking() {
            runOnUiThread {
                tts?.stop()
                notifyTts(false)
            }
        }

        @JavascriptInterface
        fun copyText(text: String) {
            runOnUiThread {
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return@runOnUiThread
                cm.setPrimaryClip(ClipData.newPlainText("EduTerm", text))
            }
        }

        @JavascriptInterface
        fun setChromeColors(bgHex: String, dark: Boolean) {
            runOnUiThread {
                try {
                    webView.setBackgroundColor(Color.parseColor(bgHex))
                } catch (_: Exception) {
                }
                insetsController?.isAppearanceLightStatusBars = !dark
                insetsController?.isAppearanceLightNavigationBars = !dark
            }
        }

        @JavascriptInterface
        fun getInsets(): String = JSONObject().put("top", insetTop).put("bottom", insetBottom).toString()

        @JavascriptInterface
        fun pingEvren(cbId: String, model: String, apiKey: String) {
            thread(name = "evren-ping") {
                try {
                    val res = EvrenApiClient.ping(model, apiKey, BuildConfig.EVREN_BASE_URL)
                    resolveJs(cbId, true, res.toString())
                } catch (e: Exception) {
                    resolveJs(cbId, false, e.message ?: e.toString())
                }
            }
        }
    }
}
