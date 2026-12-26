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
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.concurrent.thread

/**
 * Standalone EduTerm AI Mobile Studio with full PC feature parity:
 * YouTube URL + Local Video/Audio Upload, EVREN Terminology Extraction,
 * Prerequisite Concept Graph (DAG), Socratic Tutor, Cornell Notes,
 * Manimator Animated Explainer + Native TTS, Learner Profile, and EVREN Cloud Settings.
 */
class StudioActivity : AppCompatActivity() {
    companion object {
        private const val PREFS_NAME = "eduterm_quota_prefs"
        private const val KEY_QUOTA_DAY = "quota_day"
        private const val KEY_QUOTA_USED = "quota_used"
        private const val FREE_DAILY_LIMIT = 15
    }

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

    private fun todayKey(): String = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())

    @Synchronized
    private fun getQuotaState(): JSONObject {
        val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val today = todayKey()
        val savedDay = prefs.getString(KEY_QUOTA_DAY, "") ?: ""
        val used = if (savedDay == today) prefs.getInt(KEY_QUOTA_USED, 0) else 0
        if (savedDay != today) {
            prefs.edit().putString(KEY_QUOTA_DAY, today).putInt(KEY_QUOTA_USED, 0).apply()
        }
        val remaining = maxOf(0, FREE_DAILY_LIMIT - used)
        return JSONObject()
            .put("used", used)
            .put("limit", FREE_DAILY_LIMIT)
            .put("remaining", remaining)
    }

    @Synchronized
    private fun tryConsumeQuota(apiKey: String): Boolean {
        if (apiKey.trim().isNotEmpty()) return true // Unlimited with user's own API key
        val state = getQuotaState()
        val used = state.getInt("used")
        if (used >= FREE_DAILY_LIMIT) return false
        val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        prefs.edit().putString(KEY_QUOTA_DAY, todayKey()).putInt(KEY_QUOTA_USED, used + 1).apply()
        notifyQuota()
        return true
    }

    private fun notifyQuota() {
        val payload = JSONObject.quote(getQuotaState().toString())
        runOnUiThread {
            if (::webView.isInitialized) {
                webView.evaluateJavascript("window.__onQuota && window.__onQuota($payload);", null)
            }
        }
    }

    private fun extractYoutubeId(url: String): String {
        val patterns = listOf(
            Regex("[?&]v=([A-Za-z0-9_-]{11})"),
            Regex("youtu\\.be/([A-Za-z0-9_-]{11})"),
            Regex("youtube\\.com/(?:embed|shorts|live)/([A-Za-z0-9_-]{11})")
        )
        for (p in patterns) {
            val m = p.find(url)
            if (m != null) return m.groupValues[1]
        }
        return ""
    }

    private fun unescapeXml(s: String): String = s
        .replace(Regex("<[^>]+>"), " ")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace(Regex("\\s+"), " ")
        .trim()

    private fun fetchYoutubeTranscript(videoId: String): Pair<String, String>? {
        return try {
            val payload = JSONObject()
                .put("videoId", videoId)
                .put(
                    "context",
                    JSONObject().put(
                        "client",
                        JSONObject()
                            .put("clientName", "ANDROID")
                            .put("clientVersion", "20.10.38")
                    )
                )
            val conn = (URL("https://www.youtube.com/youtubei/v1/player").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 8000
                readTimeout = 8000
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("User-Agent", "com.google.android.youtube/20.10.38")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload.toString()) }
            val code = conn.responseCode
            val raw = (if (code in 200..299) conn.inputStream else null)
                ?.let { BufferedReader(InputStreamReader(it, Charsets.UTF_8)).readText() }.orEmpty()
            conn.disconnect()
            if (raw.isEmpty()) return null

            val tracks: JSONArray = JSONObject(raw)
                .optJSONObject("captions")
                ?.optJSONObject("playerCaptionsTracklistRenderer")
                ?.optJSONArray("captionTracks") ?: return null
            if (tracks.length() == 0) return null

            // Prefer manual tr/en, then auto tr/en, then first available
            var chosen: JSONObject? = null
            var bestScore = -1
            for (i in 0 until tracks.length()) {
                val tr = tracks.optJSONObject(i) ?: continue
                val lang = tr.optString("languageCode", "").lowercase()
                val isAsr = tr.optString("kind", "") == "asr"
                val score = when {
                    (lang.startsWith("tr") || lang.startsWith("en")) && !isAsr -> 4
                    lang.startsWith("tr") || lang.startsWith("en") -> 3
                    !isAsr -> 2
                    else -> 1
                }
                if (score > bestScore) {
                    bestScore = score
                    chosen = tr
                }
            }
            val trackUrl = chosen?.optString("baseUrl", "").orEmpty()
            val langCode = chosen?.optString("languageCode", "").orEmpty().lowercase()
            if (trackUrl.isEmpty()) return null

            val c2 = (URL(trackUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 8000
                readTimeout = 8000
                setRequestProperty("User-Agent", "com.google.android.youtube/20.10.38")
            }
            val xml = (if (c2.responseCode in 200..299) c2.inputStream else null)
                ?.let { BufferedReader(InputStreamReader(it, Charsets.UTF_8)).readText() }.orEmpty()
            c2.disconnect()
            if (xml.isEmpty()) return null

            val sb = StringBuilder()
            val pRegex = Regex("<p\\b[^>]*\\bt=\"(\\d+)\"[^>]*>([\\s\\S]*?)</p>")
            val matches = pRegex.findAll(xml).toList()
            if (matches.isNotEmpty()) {
                for (m in matches) {
                    val ms = m.groupValues[1].toLongOrNull() ?: 0L
                    val txt = unescapeXml(m.groupValues[2])
                    if (txt.isEmpty()) continue
                    val sec = ms / 1000
                    val mm = sec / 60
                    val ss = sec % 60
                    sb.append(String.format(Locale.US, "[%02d:%02d] %s\n", mm, ss, txt))
                    if (sb.length > 14000) break
                }
            } else {
                val tRegex = Regex("<text\\b[^>]*\\bstart=\"([0-9.]+)\"[^>]*>([\\s\\S]*?)</text>")
                for (m in tRegex.findAll(xml)) {
                    val sec = m.groupValues[1].toDoubleOrNull()?.toLong() ?: 0L
                    val txt = unescapeXml(m.groupValues[2])
                    if (txt.isEmpty()) continue
                    sb.append(String.format(Locale.US, "[%02d:%02d] %s\n", sec / 60, sec % 60, txt))
                    if (sb.length > 14000) break
                }
            }
            val out = sb.toString().trim()
            if (out.length < 20) null else Pair(out, if (langCode.startsWith("tr")) "tr" else if (langCode.startsWith("en")) "en" else "auto")
        } catch (_: Exception) {
            null
        }
    }

    inner class EvrenJsBridge {
        @JavascriptInterface
        fun fetchYoutubeMeta(cbId: String, ytUrl: String) {
            thread(name = "yt-meta") {
                try {
                    val cleanUrl = ytUrl.trim()
                    val enc = URLEncoder.encode(cleanUrl, "UTF-8")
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
                        return@thread
                    }
                    val obj = JSONObject(raw)
                    val vid = extractYoutubeId(cleanUrl)
                    if (vid.isNotEmpty()) {
                        val cap = fetchYoutubeTranscript(vid)
                        if (cap != null) {
                            obj.put("transcript", cap.first)
                            obj.put("transcript_lang", cap.second)
                        }
                    }
                    resolveJs(cbId, true, obj.toString())
                } catch (e: Exception) {
                    resolveJs(cbId, false, e.message ?: e.toString())
                }
            }
        }

        @JavascriptInterface
        fun extractTerms(cbId: String, transcript: String, lang: String, model: String, apiKey: String) {
            thread(name = "evren-extract") {
                if (!tryConsumeQuota(apiKey)) {
                    resolveJs(cbId, false, "QUOTA_EXCEEDED")
                    return@thread
                }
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
                if (!tryConsumeQuota(apiKey)) {
                    resolveJs(cbId, false, "QUOTA_EXCEEDED")
                    return@thread
                }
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
                if (!tryConsumeQuota(apiKey)) {
                    resolveJs(cbId, false, "QUOTA_EXCEEDED")
                    return@thread
                }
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
        fun getQuota(): String = getQuotaState().toString()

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
