package edu.boun.cmpe492.edutermstudio

import android.Manifest
import android.app.DownloadManager
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.http.SslError
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.webkit.CookieManager
import android.webkit.PermissionRequest
import android.webkit.SslErrorHandler
import android.webkit.URLUtil
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import java.io.IOException
import java.net.URLEncoder
import kotlin.concurrent.thread

class StudioActivity : AppCompatActivity() {
    private companion object {
        const val STUDIO_PORT = 17860
        const val STUDIO_URL = "http://localhost:$STUDIO_PORT/"
        const val PAIR_PATH = "/__eduterm_pair"
    }

    private lateinit var root: FrameLayout
    private lateinit var webView: WebView
    private lateinit var connectionError: View
    private lateinit var connectionTitle: TextView
    private lateinit var connectionDetail: TextView
    private var studioUrl = STUDIO_URL
    private var selectedFiles: ValueCallback<Array<Uri>>? = null
    private var cameraRequest: PermissionRequest? = null
    private var fullScreenView: View? = null
    private var fullScreenCallback: WebChromeClient.CustomViewCallback? = null

    private val filePicker = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        val files = WebChromeClient.FileChooserParams.parseResult(result.resultCode, result.data)
            ?.filter { it.scheme == "content" }
            ?.toTypedArray()
        selectedFiles?.onReceiveValue(files?.takeIf { it.isNotEmpty() })
        selectedFiles = null
    }

    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        cameraRequest?.let { request ->
            if (granted) request.grant(arrayOf(PermissionRequest.RESOURCE_VIDEO_CAPTURE)) else request.deny()
        }
        cameraRequest = null
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        studioUrl = savedInstanceState?.getString("studioUrl") ?: defaultStudioUrl()

        WindowCompat.setDecorFitsSystemWindows(window, false)
        val windowController = WindowCompat.getInsetsController(window, window.decorView)
        windowController.isAppearanceLightStatusBars = true
        windowController.isAppearanceLightNavigationBars = true
        root = FrameLayout(this).apply { setBackgroundColor(Color.rgb(245, 246, 250)) }
        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val padding = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout() or WindowInsetsCompat.Type.ime()
            )
            view.setPadding(padding.left, padding.top, padding.right, padding.bottom)
            insets
        }

        WebView.setWebContentsDebuggingEnabled(applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0)
        webView = createWebView()
        connectionError = createConnectionError().also { it.isVisible = false }
        root.addView(webView, FrameLayout.LayoutParams(-1, -1))
        root.addView(connectionError, FrameLayout.LayoutParams(-1, -1))
        setContentView(root)

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                when {
                    fullScreenView != null -> exitFullScreen()
                    webView.canGoBack() -> webView.goBack()
                    else -> finish()
                }
            }
        })

        if (savedInstanceState == null || webView.restoreState(savedInstanceState) == null) {
            if (studioUrl != STUDIO_URL && CookieManager.getInstance().getCookie(studioUrl).isNullOrEmpty()) {
                showConnectionError(R.string.pairing_required)
            } else {
                webView.loadUrl(studioUrl)
            }
        }
    }

    private fun createWebView() = WebView(this).apply {
        // The top-level site is the paired EduTerm server. No JavaScript interface is exposed.
        settings.javaScriptEnabled = true
        settings.domStorageEnabled = true
        settings.allowFileAccess = false
        settings.allowContentAccess = false
        settings.mixedContentMode = WebSettings.MIXED_CONTENT_NEVER_ALLOW

        webViewClient = object : WebViewClient() {
            override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                if (!request.isForMainFrame || isStudioOrigin(request.url)) return false
                if (request.hasGesture() && request.url.scheme == "https") {
                    try {
                        startActivity(Intent(Intent.ACTION_VIEW, request.url))
                    } catch (_: ActivityNotFoundException) {
                        // An emulator may have no external browser installed.
                    }
                }
                return true
            }

            override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
                if (!request.isForMainFrame) return
                showConnectionError(if (error.errorCode == ERROR_FAILED_SSL_HANDSHAKE)
                    R.string.pairing_tls_error else connectionHint())
            }

            override fun onReceivedHttpError(view: WebView, request: WebResourceRequest, response: WebResourceResponse) {
                if (!request.isForMainFrame) return
                val detail = when {
                    response.statusCode == 401 && request.url.path == PAIR_PATH -> R.string.pairing_invalid
                    response.statusCode == 401 -> R.string.pairing_required
                    response.statusCode == 502 -> R.string.desktop_unavailable
                    else -> connectionHint()
                }
                showConnectionError(detail)
            }

            override fun onReceivedSslError(view: WebView, handler: SslErrorHandler, error: SslError) {
                handler.cancel()
                if (error.url == view.url || error.url == view.originalUrl) {
                    showConnectionError(R.string.pairing_tls_error)
                }
            }
        }

        webChromeClient = object : WebChromeClient() {
            override fun onShowFileChooser(
                view: WebView,
                callback: ValueCallback<Array<Uri>>,
                params: FileChooserParams
            ): Boolean {
                if (!isStudioOrigin(Uri.parse(view.url.orEmpty())) || selectedFiles != null) return false
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    val acceptTypes = params.acceptTypes.flatMap { it.split(",") }
                        .map(String::trim)
                        .mapNotNull { type ->
                            when {
                                '/' in type -> type
                                type.startsWith(".") -> android.webkit.MimeTypeMap.getSingleton()
                                    .getMimeTypeFromExtension(type.drop(1))
                                else -> null
                            }
                        }.distinct()
                    type = acceptTypes.singleOrNull() ?: "*/*"
                    if (acceptTypes.size > 1) putExtra(Intent.EXTRA_MIME_TYPES, acceptTypes.toTypedArray())
                }
                selectedFiles = callback
                try {
                    filePicker.launch(intent)
                } catch (_: ActivityNotFoundException) {
                    selectedFiles = null
                    callback.onReceiveValue(null)
                }
                return true
            }

            override fun onPermissionRequest(request: PermissionRequest) {
                if (!isStudioOrigin(request.origin) ||
                    PermissionRequest.RESOURCE_VIDEO_CAPTURE !in request.resources ||
                    cameraRequest != null
                ) {
                    request.deny()
                } else if (ContextCompat.checkSelfPermission(this@StudioActivity, Manifest.permission.CAMERA)
                    == PackageManager.PERMISSION_GRANTED
                ) {
                    request.grant(arrayOf(PermissionRequest.RESOURCE_VIDEO_CAPTURE))
                } else {
                    cameraRequest = request
                    cameraPermission.launch(Manifest.permission.CAMERA)
                }
            }

            override fun onPermissionRequestCanceled(request: PermissionRequest) {
                if (request == cameraRequest) cameraRequest = null
            }

            override fun onShowCustomView(view: View, callback: CustomViewCallback) {
                if (fullScreenView != null) {
                    callback.onCustomViewHidden()
                    return
                }
                fullScreenView = view
                fullScreenCallback = callback
                root.addView(view, FrameLayout.LayoutParams(-1, -1))
                webView.isVisible = false
                WindowCompat.getInsetsController(window, root).hide(WindowInsetsCompat.Type.systemBars())
            }

            override fun onHideCustomView() = exitFullScreen()
        }

        setDownloadListener { url, userAgent, disposition, mimeType, _ ->
            val uri = Uri.parse(url)
            if (isStudioOrigin(uri)) enqueueDownload(uri, userAgent, disposition, mimeType)
        }
    }

    private fun defaultStudioUrl() = BuildConfig.PHONE_STUDIO_URL.ifBlank { STUDIO_URL }

    private fun isStudioOrigin(uri: Uri): Boolean {
        val origin = Uri.parse(studioUrl)
        return uri.scheme == origin.scheme && uri.host == origin.host && uri.port == origin.port && uri.userInfo == null
    }

    private fun createConnectionError(): View = ScrollView(this).apply {
        isFillViewport = true
        addView(LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            val inset = (resources.displayMetrics.density * 24).toInt()
            setPadding(inset, inset, inset, inset)
            connectionTitle = TextView(context).apply {
                textSize = 24f
                gravity = Gravity.CENTER
            }
            addView(connectionTitle)
            connectionDetail = TextView(context).apply {
                gravity = Gravity.CENTER
                setPadding(0, inset / 2, 0, inset)
            }
            addView(connectionDetail)
            if (BuildConfig.PHONE_STUDIO_URL.isNotEmpty()) {
                addView(TextView(context).apply {
                    text = BuildConfig.PHONE_STUDIO_URL.removeSuffix("/")
                    gravity = Gravity.CENTER
                })
                val code = EditText(context).apply {
                    setHint(R.string.pairing_code)
                    inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
                    setSingleLine()
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                        importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO
                    }
                    isSaveEnabled = false
                }
                addView(code, LinearLayout.LayoutParams(-1, -2))
                addView(Button(context).apply {
                    setText(R.string.pairing_connect)
                    setOnClickListener {
                        val value = code.text.toString().trim()
                        if (value.isEmpty()) {
                            code.error = getString(R.string.pairing_code_required)
                        } else {
                            code.text.clear()
                            ContextCompat.getSystemService(context, android.view.inputmethod.InputMethodManager::class.java)
                                ?.hideSoftInputFromWindow(code.windowToken, 0)
                            studioUrl = BuildConfig.PHONE_STUDIO_URL
                            showPage()
                            val body = "code=" + URLEncoder.encode(value, Charsets.UTF_8.name())
                            webView.postUrl(studioUrl.trimEnd('/') + PAIR_PATH, body.toByteArray())
                        }
                    }
                })
            }
            addView(Button(context).apply {
                setText(if (BuildConfig.PHONE_STUDIO_URL.isEmpty()) R.string.retry else R.string.retry_wifi)
                setOnClickListener { connect(defaultStudioUrl()) }
            })
            if (BuildConfig.PHONE_STUDIO_URL.isNotEmpty()) {
                addView(Button(context).apply {
                    setText(R.string.connect_usb)
                    setOnClickListener { connect(STUDIO_URL) }
                })
            }
        }, FrameLayout.LayoutParams(-1, -2, Gravity.CENTER))
    }

    private fun connect(url: String) {
        studioUrl = url
        showPage()
        webView.loadUrl(url)
    }

    private fun connectionHint() =
        if (studioUrl == STUDIO_URL) R.string.connection_detail else R.string.pairing_network_error

    private fun showConnectionError(detail: Int = connectionHint()) {
        connectionTitle.setText(if (detail == R.string.pairing_required || detail == R.string.pairing_invalid)
            R.string.pairing_title else R.string.connection_title)
        connectionDetail.setText(detail)
        webView.isVisible = false
        connectionError.isVisible = true
    }

    private fun showPage() {
        connectionError.isVisible = false
        webView.isVisible = true
    }

    private fun exitFullScreen() {
        val view = fullScreenView ?: return
        root.removeView(view)
        fullScreenView = null
        fullScreenCallback?.onCustomViewHidden()
        fullScreenCallback = null
        webView.isVisible = true
        WindowCompat.getInsetsController(window, root).show(WindowInsetsCompat.Type.systemBars())
    }

    private fun enqueueDownload(uri: Uri, userAgent: String?, disposition: String?, mimeType: String?) {
        val filename = URLUtil.guessFileName(uri.toString(), disposition, mimeType)
        if (uri.scheme == "https") {
            val app = applicationContext
            val cookie = CookieManager.getInstance().getCookie(uri.toString())
            Toast.makeText(this, R.string.downloading, Toast.LENGTH_SHORT).show()
            thread(name = "EduTerm download") {
                val message = try {
                    savePairedDownload(app, uri, filename, mimeType, userAgent, cookie)
                    R.string.download_saved
                } catch (_: IOException) {
                    R.string.download_failed
                } catch (_: SecurityException) {
                    R.string.download_failed
                }
                runOnUiThread { Toast.makeText(app, message, Toast.LENGTH_SHORT).show() }
            }
            return
        }
        val request = DownloadManager.Request(uri).apply {
            setTitle(filename)
            if (!userAgent.isNullOrBlank()) addRequestHeader("User-Agent", userAgent)
            if (!mimeType.isNullOrBlank()) setMimeType(mimeType)
            setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, filename)
            } else {
                setDestinationInExternalFilesDir(this@StudioActivity, Environment.DIRECTORY_DOWNLOADS, filename)
            }
        }
        try {
            getSystemService(DownloadManager::class.java).enqueue(request)
            Toast.makeText(this, R.string.downloading, Toast.LENGTH_SHORT).show()
        } catch (_: RuntimeException) {
            Toast.makeText(this, R.string.download_failed, Toast.LENGTH_SHORT).show()
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        outState.putString("studioUrl", studioUrl)
        webView.saveState(outState)
        super.onSaveInstanceState(outState)
    }

    override fun onDestroy() {
        selectedFiles?.onReceiveValue(null)
        cameraRequest?.deny()
        exitFullScreen()
        root.removeView(webView)
        webView.destroy()
        super.onDestroy()
    }
}
