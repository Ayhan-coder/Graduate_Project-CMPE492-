package edu.boun.cmpe492.edutermstudio

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.net.URL
import javax.net.ssl.HttpsURLConnection

internal fun savePairedDownload(
    context: Context,
    uri: Uri,
    filename: String,
    mimeType: String?,
    userAgent: String?,
    sessionCookie: String?
) {
    val connection = URL(uri.toString()).openConnection() as HttpsURLConnection
    try {
        connection.instanceFollowRedirects = false
        connection.connectTimeout = 15_000
        connection.readTimeout = 60_000
        userAgent?.let { connection.setRequestProperty("User-Agent", it) }
        sessionCookie?.let { connection.setRequestProperty("Cookie", it) }
        if (connection.responseCode != 200) throw IOException("Download returned ${connection.responseCode}")
        val name = filename.substringAfterLast('/').substringAfterLast('\\')
            .takeUnless { it.isBlank() || it == "." || it == ".." } ?: "eduterm-download"
        connection.inputStream.use { input ->
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                saveToDownloads(context, input, name, mimeType)
            } else {
                val directory = context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS)
                    ?: throw IOException("Downloads directory unavailable")
                val file = File(directory, name)
                if (!file.createNewFile()) throw IOException("A download with this name already exists")
                try {
                    file.outputStream().use { input.copyTo(it) }
                } catch (e: IOException) {
                    file.delete()
                    throw e
                }
            }
        }
    } finally {
        connection.disconnect()
    }
}

@androidx.annotation.RequiresApi(Build.VERSION_CODES.Q)
private fun saveToDownloads(context: Context, input: InputStream, filename: String, mimeType: String?) {
    val resolver = context.contentResolver
    val values = ContentValues().apply {
        put(MediaStore.MediaColumns.DISPLAY_NAME, filename)
        put(MediaStore.MediaColumns.MIME_TYPE, mimeType ?: "application/octet-stream")
        put(MediaStore.MediaColumns.IS_PENDING, 1)
    }
    val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
        ?: throw IOException("Could not create a download")
    var saved = false
    try {
        val output = resolver.openOutputStream(uri) ?: throw IOException("Could not open the download")
        output.use { input.copyTo(it) }
        resolver.update(uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null)
        saved = true
    } finally {
        if (!saved) resolver.delete(uri, null, null)
    }
}
