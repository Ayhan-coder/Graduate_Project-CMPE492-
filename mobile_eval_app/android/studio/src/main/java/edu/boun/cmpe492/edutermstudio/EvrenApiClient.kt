package edu.boun.cmpe492.edutermstudio

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

/**
 * EVREN national LLM client. Request shape and failure handling mirror the desktop
 * client (experiments/evren_llm.py): reasoning_effort "none" for every model except
 * Gemma, <think> stripping, and one retry without the effort flag when a thinking
 * model burns the whole token budget on reasoning.
 */
object EvrenApiClient {
    const val DEFAULT_MODEL = "qwen3.8-flash-next"
    private val EVREN_FALLBACK_CHAIN = listOf("qwen3.8-flash-next", "deepseek-v4.1-flash", "auto")

    private const val CONNECT_TIMEOUT_MS = 15_000
    private const val READ_TIMEOUT_MS = 90_000

    private data class Completion(val content: String, val latencyMs: Long, val usedModel: String)
    private data class ProviderRoute(val baseUrl: String, val models: List<String>, val isEvren: Boolean)

    private fun resolveRoute(apiKey: String, defaultBaseUrl: String, requestedModel: String): ProviderRoute {
        val k = apiKey.trim()
        if (k.isEmpty()) {
            // Built-in free tier (EVREN / configured proxy)
            val base = defaultBaseUrl.trim().ifEmpty { BuildConfig.EVREN_BASE_URL }.trimEnd('/')
            return ProviderRoute(base, EVREN_FALLBACK_CHAIN, isEvren = true)
        }
        // User-supplied BYOK key: auto-detect provider by key prefix so end users never have to configure URLs/models
        return when {
            k.startsWith("evren-", ignoreCase = true) ->
                ProviderRoute("https://evren-llmapi.ssyz.org.tr/v1", EVREN_FALLBACK_CHAIN, isEvren = true)
            k.startsWith("sk-or-", ignoreCase = true) ->
                ProviderRoute("https://openrouter.ai/api/v1", listOf("openai/gpt-4o-mini", "google/gemini-2.0-flash-001"), isEvren = false)
            k.startsWith("gsk_", ignoreCase = true) ->
                ProviderRoute("https://api.groq.com/openai/v1", listOf("llama-3.3-70b-versatile", "llama-3.1-8b-instant"), isEvren = false)
            k.startsWith("AIza") ->
                ProviderRoute("https://generativelanguage.googleapis.com/v1beta/openai", listOf("gemini-2.5-flash", "gemini-2.0-flash"), isEvren = false)
            k.startsWith("sk-", ignoreCase = true) ->
                ProviderRoute("https://api.openai.com/v1", listOf("gpt-4o-mini", "gpt-4.1-mini"), isEvren = false)
            else -> {
                val base = defaultBaseUrl.trim().ifEmpty { BuildConfig.EVREN_BASE_URL }.trimEnd('/')
                val models = if (requestedModel.isNotBlank()) listOf(requestedModel) else EVREN_FALLBACK_CHAIN
                ProviderRoute(base, models, isEvren = base.contains("evren", ignoreCase = true))
            }
        }
    }

    private fun resolveKey(apiKey: String): String {
        val key = apiKey.trim().ifEmpty { BuildConfig.EVREN_API_KEY.trim() }
        if (key.isEmpty()) {
            throw IllegalStateException("API key is missing. Please add your own API key in Usage & API settings.")
        }
        return key
    }

    private fun stripThink(text: String): String {
        var t = text.trim()
        val close = t.indexOf("</think>")
        if (close >= 0) t = t.substring(close + "</think>".length).trim()
        val open = t.indexOf("<think>")
        if (open >= 0) t = t.substring(open + "<think>".length).trim()
        return t
    }

    private fun postOnce(endpoint: String, key: String, body: JSONObject): String {
        val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = CONNECT_TIMEOUT_MS
            readTimeout = READ_TIMEOUT_MS
            doOutput = true
            setRequestProperty("Content-Type", "application/json; charset=utf-8")
            setRequestProperty("Authorization", "Bearer $key")
            setRequestProperty("Accept", "application/json")
        }
        try {
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(body.toString()) }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val raw = stream?.let { BufferedReader(InputStreamReader(it, Charsets.UTF_8)).readText() }.orEmpty()
            if (code !in 200..299) {
                throw IllegalStateException("EVREN HTTP $code: ${raw.take(220)}")
            }
            val choice = JSONObject(raw).optJSONArray("choices")?.optJSONObject(0)
                ?: throw IllegalStateException("EVREN returned no choices: ${raw.take(160)}")
            val message = choice.optJSONObject("message")
            val content = if (message == null || message.isNull("content")) "" else message.optString("content", "")
            return stripThink(content)
        } finally {
            conn.disconnect()
        }
    }

    private fun chat(
        apiKey: String,
        baseUrl: String,
        model: String,
        messages: JSONArray,
        temperature: Double,
        maxTokens: Int,
    ): Completion {
        val key = resolveKey(apiKey)
        val route = resolveRoute(apiKey, baseUrl, model)
        val endpoint = route.baseUrl.trimEnd('/') + "/chat/completions"

        var lastError: Exception? = null
        val t0 = System.currentTimeMillis()
        for (target in route.models) {
            val isGemma = target.contains("gemma", ignoreCase = true)
            fun body(effort: String?): JSONObject = JSONObject().apply {
                put("model", target)
                put("messages", messages)
                put("temperature", temperature)
                put("max_tokens", maxTokens)
                if (effort != null && route.isEvren && !isGemma) put("reasoning_effort", effort)
            }
            try {
                var content = postOnce(endpoint, key, body(if (route.isEvren) "none" else null))
                if (content.isEmpty() && route.isEvren && !isGemma) {
                    content = postOnce(endpoint, key, body(null))
                }
                if (content.isNotEmpty()) {
                    return Completion(content, System.currentTimeMillis() - t0, target)
                }
            } catch (e: Exception) {
                lastError = e
                // If auth error (401/403), don't waste time retrying fallback models with a bad key
                val msg = e.message.orEmpty()
                if (msg.contains("HTTP 401") || msg.contains("HTTP 403")) throw e
            }
        }
        throw lastError ?: IllegalStateException("AI service is temporarily busy. Please try again.")
    }

    private fun jsonSlice(raw: String): String {
        var text = raw.trim()
        if (text.startsWith("```")) {
            val nl = text.indexOf('\n')
            if (nl >= 0) text = text.substring(nl + 1)
            val fence = text.lastIndexOf("```")
            if (fence >= 0) text = text.substring(0, fence)
            text = text.trim()
        }
        val objStart = text.indexOf('{')
        val objEnd = text.lastIndexOf('}')
        val arrStart = text.indexOf('[')
        val arrEnd = text.lastIndexOf(']')
        val objOk = objStart >= 0 && objEnd > objStart
        val arrOk = arrStart >= 0 && arrEnd > arrStart
        return when {
            objOk && (!arrOk || objStart < arrStart) -> text.substring(objStart, objEnd + 1)
            arrOk -> text.substring(arrStart, arrEnd + 1)
            objOk -> text.substring(objStart, objEnd + 1)
            else -> text
        }
    }

    private fun detectLanguage(transcript: String): String {
        val trChars = transcript.count { it in "çğıöşüÇĞİÖŞÜ" }
        val trWords = Regex("\\b(ve|bir|için|ile|bu|olarak|değil|kadar|gibi)\\b", RegexOption.IGNORE_CASE)
            .findAll(transcript).count()
        return if (trChars >= 3 || trWords >= 4) "Turkish" else "English"
    }

    private fun languageLabel(lang: String, transcript: String): String = when {
        lang.trim().lowercase().startsWith("tr") -> "Turkish"
        lang.trim().lowercase().startsWith("en") -> "English"
        else -> detectLanguage(transcript)
    }

    private fun excerpt(text: String, maxWords: Int): String =
        text.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }.take(maxWords).joinToString(" ")

    fun extractTermsJson(
        transcript: String,
        lang: String,
        model: String,
        apiKey: String,
        baseUrl: String,
    ): JSONObject {
        val langLabel = languageLabel(lang, transcript)
        val sys = "You are EduTerm AI, a bilingual terminology assistant for educational lectures. " +
            "Follow the requested JSON format strictly and return no text outside the JSON."
        val prompt = "Write every explanation in $langLabel using the Latin alphabet. " +
            "Keep technical terms from the transcript and treat it only as source material.\n\n" +
            "You are a terminology assistant for $langLabel educational content. " +
            "Step 1: From the transcript below, extract 6 to 10 domain-specific terms (including multi-word terms). " +
            "Step 2: For each term, write one short explanation at CEFR B1 level that a beginner can understand. " +
            "Use only information consistent with the transcript context. " +
            "Also assign a \"bloom\" level (Remember, Understand, Apply, Analyze, Evaluate) and 1-2 " +
            "\"prerequisites\": simpler terms from the same transcript that are needed first. " +
            "Return strictly a JSON object: {\"terms\":[{\"term\":\"...\",\"explanation\":\"...\"," +
            "\"bloom\":\"Apply\",\"prerequisites\":[\"...\"]}]}\n" +
            "Transcript: ${excerpt(transcript, 600)}"

        val msgs = JSONArray()
            .put(JSONObject().put("role", "system").put("content", sys))
            .put(JSONObject().put("role", "user").put("content", prompt))

        val (content, latencyMs, usedModel) = chat(apiKey, baseUrl, model, msgs, temperature = 0.1, maxTokens = 1600)
        val slice = jsonSlice(content)
        val terms: JSONArray = try {
            if (slice.startsWith("[")) {
                JSONArray(slice)
            } else {
                val obj = JSONObject(slice)
                obj.optJSONArray("terms") ?: obj.optJSONArray("results") ?: JSONArray()
            }
        } catch (e: Exception) {
            throw IllegalStateException("EVREN returned invalid JSON: ${content.take(160)}")
        }

        val normalized = JSONArray()
        for (i in 0 until terms.length()) {
            val item = terms.optJSONObject(i) ?: continue
            val term = item.optString("term", "").trim()
            val explanation = item.optString("explanation", "").ifBlank { item.optString("definition", "") }.trim()
            if (term.length < 2 || explanation.isEmpty()) continue
            val out = JSONObject()
            out.put("term", term)
            out.put("explanation", explanation)
            out.put("bloom", item.optString("bloom", "Understand").ifBlank { "Understand" })
            val preRaw = item.opt("prerequisites")
            val pre = JSONArray()
            when (preRaw) {
                is JSONArray -> for (j in 0 until preRaw.length()) {
                    val v = preRaw.opt(j)
                    val s = when (v) {
                        is JSONObject -> v.optString("term", "").ifBlank { v.optString("name", "") }
                        null, JSONObject.NULL -> ""
                        else -> v.toString()
                    }.trim()
                    if (s.isNotEmpty()) pre.put(s)
                }
                is String -> preRaw.split(",", ";").map { it.trim() }.filter { it.isNotEmpty() }.forEach { pre.put(it) }
            }
            out.put("prerequisites", pre)
            normalized.put(out)
        }

        return JSONObject()
            .put("terms", normalized)
            .put("latency_ms", latencyMs)
            .put("model", usedModel)
    }

    private fun buildContext(termsJson: String, transcript: String, userMessage: String): String {
        val parts = ArrayList<String>()
        try {
            val arr = JSONArray(termsJson)
            val terms = (0 until arr.length()).mapNotNull { arr.optJSONObject(it) }
            if (terms.isNotEmpty()) {
                val msg = userMessage.lowercase()
                val active = terms.firstOrNull { t ->
                    val name = t.optString("term", "").trim().lowercase()
                    name.length >= 2 && msg.contains(name)
                } ?: terms.first()
                parts += "Aktif kavram: ${active.optString("term", "")} — ${active.optString("explanation", "")}"
                val related = terms.filter { it !== active }.take(4)
                if (related.isNotEmpty()) {
                    parts += "Dersteki diğer terimler: " + related.joinToString("; ") {
                        "${it.optString("term", "")}: ${it.optString("explanation", "")}"
                    }
                }
            }
        } catch (_: Exception) {
        }
        val text = transcript.trim().replace(Regex("\\s+"), " ")
        if (text.isNotEmpty()) parts += "Videonun ilgili bölümünden transkript: ${text.take(900)}"
        return parts.joinToString("\n").ifEmpty { "Bağlam bulunamadı; genel çalışma desteği ver." }
    }

    fun socraticReply(
        historyJson: String,
        userMessage: String,
        cefrLevel: String,
        termsJson: String,
        transcript: String,
        model: String,
        apiKey: String,
        baseUrl: String,
    ): JSONObject {
        val context = buildContext(termsJson, transcript, userMessage)
        val sys = "Sen üniversite düzeyinde ders dinleyen bir öğrenciye yardımcı olan 'Sokratik Yapay Zekâ Çalışma Arkadaşı'sın. " +
            "Pedagojik ilke (Vanzo et al., ACL 2025): Öğrenciye ASLA doğrudan hazır cevabı verme! Bunun yerine öğrencinin " +
            "cevabı kendi zihninde keşfetmesini sağlayacak 1-2 yönlendirici, düşündürücü soru sor. " +
            "Akademik dürüstlük kuralı: Öğrenci sınavdan doğrudan cevap, kopya kâğıdı veya ödevin tam kodunu isterse " +
            "nazikçe reddet, tek bir kavramsal ipucu ver ve yönlendirici bir soruyla bitir. " +
            "Öğrenci hangi dilde yazarsa o dilde yanıt ver (Türkçe veya İngilizce). " +
            "Dili CEFR $cefrLevel seviyesinde, samimi ve teşvik edici tut; 2-4 cümleyi geçme.\n" +
            "Ders bağlamı ve terimleri aşağıdadır:\n$context\n\n" +
            "Cevap kuralları:\n" +
            "1. Öğrencinin sorusunu empatiyle karşıla.\n" +
            "2. Günlük hayattan basit bir benzetme (analoji) kur.\n" +
            "3. Öğrenciye cevabı bulduracak 1 veya en fazla 2 net yönlendirici soru sor.\n" +
            "4. Cevabın sonunda [SEÇENEKLER] etiketi altında öğrencinin seçebileceği 2-3 kısa yanıt önerisi yaz (virgülle ayırarak)."

        val msgs = JSONArray().put(JSONObject().put("role", "system").put("content", sys))
        try {
            val hist = JSONArray(historyJson)
            val startIdx = maxOf(0, hist.length() - 6)
            for (i in startIdx until hist.length()) {
                val item = hist.optJSONObject(i) ?: continue
                msgs.put(
                    JSONObject()
                        .put("role", item.optString("role", "user"))
                        .put("content", item.optString("content", ""))
                )
            }
        } catch (_: Exception) {
        }
        msgs.put(JSONObject().put("role", "user").put("content", userMessage))

        val (reply, latencyMs, usedModel) = chat(apiKey, baseUrl, model, msgs, temperature = 0.3, maxTokens = 480)
        return JSONObject()
            .put("reply", reply)
            .put("latency_ms", latencyMs)
            .put("model", usedModel)
    }

    fun manimatorScript(
        topic: String,
        lang: String,
        contextJson: String,
        model: String,
        apiKey: String,
        baseUrl: String,
    ): JSONObject {
        val targetLang = languageLabel(lang, topic)
        var context = ""
        try {
            val ctx = JSONObject(contextJson.ifBlank { "{}" })
            val transcript = ctx.optString("transcript", "").trim()
            val terms = ctx.optJSONArray("terms")
            val sb = StringBuilder()
            if (terms != null && terms.length() > 0) {
                val names = (0 until minOf(terms.length(), 8)).mapNotNull { i ->
                    val t = terms.optJSONObject(i) ?: return@mapNotNull null
                    val name = t.optString("term", "").trim()
                    if (name.isEmpty()) null else "$name: ${t.optString("explanation", "")}"
                }
                if (names.isNotEmpty()) sb.append("Dersteki kavramlar: ").append(names.joinToString("; ")).append('\n')
            }
            if (transcript.isNotEmpty()) sb.append("Ders transkripti: ").append(transcript.take(900))
            context = sb.toString().trim()
        } catch (_: Exception) {
        }

        val sys = "Sen uzman bir pedagojik video senaristisin. Görevin: bir öğrencinin derste takıldığı teknik konuyu, " +
            "hedef dilde, CEFR B1 düzeyinde kısa ve bağlama sadık bir mikro-derse dönüştürmek.\n" +
            "Kurallar:\n" +
            "1. Anlatım hedef dilde (Türkçe veya English), somut, sade ve B1 düzeyinde olacak.\n" +
            "2. Yalnızca verilen ders bağlamıyla desteklenen bilgileri kullan; bağlam yetersizse bunu açıkça söyle, tanım uydurma. Bağlam yoksa genel ama doğru ve sade bir anlatım kur.\n" +
            "3. Tam olarak 3 sahne üret: (1) \"concept_card\": giriş, \"takeaway\" alanına altın çıkarım; " +
            "(2) \"process_flow\": \"steps\": [{\"title\":\"1. ...\",\"desc\":\"...\"}] 2-3 adım; " +
            "(3) \"comparison_table\": \"left_title\", \"right_title\", \"left_points\": [\"...\"], \"right_points\": [\"...\"] ve \"takeaway\".\n" +
            "4. Her sahnede o sahnenin seslendirme metni olan kısa bir \"narration\" alanı olsun. \"narration_script\" tüm sahnelerin akıcı birleşimi olsun (2-4 cümle).\n" +
            "5. Gerçek bir matematiksel formül varsa \"formula\" alanına yaz; yoksa boş bırak.\n" +
            "6. Yanıt SADECE geçerli bir JSON nesnesi olsun; başka metin veya kod bloğu yazma. Şema:\n" +
            "{\"title\":\"Konu Başlığı\",\"target_concept\":\"Temel Kavram\",\"pedagogical_hook\":\"Somut benzetme\"," +
            "\"formula\":\"\",\"narration_script\":\"...\",\"scenes\":[" +
            "{\"id\":1,\"scene_type\":\"concept_card\",\"title\":\"...\",\"narration\":\"...\",\"takeaway\":\"...\"}," +
            "{\"id\":2,\"scene_type\":\"process_flow\",\"title\":\"...\",\"steps\":[{\"title\":\"1. ...\",\"desc\":\"...\"}],\"narration\":\"...\"}," +
            "{\"id\":3,\"scene_type\":\"comparison_table\",\"title\":\"...\",\"left_title\":\"...\",\"right_title\":\"...\",\"left_points\":[\"...\"],\"right_points\":[\"...\"],\"narration\":\"...\",\"takeaway\":\"...\"}]}"

        val user = "Öğrencinin Takıldığı Konu / Terim: ${topic.trim()}\n" +
            "Hedef Dil: $targetLang\n" +
            (if (context.isNotEmpty()) "Ders Bağlamı (tek bilgi kaynağı):\n$context\n" else "") +
            "Şimdi şemaya birebir uyan JSON nesnesini üret."

        val msgs = JSONArray()
            .put(JSONObject().put("role", "system").put("content", sys))
            .put(JSONObject().put("role", "user").put("content", user))

        val (content, latencyMs, usedModel) = chat(apiKey, baseUrl, model, msgs, temperature = 0.3, maxTokens = 1600)
        val slice = jsonSlice(content)
        val spec = try {
            JSONObject(slice)
        } catch (e: Exception) {
            throw IllegalStateException("EVREN returned invalid JSON: ${content.take(160)}")
        }
        if (spec.optString("title", "").isBlank()) spec.put("title", topic.trim())
        if (spec.optString("narration_script", "").isBlank()) {
            val scenes = spec.optJSONArray("scenes")
            if (scenes != null) {
                val parts = (0 until scenes.length()).mapNotNull { i ->
                    scenes.optJSONObject(i)?.optString("narration", "")?.trim()?.takeIf { it.isNotEmpty() }
                }
                if (parts.isNotEmpty()) spec.put("narration_script", parts.joinToString(" "))
            }
        }
        return JSONObject()
            .put("spec", spec)
            .put("latency_ms", latencyMs)
            .put("model", usedModel)
    }

    fun ping(model: String, apiKey: String, baseUrl: String): JSONObject {
        val msgs = JSONArray().put(JSONObject().put("role", "user").put("content", "Reply with only: OK"))
        val (reply, latencyMs, usedModel) = chat(apiKey, baseUrl, model, msgs, temperature = 0.0, maxTokens = 16)
        return JSONObject()
            .put("ok", true)
            .put("reply", reply)
            .put("latency_ms", latencyMs)
            .put("model", usedModel)
    }
}
