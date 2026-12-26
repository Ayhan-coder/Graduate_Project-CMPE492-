# EduTerm AI — Google Play Console Store Listing & Release Checklist

## 1. App Details (Turkish — Primary)
- **App Name (≤30 chars):** `EduTerm AI — Öğrenme Stüdyosu`
- **Short Description (≤80 chars):** `Ders videolarındaki kavramları çıkar, önkoşul haritası kur ve Sokratik öğren.` (76 chars)
- **Category:** Education (Eğitim)
- **Pricing:** Free (No ads, no in-app purchases — non-commercial)

### Full Description (TR)
Üniversite dersleri ve teknik eğitim videoları yoğun alan terminolojisi içerdiği için yeni öğrenenler açısından ciddi bir anlama eşiği oluşturur. **EduTerm AI**, ders videolarını ve transkriptlerini etkileşimli bir çalışma deneyimine dönüştüren ücretsiz, kâr amacı gütmeyen bir öğrenme asistanıdır.

**Öne Çıkan Özellikler:**
- **Video İzle & Takıldığın Anda Sor:** YouTube bağlantısı yapıştırın (altyazılı videolarda transkript otomatik yüklenir) veya cihazınızdan ders videosu seçin. Anlamadığınız saniyede **"Anlamadım • Tutor'a Sor"** butonuna basın; video otomatik duraklar ve asistan tam o saniyedeki anlatıma göre size yardımcı olur.
- **Akıllı Kavram Çıkarımı (TR & EN):** Ders metninden çekirdek teknik kavramları, Bloom taksonomi düzeylerini ve sade CEFR B1 açıklamalarını otomatik çıkarır.
- **Önkoşul Kavram Haritası (DAG):** Hangi kavramı önce öğrenmeniz gerektiğini görsel akış şemasıyla gösterir.
- **Sokratik Çalışma Arkadaşı:** Doğrudan ezber cevap vermek yerine B1 / B2 / C1 seviyesinde yönlendirici sorular ve günlük hayat benzetmeleriyle kavramı keşfetmenizi sağlar.
- **Sesli Animasyonlu Mikro-Dersler:** Takıldığınız kavram için 3 sahneli görsel özet ve sesli anlatım üretir.
- **Cornell Çalışma Notları:** Tek dokunuşla ipucu–not–özet formatında çalışma kâğıdı oluşturur ve kopyalamanızı sağlar.

**Ücretsiz Kullanım & Kendi API Desteği:**
EduTerm AI tamamen ücretsiz ve reklamsızdır. Günlük 15 ücretsiz yapay zekâ isteği her gün otomatik yenilenir; beklemeden sınırsız devam etmek isterseniz kendi API anahtarınızı (OpenAI, Gemini, Groq, OpenRouter veya EVREN) girebilirsiniz. Anahtarınız yalnızca cihazınızda saklanır.

---

## 2. App Details (English)
- **App Name (≤30 chars):** `EduTerm AI — Study Studio`
- **Short Description (≤80 chars):** `Watch lectures, extract concepts, map prerequisites & learn with a Socratic AI.` (79 chars)

### Full Description (EN)
University lectures and technical videos are packed with dense domain jargon. **EduTerm AI** is a free, non-commercial bilingual (English & Turkish) learning assistant that turns lecture videos and transcripts into an interactive study studio.

- **Watch & Ask Where You're Stuck:** Paste a YouTube lecture link (auto-loads captions when available) or pick a local video. Tap **"Stuck Here • Ask Tutor"** at any moment—the video pauses and the Socratic tutor helps you with the exact timestamped context.
- **Terminology Extraction & Prerequisite Graph (DAG):** Automatically extracts key technical terms with CEFR-B1 explanations, Bloom levels, and a visual prerequisite roadmap.
- **Socratic Study Companion:** Guides you step by step with analogies and hints across B1, B2, and C1 levels instead of handing out rote answers.
- **Audio Micro-Lessons & Cornell Notes:** Generates 3-scene visual/spoken explainers and one-page Cornell study sheets ready to copy.
- **Free & Ad-Free:** Includes 15 free daily AI requests (resets daily). For unlimited use, optionally enter your own API key (OpenAI, Gemini, Groq, OpenRouter, or EVREN)—stored strictly on your device.

---

## 3. Google Play Data Safety Form Answers
- **Does your app collect or share any of the required user data types?** → **No** (no account, no analytics, no ads; user-entered text is processed ephemerally in transit to generate AI replies and not stored by the developer).
- **Is all of the user data collected by your app encrypted in transit?** → **Yes** (HTTPS enforced via `network_security_config`).
- **Privacy Policy URL:** Host `mobile_eval_app/play_store/privacy_policy.html` via GitHub Pages (e.g., `https://ayhan-coder.github.io/Graduate_Project-CMPE492-/privacy_policy.html`).

---

## 4. Release `.aab` Build & Signing Commands
1. Generate your upload keystore **once** (keep `eduterm-release.jks` backed up safely — NEVER commit it to Git!):
   ```bash
   keytool -genkey -v -keystore eduterm-release.jks -keyalg RSA -keysize 2048 -validity 10000 -alias eduterm
   ```
2. Create `mobile_eval_app/android/keystore.properties` (gitignored):
   ```properties
   storeFile=C:/path/to/eduterm-release.jks
   storePassword=YOUR_STORE_PASSWORD
   keyAlias=eduterm
   keyPassword=YOUR_KEY_PASSWORD
   ```
3. Build the Play Store `.aab` (pointing to your Cloudflare Worker proxy):
   ```bash
   cd mobile_eval_app/android
   gradle :studio:bundleRelease -PplayProxyUrl=https://eduterm-ai-proxy.<subdomain>.workers.dev/v1
   ```
4. Upload `mobile_eval_app/android/studio/build/outputs/bundle/release/studio-release.aab` to Google Play Console!
