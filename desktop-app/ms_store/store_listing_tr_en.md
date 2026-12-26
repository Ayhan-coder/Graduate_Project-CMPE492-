# EduTerm AI — Microsoft Store Listing & Submission Guide

Microsoft Store (Partner Center) directly supports **Win32 `.exe` installers** (including Inno Setup with `/VERYSILENT /SUPPRESSMSGBOXES /NORESTART`) as well as MSIX packages.

## 1. Partner Center App Details
- **App Name:** `EduTerm AI`
- **Category:** Education → Study guides
- **Pricing:** Free (Non-commercial, zero ads, zero in-app purchases)
- **Age Rating (IARC):** 3+ / Everyone
- **Privacy Policy URL:** `https://ayhan-coder.github.io/Graduate_Project-CMPE492-/privacy_policy.html` (source in `docs/privacy_policy.html`)
- **System Requirements:** Windows 10 (19041+) / Windows 11 (64-bit x64), 4 GB RAM minimum (no NVIDIA GPU required — automatically optimizes for CPU-only PCs)

## 2. Short Description (TR / EN)
- **TR:** Ders videolarındaki teknik kavramları otomatik çıkar, önkoşul haritası kur ve Sokratik yapay zekâ asistanıyla öğren.
- **EN:** Watch technical lectures, automatically extract domain concepts, map prerequisites, and learn with a Socratic AI tutor.

## 3. Full Description (TR)
**EduTerm AI**, üniversite dersleri ve teknik eğitim videolarındaki yoğun terminolojiyi sadeleştirerek öğrenmeyi kolaylaştıran ücretsiz, reklamsız ve kâr amacı gütmeyen bir Windows masaüstü öğrenme stüdyosudur.

- **Sıfır Kurulum Gereksinimi:** Python, FFmpeg veya GPU kurulu olmayan herhangi bir Windows 10/11 bilgisayarda doğrudan çalışır.
- **Akıllı Donanım & Bağlantı Seçimi:** Bilgisayarınızda NVIDIA GPU varsa yerel hızlandırma, yoksa otomatik en hızlı bulut/hafif model seçimi yapılır — teknik ayarlarla uğraşmazsınız.
- **Video İzle & Takıldığın Anda Sor:** YouTube ders bağlantısı yapıştırın veya cihazınızdan video yükleyin. Anlamadığınız saniyede durdurup Sokratik asistana sorun.
- **Önkoşul Kavram Haritası (DAG) & Cornell Notları:** Kavramlar arası öğrenme sırasını görsel akış şemasıyla çıkarır ve tek tıkla Cornell çalışma notu hazırlar.
- **Ücretsiz Günlük Kullanım + Kendi API Desteği:** Günde 15 ücretsiz yapay zekâ isteği otomatik yenilenir; beklemeden sınırsız devam etmek isterseniz kendi API anahtarınızı (OpenAI, Gemini, Groq, OpenRouter veya EVREN) girebilirsiniz. Anahtarınız yalnızca bilgisayarınızda yerel olarak saklanır.

## 4. Microsoft Store Win32 EXE Submission Settings
When submitting `EduTerm-AI-Setup-2.2.0.exe` in **Microsoft Partner Center → Packages**:
- **Package URL:** Upload `EduTerm-AI-Setup-2.2.0.exe` to your GitHub Release (`v2.2.0`) and paste the direct HTTPS download URL.
- **Installer Type:** `EXE (Inno Setup)`
- **Silent Install Switches:** `/VERYSILENT /SUPPRESSMSGBOXES /NORESTART`
- **Architecture:** `x64`
- **Visual Assets (ready in `desktop-app/ms_store/assets/`):**
  - `StoreLogo_300x300.png` (1:1 App Tile / Store Logo)
  - `PosterArt_1920x1080.png` (16:9 Store Hero Poster)
  - `BoxArt_720x1080.png` (2:3 Box Art)

> **Security note before public Store submission:** Point `PLAY_PROXY_URL` to your Cloudflare Worker (`mobile_eval_app/proxy/`) so your EVREN API key stays on the server and is never packaged inside the installer.
