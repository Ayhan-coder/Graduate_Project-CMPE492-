# EduTerm AI Android

Studio modülü, Android WebView içinde EduTerm’in ders analizi arayüzünü çalıştırır. Transkripsiyon ve yapay zekâ modelleri bilgisayardaki EduTerm sunucusunda çalışır.

## Telefon üzerinden Wi-Fi bağlantısı

1. Bilgisayarda EduTerm sunucusunu `127.0.0.1:7860` adresinde çalıştırın. Telefon ve bilgisayarı aynı Wi-Fi ağına bağlayın.
2. Depo kökünde, bilgisayarınızın Wi-Fi IPv4 adresini kullanarak sertifika ve eşleştirme kodu oluşturun. Bu adımı ilk kurulumda veya Wi-Fi adresi değiştiğinde yapın. Adres değişirse yeni bir eşleştirme dizini kullanın. `phone_gateway.py` için `cryptography`, `httpx`, `starlette` ve `uvicorn` gerekir.

   ```powershell
   python mobile_eval_app/android/studio/phone_gateway.py prepare --host 192.168.1.21 --directory scratch/eduterm-phone-pair
   ```

3. Bağlantı servisini depo kökünden başlatın. Telefon kullanılırken EduTerm ve bağlantı servisi açık kalmalıdır.

   ```powershell
   python mobile_eval_app/android/studio/phone_gateway.py serve --host 192.168.1.21 --directory scratch/eduterm-phone-pair
   ```

4. JDK 17, Android SDK ve Gradle 8.13 ile `mobile_eval_app/android` klasöründen Wi-Fi APK’sını derleyin. Android uygulaması bu Wi-Fi adresine ve sertifikaya bağlanır.

   ```powershell
   $certificate = (Resolve-Path '../../scratch/eduterm-phone-pair/ca.pem').Path
   gradle :studio:assembleDebug -PstudioLanHost=192.168.1.21 "-PstudioLanCertificate=$certificate"
   ```

5. APK’yı telefona belge olarak gönderip kurun. Uygulamada `pair-code.txt` içindeki kodu girin. Kod ve sunucunun özel anahtarı bilgisayardaki eşleştirme dizininde kalır.

## Android Studio emülatörü ve USB

1. Android Studio’da `mobile_eval_app/android` projesini açın. Gradle JDK ayarından JDK 17’yi ve çalıştırma hedefinden `studio` modülünü seçin.
2. Depo kökünden `run_gui.bat --no-browser` ile EduTerm sunucusunu başlatın.
3. Emülatörü açın ve `adb reverse tcp:17860 tcp:7860` komutunu çalıştırın. Sunucu başka bir port seçtiyse son portu onunla değiştirin.
4. Android Studio’dan `studio` modülünü çalıştırın. Wi-Fi APK’sı kurulmuşsa bağlantı ekranındaki **USB veya emülatör üzerinden bağlan** seçeneğini kullanın.

Debug APK çıktısı `studio/build/outputs/apk/debug/studio-debug.apk` konumundadır.
