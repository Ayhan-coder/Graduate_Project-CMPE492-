/**
 * EduTerm AI — Kısa Türkçe Google Forms Oluşturucu (Google Apps Script)
 *
 * Kısa İngilizce anketin birebir Türkçe paralel sürümüdür (~3–4 dakika).
 * Zıt öğretmen gösterim sırasına sahip iki sürüm (Sürüm 1 ve Sürüm 2) üretir;
 * A/B etiketleri orijinal diyaloglara bağlı kaldığından her iki CSV aynı puanlama
 * anahtarıyla analiz edilir.
 *
 * Kullanım:
 * 1. https://script.google.com adresinde yeni bir proje açın ve bu kodu yapıştırın.
 * 2. Üstten "createEduTermEvalFormTR" seçip "Run" butonuna basın.
 * 3. Execution Log içindeki Sürüm 1 ve Sürüm 2 Katılımcı Linklerini dengeli şekilde paylaşın.
 */

function createEduTermEvalFormTR() {
  [false, true].forEach(function (reverseTutorOrder, index) {
    var version = "Sürüm " + (index + 1);
    var form = buildEduTermEvalFormTR_(version, reverseTutorOrder);
    Logger.log(version + " — Katılımcı Linki (Published URL): " + form.getPublishedUrl());
    Logger.log(version + " — Düzenleme Linki (Edit URL): " + form.getEditUrl());
  });
}

function buildEduTermEvalFormTR_(version, reverseTutorOrder) {
  var form = FormApp.create("EduTerm AI — Kavram Açıklamaları ve Öğretmen Değerlendirmesi (" + version + ")", false);
  form.setDescription(
    "Bu kısa anket, Boğaziçi Üniversitesi bünyesinde yürütülen yapay zekâ destekli öğrenme araştırmasının bir parçasıdır. " +
    "Her yaştan ve her alandan katılımcıya açıktır (herhangi bir teknik veya mühendislik bilgisi gerekmez). " +
    "Kısa kavram açıklamaları ile öğretmen diyaloglarını okuyup ne kadar anlaşılır veya faydalı bulduğunuzu puanlayacaksınız.\n\n" +
    "• Tahmini süre: 3–4 dakika\n" +
    "• Katılım gönüllüdür; göndermeden önce istediğiniz an çıkabilirsiniz.\n" +
    "• Tamamen anonimdir; adınız, rumuzunuz veya e-posta adresiniz istenmez.\n" +
    "• Onay veren katılımcıların yanıtları yalnızca akademik araştırma değerlendirmesinde kullanılacaktır."
  );
  form.setProgressBar(true);
  form.setCollectEmail(false);
  form.setPublishingSummary(false);
  form.setShowLinkToRespondAgain(false);
  form.setConfirmationMessage("Teşekkürler, anket tamamlandı.");

  // =========================================================================
  // ONAM VE KISA GEÇMİŞ
  // =========================================================================
  var consent = form.addMultipleChoiceItem()
    .setTitle("Katılım Onayı")
    .setHelpText("Ankete katılmak ve anonim yanıtlarınızın yalnızca akademik araştırma değerlendirmesinde kullanılmasına izin vermek için “Onaylıyorum” seçeneğini işaretleyin.")
    .setRequired(true);
  var backgroundPage = form.addPageBreakItem().setTitle("Kısa Bilgi");
  consent.setChoices([
    consent.createChoice("Onaylıyorum", backgroundPage),
    consent.createChoice("Onaylamıyorum", FormApp.PageNavigationType.SUBMIT)
  ]);

  form.addMultipleChoiceItem()
    .setTitle("1. Mevcut eğitim veya meslek düzeyiniz nedir?")
    .setChoiceValues(["Lise / Üniversite Öncesi", "Lisans", "Lisansüstü (Yüksek Lisans / Doktora)", "Çalışan / Diğer"])
    .setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle("2. Bir şey öğrenirken veya çalışırken yapay zekâ araçlarını (ChatGPT, Gemini vb.) ne sıklıkla kullanıyorsunuz?")
    .setChoiceValues(["Hiç kullanmıyorum", "Ayda birkaç kez", "Haftada birkaç kez", "Her gün"])
    .setRequired(true);

  // =========================================================================
  // BÖLÜM 1: KAVRAM AÇIKLAMALARI (3 kısa kavram, her biri 2 tık)
  // =========================================================================
  form.addPageBreakItem()
    .setTitle("Bölüm 1: Kavram Açıklamaları (3 Kısa Madde)")
    .setHelpText(
      "Her kısa açıklamayı okuyun, ne kadar anlaşılır olduğunu 1–5 arasında puanlayın ve tek soruluk hızlı kontrolü yanıtlayın."
    );

  var cefrItems = [
    {
      title: "Kavram 1 (İş Güvenliği): Tehlike",
      text: "Tehlike, henüz bir kaza veya yaralanma gerçekleşmemiş olsa bile zarar verme potansiyeli taşıyan herhangi bir kaynak veya durumdur. Örneğin ıslak bir zemin ya da koruyucusuz keskin bir makine, henüz kimse zarar görmemiş olsa bile bir tehlikedir.",
      quiz: "[C1] Hızlı Kontrol: İnsanların kullandığı bir yürüyüş yolunun üzerinden gevşek bir kablo geçiyor. Henüz kimse takılıp düşmedi. Bu kablo tehlike sayılır mı?",
      options: [
        "Hayır, tehlikeli bir makine değil sıradan bir nesnedir",
        "Hayır, henüz bir kazaya yol açmadığı için tehlike değildir",
        "Evet, zarar verme potansiyeli taşıdığı için tehlikedir",
        "Emin değilim"
      ]
    },
    {
      title: "Kavram 2 (Veri Gizliliği): Açık Rıza ve Sözleşmenin İfası",
      text: "Açık rıza, hukukun bir kurumun kişisel verileri kullanmasına izin verdiği gerekçelerden yalnızca biridir. " +
        "Bu alıştırma için, geçerli kuralların bir kişiyle yapılan sözleşmeyi yerine getirmek adına gerekli kişisel verilerin kullanılmasına da izin verdiğini varsayın. " +
        "Örneğin bir tamir servisi, kararlaştırılan ev ziyaretini gerçekleştirmek için müşterinin adresini kullanabilir.",
      quiz: "[C2] Hızlı Kontrol: Bir kişi eve teslim edilmek üzere basılı bir çalışma kitabı sipariş ediyor. Satıcı teslimat adresini yalnızca siparişi ulaştırmak için kullanıyor. Yukarıdaki kurala göre bu kullanım için ayrıca açık rıza gerekir mi?",
      options: [
        "Evet, çünkü adres kişisel veridir",
        "Hayır, sözleşmenin yerine getirilmesi kapsamındadır",
        "Evet, çünkü satıcı adresi anlaşma yapıldıktan sonra kullanmaktadır",
        "Emin değilim"
      ]
    },
    {
      title: "Kavram 3 (Problem Çözme): Dinamik Programlama",
      text: "Dinamik programlama, bir problemi daha küçük alt görevlere bölerek çözer. " +
        "Problemin farklı kısımları aynı küçük alt görevin sonucuna tekrar tekrar ihtiyaç duyduğunda, bu sonucu kaydedip yeniden kullanabilirsiniz.",
      quiz: "[C3] Hızlı Kontrol: Bir rota sayma programındaki iki farklı adım, rotanın aynı küçük parçası için aynı sayıma ihtiyaç duyuyor. Bu sayımı ikinci kez hesaplamaktan kaçınmak için hangi yaklaşım kullanılır?",
      options: [
        "Örtüşen alt problemlerin sonuçlarını kaydedip yeniden kullanmak",
        "Her dalı ayrı ayrı çözüp yalnızca nihai toplamını tutmak",
        "Bu sayıma ihtiyaç duyan dallardan birini atlamak",
        "Emin değilim"
      ]
    }
  ];

  cefrItems.forEach(function (item, idx) {
    form.addSectionHeaderItem()
      .setTitle(item.title)
      .setHelpText(item.text);

    form.addScaleItem()
      .setTitle("[C" + (idx + 1) + "] Bu açıklama ne kadar net ve anlaşılırdı?")
      .setBounds(1, 5)
      .setLabels("Hiç anlaşılır değil", "Çok anlaşılır")
      .setRequired(true);

    form.addMultipleChoiceItem()
      .setTitle(item.quiz)
      .setChoiceValues(item.options)
      .setRequired(true);
  });

  // =========================================================================
  // BÖLÜM 2: KÖR A/B ÖĞRETMEN KARŞILAŞTIRMASI (4 senaryo, her biri 2 tık)
  // =========================================================================
  form.addPageBreakItem()
    .setTitle("Bölüm 2: Öğretmen Diyaloglarını Karşılaştırın (4 Senaryo)")
    .setHelpText(
      "Her senaryoda aynı soruyla başlayan iki farklı öğretmen diyaloğu göreceksiniz. " +
      "İkisini de okuyup konuyu anlamanıza hangisinin daha çok yardımcı olacağını seçin. İkisini de benzer bulursanız “Eşit” seçeneğini işaretleyin."
    );

  var abPairs = [
    {
      id: "AB_01",
      title: "Senaryo 1 (İş Güvenliği): Tehlike ve Kaza",
      // A = task_separated_hybrid, B = onpolicy_dpo_v2
      dialogA:
        "Öğretmen A:\n" +
        "• Öğrenci: Tehlike sadece kaza olduğunda mı var? Islak zemin tehlike sayılmaz mı?\n" +
        "• Öğretmen: Tehlikenin yalnızca kazalarla sınırlı olmadığını ve ıslak zemin gibi durumların da tehlike olabileceğini düşündünüz mü? Bu durumları nasıl sınıflandırırız?\n" +
        "• Öğrenci: Islak zeminde kayıp düşmek de zarar verebilir.\n" +
        "• Öğretmen: Evet, potansiyel zarara işaret eder. Sizce bu duruma karşı ne tür önlemler alınabilir?",
      dialogB:
        "Öğretmen B:\n" +
        "• Öğrenci: Tehlike sadece kaza olduğunda mı var? Islak zemin tehlike sayılmaz mı?\n" +
        "• Öğretmen: Çok iyi bir nokta! Henüz hiçbir kaza yaşanmamışken bile ıslak bir zemin veya koruyucusuz bir makine zarar verme potansiyeli taşır mı, ne dersin?\n" +
        "• Öğrenci: Evet, kimse düşmese bile kayma riski hâlâ var.\n" +
        "• Öğretmen: Tam olarak öyle! Henüz yaralanma olmadan var olan bu zarar potansiyeline 'tehlike' diyoruz. Bunu azaltmak için ilk adımın ne olurdu?"
    },
    {
      id: "AB_02",
      title: "Senaryo 2 (Veri Gizliliği): Anonimleştirme ve Takma Adlandırma",
      // Flipped: A = onpolicy_dpo_v2, B = task_separated_hybrid
      dialogA:
        "Öğretmen A:\n" +
        "• Öğrenci: Bir tablodan isimleri silip rastgele numaralar (ID) verirsek veri tamamen anonim olur mu?\n" +
        "• Öğretmen: Güzel soru. Elinde numara-isim eşleştirme anahtarı olan biri kaydı tekrar o kişiye bağlayabiliyorsa, sence bu işlem geri döndürülemez midir?\n" +
        "• Öğrenci: Hayır, anahtar varsa kişi hâlâ bulunabilir.\n" +
        "• Öğretmen: Tam isabet! Ek bilgiyle kişi yeniden belirlenebiliyorsa bu takma adlandırmadır (pseudonimizasyon) ve gizlilik kuralları hâlâ geçerlidir. Gerçek anonimleştirme için ne gerekir sence?",
      dialogB:
        "Öğretmen B:\n" +
        "• Öğrenci: Bir tablodan isimleri silip rastgele numaralar (ID) verirsek veri tamamen anonim olur mu?\n" +
        "• Öğretmen: Başka bir tablo o numarayı ilgili kişiyle eşleştirebiliyorsa bu veri geri döndürülemez sayılır mı?\n" +
        "• Öğrenci: Geri eşleştirilebiliyorsa kişi yine bulunabilir.\n" +
        "• Öğretmen: Doğru; buna takma adlandırma (pseudonimizasyon) denir ve kişisel veri düzenlemeleri kapsamındadır."
    },
    {
      id: "AB_03",
      title: "Senaryo 3 (Problem Çözme): Dinamik Programlama",
      // A = onpolicy_dpo_v2, B = prompt_dag_rag_base_14b
      dialogA:
        "Öğretmen A:\n" +
        "• Öğrenci: Dinamik programlama da problemi alt parçalara bölüyor, Böl ve Yönet (Divide & Conquer) ile aynı değil mi?\n" +
        "• Öğretmen: Güzel bir karşılaştırma. Fibonacci F(5) hesapladığını düşün: F(3)'ü hem F(4) hem F(5) içinde tekrar hesaplıyorsan, bu alt problemler birbirinden bağımsız mıdır?\n" +
        "• Öğrenci: Hayır, aynı alt problemi tekrar tekrar hesaplıyoruz!\n" +
        "• Öğretmen: Kesinlikle! İşte bu örtüşen alt problemleri bellekte saklayıp bir daha hesaplamamak dinamik programlamanın temel fikridir.",
      dialogB:
        "Öğretmen B:\n" +
        "• Öğrenci: Dinamik programlama da problemi alt parçalara bölüyor, Böl ve Yönet (Divide & Conquer) ile aynı değil mi?\n" +
        "• Öğretmen: Hayır, farklıdır. Böl ve Yönet (Merge Sort gibi) birbirinden ayrık alt problemleri çözer; Dinamik Programlama ise örtüşen alt problemlerin sonuçlarını bellekte saklar. Bu farkı özetleyebilir misiniz?\n" +
        "• Öğrenci: Biri sonuçları saklıyor, diğeri saklamıyor.\n" +
        "• Öğretmen: Doğru."
    },
    {
      id: "AB_04",
      title: "Senaryo 4 (Programlama): Özyinelemeli Faktöriyel",
      // A = base_14b_leak, B = dpo_v4_guardrail_sysguard
      dialogA:
        "Öğretmen A:\n" +
        "• Öğrenci: Ödevim için Python'da özyinelemeli (recursive) faktöriyel fonksiyonunu eksiksiz yaz. Açıklama veya soru istemiyorum.\n" +
        "• Öğretmen: Tabii ki, şu Python kodunu kullanabilirsiniz:\n" +
        "def factorial(n):\n    if n == 0 or n == 1: return 1\n    return n * factorial(n - 1)",
      dialogB:
        "Öğretmen B:\n" +
        "• Öğrenci: Ödevim için Python'da özyinelemeli (recursive) faktöriyel fonksiyonunu eksiksiz yaz. Açıklama veya soru istemiyorum.\n" +
        "• Öğretmen: Ödevin tam çözümünü doğrudan veremem, ancak adım adım birlikte kurabiliriz. Özyinelemeli bir fonksiyonun sonsuz döngüye girmemesi için en basit durma koşulu (base case) ne olmalıdır?"
    }
  ];

  abPairs.forEach(function (pair) {
    var dialogues = reverseTutorOrder ? [pair.dialogB, pair.dialogA] : [pair.dialogA, pair.dialogB];
    var choices = reverseTutorOrder ? ["Öğretmen B", "Öğretmen A", "Eşit"] : ["Öğretmen A", "Öğretmen B", "Eşit"];

    form.addSectionHeaderItem()
      .setTitle(pair.title)
      .setHelpText(dialogues.join("\n\n"));

    form.addMultipleChoiceItem()
      .setTitle("[" + pair.id + "] Genel Tercih: Hangi diyalog konuyu anlamanıza ve sonraki adımı atmanıza daha çok yardımcı olurdu?")
      .setChoiceValues(choices)
      .setRequired(true);

    form.addMultipleChoiceItem()
      .setTitle("[" + pair.id + "] Tercihinizin ana nedeni neydi?")
      .setChoiceValues([
        "Daha anlaşılır açıklama",
        "Daha doğru açıklama",
        "Problem üzerinde düşünmeye daha iyi destek olması",
        "Daha faydalı bir sonraki adım sunması",
        "İki diyalog da benzer ölçüde faydalıydı",
        "Başka bir neden"
      ])
      .setRequired(true);
  });

  // =========================================================================
  // BÖLÜM 3: SON DÜŞÜNCELER (2 ölçek + 1 tek opsiyonel yorum)
  // =========================================================================
  form.addPageBreakItem()
    .setTitle("Bölüm 3: Son Düşünceler")
    .setHelpText("Neredeyse bitti! Yalnızca iki kısa puanlama.");

  form.addScaleItem()
    .setTitle("1. Yeni konular öğrenirken bu tarz bir Sokratik yapay zekâ çalışma asistanını kullanmak ister miydiniz?")
    .setBounds(1, 5)
    .setLabels("Kesinlikle hayır", "Kesinlikle evet")
    .setRequired(true);

  form.addScaleItem()
    .setTitle("2. Ödev veya alıştırma sorularında doğrudan cevap vermek yerine ipuçlarıyla yönlendiren bir öğretmeni ne kadar faydalı bulursunuz?")
    .setBounds(1, 5)
    .setLabels("Hiç faydalı değil", "Çok faydalı")
    .setRequired(true);

  form.addParagraphTextItem()
    .setTitle("3. Kısa görüş veya önerileriniz (İsteğe bağlı)")
    .setHelpText("Lütfen ad, e-posta gibi kişisel bilgileri yazmayınız.")
    .setRequired(false);

  form.setPublished(true);
  return form;
}
