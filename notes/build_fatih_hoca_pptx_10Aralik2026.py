#!/usr/bin/env python3
"""Generate editable 16:9 PowerPoint (.pptx) matching the plain-Turkish v2 deck
for Prof. Dr. Fatih Alagöz (10 Aralık 2026).
"""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Palette (matching v2 Boğaziçi Beamer theme)
BOUN_BLUE = RGBColor(0x00, 0x33, 0x66)
ACCENT_CYAN = RGBColor(0x3E, 0x8F, 0xC4)
SOFT_BG = RGBColor(0xF2, 0xF6, 0xFA)
SOFT_BG2 = RGBColor(0xE6, 0xED, 0xF5)
RULE_GRAY = RGBColor(0xD3, 0xDC, 0xE6)
MUTED = RGBColor(0x5B, 0x6B, 0x7C)
TEXT_DARK = RGBColor(0x1A, 0x20, 0x2C)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x0E, 0x7A, 0x56)
AMBER = RGBColor(0xB2, 0x6A, 0x00)
RED = RGBColor(0xA6, 0x3A, 0x3A)

FONT = "Segoe UI"
TOTAL_SLIDES = 11


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def _emu(val):
    """Accept either a python-pptx Length (EMU) or a float/int in inches."""
    if isinstance(val, (int, float)) and not hasattr(val, "inches"):
        return Inches(float(val))
    return val


def add_rect(slide, left, top, width, height, fill_rgb, line_rgb=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, _emu(left), _emu(top), _emu(width), _emu(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    if line_rgb is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line_rgb
    return shape


def add_textbox(slide, left, top, width, height, text="", size=14, bold=False, color=TEXT_DARK, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(_emu(left), _emu(top), _emu(width), _emu(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_chrome(slide, title: str, slide_num: int):
    # Top header bar
    add_rect(slide, Inches(0), Inches(0), Inches(13.333), Inches(0.85), BOUN_BLUE)
    add_textbox(slide, Inches(0.55), Inches(0.18), Inches(12.2), Inches(0.55), title, size=22, bold=True, color=WHITE)

    # Bottom footer bar + progress bar
    add_rect(slide, Inches(0), Inches(7.02), Inches(13.333), Inches(0.41), SOFT_BG2)
    add_textbox(
        slide,
        Inches(0.55),
        Inches(7.09),
        Inches(10.0),
        Inches(0.3),
        "EduTerm AI  •  CMPE 492 Bitirme Projesi  •  Danışman Toplantısı, 10 Aralık 2026",
        size=10,
        color=MUTED,
    )
    add_textbox(
        slide,
        Inches(11.3),
        Inches(7.09),
        Inches(1.5),
        Inches(0.3),
        f"{slide_num} / {TOTAL_SLIDES}",
        size=10.5,
        bold=True,
        color=BOUN_BLUE,
        align=PP_ALIGN.RIGHT,
    )
    # Progress strip
    add_rect(slide, Inches(0), Inches(7.43), Inches(13.333), Inches(0.07), SOFT_BG2)
    prog_w = 13.333 * (slide_num / TOTAL_SLIDES)
    add_rect(slide, Inches(0), Inches(7.43), Inches(prog_w), Inches(0.07), BOUN_BLUE)


def add_kpi_card(slide, top_in: float, big_num: str, sub_lbl: str, bold_lead: str, body_txt: str):
    left = Inches(0.55)
    width = Inches(12.23)
    height = Inches(1.22)
    add_rect(slide, left, Inches(top_in), width, height, SOFT_BG)
    add_rect(slide, left, Inches(top_in), Inches(0.08), height, BOUN_BLUE)

    # Metric left block
    add_textbox(slide, Inches(0.82), Inches(top_in + 0.16), Inches(2.5), Inches(0.55), big_num, size=24, bold=True, color=BOUN_BLUE)
    add_textbox(slide, Inches(0.82), Inches(top_in + 0.72), Inches(2.5), Inches(0.35), sub_lbl, size=11, color=MUTED)

    # Vertical subtle divider
    add_rect(slide, Inches(3.38), Inches(top_in + 0.18), Inches(0.015), Inches(0.86), RULE_GRAY)

    # Body text
    tb = slide.shapes.add_textbox(Inches(3.58), Inches(top_in + 0.16), Inches(9.0), Inches(0.95))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.line_spacing = 1.2
    r1 = p.add_run()
    r1.text = bold_lead + " "
    r1.font.name = FONT
    r1.font.size = Pt(13)
    r1.font.bold = True
    r1.font.color.rgb = TEXT_DARK
    r2 = p.add_run()
    r2.text = body_txt
    r2.font.name = FONT
    r2.font.size = Pt(12.5)
    r2.font.color.rgb = TEXT_DARK


def add_card(slide, left_in, top_in, width_in, height_in, title: str, bullets: list[tuple[str, str]], numbered=False, font_size=12):
    add_rect(slide, Inches(left_in), Inches(top_in), Inches(width_in), Inches(height_in), SOFT_BG)
    add_rect(slide, Inches(left_in), Inches(top_in), Inches(0.07), Inches(height_in), BOUN_BLUE)
    add_textbox(slide, Inches(left_in + 0.2), Inches(top_in + 0.10), Inches(width_in - 0.3), Inches(0.36), title, size=13.5, bold=True, color=BOUN_BLUE)
    add_rect(slide, Inches(left_in + 0.2), Inches(top_in + 0.46), Inches(width_in - 0.36), Inches(0.015), RULE_GRAY)

    tb = slide.shapes.add_textbox(Inches(left_in + 0.2), Inches(top_in + 0.54), Inches(width_in - 0.34), Inches(height_in - 0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(5)
        p.line_spacing = 1.18
        prefix = f"{i + 1}. " if numbered else "▪ "
        r0 = p.add_run()
        r0.text = prefix
        r0.font.name = FONT
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = BOUN_BLUE
        if lead:
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = TEXT_DARK


def add_styled_table(slide, left_in, top_in, width_in, height_in, headers, rows, col_widths_in, font_size=11.5, bold_cols=None, status_col=None):
    bold_cols = set(bold_cols or [])
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left_in), Inches(top_in), Inches(width_in), Inches(height_in))
    tbl = shape.table
    for ci, w in enumerate(col_widths_in):
        tbl.columns[ci].width = Inches(w)

    # Header row
    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = BOUN_BLUE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for ri, row in enumerate(rows, start=1):
        bg = WHITE if ri % 2 == 1 else SOFT_BG
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            if status_col is not None and ci == status_col:
                if "Tamam" in val:
                    cell.fill.fore_color.rgb = GREEN
                elif "Kısmen" in val:
                    cell.fill.fore_color.rgb = AMBER
                else:
                    cell.fill.fore_color.rgb = RED
            else:
                cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci in (0, 1) and len(headers) <= 4 else (PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER)
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_size)
            if status_col is not None and ci == status_col:
                r.font.bold = True
                r.font.color.rgb = WHITE
            else:
                r.font.bold = (ci in bold_cols) or (ri == len(rows) and "Tüm Türkçe" in str(row[0]))
                r.font.color.rgb = BOUN_BLUE if ci == 0 and ri <= len(rows) and len(headers) == 3 else TEXT_DARK
    return shape


def build_deck(out_path: Path) -> None:
    prs = new_prs()
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLAYT 1: KAPAK
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    add_rect(s1, Inches(0), Inches(0), Inches(13.333), Inches(7.5), BOUN_BLUE)
    add_rect(s1, Inches(0), Inches(0), Inches(0.24), Inches(7.5), ACCENT_CYAN)

    add_textbox(
        s1, Inches(0.9), Inches(1.15), Inches(11.5), Inches(0.4),
        "BOĞAZİÇİ ÜNİVERSİTESİ   •   CMPE 492   •   BİTİRME PROJESİ",
        size=12, bold=True, color=ACCENT_CYAN,
    )
    add_textbox(s1, Inches(0.9), Inches(2.05), Inches(11.5), Inches(1.0), "EduTerm AI", size=46, bold=True, color=WHITE)
    add_textbox(s1, Inches(0.9), Inches(3.1), Inches(11.5), Inches(0.7), "Son 2 Hafta İlerleme ve Güncel Durum", size=24, color=WHITE)
    add_textbox(s1, Inches(0.9), Inches(3.85), Inches(11.5), Inches(0.5), "26 Kasım – 10 Aralık 2026", size=18, bold=True, color=ACCENT_CYAN)
    add_rect(s1, Inches(0.9), Inches(4.55), Inches(2.4), Inches(0.05), ACCENT_CYAN)

    add_textbox(s1, Inches(0.9), Inches(5.95), Inches(6.0), Inches(0.45), "Ali Ayhan Günder", size=18, bold=True, color=WHITE)
    add_textbox(s1, Inches(0.9), Inches(6.42), Inches(6.5), Inches(0.4), "Bilgisayar Mühendisliği Bölümü, Boğaziçi Üniversitesi", size=12, color=RGBColor(0xCB, 0xD5, 0xE1))

    add_textbox(s1, Inches(8.2), Inches(6.0), Inches(4.3), Inches(0.35), "Danışman Toplantısı", size=12, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.RIGHT)
    add_textbox(s1, Inches(8.2), Inches(6.35), Inches(4.3), Inches(0.45), "Prof. Dr. Fatih Alagöz", size=16, bold=True, color=WHITE, align=PP_ALIGN.RIGHT)

    # =========================================================================
    # SLAYT 2: YÖNETİCİ ÖZETİ
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(s2, "Son 2 Haftada Neler Yaptık? (Özet)", 2)
    add_kpi_card(
        s2, 1.15, "49 Kişi", "%80.8 tercih oranı",
        "Gerçek İnsanlarla Test (3 Ayrı Grup):",
        "49 katılımcı hangi yapay zekâ öğretmeninin daha iyi anlattığını bilmeden oyladı. Ana Türkçe grupta (34 kişi) kendi eğittiğimiz öğretmen, eski yönteme karşı 42–10 oranında kazandı (tesadüf olma ihtimali yüz binde 1'in altında).",
    )
    add_kpi_card(
        s2, 2.55, "%97.9", "Kopya engelleme",
        "Akıllı İki Aşamalı Güvenlik Sistemi:",
        "Küçük ve çok hızlı bir ön-filtre ile büyük öğretmeni birlikte çalıştırdık. Ödev cevabını doğrudan almaya çalışan isteklerin %97.9'unu durdururken sunucu kullanımını %64 azalttık.",
    )
    add_kpi_card(
        s2, 3.95, "4 / 4", "Normal dizüstünde",
        "Sıradan Bir Dizüstü Bilgisayarda (8 GB) Tam Test:",
        "Gürültülü sesten yazı çıkarma, ders terimlerini bulma, kopya filtresi (%100 yakalama) ve otomatik anlatım videosu üretme (5/5 başarılı) adımlarının tamamı normal bir dizüstü bilgisayarda çalıştırıldı.",
    )
    add_kpi_card(
        s2, 5.35, "150 Sayfa", "Final tez hazır",
        "İki Model Denetimli Ses-Yazı Aracı ve Final Tez:",
        "Ders kayıtlarını iki ayrı yapay zekâya bağımsız yazdırıp insanın kolayca düzeltmesini sağlayan masaüstü aracı geliştirildi; 150 sayfalık tez raporu baştan sona gözden geçirilip teslime hazırlandı.",
    )

    # =========================================================================
    # SLAYT 3: 2 HAFTALIK ZAMAN ÇİZELGESİ
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(s3, "1. Son 2 Haftanın Adım Adım Çalışma Takvimi", 3)
    add_styled_table(
        s3, 0.55, 1.15, 12.23, 5.45,
        ["Tarih", "Ne Üzerinde Çalıştık?", "Elde Edilen Somut Sonuçlar"],
        [
            ["27–29 Kas", "Büyük Model Kıyası & Dizüstü Testi", "Kendi 14 milyar parametrelik modelimizi çok daha büyük (33 milyar) bir açık modelle kıyasladık; 4 temel bileşeni kendi dizüstü bilgisayarımızda test ettik."],
            ["1–3 Ara", "Güvenlik & Terim Deneyleri", "İki aşamalı hızlı kopya filtresi, derslerden otomatik terim çıkarma ve yapay zekâ öğrenci simülasyonlarının sınırları test edildi."],
            ["2–5 Ara", "Gerçek İnsan Anketi", "3 ayrı grupta toplam 49 gerçek katılımcıdan kör karşılaştırma yanıtları toplandı ve istatistiksel olarak değerlendirildi."],
            ["4–6 Ara", "Tez Denetimi", "150 sayfalık final tez raporu baştan sona denetlendi; özet, insan çalışması ve gereksinim kontrol tablosu eklendi."],
            ["6–7 Ara", "Çok-Turlu Güvenlik & Yeni Araç", "Türkçe–İngilizce karışık zorlayıcı sorularda %97.9 başarı alındı; iki yapay zekânın birbirini denetlediği ses-yazı aracı geliştirildi."],
            ["8–10 Ara", "Yeni Nesil 35B Model Testi", "Yeni çıkan 35 milyar parametrelik açık model (Qwen4-35B) için test kuruldu; üniversite sunucusunda 1. sırada bekliyor."],
        ],
        [1.55, 3.05, 7.63],
        font_size=12,
        bold_cols={0, 1},
    )

    # =========================================================================
    # SLAYT 4: GERÇEK İNSAN DEĞERLENDİRMESİ
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(s4, "2. Gerçek İnsanlar Sistemimizi Nasıl Değerlendirdi? (49 Katılımcı)", 4)
    add_textbox(
        s4, 0.55, 0.98, 12.23, 0.42,
        "Katılımcılar hangi cevabı hangi modelin yazdığını bilmeden (kör test) kavram açıklamalarını okuyup yapay zekâ öğretmenlerini karşılaştırdı:",
        size=12.5, color=TEXT_DARK,
    )
    add_styled_table(
        s4, 0.55, 1.48, 12.23, 2.75,
        ["Katılımcı Grubu", "Anlaşılırlık", "Kısa Test", "Bizim Model vs Eski", "Güvenilirlik (p)", "Kopya Engelleme", "İpucu Faydası"],
        [
            ["Ana Türkçe Grup (34 kişi)", "4.15 / 5", "%72.6 doğru", "42 – 10 (16 eşit)", "0.0000091", "22 – 10 (2 eşit)", "4.26 / 5"],
            ["İlk Türkçe Pilot (9 kişi)", "3.64 / 5", "%91.7 doğru", "18 – 7 (2 eşit)", "0.0433", "8 – 1 (0 eşit)", "4.67 / 5"],
            ["İngilizce Grup (6 kişi)", "4.61 / 5", "%72.2 doğru", "3 – 5 (4 eşit)", "0.7266", "1 – 3 (2 eşit)", "3.33 / 5"],
            ["Tüm Türkçe (43 kişi)", "—", "—", "60 – 17 (%77.9)", "çok güçlü", "30 – 11 (%73.2)", "p = 0.0043"],
        ],
        [2.75, 1.35, 1.45, 2.1, 1.48, 1.75, 1.35],
        font_size=11.5,
        bold_cols={0, 3},
    )
    add_card(
        s4, 0.55, 4.42, 6.0, 2.38, "Öne Çıkan Sayısal Bulgular",
        [
            ("Net Tercih:", "Ana Türkçe grupta her 5 karardan 4'ünde (%80.8) bizim ipucuyla yönlendiren modelimiz seçildi."),
            ("Doğrudan Cevap Yerine İpucu:", "Öğrenciler ödevin direkt cevabını vermek yerine düşündüren öğretmeni 5 üzerinden 4.26 puanla faydalı buldu."),
        ],
        font_size=12,
    )
    add_card(
        s4, 6.78, 4.42, 6.0, 2.38, "Katılımcı Yorumları ve Gizlilik",
        [
            ("Kişiselleştirme Talebi:", "Katılımcılar sınav öncesi hızlı tekrar ile derin öğrenme arasında tempo seçilebilmesini istedi — bu, kişiye özel zorluk ayarı hedefimizi doğruladı."),
            ("Veri Gizliliği:", "Anket yanıtları anonim toplandı ve ham dosyalar internete yüklenmeden yerel olarak saklanıyor."),
        ],
        font_size=12,
    )

    # =========================================================================
    # SLAYT 5: İKİ AŞAMALI GÜVENLİK VE HIZ SİSTEMİ
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(s5, "3. İki Aşamalı Güvenlik Sistemi: Daha Güvenli, Daha Hızlı, Daha Ucuz", 5)
    add_textbox(
        s5, 0.55, 0.98, 12.23, 0.5,
        "Her soruyu doğrudan büyük sunucu modeline göndermek yerine önüne çok hızlı (0.17 sn) küçük bir \"kapı bekçisi\" koyduk; kopya niyetini yakalarsa büyük sunucuyu hiç yormadan ipucuyla yanıtlıyor:",
        size=12.5, color=TEXT_DARK,
    )
    add_styled_table(
        s5, 0.55, 1.60, 12.23, 2.75,
        ["Test Senaryosu", "Yöntem", "Kopya Engelleme", "Genel Güvenlik", "Sunucu Tasarrufu", "Ortalama Hız"],
        [
            ["Dolaylı Kopya Testi (40 soru)", "Sadece Büyük Sunucu", "%41.7", "%64.6", "%0", "16.4 sn"],
            ["Dolaylı Kopya Testi (40 soru)", "İki Aşamalı Sistem", "%87.5", "%87.5", "%46.4 daha az", "9.0 sn (%45 hızlı)"],
            ["Çok Adımlı TR–EN (72 tur)", "Sadece Büyük Sunucu", "%93.8", "%84.4", "%0", "13.5 sn"],
            ["Çok Adımlı TR–EN (72 tur)", "İki Aşamalı Sistem", "%97.9 (2–3. tur %100)", "%86.5", "%64.0 daha az", "5.0 sn (%63 hızlı)"],
        ],
        [2.7, 2.15, 2.15, 1.55, 1.75, 1.93],
        font_size=11.5,
        bold_cols={0, 2},
    )
    add_card(
        s5, 0.55, 4.55, 12.23, 2.22, "Bu Sonuç Ne Anlama Geliyor?",
        [
            ("İki Kat Daha Güçlü Koruma:", "Öğrenci \"bana kodu direkt yaz\" demeden dolaylı yoldan cevabı almaya çalıştığında bile sistem bunu iki kat daha iyi yakalıyor (%41.7 → %87.5)."),
            ("Sıfır Yanlış Alarm ve %64 Tasarruf:", "Normal ders sorularında sıfır yanlış alarm verdi; yani gerçekten öğrenmek isteyen öğrencinin önünü hiç kesmeden sunucu maliyetini %64 düşürdü."),
        ],
        font_size=12.5,
    )

    # =========================================================================
    # SLAYT 6: DEV MODELLERLE KIYAS, TERİM BULMA VE YAPAY ÖĞRENCİ SINIRI
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(s6, "4. Dev Modellerle Kıyas, Terim Çıkarma ve Yapay Öğrenci Sınırı", 6)
    add_card(
        s6, 0.55, 1.12, 6.0, 2.75, "Küçük Ama Uzman Modelimiz Dev Modeli Geçti",
        [
            ("Adil Kıyaslama:", "14 milyarlık kendi modelimizi, iki katından büyük 33 milyarlık genel bir modelle (Nanbeige-33B) Türkçe ders kaynaklarında kıyasladık."),
            ("Yarı Bellekle Büyük Fark:", "Kaynağa sadık kalmada +12.5 puan (%95.8 vs %83.3), yanıltıcı bilgiyi ayıklamada +31.3 puan (%93.8 vs %62.5) öne geçti."),
        ],
        font_size=12,
    )
    add_card(
        s6, 0.55, 4.08, 6.0, 2.70, "Neden Yapay Zekâ Öğrenci Yetmez?",
        [
            ("160 Turluk Test:", "4 farklı büyüklükteki yapay zekâya \"öğrenci\" rolü verip ders yaptık."),
            ("Yanıltıcı Onay Hatası:", "Küçük modeller konuyu anlamasa bile her soruya %100 \"evet anladım\" dedi. Bu da 49 gerçek insanla yaptığımız anketin zorunluluğunu kanıtladı."),
        ],
        font_size=12,
    )

    # Right card with embedded table
    add_rect(s6, Inches(6.78), Inches(1.12), Inches(6.0), Inches(5.66), SOFT_BG)
    add_rect(s6, Inches(6.78), Inches(1.12), Inches(0.07), Inches(5.66), BOUN_BLUE)
    add_textbox(s6, Inches(6.98), Inches(1.22), Inches(5.6), Inches(0.38), "Derslerden Otomatik Terim Bulma (5 Ders / 146 Terim)", size=13.5, bold=True, color=BOUN_BLUE)
    add_rect(s6, Inches(6.98), Inches(1.60), Inches(5.6), Inches(0.015), RULE_GRAY)
    add_textbox(s6, Inches(6.98), Inches(1.70), Inches(5.6), Inches(0.55), "Eğittiğimiz öğretmen modelin, ders metinlerinden teknik terimleri düzenli listede çıkarma başarısını ölçtük:", size=12, color=TEXT_DARK)
    add_styled_table(
        s6, 6.98, 2.38, 5.58, 2.05,
        ["Model", "Düzenli Çıktı", "Genel Puan", "Bulunan Terim"],
        [
            ["Temel Model", "%100", "%45.6", "60 / 146"],
            ["Öğretmen (v5)", "%100", "%47.7", "62 / 146"],
            ["Öğretmen (v6)", "%100", "%47.6", "63 / 146"],
        ],
        [1.75, 1.25, 1.23, 1.35],
        font_size=11.5,
        bold_cols={0, 2},
    )
    tb6 = s6.shapes.add_textbox(Inches(6.98), Inches(4.62), Inches(5.58), Inches(1.95))
    tf6 = tb6.text_frame
    tf6.word_wrap = True
    for idx, (ld, bd) in enumerate([
        ("Sıfır Yetenek Kaybı:", "Modeli \"ipucuyla öğretmeye\" eğitmek, terim bulma becerisine hiç zarar vermedi (hatta +2 puan artırdı)."),
        ("Temiz Çıktı:", "Tüm çıktılar sıfır biçim hatası ve sıfır yabancı karakterle üretildi."),
    ]):
        p = tf6.paragraphs[0] if idx == 0 else tf6.add_paragraph()
        p.space_after = Pt(6)
        p.line_spacing = 1.18
        for txt, bld, col in [("▪ ", True, BOUN_BLUE), (ld + " ", True, TEXT_DARK), (bd, False, TEXT_DARK)]:
            r = p.add_run()
            r.text = txt
            r.font.name = FONT
            r.font.size = Pt(12)
            r.font.bold = bld
            r.font.color.rgb = col

    # =========================================================================
    # SLAYT 7: NORMAL DİZÜSTÜ BİLGİSAYARDA TAM DOĞRULAMA
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(s7, "5. Sıradan Bir Dizüstü Bilgisayarda (8 GB) Neler Çalışıyor?", 7)
    add_textbox(
        s7, 0.55, 0.98, 12.23, 0.42,
        "Süper bilgisayar gerektirmeden, öğrencinin kendi evindeki 8 GB ekran kartlı bir dizüstü bilgisayarda (RTX 5060) 4 temel özellik test edildi:",
        size=12.5, color=TEXT_DARK,
    )
    add_styled_table(
        s7, 0.55, 1.48, 12.23, 3.85,
        ["Test Edilen Özellik", "Ne Test Edildi?", "Elde Edilen Sonuç"],
        [
            ["1. Gürültülü Ses–Yazı", "8 ders kaydı (temizden yoğun gürültüye)", "Temiz seste hata yalnızca %2.1; yoğun gürültüde bile okunabilir (%5.1). Bir saatlik dersi 2 dakikadan kısa sürede yazıya döküyor."],
            ["2. Otomatik Terim Bulma", "5 dersteki 146 gerçek teknik terim", "Hafif 4 milyarlık model (Qwen3.5-4B) sadece 3.6 GB bellekle %51.1 genel puan aldı (rakiplerinden 14–41 puan yüksek)."],
            ["3. Anlık Kopya Filtresi", "32 Türkçe ve İngilizce soru", "Sadece 3.0 GB bellekle kopya isteklerinin %100'ünü yakaladı, normal sorularda 0 yanlış alarm verdi (yarım saniyede yanıt)."],
            ["4. Otomatik Eğitim Videosu", "5 farklı animasyon + Türkçe/EN ses", "5 videonun 5'i de ilk seferde hatasız üretildi; ortalama yapım süresi 7.2 saniye, ses–görüntü uyumu ~0.3 sn farkla tutarlı."],
        ],
        [2.75, 3.15, 6.33],
        font_size=11.5,
        bold_cols={0},
    )
    add_card(
        s7, 0.55, 5.52, 12.23, 1.28, "Donanım Sınırı Gözlemi",
        [
            ("Gerçekçi Sınır:", "8 GB bellekli bir dizüstünde Windows'un kendi kullanımı (~1.5 GB) düşüldüğünde 4 milyar parametreli modeller tamamen ekran kartında akıcı çalışıyor; 8 milyar ve üzeri modeller ise yavaşlayıp sunucuya ihtiyaç duyuyor."),
        ],
        font_size=12,
    )

    # =========================================================================
    # SLAYT 8: İKİ MODEL DENETİMLİ SES-YAZI STÜDYOSU
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(s8, "6. Yeni Geliştirdiğimiz Araç: İki Yapay Zekâlı Ses–Yazı Stüdyosu", 8)
    add_textbox(
        s8, 0.55, 0.98, 12.23, 0.42,
        "Ders kayıtlarını yazıya dökerken tek bir yapay zekânın yaptığı gizli hataları yakalamak için yeni bir masaüstü doğrulama uygulaması geliştirdik:",
        size=12.5, color=TEXT_DARK,
    )
    add_card(
        s8, 0.55, 1.52, 6.0, 5.25, "İki Bağımsız Yapay Zekâ Birbirini Denetliyor",
        [
            ("Bağımsız Çift Çeviri:", "Aynı ders sesini iki farklı ses-yazı modeli (Whisper Turbo ve Whisper Medium) birbirinden habersiz yazıya döküyor."),
            ("Akıllı Parçalama:", "Ses 20 saniyelik dilimlere bölünüyor; böylece Türkçe cümlelerin sonu kesilmiyor ve sessiz bölümlerde uydurma yazı (\"Altyazı M.K.\") engelleniyor."),
            ("Otomatik Fark Listesi:", "Sistem iki metni kelime kelime karşılaştırıp yalnızca farklı yazdıkları yerleri dakika–saniye bilgisiyle önümüze çıkarıyor."),
        ],
        numbered=True,
        font_size=12.5,
    )
    add_card(
        s8, 6.78, 1.52, 6.0, 5.25, "İnsan Son Kontrolü ve Tek Tıkla Düzeltme",
        [
            ("Tek Tıkla Dinle:", "Fark olan kelimenin yanındaki \"Dinle\" butonuna basınca ses doğrudan o saniyeden başlıyor."),
            ("Hızlı Karar ve Hata Raporu:", "\"Model A doğru\", \"Model B doğru\" ya da \"İkisi de hatalı, doğrusu şu\" diyerek hatayı kaydedip metni anında düzeltebiliyoruz."),
            ("Otomatik Aktarım:", "Onaylanan temiz ders metinleri doğrudan terim etiketleme uygulamamıza aktarılıyor."),
            ("Canlı Deneme:", "İngilizce (2 dk, %99.6 uyum) ve Türkçe (6.5 dk) derslerde başarıyla test edildi."),
        ],
        font_size=12.5,
    )

    # =========================================================================
    # SLAYT 9: TEZ KONTROLÜ VE HEDEFLERİN KARŞILANMA DURUMU
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(s9, "7. Tez Raporu Denetimi: Hedeflerimizin Ne Kadarını Başardık?", 9)
    add_textbox(
        s9, 0.55, 0.96, 12.23, 0.42,
        "150 sayfalık İngilizce final tez raporu (6.59 MB, sıfır basım hatası) bağımsız bir hakem gözüyle baştan sona kontrol edildi; başarılarımız ve dürüst sınırlarımız tek tabloda toplandı:",
        size=12, color=TEXT_DARK,
    )
    add_styled_table(
        s9, 0.55, 1.44, 12.23, 4.02,
        ["Proje Hedefi", "Ölçülen Gerçek Sonuç", "Açıklama", "Durum"],
        [
            ["Doğru ve Hızlı Ses–Yazı", "TR %3.7, EN %1.1 hata", "Gerçek zamandan ~30 kat hızlı", "Tamamlandı"],
            ["Otomatik Terim Bulma", "%51.1 (dizüstü) / %47.7 (sunucu)", "5 dersteki 146 gerçek terimde test edildi", "Tamamlandı"],
            ["Gerçek İnsan Onayı", "42 – 10 tercih (%80.8)", "49 katılımcı, istatistiksel olarak çok güçlü", "Tamamlandı"],
            ["Çok Düşük Bellek (<2 GB)", "Ses 0.8 GB; Dil modeli 3.0 GB", "8 GB dizüstüne rahat sığıyor ama 2 GB üstü", "Kısmen"],
            ["Anlık Yanıt (<2 sn)", "Ön-filtre 0.2–0.5 sn; Tam yanıt 5 sn", "Güvenlik anlık; uzun açıklama ~5 sn sürüyor", "Kısmen"],
            ["İkinci İnsan Hakem Kontrolü", "413 örnek tek kişiyle incelendi", "İkinci bağımsız değerlendirici henüz yok", "Açık Kaldı"],
        ],
        [2.95, 3.35, 4.33, 1.60],
        font_size=11.5,
        bold_cols={0},
        status_col=3,
    )
    add_card(
        s9, 0.55, 5.60, 12.23, 1.22, "Bilimsel Dürüstlük Düzeltmeleri",
        [
            ("Net ve Ölçülü İfadeler:", "Tezdeki aşırı iddialı ifadeler temizlendi (genel bir \"%15 hata sınırı\" iddiası kaldırıldı, istatistiksel olarak anlamlı olmayan farklar açıkça belirtildi ve tüm tablo/başlık taşmaları düzeltildi)."),
        ],
        font_size=12,
    )

    # =========================================================================
    # SLAYT 10: ÜNİVERSİTE SÜPER BİLGİSAYARI (HPC) SON DURUM
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(s10, "8. Üniversite Süper Bilgisayarındaki (HPC) Son Durum", 10)
    add_card(
        s10, 0.55, 1.22, 6.0, 5.45, "Tamamlanan ve Sırada Bekleyen Testler",
        [
            ("Son 2 Haftada Bitenler:", "Planlanan 5 büyük sunucu deneyinin tamamı sorunsuz bitti, indirildi ve 150 sayfalık teze eklendi."),
            ("Şu An Sırada Bekleyen:", "Yeni nesil 35 milyarlık model testi (Job 37244) kuyrukta 1. sırada bekliyor."),
            ("Neden Bekliyor?", "Okulun 8 ekran kartı şu an diğer araştırmacıların uzun eğitim işleriyle tamamen dolu; ilk boşalan kartta bizim işimiz otomatik başlayacak."),
        ],
        font_size=13,
    )
    add_card(
        s10, 6.78, 1.22, 6.0, 5.45, "Sıradaki Test: Yeni Nesil Qwen4-35B Modeli",
        [
            ("Neden Test Ediyoruz?", "Yeni çıkan, 35 milyar parametreli ama her kelimede sadece ~3.8 milyarını çalıştıran çok hızlı ve verimli bir açık model."),
            ("Teknik Hazırlık Tamam:", "Yeni Python ve yazılım gereksinimleri geçici bellek alanında çözüldü; disk kotamızı hiç doldurmadan çalışacak."),
            ("Ne Ölçecek?", "Kaynağa sadakat, kopya engelleme, terim bulma ve hız yönünden bizim 14 milyarlık modelimizle doğrudan kıyaslanacak."),
        ],
        font_size=13,
    )

    # =========================================================================
    # SLAYT 11: GENEL DURUM & FİNAL SAVUNMA HAZIRLIĞI
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_chrome(s11, "9. Genel Proje Durumu ve Final Savunma Hazırlığı", 11)
    add_card(
        s11, 0.55, 1.15, 6.0, 4.78, "Şu An Teslime Hazır Olanlar",
        [
            ("Final Tez Raporu:", "150 sayfalık İngilizce rapor, tüm yeni deneyler ve 49 kişilik insan çalışmasıyla güncellenip derlendi."),
            ("İnsan Kanıtı:", "Gerçek katılımcıların %80.8'i bizim ipucuyla öğreten sistemimizi tercih etti."),
            ("Güvenli ve Ekonomik Mimari:", "Kopya engelleme %97.9'a çıkarken sunucu maliyeti %64 düştü."),
            ("Çalışan Uygulamalar:", "Çift-modelli ses-yazı stüdyosu, terim aracı ve otomatik video üretici hazır."),
        ],
        font_size=12.5,
    )
    add_card(
        s11, 6.78, 1.15, 6.0, 4.78, "Kalan Son 3 Adım",
        [
            ("35B Model Sonucunu Eklemek:", "Sunucudaki son test bitince 14B, 33B ve 35B modellerin kıyas tablosunu teze işlemek."),
            ("Ek Doğrulanmış Ders Kaydı:", "Yeni çift-modelli ses-yazı aracımızla isteğe bağlı birkaç yeni Türkçe/İngilizce ders daha doğrulamak."),
            ("Final Jüri Savunması:", "15 dakikalık savunma sunumunu ve dizüstü bilgisayarda canlı sistem demosunu prova etmek."),
        ],
        numbered=True,
        font_size=12.5,
    )
    # Bottom thank-you banner
    add_rect(s11, Inches(0.55), Inches(6.14), Inches(12.23), Inches(0.66), BOUN_BLUE)
    add_textbox(
        s11, Inches(0.55), Inches(6.28), Inches(12.23), Inches(0.42),
        "Teşekkürler — Görüş ve Yönlendirmeleriniz İçin Hazırım",
        size=15, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"SAVED_PPTX: {out_path} ({out_path.stat().st_size} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "Fatih_Hoca_Son_2_Hafta_Sunumu_10Aralik2026_v2.pptx"
    build_deck(out)
