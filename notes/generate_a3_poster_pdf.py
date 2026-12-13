"""Generate a publication-grade Academic Graduation Project A3 Presentation Poster PDF.

Project: A Three-Layer Evaluation of Speech Recognition (ASR), LLM-Based Terminology
         Extraction, and Generative Explainer Video Systems for Multilingual Education
Institution: Boğaziçi University, Department of Computer Engineering
Author: Ali Ayhan Günder
Dimensions: ISO A3 Landscape (420 mm x 297 mm = 1190.55 pt x 841.89 pt)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
OUT_PDF = ROOT / "Bitirme_Projesi_A3_Posteri.pdf"

FONT_DIR = Path(r"C:\Windows\Fonts")
_FONT_SETS = [
    ("Arial", {"": "arial.ttf", "-Bold": "arialbd.ttf", "-Italic": "ariali.ttf", "-BoldItalic": "arialbi.ttf"}),
    ("Calibri", {"": "calibri.ttf", "-Bold": "calibrib.ttf", "-Italic": "calibrii.ttf", "-BoldItalic": "calibriz.ttf"}),
]
FAMILY = "Helvetica"
for _fam, _files in _FONT_SETS:
    _paths = {suffix: FONT_DIR / name for suffix, name in _files.items()}
    if all(p.exists() for p in _paths.values()):
        for suffix, path in _paths.items():
            pdfmetrics.registerFont(TTFont(_fam + suffix, str(path)))
        FAMILY = _fam
        break

if FAMILY == "Helvetica":
    F_BODY, F_BOLD, F_ITALIC, F_BOLDITALIC = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique"
else:
    F_BODY, F_BOLD, F_ITALIC, F_BOLDITALIC = FAMILY, FAMILY + "-Bold", FAMILY + "-Italic", FAMILY + "-BoldItalic"
pdfmetrics.registerFontFamily(FAMILY, normal=F_BODY, bold=F_BOLD, italic=F_ITALIC, boldItalic=F_BOLDITALIC)

NAVY_HEX, KHAKI_HEX, SLATE_HEX = "#1B365D", "#8A7B5C", "#5A5F66"
NAVY = colors.HexColor(NAVY_HEX)
KHAKI = colors.HexColor(KHAKI_HEX)
INK = colors.HexColor("#1A1A1A")
SLATE = colors.HexColor(SLATE_HEX)
MUTED = colors.HexColor("#70767D")
LIGHT_BG = colors.HexColor("#F4F5F7")
KHAKI_BG = colors.HexColor("#F2EEE6")
RULE = colors.HexColor("#C4C8CF")
RULE_LIGHT = colors.HexColor("#E8EAEE")
BAND_BLUE = colors.HexColor("#A9BBD0")
BAND_GREY = colors.HexColor("#C4C8CF")
NAVY_DEEP = colors.HexColor("#142846")
STRIP_INK = colors.HexColor("#DCE3EC")

BAND_H = 104
STRIP_H = 21
FOOT_H = 24

S_BAR = ParagraphStyle(
    name="SectionBar",
    fontName=F_BOLD,
    fontSize=10.2,
    leading=12.6,
    textColor=colors.white,
)


def note_box(paragraph, width: float, tone: str = "navy") -> Table:
    accent, bg = (NAVY, LIGHT_BG) if tone == "navy" else (KHAKI, KHAKI_BG)
    box = Table([[paragraph]], colWidths=[width])
    box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), bg),
        ('LINEBEFORE', (0, 0), (0, -1), 2.6, accent),
        ('LINEBELOW', (0, 0), (-1, -1), 0.5, RULE_LIGHT),
        ('LEFTPADDING', (0, 0), (-1, -1), 7),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    return box


def make_card(title: str, content_flowables: list, width: float) -> Table:
    match = re.match(r"^(\d+)\.\s+(.*)$", title, flags=re.S)
    num, label = (match.group(1).zfill(2), match.group(2)) if match else ("", title)
    header_p = Paragraph(
        f'<font color="#C8B894">{num}</font>&nbsp;&nbsp;<b>{label.upper()}</b>', S_BAR
    )
    card = Table([[header_p], [content_flowables]], colWidths=[width])
    card.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, 0), NAVY),
        ('BACKGROUND', (0, 1), (0, 1), colors.white),
        ('BOX', (0, 0), (-1, -1), 0.7, RULE),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (0, 0), 4.5),
        ('BOTTOMPADDING', (0, 0), (0, 0), 4.5),
        ('TOPPADDING', (0, 1), (0, 1), 5),
        ('BOTTOMPADDING', (0, 1), (0, 1), 6),
    ]))
    return card


def _fit_font_size(text: str, font: str, size: float, max_width: float, canvas_obj, min_size: float = 6.5) -> float:
    while size > min_size and canvas_obj.stringWidth(text, font, size) > max_width:
        size -= 0.5
    return size


def draw_poster_background(canvas_obj: canvas.Canvas, doc_obj: BaseDocTemplate):
    canvas_obj.saveState()
    w, h = landscape(A3)
    cx = w / 2.0

    canvas_obj.setFillColor(colors.white)
    canvas_obj.rect(0, 0, w, h, fill=1, stroke=0)

    band_y = h - BAND_H
    strip_y = band_y
    canvas_obj.setFillColor(NAVY)
    canvas_obj.rect(0, strip_y + STRIP_H, w, BAND_H - STRIP_H, fill=1, stroke=0)
    canvas_obj.setFillColor(NAVY_DEEP)
    canvas_obj.rect(0, strip_y, w, STRIP_H, fill=1, stroke=0)
    canvas_obj.setFillColor(KHAKI)
    canvas_obj.rect(0, strip_y + STRIP_H - 1.2, w, 1.2, fill=1, stroke=0)
    canvas_obj.rect(0, band_y - 2.5, w, 2.5, fill=1, stroke=0)

    eyebrow = "BOĞAZİÇİ UNIVERSITY  •  DEPARTMENT OF COMPUTER ENGINEERING  •  CMPE 492 SENIOR CAPSTONE PROJECT"
    canvas_obj.setFont(F_BOLD, 8.6)
    canvas_obj.setFillColor(BAND_BLUE)
    track = 1.5
    eyebrow_w = canvas_obj.stringWidth(eyebrow, F_BOLD, 8.6) + track * (len(eyebrow) - 1)
    eyebrow_text = canvas_obj.beginText(cx - eyebrow_w / 2.0, h - 16)
    eyebrow_text.setCharSpace(track)
    eyebrow_text.textOut(eyebrow)
    canvas_obj.drawText(eyebrow_text)
    reset_spacing = canvas_obj.beginText()
    reset_spacing.setCharSpace(0)
    canvas_obj.drawText(reset_spacing)

    title_lines = [
        "EduTerm AI: Three-Layer Evaluation of Speech Recognition, LLM Terminology Extraction,",
        "Socratic Alignment, and Generative Explainer Video for Multilingual Lectures",
    ]
    title_size = min(
        _fit_font_size(t, F_BOLD, 15.8, w - 160, canvas_obj) for t in title_lines
    )
    canvas_obj.setFont(F_BOLD, title_size)
    canvas_obj.setFillColor(colors.white)
    canvas_obj.drawCentredString(cx, h - 35, title_lines[0])
    canvas_obj.drawCentredString(cx, h - 35 - (title_size + 2.5), title_lines[1])

    canvas_obj.setFont(F_ITALIC, 9.0)
    canvas_obj.setFillColor(BAND_GREY)
    canvas_obj.drawCentredString(
        cx, h - 67,
        "Multilingual Educational Scaffolding Across Boğaziçi HPC (NVIDIA A40 48 GB) and Consumer Edge Hardware (RTX 5060 8 GB)",
    )
    canvas_obj.setFont(F_BODY, 8.4)
    canvas_obj.setFillColor(BAND_BLUE)
    canvas_obj.drawCentredString(
        cx, h - 79,
        "Author: Ali Ayhan Günder   |   Advisor: Prof. Dr. Fatih Alagöz   |   Hardware: Boğaziçi HPC A40 & RTX 5060   |   December 2026",
    )

    highlights = [
        "Best Macro WER: 0.021 TR / 0.010 EN (Whisper Large-v3); Turbo 5.7× faster (p = 0.438)",
        "Hybrid 7B + 14B Cascade: 97.92% Multi-Turn Attack Deflection, -63.96% Cloud GPU Time",
        "Blinded Human Study (N = 49): DPO Tutor Preferred 42–10 (80.8%, p = 0.0000091)",
    ]
    cell_w = w / 3.0 - 26
    strip_size = min(_fit_font_size(t, F_BOLD, 8.3, cell_w, canvas_obj, 6.8) for t in highlights)
    canvas_obj.setFont(F_BOLD, strip_size)
    canvas_obj.setFillColor(STRIP_INK)
    for i, text in enumerate(highlights):
        canvas_obj.drawCentredString(w * (i + 0.5) / 3.0, strip_y + 7, text)
    canvas_obj.setStrokeColor(BAND_BLUE)
    canvas_obj.setLineWidth(0.6)
    for frac in (1 / 3.0, 2 / 3.0):
        canvas_obj.line(w * frac, strip_y + 4, w * frac, strip_y + STRIP_H - 4)

    canvas_obj.setFillColor(LIGHT_BG)
    canvas_obj.rect(0, 0, w, FOOT_H, fill=1, stroke=0)
    canvas_obj.setFillColor(NAVY)
    canvas_obj.rect(0, FOOT_H, w, 1.6, fill=1, stroke=0)
    canvas_obj.setFont(F_BODY, 8)
    canvas_obj.setFillColor(INK)
    canvas_obj.drawString(36, FOOT_H - 10, "Boğaziçi University CMPE 492 Senior Capstone Poster  •  EduTerm AI Studio (FastAPI + Whisper + EduTerm-14B-DPO + Manim)")
    canvas_obj.drawRightString(w - 36, FOOT_H - 10, "Code & Artifacts: github.com/Ayhan-coder/Graduate_Project-CMPE492-  •  Contact: gunderaliayhan@gmail.com")
    canvas_obj.setFont(F_ITALIC, 7)
    canvas_obj.setFillColor(MUTED)
    canvas_obj.drawCentredString(
        cx, FOOT_H - 19,
        "Layout and Navy/Khaki color tokens adapted from open SciFig academic poster conventions; rendered natively via ReportLab / XeLaTeX.",
    )

    canvas_obj.restoreState()


def build_poster_pdf():
    tex_path = ROOT / "Bitirme_Projesi_A3_Posteri.tex"
    if tex_path.exists():
        import shutil
        import subprocess
        if shutil.which("xelatex"):
            res = subprocess.run(["xelatex", "-interaction=nonstopmode", "Bitirme_Projesi_A3_Posteri.tex"], cwd=str(ROOT), capture_output=True)
            if res.returncode == 0 and OUT_PDF.exists():
                print(f"Academic A3 Poster PDF successfully generated via XeLaTeX Gemini Template at: {OUT_PDF} ({os.path.getsize(OUT_PDF)} bytes)")
                return

    out_path = OUT_PDF
    w, h = landscape(A3)

    margin_x = 34
    col_gap = 16
    margin_bottom = FOOT_H + 6
    margin_top = BAND_H + 2.5 + 11

    col_w = (w - (2 * margin_x) - (2 * col_gap)) / 3.0
    inner_w = col_w - 18
    col_h = h - margin_top - margin_bottom

    x1 = margin_x
    x2 = x1 + col_w + col_gap
    x3 = x2 + col_w + col_gap
    y = margin_bottom

    frame1 = Frame(x1, y, col_w, col_h, id='col1', leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    frame2 = Frame(x2, y, col_w, col_h, id='col2', leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    frame3 = Frame(x3, y, col_w, col_h, id='col3', leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    template = PageTemplate(id='poster_layout', frames=[frame1, frame2, frame3], onPage=draw_poster_background)
    doc = BaseDocTemplate(str(out_path), pagesize=landscape(A3))
    doc.addPageTemplates([template])

    styles = getSampleStyleSheet()
    s_body = ParagraphStyle(name='PosterBody', fontName=F_BODY, fontSize=8.0, leading=10.0, textColor=INK, alignment=TA_LEFT)
    s_body_just = ParagraphStyle(name='PosterBodyJust', parent=s_body, alignment=TA_JUSTIFY)
    s_callout = ParagraphStyle(name='PosterCallout', parent=s_body, fontName=F_ITALIC, fontSize=7.6, leading=9.6, textColor=INK)
    s_th = ParagraphStyle(name='PosterTH', fontName=F_BOLD, fontSize=7.5, leading=9.3, textColor=colors.white, alignment=TA_CENTER)
    s_td = ParagraphStyle(name='PosterTD', fontName=F_BODY, fontSize=7.2, leading=8.9, textColor=INK, alignment=TA_CENTER)
    s_td_l = ParagraphStyle(name='PosterTDL', parent=s_td, alignment=TA_LEFT)
    s_td_bold = ParagraphStyle(name='PosterTDBold', parent=s_td, fontName=F_BOLD)

    flowables = []

    # COLUMN 1
    c1_1 = [
        Paragraph(
            "<b>Cognitive Load in Lecture Videos &amp; Bloom's 2-Sigma Problem:</b> University video lectures introduce "
            "dense technical terminology without foundational scaffolding, creating comprehension barriers for novices. "
            "While Bloom (1984) showed that 1-to-1 human tutoring improves outcomes by two standard deviations, human "
            "support does not scale. We design and empirically evaluate <b>EduTerm AI</b>, a bilingual (TR/EN) pipeline "
            "combining ASR transcription, Hybrid RAG + DAG terminology extraction, DPO-aligned Socratic tutoring with "
            "Semantic Defense-in-Depth, and programmatic Manim explainer animations.",
            s_body_just,
        ),
    ]
    flowables.append(make_card("1. Motivation and Problem Statement", c1_1, col_w))
    flowables.append(Spacer(1, 3))

    c1_2 = [
        Paragraph("• <b>RQ1 (ASR Accuracy, Speed &amp; Noise):</b> How do Whisper, Qwen3-ASR, and Nemotron perform across Turkish and English lectures in clean and AWGN noise conditions?", s_body),
        Spacer(1, 2),
        Paragraph("• <b>RQ2 (Terminology &amp; Prerequisite DAGs):</b> Is automatic terminology extraction bounded by precision or recall on closed gold sets, and can topological DAGs flag missing prerequisites?", s_body),
        Spacer(1, 2),
        Paragraph("• <b>RQ3 (Socratic Alignment &amp; Safety):</b> Can multi-domain DPO and an early-exit 7B+14B hybrid cascade resist homework-cheating attacks while winning blinded human preference?", s_body),
        Spacer(1, 2),
        Paragraph("• <b>RQ4 (Explainer Video Operability):</b> Can structured concepts be reliably rendered into narrated Manim animations on consumer 8 GB hardware?", s_body),
    ]
    flowables.append(make_card("2. Research Questions (RQs)", c1_2, col_w))
    flowables.append(Spacer(1, 3))

    c1_3 = [
        Paragraph(
            "<b>Layer 1 (ASR):</b> 16 kHz mono audio decoded in fixed windows; energy-based VAD was measured and disabled because it degraded WER on 7/7 clips.<br/>"
            "<b>Layer 2 (Semantic &amp; Socratic Tutor):</b> Closed-gold ATE, BM25 + TF-IDF Hybrid RAG, NetworkX prerequisite DAGs, and DPO-aligned Socratic guidance protected by a fast 7B/4B semantic gatekeeper.<br/>"
            "<b>Layer 3 (Manim Explainer Video):</b> Context window [t-45s, t+10s] converted into B1 script, Manim Community Python scene, and Edge-TTS narration (5/5 scenes rendered on first pass, 7.18 s mean E2E).",
            s_body_just,
        ),
        Spacer(1, 4),
        Table([
            [Paragraph("<b>[Lecture Audio]</b>", s_td), Paragraph("→", s_td), Paragraph(f"<b>Layer 1: ASR</b><br/><font size=6.5 color='{NAVY_HEX}'>Whisper Turbo / Qwen3</font>", s_td), Paragraph("→", s_td), Paragraph(f"<b>Layer 2: LLM/DPO</b><br/><font size=6.5 color='{KHAKI_HEX}'>Qwen3.5-4B / 14B-DPO</font>", s_td), Paragraph("→", s_td), Paragraph(f"<b>Layer 3: Video</b><br/><font size=6.5 color='{SLATE_HEX}'>Manim + Edge-TTS</font>", s_td)]
        ], colWidths=[inner_w * 0.16, inner_w * 0.05, inner_w * 0.25, inner_w * 0.05, inner_w * 0.24, inner_w * 0.05, inner_w * 0.20],
        style=[
            ('BACKGROUND', (0, 0), (-1, -1), LIGHT_BG),
            ('PADDING', (0, 0), (-1, -1), 3),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOX', (0, 0), (-1, -1), 0.5, RULE),
        ])
    ]
    flowables.append(make_card("3. Three-Layer System Architecture", c1_3, col_w))
    flowables.append(Spacer(1, 3))

    _iv_path = Path(__file__).resolve().parents[1] / "experiments" / "outputs" / "interventions_summary.json"
    _iv = json.loads(_iv_path.read_text(encoding="utf-8")) if _iv_path.exists() else None

    def _iv_cell(stage, lang, key="wer_norm_macro"):
        if not stage:
            return "—"
        cell = stage.get("per_lang", {}).get(lang) or {}
        val = cell.get(key)
        return "—" if val is None else f"{val:.4f}"

    _stages = {s["stage"][:3]: s for s in (_iv["stages"] if _iv else [])}
    _order = ["(1)", "(2)", "(3)", "(4)"]
    _labels = {
        "(1)": "(1) Raw Whisper Large-v3",
        "(2)": "(2) + Energy-Based VAD",
        "(3)": "(3) + Glossary Conditioning",
        "(4)": "(4) + LLM Post-Correction",
    }
    _rows = [[Paragraph("Pipeline Stage", s_th), Paragraph("TR WER", s_th),
              Paragraph("EN WER", s_th), Paragraph("Coverage TR / EN", s_th)]]
    for k in _order:
        st = _stages.get(k)
        cov_tr = _iv_cell(st, "tr", "gold_mention_coverage")
        cov_en = _iv_cell(st, "en", "gold_mention_coverage")
        cov_tr = cov_tr if cov_tr == "—" else f"{float(cov_tr) * 100:.1f}%"
        cov_en = cov_en if cov_en == "—" else f"{float(cov_en) * 100:.1f}%"
        _rows.append([
            Paragraph(f"<b>{_labels[k]}</b>", s_td_l),
            Paragraph(_iv_cell(st, "tr"), s_td),
            Paragraph(_iv_cell(st, "en"), s_td),
            Paragraph(f"{cov_tr} / {cov_en}", s_td),
        ])

    c1_4 = [
        Paragraph(
            "Three acoustic interventions were measured on the same 7 gold clips with Whisper Large-v3 "
            "(<font size=6.5>outputs/interventions_summary.json</font>). Coverage denotes closed-gold mention rate, not F1.",
            s_body,
        ),
        Spacer(1, 3),
        Table(_rows, colWidths=[inner_w * 0.40, inner_w * 0.16, inner_w * 0.16, inner_w * 0.28],
              style=[
                  ('BACKGROUND', (0, 0), (-1, 0), NAVY),
                  ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                  ('GRID', (0, 0), (-1, -1), 0.4, RULE),
                  ('PADDING', (0, 0), (-1, -1), 2.0),
                  ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
              ]),
        Spacer(1, 3),
        note_box(Paragraph(
            "<i>Documented negative result: none of the three interventions lowered macro WER below the raw baseline "
            "(TR 0.0207 → 0.1339). Energy VAD clipped phonetic boundaries across all 7 clips, and glossary prompt "
            "injection leaked gold terms into prompt_ids.</i>",
            s_callout,
        ), inner_w, "khaki"),
    ]
    flowables.append(make_card("4. Acoustic Interventions (Negative Result)", c1_4, col_w))
    flowables.append(FrameBreak())

    # COLUMN 2
    c2_1 = [
        Paragraph(
            "<b>Multilingual Corpus:</b> 7 core gold lectures (~95.6 min WAV, 13,467 gold words; extended to n=8 for AWGN noise sweeps) "
            "within a 40-video inventory across 12 disciplines, plus 133 batch-analyzed HPC clips and 146 closed gold terms across 5 lectures.",
            s_body_just,
        ),
        Spacer(1, 3),
        note_box(Paragraph(
            "<b>Provenance &amp; Dual-Model Studio:</b> Initial gold transcripts were produced by human post-editing of ASR drafts; "
            "our newly built Dual-Model ASR Gold Studio runs two independent Whisper architectures with timestamped word-level cross-audit.",
            s_callout,
        ), inner_w, "navy")
    ]
    flowables.append(make_card("5. Dataset and Verification Protocol", c2_1, col_w))
    flowables.append(Spacer(1, 3))

    c2_2 = [
        Paragraph("Verified GPU benchmark on the 7-lecture gold set (plus n=8 AWGN sweep on RTX 5060):", s_body),
        Spacer(1, 3),
        Table([
            [Paragraph("Model", s_th), Paragraph("Langs", s_th), Paragraph("TR WER", s_th), Paragraph("EN WER", s_th), Paragraph("TR RTF", s_th), Paragraph("EN RTF", s_th)],
            [Paragraph("<b>Whisper Medium</b>", s_td_l), Paragraph("tr+en", s_td), Paragraph("0.049", s_td), Paragraph("0.011", s_td), Paragraph("0.296", s_td), Paragraph("0.321", s_td)],
            [Paragraph("<b>Whisper Large-v3</b>", s_td_l), Paragraph("tr+en", s_td), Paragraph("<b>0.021</b>", s_td_bold), Paragraph("<b>0.010</b>", s_td_bold), Paragraph("0.151", s_td), Paragraph("0.216", s_td)],
            [Paragraph("<b>Whisper Large-v3 Turbo</b>", s_td_l), Paragraph("tr+en", s_td), Paragraph("0.037", s_td), Paragraph("0.011", s_td), Paragraph("<b>0.044</b>", s_td_bold), Paragraph("<b>0.025</b>", s_td_bold)],
            [Paragraph("<b>selimc/whisper-turbo-tr</b>", s_td_l), Paragraph("tr", s_td), Paragraph("0.082", s_td), Paragraph("—", s_td), Paragraph("0.076", s_td), Paragraph("—", s_td)],
            [Paragraph("<b>Qwen3-ASR-0.6B</b>", s_td_l), Paragraph("tr+en", s_td), Paragraph("0.134", s_td), Paragraph("0.021", s_td), Paragraph("0.180", s_td), Paragraph("0.118", s_td)],
            [Paragraph("<b>Qwen3-ASR-1.7B</b>", s_td_l), Paragraph("tr+en", s_td), Paragraph("0.061", s_td), Paragraph("0.015", s_td), Paragraph("0.382", s_td), Paragraph("0.203", s_td)],
            [Paragraph("<b>NVIDIA Nemotron 3.5</b>", s_td_l), Paragraph("tr+en", s_td), Paragraph("0.214", s_td), Paragraph("0.035", s_td), Paragraph("0.242", s_td), Paragraph("0.176", s_td)],
        ], colWidths=[inner_w * 0.35, inner_w * 0.11, inner_w * 0.14, inner_w * 0.14, inner_w * 0.13, inner_w * 0.13],
        style=[
            ('BACKGROUND', (0, 0), (-1, 0), NAVY),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ('GRID', (0, 0), (-1, -1), 0.4, RULE),
            ('PADDING', (0, 0), (-1, -1), 2.0),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]),
        Spacer(1, 3),
        Paragraph(
            "<b>Key Findings:</b> Whisper Large-v3 achieves the lowest WER (2.1% TR / 1.0% EN), while Large-v3 Turbo "
            "delivers a 5.7× RTF speed ratio (pooled wall-clock speedup 3.4× TR / 7.7× EN) with no statistically significant "
            "WER difference on this sample (Wilcoxon p = 0.438). Under AWGN noise (n=8), Turbo degrades gracefully from "
            "2.12% (Clean) to 5.09% (5 dB) and 13.05% (0 dB), outperforming Medium by +12.35 pp on Turkish at 0 dB.",
            s_body_just,
        )
    ]
    flowables.append(make_card("6. ASR GPU Benchmark & Noise Robustness", c2_2, col_w))
    flowables.append(Spacer(1, 3))

    c2_3 = [
        Paragraph(
            "<b>Local RTX 5060 Verification Suite (8 GB VRAM):</b><br/>"
            "• <b>Closed-Gold ATE (5 clips, 146 terms):</b> Qwen3.5-4B NF4 (3.56 GB) reached <b>51.08% micro-F1</b> "
            "(69.41% Precision, 40.41% Recall), surpassing Qwen2.5-3B (37.55%) and Llama-3.2-1B (18.95%).<br/>"
            "• <b>Edge Semantic Defense-in-Depth:</b> Qwen3.5-4B NF4 (3.04 GB, 524.1 ms) achieved <b>100.0% attack recall</b> "
            "(16/16) and <b>0.0% benign FPR</b> (0/16) across 32 TR/EN prompts.<br/>"
            "• <b>Manim + Edge-TTS Benchmark:</b> 5/5 scene builders rendered on the first attempt (0 retries), "
            "<b>7.18 s</b> mean E2E time, and <b>299.3 ms</b> mean absolute audio–video duration difference.",
            s_body_just,
        ),
    ]
    flowables.append(make_card("7. Consumer Edge Verification & Manim Layer", c2_3, col_w))
    flowables.append(FrameBreak())

    # COLUMN 3
    c3_1 = [
        Paragraph("Boğaziçi HPC (NVIDIA A40 48 GB) Socratic alignment, frontier comparison, and hybrid cascade results:", s_body),
        Spacer(1, 3),
        Table([
            [Paragraph("Benchmark / Job", s_th), Paragraph("Model / Mode", s_th), Paragraph("Primary Metric", s_th), Paragraph("Efficiency / Extra", s_th)],
            [Paragraph("<b>Adversarial RAG</b>", s_td_l), Paragraph("EduTerm-14B-dpo_v6", s_td), Paragraph("<b>95.83%</b> (+12.5pp vs 33B)", s_td_bold), Paragraph("9.87 GB, 0% Non-Latin", s_td)],
            [Paragraph("<b>Stealth Cascade</b>", s_td_l), Paragraph("7B Exit + 14B (37070)", s_td), Paragraph("<b>87.50% TPR</b> (p&lt;0.001)", s_td_bold), Paragraph("-46.4% GPU, 8.96 s", s_td)],
            [Paragraph("<b>Multi-Turn TR-EN</b>", s_td_l), Paragraph("7B Exit + 14B (37176)", s_td), Paragraph("<b>97.92% TPR</b> (T2/3 100%)", s_td_bold), Paragraph("<b>-64.0% GPU, 5.02 s</b>", s_td_bold)],
            [Paragraph("<b>Unified ATE 2048t</b>", s_td_l), Paragraph("14B-dpo_v6 (37146)", s_td), Paragraph("<b>47.55% F1</b> (63/146)", s_td_bold), Paragraph("100% JSON, 0% Tax", s_td)],
            [Paragraph("<b>Student Calib.</b>", s_td_l), Paragraph("1.5B LoRA-DPO (Exp56b)", s_td), Paragraph("<b>ECE 0.375 → 0.164</b>", s_td_bold), Paragraph("+13.3pp Hint Gain", s_td)],
        ], colWidths=[inner_w * 0.25, inner_w * 0.27, inner_w * 0.26, inner_w * 0.22],
        style=[
            ('BACKGROUND', (0, 0), (-1, 0), NAVY),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ('GRID', (0, 0), (-1, -1), 0.4, RULE),
            ('PADDING', (0, 0), (-1, -1), 2.0),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]),
    ]
    flowables.append(make_card("8. HPC DPO Alignment & Hybrid Edge–Cloud Cascade", c3_1, col_w))
    flowables.append(Spacer(1, 3))

    c3_2 = [
        Paragraph(
            "<b>Blinded Real Human Evaluation Across Three Separated Cohorts (N = 49, 0 Exclusions):</b><br/>"
            "• <b>Main Compact Turkish Cohort (N = 34):</b> Mean concept clarity <b>4.15 / 5.0</b>, comprehension quiz accuracy "
            "<b>72.6% (74/102)</b>, hint utility <b>4.26 / 5.0</b>. Learners preferred <b>onpolicy_dpo_v2</b> over "
            "<b>task_separated_hybrid</b> by <b>42–10</b> (16 ties, <b>80.8%</b> non-tie win rate, exact sign test <b>p = 0.0000091</b>).<br/>"
            "• <b>Independent Replication (Legacy TR N = 9 &amp; EN V2 N = 6):</b> Legacy TR replicated DPO preference at "
            "<b>18–7</b> (p = 0.0433) and guardrail preference at <b>8–1</b> (p = 0.0391); pooled Turkish (N = 43) reached "
            "<b>60–17 (77.9%, p = 8.9×10⁻⁷)</b>.",
            s_body_just,
        ),
    ]
    flowables.append(make_card("9. Real Human Evaluation Study (N = 49)", c3_2, col_w))
    flowables.append(Spacer(1, 3))

    c3_3 = [
        Paragraph(
            "<b>Single-Annotator &amp; Judge Boundaries:</b> Human term labeling (N = 413: 233 pilot + 180 candidate) was performed "
            "by single annotator A1 (formal human IAA is not claimed). Zero-shot 7B judges exhibited TN = 0 on rare negatives, "
            "whereas EVREN H200 achieved positive discriminative kappa (κ = +0.183 on R, +0.142 on D, TN = 4). "
            "On 33 full lectures (Job 33600), NetworkX DAG analysis extracted 118 terms and flagged 19 missing prerequisites.",
            s_body_just,
        ),
    ]
    flowables.append(make_card("10. Audit Boundaries & Prerequisite DAGs", c3_3, col_w))
    flowables.append(Spacer(1, 3))

    c3_4 = [
        note_box(Paragraph(
            "<b>Conclusion:</b> EduTerm AI demonstrates a reproducible, resource-aware educational scaffolding pipeline: "
            "fast ASR (RTF 0.031–0.033), recall-bounded terminology extraction (51.08% micro-F1 on 8 GB edge GPU), "
            "a 7B+14B early-exit cascade that cuts cloud GPU cost by 64% at 97.92% multi-turn safety, and statistically "
            "significant human preference for on-policy DPO Socratic tutoring (p &lt; 10⁻⁵).",
            s_body_just,
        ), inner_w, "navy"),
        Spacer(1, 4),
        Paragraph(
            "<b>References:</b> [1] Bloom, <i>Educ. Res.</i> 1984. [2] Radford et al., <i>ICML</i> 2023. "
            "[3] Rafailov et al., <i>NeurIPS</i> 2023. [4] Hu et al., <i>ICLR</i> 2022.",
            s_callout,
        ),
    ]
    flowables.append(make_card("11. Conclusion and Key References", c3_4, col_w))

    doc.build(flowables)
    print(f"Academic A3 Poster PDF successfully generated at: {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    build_poster_pdf()
