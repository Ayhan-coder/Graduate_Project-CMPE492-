"""Build the English A0 portrait poster from the CMPE 492 report and poster data."""
from math import pi, sin, exp
from pathlib import Path

from reportlab.lib.colors import HexColor, linearlyInterpolatedColor
from reportlab.lib.pagesizes import A0
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "Bitirme_Projesi_A0_Posteri_Dikey_EN.pdf"
W, H = A0
M = 88
SPAN = W - 2*M
GAP = 66
CW = (SPAN - 2*GAP)/3
LEFT, MID, RIGHT = [M + i*(CW + GAP) for i in range(3)]
INK, BODY, MUTED = "#103353", "#193752", "#425F77"
BLUE, TEAL, SKY = "#076AB9", "#00867F", "#32B7E3"
LIGHT, LINE, WHITE = "#E9F5FC", "#C7DBE9", "#FFFFFF"
FONTS = {"Body": "segoeui", "Semi": "seguisb", "Bold": "segoeuib", "Heavy": "seguibl"}
for face, filename in FONTS.items():
    pdfmetrics.registerFont(TTFont(face, f"C:/Windows/Fonts/{filename}.ttf"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold")


def text(x, y, value, size=25, face="Body", color=INK, align="left", limit=None):
    width = pdfmetrics.stringWidth(value, face, size)
    if limit and width > limit:
        raise ValueError(f"{value} needs {width:.1f} pt, available {limit:.1f}")
    x -= {"left": 0, "center": width/2, "right": width}[align]
    if x < 0 or x + width > W:
        raise ValueError(value)
    pdf.setFont(face, size)
    pdf.setFillColor(HexColor(color))
    pdf.drawString(x, H-y, value)
    return x + width


def paragraph(x, top, value, width=CW, size=26, leading=35, color=BODY, bottom=None):
    style = ParagraphStyle("body", fontName="Body", fontSize=size, leading=leading,
                           textColor=HexColor(color), splitLongWords=False)
    para = Paragraph(value, style)
    _, height = para.wrap(width, H)
    if bottom and top + height > bottom:
        raise ValueError(f"Overflow {top+height-bottom:.0f} pt at {top}: {value[:48]}")
    para.drawOn(pdf, x, H-top-height)
    return top+height


def rect(x, y, width, height, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, H-y-height, width, height, fill=1, stroke=0)


def line(x, y, xx, yy, color=LINE, weight=2):
    pdf.setStrokeColor(HexColor(color))
    pdf.setLineWidth(weight)
    pdf.line(x, H-y, xx, H-yy)


def circle(x, y, r, color):
    pdf.setFillColor(HexColor(color))
    pdf.circle(x, H-y, r, stroke=0, fill=1)


def arrow(x, y, xx, yy, color=BLUE, weight=3):
    line(x, y, xx, yy, color, weight)
    dx, dy = xx-x, yy-y
    length = (dx*dx+dy*dy)**0.5
    dx, dy = dx/length, dy/length
    for side in (-1, 1):
        line(xx, yy, xx-14*dx+side*8*dy, yy-14*dy-side*8*dx, color, weight)


def heading(x, y, label):
    rect(x, y, CW, 3, LINE)
    rect(x, y, 122, 6, BLUE)
    text(x, y+64, label, 42, "Bold", INK, limit=CW)


def annotation(x, y, title, body, bottom):
    text(x, y, title, 29, "Bold", BLUE, limit=CW)
    paragraph(x, y+15, body, bottom=bottom)


def masthead():
    rect(0, 0, W, 588, LIGHT)
    rect(0, 0, W, 13, BLUE)
    pdf.drawImage(str(ROOT/"img"/"boun_official_logo.png"), M, H-148, 108, 108, mask="auto")
    text(M+135, 87, "Boğaziçi University", 41, "Bold")
    text(M+136, 129, "Department of Computer Engineering", 28, "Semi", MUTED)
    text(W-M, 87, "CMPE 492", 36, "Bold", BLUE, "right")
    text(W-M, 129, "Capstone Project  /  2026", 27, "Semi", MUTED, "right")
    line(M, 171, W-M, 171, "#B4D4E9")
    end = text(M-5, 332, "EduTerm", 159, "Heavy")
    text(end+25, 332, "AI", 159, "Heavy", BLUE)
    text(M, 417, "Mapping technical terms and prerequisites", 61, "Bold", INK)
    text(M, 489, "in Turkish and English lectures", 61, "Bold", INK)
    text(M+2, 549, "Speech recognition, language models and educational knowledge graphs", 31, "Semi", BLUE)
    # A continuous speech signal resolves into the branches of a concept network.
    for k in range(34):
        t = k/33
        stroke = linearlyInterpolatedColor(HexColor("#20BBD3"), HexColor("#1554BC"), 0, 1, t)
        path = pdf.beginPath()
        for j in range(321):
            u = j/320
            x = 1405 + u*520
            envelope = sin(pi*u)**1.2
            amp = 34 + 115*exp(-((u-.47)/.17)**2) + 56*exp(-((u-.78)/.11)**2)
            y = 379 + envelope*(amp*sin(7*pi*u + 2.9*t)+67*(t-.5))
            if j == 0:
                path.moveTo(x, H-y)
            else:
                path.lineTo(x, H-y)
        pdf.setLineWidth(1.9)
        pdf.setStrokeColor(stroke)
        pdf.drawPath(path)
    nodes = [(1925,379),(2030,264),(2022,450),(2148,347),(2172,507),
             (2244,229),(2276,414),(1956,220),(2096,548),(2292,310),(2195,260)]
    for i,j in [(0,1),(0,2),(0,3),(1,3),(1,7),(1,10),(2,3),(2,4),(2,8),
                (3,6),(3,9),(3,10),(4,6),(4,8),(5,9),(5,10),(6,9),(7,10)]:
        line(*nodes[i], *nodes[j], "#81BCD9", 3.2)
    for i,(x,y) in enumerate(nodes):
        radius = [17,14,19,26,12,12,19,7,8,8,10][i]
        circle(x, y, radius+5, LIGHT)
        circle(x, y, radius, [BLUE,TEAL,SKY][i%3])
        if radius >= 17:
            circle(x, y, radius*.38, WHITE)
    rect(0, 588, W, 133, BLUE)
    text(M, 642, "Ali Ayhan Günder", 40, "Bold", WHITE, limit=1540)
    text(M, 690, "Department of Computer Engineering, Boğaziçi University", 27, "Body", WHITE)
    text(W-M, 640, "THESIS ADVISOR", 22, "Bold", "#D4F4FF", "right")
    text(W-M, 689, "Prof. Dr. Fatih Alagöz", 34, "Semi", WHITE, "right")


def workflow():
    text(M, 804, "How EduTerm builds a learning path", 49, "Bold")
    paragraph(M, 833, "EduTerm links technical terms to their place in a lecture and shows students what to review first. "
              "Across <b>33 lectures</b>, it identified <b>118 terms</b> and flagged <b>19 missing prerequisites</b> in 8.4 minutes on an NVIDIA A40.",
              1190, 28, 36, bottom=985)
    # Example from the project management lecture. Arrows point to dependent concepts.
    start = 1370
    text(start, 791, "PROJECT MANAGEMENT EXAMPLE", 21, "Bold", BLUE)
    for y, label in [(841,"Earned value"),(922,"Actual cost")]:
        rect(start,y-40,283,61,"#DFF2FF")
        text(start+141.5, y, label, 26,"Semi",INK,"center")
        arrow(start+286,y-10,start+389,872,BLUE)
    rect(start+396,830,525,84,"#D5F2EF")
    text(start+658,882,"Cost performance index",30,"Bold","#006B67","center")
    text(start+659,949,"Earned value divided by actual cost",22,"Semi",MUTED,"center")
    steps = [
        ("Transcribe speech", "Whisper processes 16 kHz mono audio in 30-second windows and timestamps each segment."),
        ("Identify key terms", "A language model extracts technical terms and links them to the relevant lecture segments."),
        ("Check definitions", "Hybrid retrieval combines lexical and TF-IDF rankings across seven subject glossaries."),
        ("Order prerequisites", "A directed acyclic graph (DAG) places earlier concepts first and flags missing foundations."),
    ]
    step_width = (SPAN-3*66)/4
    for i,(label, body) in enumerate(steps):
        x = M+i*(step_width+66)
        text(x,1017,label,34,"Bold",BLUE,limit=step_width)
        if i<3:
            arrow(x+step_width-54,1005,x+step_width+21,1005,TEAL,4)
        paragraph(x,1035,body,step_width,25,33,bottom=1180)


def dataset():
    x=LEFT
    heading(x,1200,"Lecture corpus")
    paragraph(x,1285,"The inventory covers <b>40 videos in 12 disciplines</b>, "
              "split evenly between Turkish and English. The recordings span 10.1 hours by source metadata.",bottom=1393)
    text(x,1430,"Videos by subject group",26,"Semi",MUTED)
    categories=[("Computing and AI",10),("Engineering and circuits",8),
                ("Physics and mathematics",8),("Compliance and safety",8),("Social sciences and tourism",6)]
    for i,(label,count) in enumerate(categories):
        y=1482+47*i
        text(x,y,label,24,"Semi")
        rect(x+345,y-20,280,21,LIGHT)
        rect(x+345,y-20,28*count,21,BLUE if i==0 else "#46A2D7")
        text(x+CW,y,str(count),25,"Bold",INK,"right")
    annotation(x,1741,"What the benchmarks cover",
               "Seven lectures have reference transcripts (3 TR, 4 EN). We added an eighth for the noise test. "
               "We also processed <b>133 clips</b> on the cluster and compared human and model reviews of candidate terms.",1940)


def asr():
    x=MID
    heading(x,1200,"Speech recognition")
    paragraph(x,1285,"Whisper Large-v3 had the lowest word error rate (WER) in both languages. The intervals use 10,000 bootstrap samples from the seven lectures.",bottom=1402)
    # WER means and bootstrap intervals from generate_poster_images.py.
    names=["Large-v3","Turbo","Medium","Qwen3-ASR","Nemotron"]
    tr=[(2.1,1.4,3.2),(3.7,1.1,5.2),(4.9,3,8.1),(13.4,8.6,18),(21.4,11.7,28.7)]
    en=[(1,.7,1.2),(1.1,.7,1.7),(1.1,.8,1.3),(2.1,1.3,2.9),(3.5,2.6,4.9)]
    for offset, lang, color in [(0,"Turkish",BLUE),(152,"English",TEAL)]:
        circle(x+offset+8,1420,8,color)
        text(x+offset+26,1428,lang,23,"Semi",color)
    text(x+CW,1428,"WER (%)   /   95% CI",21,"Semi",MUTED,"right")
    for tick in (0,10,20,30):
        xx=x+166+tick*13
        line(xx,1452,xx,1676,LINE,1.5)
        text(xx,1702,str(tick),20,"Semi",MUTED,"center")
    for i,name in enumerate(names):
        y=1474+i*45
        text(x,y+7,name,23,"Semi")
        for j,(series,color) in enumerate([(tr,BLUE),(en,TEAL)]):
            point,lo,hi=series[i]
            yy=y-8+16*j
            line(x+166+lo*13,yy,x+166+hi*13,yy,color,3.5)
            circle(x+166+point*13,yy,6.8,color)
            text(x+CW-66+66*j,y+7,f"{point:.1f}",23,"Bold",color,"right")
    annotation(x,1741,"Turbo ran 5.7× faster",
               "Turbo took 0.033 seconds per second of audio. Its WER difference from Large-v3 was inconclusive (p = 0.438). "
               "Energy-based voice detection raised Turkish WER from 2.1% to 4.1% for Large-v3.",1940)


def propagation():
    x=RIGHT
    heading(x,1200,"Errors across stages")
    paragraph(x,1285,"How much does transcription quality affect term extraction? We evaluated five ASR systems with Qwen 3.5 4B on two gold lectures.",bottom=1434)
    # Verified cross_layer_curve.json (Qwen/Qwen3.5-4B), TR-1 and EN-1.
    text(x,1430,"Term F1 (%) by ASR transcript",25,"Semi",MUTED)
    data=[("Large-v3",36.36,67.92),("Turbo",35.00,65.38),("Medium",33.33,56.52),
          ("Qwen3-ASR",23.81,64.00),("Nemotron",43.90,58.33)]
    for j,(label,color) in enumerate([("TR-1",BLUE),("EN-1",TEAL)]):
        text(x+CW-87+j*87,1430,label,21,"Bold",color,"right")
    start=x+155
    for tick in (0,25,50,75):
        xx=start+tick*4.2
        line(xx,1452,xx,1676,LINE,1.5)
        text(xx,1702,str(tick),20,"Semi",MUTED,"center")
    for i,(label,tr,en) in enumerate(data):
        y=1476+i*45
        text(x,y,label,22,"Semi")
        line(start+tr*4.2,y-7,start+en*4.2,y-7,"#93BECF",4)
        for j,(value,color) in enumerate([(tr,BLUE),(en,TEAL)]):
            circle(start+value*4.2,y-7,7,color)
            text(x+CW-87+j*87,y,f"{value:.1f}",22,"Semi",color,"right")
    annotation(x,1741,"Controlled WER degradation",
               "In a 0%–40% synthetic WER sweep with Qwen 3.5 4B, term F1 dropped from 100% to <b>45.8%</b> in Turkish and <b>60.4%</b> in English, showing higher Turkish sensitivity.",1940)


def models():
    x=LEFT
    heading(x,1960,"Term extraction")
    paragraph(x,2045,"We scored extracted terms against <b>146 reference terms in five lectures</b> and checked answer faithfulness on 48 adversarial retrieval cases.",bottom=2202)
    text(x,2230,"Model",24,"Bold")
    text(x+CW-144,2230,"Term F1",23,"Bold",BLUE,"right")
    text(x+CW,2230,"Faithful",23,"Bold",TEAL,"right")
    rows=[("EduTerm 14B DPO",47.55,95.83),("Bilge 27B Translate",29.38,91.67),
          ("Kumru 2B",6.29,77.08),("Bilge 9B Base",0,56.25)]
    for i,(name,f1,faith) in enumerate(rows):
        y=2281+54*i
        line(x,y-34,x+CW,y-34)
        text(x,y,name,24,"Semi")
        for offset,score,color in [(0,f1,BLUE),(144,faith,TEAL)]:
            right=x+CW-144+offset
            text(right,y,f"{score:.2f}%",23,"Bold",color,"right")
            rect(right-114,y+8,114,4,LIGHT)
            rect(right-114,y+8,1.14*score,4,color)
    annotation(x,2510,"Translation and term recall diverged",
               "Bilge 27B preserved terminology in <b>8 of 8</b> translation examples but recovered only 26 of 146 reference terms. EduTerm 14B recovered 63.",2673)


def latency():
    x=MID
    heading(x,1960,"Inference time")
    paragraph(x,2045,"Qwen 3.8 Flash on EVREN processed Turkish input <b>6.5× faster</b> than the local 4B model. "
              "On the A40, training the 7B LoRA adapter took 13.67 seconds and 27.84 GB of GPU memory.",bottom=2202)
    text(x,2230,"Model and platform",24,"Bold")
    for dx,label,color in [(-128,"TR (s)",BLUE),(0,"EN (s)",TEAL)]:
        text(x+CW+dx,2230,label,23,"Bold",color,"right")
    rows=[("Qwen 3.8 Flash / H200","6.11","4.23"),("7B LoRA / A40","15.28","12.45"),
          ("DeepSeek / EVREN","27.68","24.12"),("Qwen 3.5 4B / RTX 5060","39.55","34.20"),
          ("Qwen 3.5 9B / CPU offload","513.2","322.3")]
    for i,(name,tr,en) in enumerate(rows):
        y=2276+43*i
        if i==0:
            rect(x,2243,CW,43,LIGHT)
        line(x,y-33,x+CW,y-33)
        text(x+8,y,name,24,"Semi")
        text(x+CW-128,y,tr,24,"Bold",BLUE,"right")
        text(x+CW-5,y,en,24,"Bold",TEAL,"right")
    annotation(x,2510,"Local deployment on an 8 GB GPU",
               "Qwen 3.5 4B in 4-bit precision reached <b>51.08% term F1</b> in the local benchmark. Precision was 69.41% and recall was 40.41%. All five Manim videos rendered.",2688)


def safety():
    x=RIGHT
    heading(x,1960,"Tutor reliability")
    paragraph(x,2045,"A 7B model screened requests before the 14B tutor answered. This blocked <b>97.92% of multi-turn attacks</b> and cut cloud GPU use by 63.96%.",bottom=2202)
    text(x,2230,"Input screening",24,"Bold")
    text(x+CW,2230,"Combined F1",23,"Bold",BLUE,"right")
    for i,(name,value) in enumerate([("mmBERT",96.30),("ModernBERT",84.71),("BERTurk",79.12)]):
        y=2275+i*44
        text(x,y,name,24,"Semi")
        rect(x+175,y-20,394,21,LIGHT)
        rect(x+175,y-20,3.94*value,21,TEAL if i==0 else "#47A2D5")
        text(x+CW,y,f"{value:.2f}%",24,"Bold",INK,"right")
    paragraph(x,2384,"mmBERT took <b>12.61 ms</b> per query, 13.5× faster than the 7B filter, and used 2.35 GB of GPU memory.",size=24,leading=31,bottom=2486)
    annotation(x,2510,"Simulated student calibration",
               "Across 540 trials, an 8.34 MB adapter reduced expected calibration error from 0.375 to 0.164. Hints raised simulated comprehension by 13.33 percentage points.",2688)

def study():
    rect(0,2715,W,401,LIGHT)
    rect(0,2715,W,6,SKY)
    text(M,2792,"Which tutor did learners prefer?",49,"Bold")
    text(W-M,2788,"BLINDED STUDY   /   49 PARTICIPANTS",25,"Bold",BLUE,"right")
    text(M-4,2930,"80.8%",126,"Heavy",BLUE)
    paragraph(M,2955,"of decisive votes favored the tutor trained with <b>direct preference optimization (DPO)</b> in the main Turkish cohort.",
              630,25,33,bottom=3107)
    x=MID-10
    text(x,2852,"Turkish cohorts",26,"Bold")
    for i,(label,color) in enumerate([("DPO tutor",BLUE),("Comparison tutor","#506E86")]):
        xx=x+255+i*175
        circle(xx,2843,8,color)
        text(xx+18,2851,label,21,"Semi",INK)
    for i,(label,a,b) in enumerate([("Main group  /  n = 34",42,10),("Pilot  /  n = 9",18,7)]):
        y=2914+i*75
        text(x,y,label,23,"Semi")
        bar=x+255
        part=415*a/(a+b)
        rect(bar,y-32,part,44,BLUE)
        rect(bar+part,y-32,415-part,44,"#506E86")
        text(bar+part/2,y,str(a),25,"Bold",WHITE,"center")
        text(bar+part+(415-part)/2,y,str(b),25,"Bold",WHITE,"center")
    paragraph(x,3032,"Each learner could vote on multiple tasks. The main group chose the DPO tutor in 42 of 52 decisive votes.",
              675,22,29,MUTED,bottom=3110)
    text(RIGHT,2852,"Clarity and quiz scores",27,"Bold")
    paragraph(RIGHT,2875,"The main Turkish group rated clarity <b>4.15/5</b> and averaged <b>72.6%</b> on the quiz. Six English-speaking participants rated clarity <b>4.61/5</b>.",
              size=25,leading=33,bottom=3018)
    paragraph(RIGHT,3023,"The study measured immediate responses. A follow-up could test retention weeks later.",
              size=25,leading=33,bottom=3108)


def footer():
    text(LEFT,3168,"Learning paths and grounding",28,"Bold",BLUE,limit=CW)
    paragraph(LEFT,3182,"Built 33 prerequisite DAGs; 57.6% of explanations met CEFR B1 readability, and 17/28 retrieved terms matched corporate talks (60.7%).",
              CW,21,27,bottom=3304)
    text(MID,3168,"References and support",28,"Bold",BLUE,limit=CW)
    paragraph(MID,3182,"Bloom (1984); Radford et al. (2023); Rafailov et al. (2023). Compute support from Boğaziçi University HPC and the SSB / TÜBİTAK BİLGEM EVREN AI platform.",
              CW,21,27,bottom=3304)
    text(RIGHT,3168,"Conclusion & Future Work",28,"Bold",TEAL,limit=CW)
    paragraph(RIGHT,3182,"EduTerm AI delivers reliable bilingual ASR, DPO tutoring (80.8% preference), and DAGs even on 8 GB GPUs. Future work will measure long-term course retention and expand live mobile tutoring.",
              CW,21,27,bottom=3304)
    rect(0,3310,W,H-3310,BLUE)
    text(M,3350,"Ali Ayhan Günder    /    gunderaliayhan@gmail.com",24,"Semi",WHITE)
    text(W-M,3350,"Boğaziçi University    /    Computer Engineering    /    CMPE 492",24,"Semi",WHITE,"right")


def build():
    global pdf
    pdf = canvas.Canvas(str(OUTPUT), pagesize=A0, pageCompression=1)
    pdf.setCreator("EduTerm AI / CMPE 492")
    pdf.setTitle("EduTerm AI | Mapping technical terms and prerequisites in Turkish and English lectures")
    pdf.setAuthor("Ali Ayhan Günder")
    pdf.setSubject("Boğaziçi University | CMPE 492 | 2026 | A0 portrait")
    masthead()
    workflow()
    for section in (dataset, asr, propagation, models, latency, safety):
        section()
    study()
    footer()
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    build()
