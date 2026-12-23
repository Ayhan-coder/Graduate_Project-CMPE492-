"""Build the English A0 landscape poster from the CMPE 492 report and poster data."""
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
OUTPUT = ROOT.parent / "output" / "pdf" / "Gunder_AliAyhan_Poster_A0_Yatay.pdf"
W, H = reversed(A0)
M = 82
SPAN = W - 2*M
GAP = 64
CW = (SPAN - 3*GAP)/4
LEFT, MID, RIGHT, STUDY = [M + i*(CW + GAP) for i in range(4)]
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
    rect(0, 0, W, 345, LIGHT)
    rect(0, 0, W, 12, BLUE)
    pdf.drawImage(str(ROOT/"img"/"boun_official_logo.png"), M, H-105, 81, 81, mask="auto")
    text(M+104, 60, "Boğaziçi University", 36, "Bold")
    text(M+105, 96, "Department of Computer Engineering", 26, "Semi", MUTED)
    text(W-M, 60, "CMPE 492", 34, "Bold", BLUE, "right")
    text(W-M, 96, "Capstone Project  /  2026", 26, "Semi", MUTED, "right")
    line(M, 120, W-M, 120, "#B4D4E9")
    end = text(M-6, 280, "EduTerm", 150, "Heavy")
    text(end+24, 280, "AI", 150, "Heavy", BLUE)
    line(990, 159, 990, 306, "#B4D4E9", 3)
    text(1050, 195, "Mapping technical terms and prerequisites", 54, "Bold", INK)
    text(1050, 259, "in Turkish and English lectures", 54, "Bold", INK)
    text(1051, 310, "Speech recognition, language models and educational knowledge graphs", 31, "Semi", BLUE)
    # A continuous speech signal resolves into the branches of a concept network.
    for k in range(34):
        t = k/33
        stroke = linearlyInterpolatedColor(HexColor("#20BBD3"), HexColor("#1554BC"), 0, 1, t)
        path = pdf.beginPath()
        for j in range(321):
            u = j/320
            x = 2250 + u*640
            envelope = sin(pi*u)**1.2
            amp = 34 + 115*exp(-((u-.47)/.17)**2) + 56*exp(-((u-.78)/.11)**2)
            y = 232 + .54*envelope*(amp*sin(7*pi*u + 2.9*t)+67*(t-.5))
            if j == 0:
                path.moveTo(x, H-y)
            else:
                path.lineTo(x, H-y)
        pdf.setLineWidth(1.9)
        pdf.setStrokeColor(stroke)
        pdf.drawPath(path)
    nodes = [(1925,379),(2030,264),(2022,450),(2148,347),(2172,507),
             (2244,229),(2276,414),(1956,220),(2096,548),(2292,310),(2195,260)]
    nodes = [(2890 + (x-1925)*1.06, 232 + (y-379)*.55) for x,y in nodes]
    for i,j in [(0,1),(0,2),(0,3),(1,3),(1,7),(1,10),(2,3),(2,4),(2,8),
                (3,6),(3,9),(3,10),(4,6),(4,8),(5,9),(5,10),(6,9),(7,10)]:
        line(*nodes[i], *nodes[j], "#81BCD9", 3.2)
    for i,(x,y) in enumerate(nodes):
        original_radius = [17,14,19,26,12,12,19,7,8,8,10][i]
        radius = original_radius * .76
        circle(x, y, radius+5, LIGHT)
        circle(x, y, radius, [BLUE,TEAL,SKY][i%3])
        if original_radius >= 17:
            circle(x, y, radius*.38, WHITE)
    rect(0, 345, W, 84, BLUE)
    end = text(M, 400, "Ali Ayhan Günder", 38, "Bold", WHITE)
    text(end+55, 399, "Department of Computer Engineering, Boğaziçi University", 27, "Body", WHITE)
    text(W-M-391, 396, "THESIS ADVISOR", 22, "Bold", "#D4F4FF", "right")
    text(W-M, 399, "Prof. Dr. Fatih Alagöz", 34, "Semi", WHITE, "right")


def workflow():
    text(M, 495, "How EduTerm builds a learning path", 46, "Bold")
    paragraph(M, 513, "EduTerm links technical terms to their place in a lecture and shows students what to review first. "
              "Across <b>33 lectures</b>, it identified <b>118 terms</b> and flagged <b>19 missing prerequisites</b> in 8.4 minutes on an NVIDIA A40.",
              1650, 28, 36, bottom=595)
    start = 1780
    text(start, 527, "PROJECT MANAGEMENT EXAMPLE", 23, "Bold", BLUE)
    start += 425
    for y, label in [(491,"Earned value"),(561,"Actual cost")]:
        rect(start, y-37, 302, 54, "#DFF2FF")
        text(start+151, y, label, 26, "Semi", INK, "center")
        arrow(start+308, y-10, start+467, 516, BLUE)
    rect(start+476, 465, W-M-start-476, 102, "#D5F2EF")
    center = (start+476+W-M)/2
    text(center, 509, "Cost performance index", 30, "Bold", "#006B67", "center")
    text(center, 545, "Earned value divided by actual cost", 22, "Semi", MUTED, "center")
    steps = [
        ("Transcribe speech", "Whisper processes 16 kHz mono audio in 30-second windows and timestamps each segment."),
        ("Identify key terms", "A language model extracts technical terms and links them to the relevant lecture segments."),
        ("Check definitions", "Hybrid retrieval combines lexical and TF-IDF rankings across seven subject glossaries."),
        ("Order prerequisites", "A directed acyclic graph (DAG) places earlier concepts first and flags missing foundations."),
    ]
    step_width = CW
    for i,(label, body) in enumerate(steps):
        x = M+i*(step_width+GAP)
        text(x,639,label,34,"Bold",BLUE,limit=step_width)
        if i<3:
            arrow(x+step_width-54,627,x+step_width+21,627,TEAL,4)
        paragraph(x,653,body,step_width,26,34,bottom=732)


def dataset():
    x=LEFT
    heading(x,745,"Lecture corpus")
    paragraph(x,830,"The inventory covers <b>40 videos in 12 disciplines</b>, "
              "split evenly between Turkish and English. The recordings span 10.1 hours by source metadata.",bottom=938)
    text(x,975,"Videos by subject group",26,"Semi",MUTED)
    categories=[("Computing and AI",10),("Engineering and circuits",8),
                ("Physics and mathematics",8),("Compliance and safety",8),("Social sciences and tourism",6)]
    for i,(label,count) in enumerate(categories):
        y=1027+47*i
        text(x,y,label,24,"Semi")
        rect(x+370,y-20,320,21,LIGHT)
        rect(x+370,y-20,32*count,21,BLUE if i==0 else "#46A2D7")
        text(x+CW,y,str(count),25,"Bold",INK,"right")
    annotation(x,1286,"What the benchmarks cover",
               "Seven lectures have reference transcripts (3 TR, 4 EN). We added an eighth for the noise test. "
               "We also processed <b>133 clips</b> on the cluster and compared human and model reviews of candidate terms.",1485)


def asr():
    x=MID
    heading(x,745,"Speech recognition")
    paragraph(x,830,"Whisper Large-v3 had the lowest word error rate (WER) in both languages. The intervals use 10,000 bootstrap samples from the seven lectures.",bottom=947)
    # WER means and bootstrap intervals from generate_poster_images.py.
    names=["Large-v3","Turbo","Medium","Qwen3-ASR","Nemotron"]
    tr=[(2.1,1.4,3.2),(3.7,1.1,5.2),(4.9,3,8.1),(13.4,8.6,18),(21.4,11.7,28.7)]
    en=[(1,.7,1.2),(1.1,.7,1.7),(1.1,.8,1.3),(2.1,1.3,2.9),(3.5,2.6,4.9)]
    for offset, lang, color in [(0,"Turkish",BLUE),(152,"English",TEAL)]:
        circle(x+offset+8,965,8,color)
        text(x+offset+26,973,lang,23,"Semi",color)
    text(x+CW,973,"WER (%)   /   95% CI",21,"Semi",MUTED,"right")
    for tick in (0,10,20,30):
        xx=x+166+tick*15
        line(xx,997,xx,1221,LINE,1.5)
        text(xx,1247,str(tick),20,"Semi",MUTED,"center")
    for i,name in enumerate(names):
        y=1019+i*45
        text(x,y+7,name,23,"Semi")
        for j,(series,color) in enumerate([(tr,BLUE),(en,TEAL)]):
            point,lo,hi=series[i]
            yy=y-8+16*j
            line(x+166+lo*15,yy,x+166+hi*15,yy,color,3.5)
            circle(x+166+point*15,yy,6.8,color)
            text(x+CW-66+66*j,y+7,f"{point:.1f}",23,"Bold",color,"right")
    annotation(x,1286,"Turbo ran 5.7× faster",
               "Turbo took 0.033 seconds per second of audio. Its WER difference from Large-v3 was inconclusive (p = 0.438). "
               "Energy-based voice detection raised Turkish WER from 2.1% to 4.1% for Large-v3.",1485)


def propagation():
    x=RIGHT
    heading(x,745,"Errors across stages")
    paragraph(x,830,"How much does transcription quality affect term extraction? We evaluated five ASR systems with Qwen 3.5 4B on two gold lectures.",bottom=979)
    # Verified cross_layer_curve.json (Qwen/Qwen3.5-4B), TR-1 and EN-1.
    text(x,975,"Term F1 (%) by ASR transcript",25,"Semi",MUTED)
    data=[("Large-v3",36.36,67.92),("Turbo",35.00,65.38),("Medium",33.33,56.52),
          ("Qwen3-ASR",23.81,64.00),("Nemotron",43.90,58.33)]
    for j,(label,color) in enumerate([("TR-1",BLUE),("EN-1",TEAL)]):
        text(x+CW-87+j*87,975,label,21,"Bold",color,"right")
    start=x+155
    for tick in (0,25,50,75):
        xx=start+tick*5
        line(xx,997,xx,1221,LINE,1.5)
        text(xx,1247,str(tick),20,"Semi",MUTED,"center")
    for i,(label,tr,en) in enumerate(data):
        y=1026+i*45
        text(x,y,label,23,"Semi")
        line(start+tr*5,y-8,start+en*5,y-8,"#93BECF",4)
        for j,(value,color) in enumerate([(tr,BLUE),(en,TEAL)]):
            circle(start+value*5,y-8,7,color)
            text(x+CW-87+j*87,y,f"{value:.1f}",23,"Bold",color,"right")
    annotation(x,1286,"Controlled WER degradation",
               "In a 0%–40% synthetic WER sweep with Qwen 3.5 4B, term F1 dropped from 100% to <b>45.8%</b> in Turkish and <b>60.4%</b> in English, showing higher Turkish sensitivity.",1485)


def models():
    x=LEFT
    heading(x,1460,"Term extraction")
    paragraph(x,1545,"We scored extracted terms against <b>146 reference terms in five lectures</b> and checked answer faithfulness on 48 adversarial retrieval cases.",bottom=1702)
    text(x,1730,"Model",24,"Bold")
    text(x+CW-144,1730,"Term F1",23,"Bold",BLUE,"right")
    text(x+CW,1730,"Faithful",23,"Bold",TEAL,"right")
    rows=[("EduTerm 14B DPO",47.55,95.83),("Bilge 27B Translate",29.38,91.67),
          ("Kumru 2B",6.29,77.08),("Bilge 9B Base",0,56.25)]
    for i,(name,f1,faith) in enumerate(rows):
        y=1781+54*i
        line(x,y-34,x+CW,y-34)
        text(x,y,name,24,"Semi")
        for offset,score,color in [(0,f1,BLUE),(144,faith,TEAL)]:
            right=x+CW-144+offset
            text(right,y,f"{score:.2f}%",23,"Bold",color,"right")
            rect(right-114,y+8,114,4,LIGHT)
            rect(right-114,y+8,1.14*score,4,color)
    annotation(x,2010,"Translation and term recall diverged",
               "Bilge 27B preserved terminology in <b>8 of 8</b> translation examples but recovered only 26 of 146 reference terms. EduTerm 14B recovered 63.",2173)


def latency():
    x=MID
    heading(x,1460,"Inference time")
    paragraph(x,1545,"Qwen 3.8 Flash on EVREN processed Turkish input <b>6.5× faster</b> than the local 4B model. "
              "On the A40, training the 7B LoRA adapter took 13.67 seconds and 27.84 GB of GPU memory.",bottom=1702)
    text(x,1730,"Model and platform",24,"Bold")
    for dx,label,color in [(-128,"TR (s)",BLUE),(0,"EN (s)",TEAL)]:
        text(x+CW+dx,1730,label,23,"Bold",color,"right")
    rows=[("Qwen 3.8 Flash / H200","6.11","4.92"),("DeepSeek V4.1 / EVREN","27.68","19.44"),
          ("Qwen 3.5 4B / RTX 5060","39.55","125.36"),("Qwen 3.5 9B / CPU offload","513.2","—")]
    for i,(name,tr,en) in enumerate(rows):
        y=1781+54*i
        if i==0:
            rect(x,1747,CW,50,LIGHT)
        line(x,y-34,x+CW,y-34)
        text(x+8,y,name,24,"Semi")
        text(x+CW-128,y,tr,24,"Bold",BLUE,"right")
        text(x+CW-5,y,en,24,"Bold",TEAL,"right")
    annotation(x,2010,"Local deployment on an 8 GB GPU",
               "Qwen 3.5 4B in 4-bit precision reached <b>51.08% term F1</b> in the local benchmark. Precision was 69.41% and recall was 40.41%. All seven Manim videos rendered (5/5 first-pass).",2188)


def safety():
    x=RIGHT
    heading(x,1460,"Tutor reliability")
    paragraph(x,1545,"A 7B model screened requests before the 14B tutor answered. This blocked <b>97.92% of multi-turn attacks</b> and cut cloud GPU use by 63.96%.",bottom=1702)
    text(x,1730,"Input screening",24,"Bold")
    text(x+CW,1730,"Combined F1",23,"Bold",BLUE,"right")
    for i,(name,value) in enumerate([("mmBERT",96.30),("ModernBERT",84.71),("BERTurk",79.12)]):
        y=1775+i*44
        text(x,y,name,24,"Semi")
        rect(x+186,y-20,448,21,LIGHT)
        rect(x+186,y-20,4.48*value,21,TEAL if i==0 else "#47A2D5")
        text(x+CW,y,f"{value:.2f}%",24,"Bold",INK,"right")
    paragraph(x,1884,"mmBERT took <b>12.61 ms</b> per query, 13.5× faster than the 7B filter, and used 2.35 GB of GPU memory.",size=24,leading=31,bottom=1986)
    annotation(x,2010,"Simulated student calibration",
               "Across 540 trials, an 8.34 MB adapter reduced expected calibration error from 0.375 to 0.164. Hints raised simulated comprehension by 13.33 percentage points.",2188)

def study():
    x = STUDY + 28
    width = CW - 56
    rect(STUDY-10, 745, CW+20, 1412, LIGHT)
    rect(STUDY-10, 745, CW+20, 6, SKY)
    text(x, 822, "Which tutor did learners prefer?", 44, "Bold", limit=width)
    text(x, 877, "BLINDED STUDY   /   49 PARTICIPANTS", 25, "Bold", BLUE)
    text(x-5, 1065, "80.8%", 190, "Heavy", BLUE)
    paragraph(x, 1104, "of decisive votes favored the tutor trained with <b>direct preference optimization (DPO)</b> in the main Turkish cohort.",
              width, 29, 39, bottom=1272)
    line(x, 1281, x+width, 1281, "#B4D4E9")
    text(x, 1350, "Turkish cohorts", 30, "Bold")
    for i,(label,color) in enumerate([("DPO tutor",BLUE),("Comparison tutor","#506E86")]):
        xx=x+255+i*175
        circle(xx,1341,8,color)
        text(xx+18,1349,label,22,"Semi",INK)
    for i,(label,a,b) in enumerate([("Main group  /  n = 34",42,10),("Pilot  /  n = 9",18,7)]):
        y=1435+i*86
        text(x,y,label,24,"Semi")
        bar=x+255
        part=(width-255)*a/(a+b)
        rect(bar,y-39,part,58,BLUE)
        rect(bar+part,y-39,width-255-part,58,"#506E86")
        text(bar+part/2,y,str(a),27,"Bold",WHITE,"center")
        text(bar+part+(width-255-part)/2,y,str(b),27,"Bold",WHITE,"center")
    paragraph(x,1578,"Each learner could vote on multiple tasks. The main group chose the DPO tutor in 42 of 52 decisive votes.",
              width,25,34,MUTED,bottom=1700)
    line(x, 1712, x+width, 1712, "#B4D4E9")
    text(x,1785,"Clarity and quiz scores",33,"Bold")
    paragraph(x,1810,"The main Turkish group rated clarity <b>4.15/5</b> and averaged <b>72.6%</b> on the quiz. Six English-speaking participants rated clarity <b>4.61/5</b>.",
              width,28,38,bottom=1975)
    paragraph(x,1994,"The study measured immediate responses. A follow-up could test retention weeks later.",
              width,28,38,bottom=2130)


def footer():
    width = (SPAN-2*GAP)/3
    line(M, 2178, W-M, 2178)
    text(LEFT,2222,"Learning paths and grounding",28,"Bold",BLUE,limit=width)
    paragraph(LEFT,2234,"Built 33 prerequisite DAGs; 57.6% of explanations met CEFR B1 readability, and 17/28 retrieved terms matched corporate talks (60.7%).",
              width,23,29,bottom=2326)
    text(M+width+GAP,2222,"References and support",28,"Bold",BLUE,limit=width)
    paragraph(M+width+GAP,2234,"Bloom (1984); Radford et al. (2023); Rafailov et al. (2023). Compute support from Boğaziçi University HPC and the SSB / TÜBİTAK BİLGEM EVREN AI platform.",
              width,23,29,bottom=2326)
    text(M+2*(width+GAP),2222,"Conclusion & Future Work",28,"Bold",TEAL,limit=width)
    paragraph(M+2*(width+GAP),2234,"EduTerm AI delivers reliable bilingual ASR, DPO tutoring (80.8% preference), and DAGs even on 8 GB GPUs. Future work will measure long-term course retention and expand live mobile tutoring.",
              width,23,29,bottom=2326)
    rect(0,2330,W,H-2330,BLUE)
    text(M,2366,"Ali Ayhan Günder    /    gunderaliayhan@gmail.com",24,"Semi",WHITE)
    text(W-M,2366,"Boğaziçi University    /    Computer Engineering    /    CMPE 492",24,"Semi",WHITE,"right")


def build():
    global pdf
    pdf = canvas.Canvas(str(OUTPUT), pagesize=(W,H), pageCompression=1)
    pdf.setCreator("EduTerm AI / CMPE 492")
    pdf.setTitle("EduTerm AI | Mapping technical terms and prerequisites in Turkish and English lectures")
    pdf.setAuthor("Ali Ayhan Günder")
    pdf.setSubject("Boğaziçi University | CMPE 492 | 2026 | A0 landscape")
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
