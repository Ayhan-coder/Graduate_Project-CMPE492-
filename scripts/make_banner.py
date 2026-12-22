"""Generate the EduTerm AI banner (docs/assets/eduterm_banner.png)."""
from math import pi, sin, exp
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "eduterm_banner.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

S = 2  # supersample
W, H = 1600 * S, 420 * S
NAVY, BLUE, TEAL, SKY = (16, 51, 83), (7, 106, 185), (0, 134, 127), (50, 183, 227)

img = Image.new("RGB", (W, H), (233, 245, 252))
d = ImageDraw.Draw(img)

# top accent bar + bottom band
d.rectangle((0, 0, W, 10 * S), fill=BLUE)
d.rectangle((0, H - 64 * S, W, H), fill=BLUE)


def font(name, size):
    for f in (name, "segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, size * S)
        except OSError:
            continue
    return ImageFont.load_default()


f_title = font("seguibl.ttf", 118)
f_sub = font("segoeuib.ttf", 36)
f_small = font("seguisb.ttf", 25)
f_band = font("seguisb.ttf", 27)

x0 = 80 * S
d.text((x0, 34 * S), "EduTerm", font=f_title, fill=NAVY)
tw = d.textlength("EduTerm ", font=f_title)
d.text((x0 + tw, 34 * S), "AI", font=f_title, fill=BLUE)
d.text((x0 + 4 * S, 182 * S), "Mapping technical terms and prerequisites", font=f_sub, fill=NAVY)
d.text((x0 + 4 * S, 226 * S), "in Turkish and English lectures", font=f_sub, fill=NAVY)
d.text((x0 + 4 * S, 282 * S), "Speech recognition  \u00b7  language models  \u00b7  knowledge graphs",
       font=f_small, fill=BLUE)
d.text((x0 + 4 * S, H - 50 * S), "Bo\u011fazi\u00e7i University  /  Computer Engineering  /  CMPE 492 Capstone  /  2026",
       font=f_band, fill=(255, 255, 255))

# speech waveform resolving into a concept network
for k in range(30):
    t = k / 29
    col = (int(32 + (21 - 32) * t), int(187 + (84 - 187) * t), int(211 + (188 - 211) * t))
    pts = []
    for j in range(321):
        u = j / 320
        x = (920 + u * 360) * S
        env = sin(pi * u) ** 1.2
        amp = 22 + 80 * exp(-((u - .47) / .17) ** 2) + 38 * exp(-((u - .78) / .11) ** 2)
        y = (190 + env * (amp * sin(7 * pi * u + 2.9 * t) + 46 * (t - .5))) * S
        pts.append((x, y))
    d.line(pts, fill=col, width=int(1.6 * S))

nodes = [(1290, 190), (1370, 105), (1362, 262), (1450, 172), (1468, 300),
         (1520, 82), (1530, 238), (1318, 72), (1428, 330), (1560, 148)]
edges = [(0, 1), (0, 2), (0, 3), (1, 3), (1, 7), (2, 3), (2, 4), (2, 8),
         (3, 6), (3, 9), (4, 6), (4, 8), (5, 9), (6, 9)]
for i, j in edges:
    d.line([(nodes[i][0] * S, nodes[i][1] * S), (nodes[j][0] * S, nodes[j][1] * S)],
           fill=(129, 188, 217), width=int(2.4 * S))
radii = [15, 12, 16, 22, 10, 10, 16, 7, 8, 8]
cols = [BLUE, TEAL, SKY]
for n, ((x, y), r) in enumerate(zip(nodes, radii)):
    r *= S
    d.ellipse((x * S - r - 4 * S, y * S - r - 4 * S, x * S + r + 4 * S, y * S + r + 4 * S), fill=(233, 245, 252))
    d.ellipse((x * S - r, y * S - r, x * S + r, y * S + r), fill=cols[n % 3])
    if r >= 15 * S:
        rr = int(r * .38)
        d.ellipse((x * S - rr, y * S - rr, x * S + rr, y * S + rr), fill=(255, 255, 255))

img = img.resize((1600, 420), Image.Resampling.LANCZOS)
img.save(OUT, optimize=True)
print("BANNER_OK", OUT, OUT.stat().st_size // 1024, "KB")
