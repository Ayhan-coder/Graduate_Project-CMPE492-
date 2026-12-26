"""Generate multi-resolution Windows icon (assets/icon.ico) for EduTerm AI Desktop."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "assets" / "icon.ico"
OUT.parent.mkdir(parents=True, exist_ok=True)

S = 512
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)

# Rounded navy-to-blue studio badge
d.rounded_rectangle((16, 16, S - 16, S - 16), radius=108, fill=(16, 51, 83, 255), outline=(56, 189, 248, 255), width=14)

# Accent acoustic bars at top-center
bars = [(-88, 60), (-44, 110), (0, 150), (44, 105), (88, 65)]
cols = [(50, 183, 227, 255), (0, 134, 127, 255), (56, 189, 248, 255), (0, 134, 127, 255), (50, 183, 227, 255)]
cy = 185
for (dx, h), col in zip(bars, cols):
    cx = S // 2 + dx
    d.rounded_rectangle((cx - 14, cy - h // 2, cx + 14, cy + h // 2), radius=12, fill=col)

# Crisp "ET" monogram below
font = None
for fname in ("seguibl.ttf", "segoeuib.ttf", "arialbd.ttf"):
    try:
        font = ImageFont.truetype(fname, 155)
        break
    except OSError:
        continue
if font is None:
    font = ImageFont.load_default()

text = "ET"
bbox = d.textbbox((0, 0), text, font=font)
tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
d.text(((S - tw) / 2 - bbox[0], 295 - bbox[1]), text, font=font, fill=(248, 250, 252, 255))

img.save(OUT, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("ICON_OK:", OUT, OUT.stat().st_size, "bytes")
