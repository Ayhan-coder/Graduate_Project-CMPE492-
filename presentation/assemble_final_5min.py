# -*- coding: utf-8 -*-
"""
Assembles ALL recorded EduTerm AI videos into:
  1. presentation/eduterm_bonus_features_and_mobile_1min.mp4 (~56s standalone)
  2. presentation/eduterm_MASTER_5MIN_FINAL.mp4 (~299.5s = exact 5:00 max!)

Combines:
  - Main v3 walkthrough (Live EduTerm Local Studio, Concept Graph, Socratic Tutor,
    3 Manimator Videos, Web Poster, Portrait A0 Poster) + 4th Manimator highlight
    synced to `eduterm_demo_voiceover_5min.mp3` (243.65s)
  - Bonus Desktop Features (Dual-Model ASR Gold Studio, Eye-Tracker, Poster Modal)
    + Live Android Emulator (`knb_phone`) Mobile App framed on a 1600x900 dark studio slide
    synced to `_bonus_voiceover_1min.mp3` (56.52s)
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parent.parent
PRES = ROOT / "presentation"

MAIN_RAW_V3 = sorted((PRES / "_demo_raw_rec_v3").glob("*.webm"))[-1]
EXTRA_MANIM = ROOT / "experiments" / "gui" / "static" / "generated_videos" / "explainer_1791145995_aca8fa.mp4"
MAIN_AUDIO = PRES / "eduterm_demo_voiceover_5min.mp3"

DESKTOP_BONUS = PRES / "_bonus_desktop_1600x900.mp4"
MOBILE_RAW = PRES / "_bonus_mobile_raw.mp4"
MOBILE_BG_PNG = PRES / "_mobile_studio_bg.png"
MOBILE_FRAMED = PRES / "_bonus_mobile_1600x900.mp4"
BONUS_AUDIO = PRES / "_bonus_voiceover_1min.mp3"

BONUS_FINAL = PRES / "eduterm_bonus_features_and_mobile_1min.mp4"
MASTER_5MIN = PRES / "eduterm_MASTER_5MIN_FINAL.mp4"


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    ).strip()
    return float(out)


def make_mobile_bg_png() -> None:
    """Create a crisp 1600x900 studio slide framing the centered Android emulator."""
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Top title bar
    ax.text(8.0, 8.58, "EduTerm AI — Native Android Mobile Studio (Live Emulator)",
            color="#38bdf8", fontsize=22, fontweight="bold", ha="center", va="center", family="DejaVu Sans")

    # Left callout card
    left_card = patches.FancyBboxPatch((0.55, 2.2), 4.85, 5.2, boxstyle="round,pad=0.18,rounding_size=0.25",
                                       linewidth=1.8, edgecolor="#1e3a5f", facecolor="#111c33")
    ax.add_patch(left_card)
    ax.text(2.97, 6.85, "Mobile Studio Features", color="#f8fafc", fontsize=17, fontweight="bold", ha="center", family="DejaVu Sans")
    left_lines = [
        "• Native Android App",
        "  (edu.boun.cmpe492.edutermstudio)",
        "• Mobile Lecture & Term View",
        "• CEFR-B1 Explanations On-The-Go",
        "• Socratic AI Tutor & Hints",
        "• Synced with Local / Cloud Backend",
    ]
    y = 6.05
    for ln in left_lines:
        ax.text(0.85, y, ln, color="#cbd5e1", fontsize=13.5, ha="left", va="center", family="DejaVu Sans")
        y -= 0.62

    # Right callout card
    right_card = patches.FancyBboxPatch((10.60, 2.2), 4.85, 5.2, boxstyle="round,pad=0.18,rounding_size=0.25",
                                        linewidth=1.8, edgecolor="#1e3a5f", facecolor="#111c33")
    ax.add_patch(right_card)
    ax.text(13.02, 6.85, "Verified Human Results", color="#34d399", fontsize=17, fontweight="bold", ha="center", family="DejaVu Sans")
    right_lines = [
        "• N = 49 Real Participants",
        "  (3 Independent Cohorts)",
        "• 80.8% DPO Preference",
        "  (42–10, p < 10⁻⁵ in N = 34)",
        "• 4.15 / 5.0 Clarity Rating",
        "• 72.6% Quiz Accuracy",
    ]
    y = 6.05
    for ln in right_lines:
        ax.text(10.90, y, ln, color="#cbd5e1", fontsize=13.5, ha="left", va="center", family="DejaVu Sans")
        y -= 0.62

    # Subtle phone bezel frame in center
    bezel = patches.FancyBboxPatch((6.10, 0.36), 3.80, 7.82, boxstyle="round,pad=0.06,rounding_size=0.22",
                                   linewidth=2.4, edgecolor="#38bdf8", facecolor="#020617")
    ax.add_patch(bezel)

    ax.text(8.0, 0.14, "Boğaziçi University CMPE 492 Capstone Project  •  Live Android Emulator Capture (knb_phone)",
            color="#64748b", fontsize=11, ha="center", va="center", family="DejaVu Sans")

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(MOBILE_BG_PNG, dpi=100, facecolor="#0b1120")
    plt.close(fig)


def main() -> None:
    # 1. Build crisp 1600x900 framed mobile emulator clip
    make_mobile_bg_png()
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-loop", "1", "-i", str(MOBILE_BG_PNG),
            "-i", str(MOBILE_RAW),
            "-filter_complex",
            "[1:v]scale=-2:760,fps=30[phone];[0:v][phone]overlay=(W-w)/2:80:shortest=1",
            "-threads", "4", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            str(MOBILE_FRAMED),
        ],
        check=True,
    )
    print(f"MOBILE_FRAMED_OK: {MOBILE_FRAMED} ({probe_duration(MOBILE_FRAMED):.2f}s)")

    # 2. Build standalone ~56s Bonus Video (Desktop Extra Features + Framed Mobile Emulator + Bonus Audio)
    b_aud_dur = probe_duration(BONUS_AUDIO)
    d_dur = probe_duration(DESKTOP_BONUS)
    m_dur = probe_duration(MOBILE_FRAMED)
    b_pts = b_aud_dur / max(1.0, d_dur + m_dur)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(DESKTOP_BONUS),
            "-i", str(MOBILE_FRAMED),
            "-i", str(BONUS_AUDIO),
            "-filter_complex",
            f"[0:v]fps=30,scale=1600:900,setsar=1[v0];[1:v]fps=30,scale=1600:900,setsar=1[v1];"
            f"[v0][v1]concat=n=2:v=1:a=0,setpts={b_pts:.5f}*PTS[v]",
            "-map", "[v]", "-map", "2:a",
            "-threads", "4", "-r", "30", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(BONUS_FINAL),
        ],
        check=True,
    )
    print(f"BONUS_1MIN_READY: {BONUS_FINAL} ({probe_duration(BONUS_FINAL):.2f}s)")

    # 3. Build Main 4:03 segment (v3 raw + extra Manimator video -> exact match to 243.65s main audio)
    main_seg = PRES / "_master_part1_main.mp4"
    m_aud_dur = probe_duration(MAIN_AUDIO)
    v3_dur = probe_duration(MAIN_RAW_V3)
    em_dur = probe_duration(EXTRA_MANIM)
    m_pts = m_aud_dur / max(1.0, v3_dur + em_dur)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(MAIN_RAW_V3),
            "-i", str(EXTRA_MANIM),
            "-i", str(MAIN_AUDIO),
            "-filter_complex",
            f"[0:v]fps=30,scale=1600:900,setsar=1[v0];"
            f"[1:v]fps=30,scale=1600:900:force_original_aspect_ratio=decrease,pad=1600:900:(ow-iw)/2:(oh-ih)/2:color=#0a0f1c,setsar=1[v1];"
            f"[v0][v1]concat=n=2:v=1:a=0,setpts={m_pts:.5f}*PTS[v]",
            "-map", "[v]", "-map", "2:a",
            "-threads", "4", "-r", "30", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(main_seg),
        ],
        check=True,
    )
    print(f"MAIN_PART1_READY: {main_seg} ({probe_duration(main_seg):.2f}s)")

    # 4. Concatenate Part 1 (~243.6s) + Part 2 (~56.4s) -> EXACT 5:00 (299.5s) Master MP4!
    total_raw = probe_duration(main_seg) + probe_duration(BONUS_FINAL)
    target = 299.0  # Strictly <= 5:00 (4m 59s)
    speed_adj = max(1.0, total_raw / target)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(main_seg),
            "-i", str(BONUS_FINAL),
            "-filter_complex",
            f"[0:v]fps=30,scale=1600:900,setsar=1[v0];[1:v]fps=30,scale=1600:900,setsar=1[v1];"
            f"[0:a]aresample=48000,aformat=channel_layouts=mono[a0];[1:a]aresample=48000,aformat=channel_layouts=mono[a1];"
            f"[v0][a0][v1][a1]concat=n=2:v=1:a=1[vc][ac];"
            f"[vc]setpts={1.0/speed_adj:.6f}*PTS[v];[ac]atempo={speed_adj:.6f}[a]",
            "-map", "[v]", "-map", "[a]",
            "-threads", "4", "-r", "30", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-t", "299.5",
            str(MASTER_5MIN),
        ],
        check=True,
    )
    final_dur = probe_duration(MASTER_5MIN)
    print(f"MASTER_5MIN_READY: {MASTER_5MIN} | DURATION={final_dur:.2f}s ({MASTER_5MIN.stat().st_size/(1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
