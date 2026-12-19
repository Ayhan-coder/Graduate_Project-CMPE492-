# -*- coding: utf-8 -*-
"""
Records a ~1-minute Bonus Demo showcasing:
  Part A (~30s): Other EduTerm AI Desktop Features
    - Dual-Model ASR Gold Studio (http://127.0.0.1:8766)
    - Eye-Tracker Focus Monitor & In-App Poster / Study Tools (http://127.0.0.1:7860)
  Part B (~28s): Native Android Mobile App on Live Emulator (`knb_phone`)
    - Installs & launches `edu.boun.cmpe492.edutermeval/.MainActivity`
    - Records screen directly via `adb shell screenrecord` with automated taps/swipes
    - Composites cleanly onto a 1600x900 dark studio frame with feature callouts

Outputs:
  1. presentation/eduterm_bonus_features_and_mobile_1min.mp4  (~58s standalone)
  2. presentation/eduterm_complete_demo_with_mobile_5min.mp4  (~4m16s combined with v3!)
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import time
from pathlib import Path

import edge_tts
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
PRES = ROOT / "presentation"
ADB = r"C:\Users\Slayer\AppData\Local\Android\Sdk\platform-tools\adb.exe"
APK = ROOT / "mobile_eval_app" / "android" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"

RAW_DESKTOP_DIR = PRES / "_bonus_desktop_raw"
DESKTOP_CLIP = PRES / "_bonus_desktop_1600x900.mp4"
MOBILE_RAW = PRES / "_bonus_mobile_raw.mp4"
MOBILE_FRAMED = PRES / "_bonus_mobile_1600x900.mp4"
BONUS_AUDIO = PRES / "_bonus_voiceover_1min.mp3"
BONUS_FINAL = PRES / "eduterm_bonus_features_and_mobile_1min.mp4"
MAIN_V3_MP4 = PRES / "eduterm_demo_video_final.mp4"
COMBINED_5MIN = PRES / "eduterm_complete_demo_with_mobile_5min.mp4"

BONUS_SCRIPT = (
    "Let's also look at two more key parts of EduTerm AI. "
    "First, here is our Dual-Model ASR Gold Studio. "
    "It runs two independent Whisper models side by side on every lecture clip, "
    "highlights exact word-level disagreements, and lets a human reviewer listen and fix errors cleanly. "
    "Inside the main studio, students can also enable the Eye-Tracker focus monitor "
    "and review flashcards, quiz terms, and the full interactive benchmark poster. "
    "Second, here is our native Android mobile app running live on the Android emulator. "
    "We built this mobile app to run our blinded human evaluation study with 49 real participants. "
    "Learners read B1 concept explanations, answer quick comprehension quizzes, "
    "and vote side by side between our DPO Socratic tutor and the baseline model, right from their phone. "
    "Thank you for watching the complete EduTerm AI demonstration."
)

CURSOR_JS = r"""
(() => {
  if (document.getElementById('__demo_cursor')) return;
  const style = document.createElement('style');
  style.textContent = `
    #__demo_cursor {
      position: fixed; left: 800px; top: 450px; z-index: 2147483647;
      pointer-events: none; width: 28px; height: 28px;
      transform: translate(-3px, -3px);
      filter: drop-shadow(0 3px 6px rgba(0,0,0,0.45));
    }
    .__demo_ripple {
      position: fixed; z-index: 2147483646; pointer-events: none;
      width: 18px; height: 18px; border-radius: 50%;
      border: 3px solid #2563eb; background: rgba(37, 99, 235, 0.30);
      transform: translate(-50%, -50%) scale(0.4);
      animation: __rippleAnim 0.42s ease-out forwards;
    }
    @keyframes __rippleAnim {
      to { transform: translate(-50%, -50%) scale(2.8); opacity: 0; }
    }
    #__demo_caption_pill {
      position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%);
      z-index: 2147483645; pointer-events: none;
      background: rgba(15, 23, 42, 0.92); color: #f8fafc;
      font-family: 'Segoe UI', Inter, sans-serif; font-size: 16px; font-weight: 600;
      padding: 9px 22px; border-radius: 999px;
      border: 1px solid rgba(96, 165, 250, 0.5);
      box-shadow: 0 8px 24px rgba(0,0,0,0.35);
    }
  `;
  document.head.appendChild(style);
  const cur = document.createElement('div');
  cur.id = '__demo_cursor';
  cur.innerHTML = `<svg viewBox="0 0 28 28" width="28" height="28">
    <path d="M4 2 L4 22 L9.5 17 L13.8 25.5 L17 24 L12.7 15.5 L20 15.5 Z"
          fill="#2563eb" stroke="#ffffff" stroke-width="2" stroke-linejoin="round"/>
  </svg>`;
  document.body.appendChild(cur);
  const pill = document.createElement('div');
  pill.id = '__demo_caption_pill';
  pill.textContent = 'EduTerm AI — Bonus Features & Mobile App';
  document.body.appendChild(pill);
  window.__moveCursor = (x, y) => { const c = document.getElementById('__demo_cursor'); if (c) { c.style.left = x + 'px'; c.style.top = y + 'px'; } };
  window.__clickRipple = (x, y) => { const r = document.createElement('div'); r.className = '__demo_ripple'; r.style.left = x + 'px'; r.style.top = y + 'px'; document.body.appendChild(r); setTimeout(() => r.remove(), 450); };
  window.__setBanner = (t) => { const p = document.getElementById('__demo_caption_pill'); if (p) p.textContent = t; };
})();
"""


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    ).strip()
    return float(out)


def adb(*args: str, check: bool = False) -> str:
    res = subprocess.run([ADB, *args], capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"adb {args} failed: {res.stderr}")
    return res.stdout.strip()


def record_desktop_bonus() -> Path:
    if RAW_DESKTOP_DIR.exists():
        shutil.rmtree(RAW_DESKTOP_DIR)
    RAW_DESKTOP_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            headless=False,
            args=["--window-size=1620,960", "--window-position=40,20"],
        )
        context = browser.new_context(
            viewport={"width": 1600, "height": 900},
            record_video_dir=str(RAW_DESKTOP_DIR),
            record_video_size={"width": 1600, "height": 900},
        )
        page = context.new_page()
        cx, cy = 800.0, 450.0

        def ensure(banner: str) -> None:
            page.evaluate(CURSOR_JS)
            page.evaluate(f"window.__moveCursor({cx:.1f}, {cy:.1f})")
            page.evaluate("(t) => window.__setBanner(t)", banner)

        def glide(tx: float, ty: float, dur: float = 0.45) -> None:
            nonlocal cx, cy
            sx, sy = cx, cy
            steps = max(16, int(dur * 28))
            for i in range(1, steps + 1):
                u = i / steps
                e = 3 * u * u - 2 * u * u * u
                cx, cy = sx + (tx - sx) * e, sy + (ty - sy) * e
                page.mouse.move(cx, cy)
                page.evaluate(f"window.__moveCursor({cx:.1f}, {cy:.1f})")
                time.sleep(dur / steps)

        def click_sel(sel: str, pause: float = 0.8) -> bool:
            try:
                loc = page.locator(sel).first
                if not loc.is_visible(timeout=1500):
                    return False
                box = loc.bounding_box()
                if not box:
                    return False
                tx, ty = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                glide(tx, ty, 0.40)
                page.evaluate(f"window.__clickRipple({tx:.1f}, {ty:.1f})")
                page.mouse.click(tx, ty)
                time.sleep(pause)
                return True
            except Exception:
                return False

        # 1. Dual-Model ASR Gold Studio (~16s)
        page.goto("http://127.0.0.1:8766", wait_until="networkidle")
        ensure("Dual-Model ASR Gold Studio — Parallel Whisper Cross-Audit (12 Gold / 113 Clips)")
        glide(300, 260, 0.55)
        time.sleep(1.2)
        glide(920, 260, 0.65)
        time.sleep(1.5)
        # Scroll down to show dual-model word diff & audio review controls
        for sy in (220, 480, 720, 200):
            page.evaluate(f"window.scrollTo({{top: {sy}, behavior: 'smooth'}})")
            glide(450 + (sy % 650), 380 + (sy % 220), 0.7)
            time.sleep(1.4)

        # 2. EduTerm AI Main Studio: Eye-Tracker + Poster Modal (~14s)
        page.goto("http://127.0.0.1:7860", wait_until="networkidle")
        ensure("EduTerm AI Studio — Eye-Tracker Focus Monitor & In-App Benchmark Poster")
        click_sel("#btnToggleLanguage", pause=0.8)
        click_sel("#btnToggleEyeTrackerPill", pause=1.8)
        glide(820, 440, 0.55)
        time.sleep(1.5)
        click_sel("#btnOpenPoster", pause=2.2)
        glide(520, 360, 0.65)
        glide(1080, 520, 0.65)
        time.sleep(2.0)

        vid_path = Path(page.video.path())
        context.close()
        browser.close()

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(vid_path),
            "-r", "30", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            str(DESKTOP_CLIP),
        ],
        check=True,
    )
    print(f"DESKTOP_BONUS_READY: {DESKTOP_CLIP} ({probe_duration(DESKTOP_CLIP):.2f}s)")
    return DESKTOP_CLIP


def record_mobile_emulator() -> Path:
    print("Waiting for Android emulator (knb_phone) boot...")
    adb("wait-for-device")
    for _ in range(60):
        boot = adb("shell", "getprop", "sys.boot_completed")
        if boot == "1":
            break
        time.sleep(2)
    time.sleep(3)

    print("Installing & launching EduTerm Mobile Evaluation App...")
    adb("install", "-r", str(APK))
    adb("shell", "input", "keyevent", "82")  # unlock screen
    time.sleep(1)
    adb("shell", "am", "start", "-n", "edu.boun.cmpe492.edutermeval/.MainActivity")
    time.sleep(3)

    # Get screen dimensions for clean swipes/taps
    wm = adb("shell", "wm", "size")
    w, h = 1080, 2400
    if "Physical size:" in wm:
        try:
            dims = wm.split("Physical size:")[-1].strip().splitlines()[0].split("x")
            w, h = int(dims[0]), int(dims[1])
        except Exception:
            pass
    print(f"Emulator screen: {w}x{h} — starting 28s screenrecord...")

    adb("shell", "rm", "-f", "/sdcard/eduterm_mobile.mp4")
    rec_proc = subprocess.Popen(
        [ADB, "shell", "screenrecord", "--time-limit", "28", "--bit-rate", "6000000", "/sdcard/eduterm_mobile.mp4"]
    )
    time.sleep(2.5)

    # Automated smooth swipes & taps through the mobile app!
    cx = w // 2
    # Scroll down gently to show consent / intro / study cards
    for _ in range(3):
        adb("shell", "input", "swipe", str(cx), str(int(h * 0.72)), str(cx), str(int(h * 0.30)), "450")
        time.sleep(2.5)
    # Tap primary start/continue button area near lower-center
    adb("shell", "input", "tap", str(cx), str(int(h * 0.80)))
    time.sleep(3.0)
    # Scroll down to show quiz / A-B tutor comparison screen
    for _ in range(3):
        adb("shell", "input", "swipe", str(cx), str(int(h * 0.74)), str(cx), str(int(h * 0.28)), "450")
        time.sleep(2.6)
    # Scroll back up slightly
    adb("shell", "input", "swipe", str(cx), str(int(h * 0.35)), str(cx), str(int(h * 0.75)), "450")
    time.sleep(2.5)

    rec_proc.wait(timeout=35)
    time.sleep(1.5)
    adb("pull", "/sdcard/eduterm_mobile.mp4", str(MOBILE_RAW), check=True)
    print(f"MOBILE_RAW_PULLED: {MOBILE_RAW} ({probe_duration(MOBILE_RAW):.2f}s)")

    # Composite portrait mobile recording cleanly into a 1600x900 dark studio slide
    # Left/right clean dark background (#0f172a), phone scaled to height 820 centered!
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=#0f172a:s=1600x900:r=30",
            "-i", str(MOBILE_RAW),
            "-filter_complex",
            "[1:v]scale=-2:820,fps=30[phone];[0:v][phone]overlay=(W-w)/2:(H-h)/2:shortest=1,"
            "drawtext=text='EduTerm AI — Native Android Mobile App (Live Emulator)':fontcolor=white:fontsize=26:x=(w-text_w)/2:y=12",
            "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            str(MOBILE_FRAMED),
        ],
        check=True,
    )
    print(f"MOBILE_FRAMED_READY: {MOBILE_FRAMED} ({probe_duration(MOBILE_FRAMED):.2f}s)")
    return MOBILE_FRAMED


def main() -> None:
    # 1. Synthesize 1-minute bonus voiceover
    async def synth():
        comm = edge_tts.Communicate(BONUS_SCRIPT, voice="en-US-GuyNeural", rate="-6%")
        await comm.save(str(BONUS_AUDIO))

    asyncio.run(synth())
    aud_dur = probe_duration(BONUS_AUDIO)
    print(f"BONUS_AUDIO_READY: {BONUS_AUDIO} ({aud_dur:.2f}s)")

    # 2. Record Desktop Extra Features + Live Android Emulator
    d_clip = record_desktop_bonus()
    m_clip = record_mobile_emulator()

    # 3. Concatenate Desktop Bonus + Mobile Emulator and sync cleanly to BONUS_AUDIO
    concat_txt = PRES / "_bonus_concat.txt"
    concat_txt.write_text(f"file '{d_clip.as_posix()}'\nfile '{m_clip.as_posix()}'\n", encoding="utf-8")
    raw_bonus = PRES / "_bonus_concat_raw.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(raw_bonus)],
        check=True,
    )
    raw_b_dur = probe_duration(raw_bonus)
    pts_f = aud_dur / max(1.0, raw_b_dur)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(raw_bonus),
            "-i", str(BONUS_AUDIO),
            "-vf", f"setpts={pts_f:.5f}*PTS",
            "-r", "30",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(BONUS_FINAL),
        ],
        check=True,
    )
    b_dur = probe_duration(BONUS_FINAL)
    print(f"BONUS_1MIN_READY: {BONUS_FINAL} ({b_dur:.2f}s, {BONUS_FINAL.stat().st_size/(1024*1024):.2f} MB)")

    # 4. Also combine Main v3 (3:18) + Bonus 1-Min (~0:52) into ONE complete <5-min Master Video!
    if MAIN_V3_MP4.exists():
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(MAIN_V3_MP4),
                "-i", str(BONUS_FINAL),
                "-filter_complex",
                "[0:v]fps=30,scale=1600:900,setsar=1[v0];[1:v]fps=30,scale=1600:900,setsar=1[v1];"
                "[0:a]aresample=48000,aformat=channel_layouts=mono[a0];[1:a]aresample=48000,aformat=channel_layouts=mono[a1];"
                "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]",
                "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k",
                str(COMBINED_5MIN),
            ],
            check=True,
        )
        c_dur = probe_duration(COMBINED_5MIN)
        print(f"COMBINED_5MIN_READY: {COMBINED_5MIN} ({c_dur:.2f}s, {COMBINED_5MIN.stat().st_size/(1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
