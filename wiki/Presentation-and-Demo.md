# Presentation and Demo

`presentation/` holds the defense deck and the demo-video assembly pipeline.

## Defense Deck

- **`slides.md`** — Marp document (theme `uncover`, dark gradient style), the single source of truth for all 16 defense slides including speaker notes.
- **`index.html`** — self-contained, zero-dependency interactive browser deck (keyboard navigation: Right/Space forward, Left/Back backward, P/O/F special views).
- **`serve_presentation.py`** — stdlib `http.server` on a free localhost port; auto-opens the browser.

```bat
run_presentation.bat
:: or: python presentation/serve_presentation.py  (default http://localhost:8000)
```

## Demo Video Assembly

- **`assemble_final_5min.py`** — orchestrates `ffmpeg`/`ffprobe`: builds a ~56 s bonus clip (desktop features + framed Android emulator) and a ~243.6 s main segment synced to the voiceover MP3, concatenates, and speed-adjusts so the master (`eduterm_MASTER_5MIN_FINAL.mp4`) is exactly ≤ 299.5 s.
- **Recording helpers** — `record_eduterm_demo.py`, `record_eduterm_demo_v2.py`, `record_bonus_and_mobile.py` capture raw screen/video inputs.
- **`_manim_stage*.html`, `_poster_stage*.html`** — Manimator preview pages used during animation generation.
- External tools required: `ffmpeg`, `ffprobe`, `yt-dlp`.

> The official submission demo is the 4-minute cut in `FINAL_TESLIM_22ARALIK/Gunder_AliAyhan_Demo_4min.mp4` (see [[Deliverables and Reports]]).

See also: [[Deliverables and Reports]] · [[Home]]